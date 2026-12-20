"""Four-tool environment: search_document, read_table, calculate, submit_answer.

Contract:
  * Every call returns a JSON-serialisable dict.  Success: {"ok": true, ...}.
    Failure: {"ok": false, "error": {"code": str, "message": str}}.
  * Outputs depend only on (tool name, arguments, document snapshots, tool
    version) -> deterministic for fixed snapshots.
  * The environment holds PageDocument objects only.  It has no access to gold
    answers, programs or gold evidence, and returns no correctness feedback:
    submit_answer only validates the submission's format and evidence ids.
"""
from __future__ import annotations

import copy
import math
import re
from collections import Counter
from typing import Any

import jsonschema

from .calculator import CalcError, evaluate
from .document import PageDocument
from .table_parser import PARSER_VERSION, clean_label, page_unit_mentions, parse_cell, parse_table

TOOL_VERSION = "finrepair-tools-v1"
SEARCH_TOP_K_DEFAULT = 5
SEARCH_TOP_K_MAX = 10

TOOL_SPECS: list[dict] = [
    {
        "name": "search_document",
        "description": "Lexical (BM25) search over the text passages and table rows of one document. "
                       "Returns passages with stable evidence ids (text_N or table_0.row_N).",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "required": ["query", "document_id"],
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 500},
                "document_id": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": SEARCH_TOP_K_MAX},
            },
        },
    },
    {
        "name": "read_table",
        "description": "Return a table of the document with its header row, row evidence ids, and any unit "
                       "or fiscal-period labels observed in the document.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "required": ["document_id", "table_id"],
            "properties": {"document_id": {"type": "string"}, "table_id": {"type": "string"}},
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression with + - * / ** ( ) and abs/round/min/max. "
                       "Use plain numbers: no commas, currency symbols or % signs.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "required": ["expression"],
            "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 300}},
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final answer (ends the episode). Give the number (append % for percentages) "
                       "and the evidence ids that support it.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "required": ["answer", "evidence_ids"],
            "properties": {
                "answer": {"type": ["string", "number"]},
                "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 20,
                                 "items": {"type": "string"}, "uniqueItems": True},
            },
        },
    },
]
TOOL_NAMES = tuple(t["name"] for t in TOOL_SPECS)
_VALIDATORS = {t["name"]: jsonschema.Draft202012Validator(t["parameters"]) for t in TOOL_SPECS}

# ---------------------------------------------------------------- tools v2
TOOL_VERSION_V2 = "finrepair-tools-v2"
UNIT_ENUM = ["percent", "percentage_points", "basis_points", "currency", "count", "ratio", "other"]
SCALE_ENUM = ["units", "thousands", "millions", "billions"]
TOOL_SPECS_V2: list[dict] = copy.deepcopy(TOOL_SPECS)
for _t in TOOL_SPECS_V2:
    if _t["name"] == "read_table":
        _t["description"] = ("Return a table with detected header rows, column labels (with fiscal years and units "
                             "when present), and every row with its evidence id, raw cells and parsed numeric "
                             "values. Raw cells are always included; parsing notes explain any interpretation.")
    if _t["name"] == "submit_answer":
        _t["description"] = ("Submit the final answer (ends the episode): a number only (append % for percentages) "
                             "or yes/no, the evidence ids of the numbers used, and optionally the unit and scale "
                             "of the number.")
        _t["parameters"]["properties"]["unit"] = {"type": "string", "enum": UNIT_ENUM}
        _t["parameters"]["properties"]["scale"] = {"type": "string", "enum": SCALE_ENUM}
TOOL_SPECS_BY_VERSION = {"v1": TOOL_SPECS, "v2": TOOL_SPECS_V2}
_TOOL_VERSION_STR = {"v1": TOOL_VERSION, "v2": TOOL_VERSION_V2}
_VALIDATORS_BY_VERSION = {v: {t["name"]: jsonschema.Draft202012Validator(t["parameters"]) for t in specs}
                          for v, specs in TOOL_SPECS_BY_VERSION.items()}


def _err(code: str, message: str, **extra) -> dict:
    return {"ok": False, "error": {"code": code, "message": message, **extra}}


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", s.lower().replace(",", ""))


class ToolEnvironment:
    def __init__(self, documents: list[PageDocument], version: str = "v1"):
        if version not in TOOL_SPECS_BY_VERSION:
            raise ValueError(f"unknown tool version {version!r}")
        self.version = version
        self.tool_specs = TOOL_SPECS_BY_VERSION[version]
        self.tool_version = _TOOL_VERSION_STR[version]
        self._validators = _VALIDATORS_BY_VERSION[version]
        self._docs = {d.document_id: d for d in documents}
        self.submission: dict | None = None
        self.seen_evidence_ids: set[str] = set()

    # ---------------------------------------------------------------- dispatch
    def call(self, name: str, arguments: Any) -> dict:
        if name not in TOOL_NAMES:
            return _err("unknown_tool", f"unknown tool {name!r}; available: {list(TOOL_NAMES)}")
        if not isinstance(arguments, dict):
            return _err("malformed_arguments", "arguments must be a JSON object")
        errors = sorted(self._validators[name].iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            return _err("invalid_arguments", "; ".join(e.message for e in errors[:3]))
        if self.submission is not None:
            return _err("episode_finished", "an answer was already submitted")
        return getattr(self, f"_{name}")(**arguments)

    def _doc(self, document_id: str) -> PageDocument | None:
        return self._docs.get(document_id)

    def state_fingerprint(self) -> dict:
        return {"tool_version": self.tool_version,
                "documents": {k: d.snapshot_sha256 for k, d in sorted(self._docs.items())}}

    # ---------------------------------------------------------------- tools
    def _search_document(self, query: str, document_id: str, top_k: int = SEARCH_TOP_K_DEFAULT) -> dict:
        doc = self._doc(document_id)
        if doc is None:
            return _err("unknown_document", f"no document {document_id!r}", available=sorted(self._docs))
        q = _tokens(query)
        if not q:
            return _err("empty_query", "query has no searchable tokens")
        passages = doc.passages
        toks = [_tokens(p.text) for p in passages]
        n = len(passages)
        avgdl = (sum(len(t) for t in toks) / n) if n else 0.0
        df = Counter(w for t in toks for w in set(t))
        k1, b = 1.5, 0.75
        scored = []
        for i, (p, t) in enumerate(zip(passages, toks)):
            tf = Counter(t)
            s = 0.0
            for w in set(q):
                if tf[w]:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / (avgdl or 1)))
            if s > 0:
                scored.append((round(s, 6), i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        results = []
        for s, i in scored[:top_k]:
            p = passages[i]
            self.seen_evidence_ids.add(p.evidence_id)
            item = {"evidence_id": p.evidence_id, "kind": p.kind, "section": p.section, "score": round(s, 4),
                    "text": p.text}
            if p.kind == "table_row" and doc.table:
                if self.version == "v1":
                    item["table_header"] = doc.table[0]
                else:
                    pt = parse_table(doc.table)
                    r = int(p.evidence_id.rsplit("_", 1)[1])
                    item["row_role"] = "header" if r in pt.header_rows else "data"
                    item["column_labels"] = [c.label for c in pt.columns]
            results.append(item)
        return {"ok": True, "document_id": document_id, "query": query, "n_results": len(results),
                "results": results,
                **({} if results else {"message": "no passage matched the query terms"})}

    def _read_table(self, document_id: str, table_id: str) -> dict:
        doc = self._doc(document_id)
        if doc is None:
            return _err("unknown_document", f"no document {document_id!r}", available=sorted(self._docs))
        if table_id not in doc.table_ids:
            return _err("table_not_found", f"no table {table_id!r} in {document_id}", available=doc.table_ids)
        if self.version == "v2":
            return self._read_table_v2(doc, document_id, table_id)
        rows = [{"evidence_id": f"table_0.row_{r}", "cells": row} for r, row in enumerate(doc.table)]
        self.seen_evidence_ids.update(x["evidence_id"] for x in rows)
        self.seen_evidence_ids.add(table_id)
        return {"ok": True, "document_id": document_id, "table_id": table_id,
                "header": doc.table[0], "header_note": "first row of the source table, shown as header",
                "n_rows": len(doc.table), "n_cols": max(len(r) for r in doc.table),
                "rows": rows, "units_hints": doc.units_hints(), "period_columns": doc.period_columns()}

    def _read_table_v2(self, doc: PageDocument, document_id: str, table_id: str) -> dict:
        pt = parse_table(doc.table)
        rows = []
        for r, row in enumerate(doc.table):
            item = {"evidence_id": f"table_0.row_{r}", "role": "header" if r in pt.header_rows else "data",
                    "cells": row}
            if item["role"] == "data":
                label, applied = clean_label(row[0]) if row else ("", [])
                item["row_label"] = label
                parsed = [parse_cell(c) for c in row[1:]]
                item["values"] = [x.value for x in parsed]
                notes = {str(i + 1): x.note for i, x in enumerate(parsed) if x.note and x.note != "text"}
                if applied:
                    notes["0"] = ",".join(applied)
                pct = [i + 1 for i, x in enumerate(parsed) if x.is_percent]
                if notes:
                    item["cell_notes"] = dict(sorted(notes.items(), key=lambda kv: int(kv[0])))
                if pct:
                    item["percent_columns"] = pct
            rows.append(item)
        self.seen_evidence_ids.update(x["evidence_id"] for x in rows)
        self.seen_evidence_ids.add(table_id)
        sents = [(p.evidence_id, p.text) for p in doc.passages if p.kind == "text"]
        return {"ok": True, "document_id": document_id, "table_id": table_id, "parser_version": PARSER_VERSION,
                "header_status": pt.header_status,
                "header_rows": [f"table_0.row_{r}" for r in pt.header_rows],
                "columns": [{"index": c.index, "label": c.label, "years": c.years,
                             **({"unit": c.unit} if c.unit else {})} for c in pt.columns],
                "table_units": pt.units,
                "page_unit_mentions": page_unit_mentions(sents),
                "rows": rows, "notes": pt.notes,
                "conventions": ("values[i] is the number parsed from cells[i+1]; '( x )' alone means negative; "
                                "'x ( y )' keeps x; nil cells and cells that may be FinQA dash artifacts "
                                "('2014'/'2013' used for a dash) are null - check cells before using them.")}

    def _calculate(self, expression: str) -> dict:
        try:
            v = evaluate(expression)
        except CalcError as e:
            return _err(e.code, e.message)
        return {"ok": True, "expression": expression, "value": v, "value_rounded": round(v, 6)}

    def _submit_answer(self, answer: Any, evidence_ids: list[str], unit: str | None = None,
                       scale: str | None = None) -> dict:
        ans = str(answer).strip()
        if not ans:
            return _err("empty_answer", "answer must be non-empty")
        if len(ans) > 200:
            return _err("answer_too_long", "answer must be at most 200 characters")
        known = set().union(*(d.evidence_ids() for d in self._docs.values())) if self._docs else set()
        unknown = [e for e in evidence_ids if e not in known]
        if unknown:
            return _err("unknown_evidence_id", f"evidence ids not in the document: {unknown}")
        self.submission = {"answer": ans, "evidence_ids": list(evidence_ids),
                           "evidence_seen_before_submit": [e in self.seen_evidence_ids for e in evidence_ids]}
        if self.version == "v2":
            self.submission.update(unit=unit, scale=scale)
        return {"ok": True, "accepted": True, "message": "answer recorded; episode ends"}
