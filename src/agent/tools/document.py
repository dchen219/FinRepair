"""Read-only document snapshots exposed to the agent.

A `PageDocument` is built from a FinQA-style record by copying ONLY the page fields
(filename, pre_text, post_text, table).  The `qa` block (question, answer,
program, exe_ans, gold_inds, ...) and FinQA's retriever outputs are never
copied, so no tool can leak them.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

PAGE_FIELDS = ("pre_text", "table", "post_text")
_UNIT_RE = re.compile(r"\b(?:in|of)\s+(thousands|millions|billions)\b|\b(thousands|millions|billions)\s+of\s+dollars\b",
                      re.I)
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")
_PERIOD_RE = re.compile(r"\b(fiscal|year ended|years ended|quarter|q[1-4])\b", re.I)


def page_snapshot_sha256(rec: dict) -> str:
    """Hash of the page content the agent can see."""
    return hashlib.sha256(json.dumps([rec["pre_text"], rec["table"], rec["post_text"]]).encode()).hexdigest()


@dataclass(frozen=True)
class Passage:
    evidence_id: str
    kind: str            # "text" | "table_row"
    section: str         # "pre_text" | "post_text" | "table_0"
    text: str


@dataclass
class PageDocument:
    document_id: str
    source_filename: str
    snapshot_sha256: str
    pre_text: list[str]
    post_text: list[str]
    table: list[list[str]]
    passages: list[Passage] = field(default_factory=list)

    @classmethod
    def from_finqa_record(cls, rec: dict) -> "PageDocument":
        page = {k: json.loads(json.dumps(rec[k])) for k in PAGE_FIELDS}  # deep copy of page fields only
        snap = page_snapshot_sha256(rec)
        doc = cls(document_id=f"doc_{snap[:12]}", source_filename=rec["filename"], snapshot_sha256=snap,
                  pre_text=page["pre_text"], post_text=page["post_text"], table=page["table"])
        doc.passages = doc._build_passages()
        return doc

    # FinQA indexes text evidence over pre_text + post_text; we keep that index
    # so evidence ids are stable and auditable against the source.
    def _build_passages(self) -> list[Passage]:
        out = []
        for i, s in enumerate(self.pre_text + self.post_text):
            sec = "pre_text" if i < len(self.pre_text) else "post_text"
            out.append(Passage(f"text_{i}", "text", sec, s))
        for r, row in enumerate(self.table):
            out.append(Passage(f"table_0.row_{r}", "table_row", "table_0", " | ".join(row)))
        return out

    @property
    def table_ids(self) -> list[str]:
        return ["table_0"] if self.table else []

    def evidence_ids(self) -> set[str]:
        return {p.evidence_id for p in self.passages} | set(self.table_ids)

    def metadata(self) -> dict:
        parts = self.source_filename.split("/")
        return {"company_ticker": parts[0] if parts else None,
                "report_year": parts[1] if len(parts) > 1 else None,
                "metadata_source": "FinQA source filename (observed)"}

    def overview(self) -> dict:
        return {"document_id": self.document_id, **self.metadata(),
                "n_text_passages": len(self.pre_text) + len(self.post_text),
                "tables": self.table_ids}

    # ------------------------------------------------------------ table helpers
    def units_hints(self) -> list[dict]:
        """Unit phrases observed in the table cells or page text, with provenance."""
        hints = []
        for r, row in enumerate(self.table):
            for c, cell in enumerate(row):
                for m in _UNIT_RE.finditer(cell):
                    hints.append({"unit": (m.group(1) or m.group(2)).lower(), "evidence_id": f"table_0.row_{r}",
                                  "column": c, "span": m.group(0)})
        for p in self.passages:
            if p.kind == "text":
                for m in _UNIT_RE.finditer(p.text):
                    hints.append({"unit": (m.group(1) or m.group(2)).lower(), "evidence_id": p.evidence_id,
                                  "column": None, "span": m.group(0)})
        return hints

    def period_columns(self) -> list[dict]:
        """Header cells that look like fiscal periods (observed text only)."""
        if not self.table:
            return []
        out = []
        for c, cell in enumerate(self.table[0]):
            years = _YEAR_RE.findall(cell)
            if years or _PERIOD_RE.search(cell):
                out.append({"column": c, "label": cell, "years": years})
        return out
