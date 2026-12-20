"""Prompt and tool contract for multi-document filings (used for SFT, GRPO and evaluation).

Three identifiers are told apart: index_document_id (given, for the first search), document_id and table_id (returned by search, for read_table).
The environment keeps a ledger of the (document_id, table_id) pairs that search results returned.  It never replaces an identifier, never selects a table,
never looks at gold values or reference trajectories, and leaves calculate, submit_answer, document contents and read_table output unchanged.
"""
from __future__ import annotations

import copy
import json
import re

import jsonschema

from .prompts import NUDGE_NO_TOOL, Prompt
from .tools.environment import SEARCH_TOP_K_DEFAULT, TOOL_SPECS, ToolEnvironment, _err

PROMPT_VERSION = "m0v2-nav-v1"
TOOL_VERSION = "finrepair-tools-v1+m0v2-nav-v1"
INDEX_LINE = re.compile(r"^(doc_[0-9a-f]{12}): ")                                # an index line names the table document it describes

SYSTEM = """You are a careful financial analyst agent. You answer one question about one SEC filing using ONLY the provided tools. \
The filing is split into an index document and several table documents.

Tools:
- search_document(query, document_id): find relevant passages and table rows; each result has an evidence_id, a document_id and a table_id.
- read_table(document_id, table_id): read a whole table with its header row.
- calculate(expression): do ALL arithmetic with this tool (plain numbers, no commas, no % or $).
- submit_answer(answer, evidence_ids): submit the final answer once; this ends the episode.

Identifiers:
- index_document_id: given with the question. It is the entry point: pass it as the document_id argument of your first search_document call.
- document_id: the document that holds a table. It is returned in each search result.
- table_id: the table in that document. It is returned in the same search result; it is null if the result leads to no table.

Procedure:
1. Search the index document for the financial evidence you need.
2. Inspect the document_id and table_id of the returned results.
3. Select a relevant result.
4. Call read_table with the document_id and table_id from that same result.
5. Read the evidence before you calculate and submit an answer. Search and read more tables if you need them.

Rules:
- Do not assume that the index document contains the financial tables.
- Do not use the index_document_id for read_table unless a search result returned it as the document_id of the table.
- Never invent document or table identifiers.
- When a tool returns an error, inspect the preceding tool results before you decide whether to retry.
- Do not repeat an identical failed call without new information.
- Base the answer only on numbers found with the tools.
- For percentages, answer like "12.5%". Otherwise answer with a plain number in the units used by the \
document (do not convert millions to units). For yes/no questions answer "yes" or "no".
- evidence_ids must be ids returned by the tools (e.g. "text_3", "table_0.row_2").
- Call exactly one tool per turn and keep reasoning short."""


def user_prompt(question: str, overview: dict) -> str:
    if overview["tables"]:
        raise ValueError("the navigation prompt expects an index document without tables")
    index = {"index_document_id": overview["document_id"], **{k: overview[k] for k in ("filing", "source", "n_text_passages") if k in overview}}
    return (f"Question: {question}\n\nFiling index (pass index_document_id as the document_id argument of your first search_document call; "
            f"table documents have other ids, which search results return):\n{json.dumps(index, sort_keys=True)}")


PROMPT = Prompt(PROMPT_VERSION, SYSTEM, NUDGE_NO_TOOL, user_prompt)

# ------------------------------------------------------------------ tool descriptions (same names, parameters, types and limits as v1)
SPECS = copy.deepcopy(TOOL_SPECS)
for _t in SPECS:
    _p = _t["parameters"]["properties"]
    if _t["name"] == "search_document":
        _t["description"] = ("Lexical (BM25) search over the text passages and table rows of one document. Returns passages with stable evidence ids (text_N or table_0.row_N). "
                             "Each result also has the document_id and table_id of the table it leads to (null if none); pass both to read_table.")
        _p["document_id"]["description"] = "The document to search: the index_document_id, or a document_id returned by an earlier search."
        _p["top_k"]["description"] = f"Maximum number of results (default {SEARCH_TOP_K_DEFAULT})."
    if _t["name"] == "read_table":
        _t["description"] = ("Return a table with its header row, row evidence ids, and any unit or fiscal-period labels observed in the document. "
                             "The document_id and table_id must come from the same earlier search result.")
        _p["document_id"]["description"] = "A document_id returned by search_document (not the index_document_id, unless a search result returned it with a table_id)."
        _p["table_id"]["description"] = "The table_id returned in the same search result."
_VALIDATORS = {t["name"]: jsonschema.Draft202012Validator(t["parameters"]) for t in SPECS}


# ------------------------------------------------------------------ environment
class NavEnvironment(ToolEnvironment):
    def __init__(self, documents):
        super().__init__(documents, "v1")
        self.tool_specs, self.tool_version, self._validators = SPECS, TOOL_VERSION, _VALIDATORS
        self.index_id = documents[0].document_id
        self.known_documents = {self.index_id}                                   # may be searched
        self.granted: set[tuple[str, str]] = set()                               # may be read

    def _lead(self, searched: str, text: str, kind: str) -> tuple[str | None, str | None]:
        """Where a result leads: the document an index line names, otherwise the searched document itself.  Only documents of this filing; one table per document."""
        m = INDEX_LINE.match(text) if searched == self.index_id and kind == "text" else None
        did = m.group(1) if m else searched
        doc = self._doc(did)
        if doc is None:
            return None, None
        return did, (doc.table_ids[0] if len(doc.table_ids) == 1 else None)

    def _search_document(self, query, document_id, top_k=SEARCH_TOP_K_DEFAULT):
        if document_id not in self.known_documents:
            return _err("unknown_document", "this document_id is neither the index_document_id nor a document_id returned by an earlier search")
        o = super()._search_document(query, document_id, top_k)
        if not o.get("ok"):
            return o
        out = []
        for x in o["results"]:
            did, tab = self._lead(document_id, x["text"], x["kind"])
            if did is not None:
                self.known_documents.add(did)
                if tab is not None:
                    self.granted.add((did, tab))
            out.append({"evidence_id": x["evidence_id"], "document_id": did, "table_id": tab, **{k: v for k, v in x.items() if k != "evidence_id"}})
        return {**{("searched_document_id" if k == "document_id" else k): v for k, v in o.items()}, "results": out}

    def _read_table(self, document_id, table_id):
        if (document_id, table_id) in self.granted:
            return super()._read_table(document_id, table_id)
        if any(d == document_id for d, _ in self.granted):
            return _err("table_not_found", "a search result returned this document_id with a different table_id; use the document_id and table_id of the same search result")
        if document_id == self.index_id:
            return _err("table_not_found", "this is the index document and no search result returned it with a table; use the document_id and table_id of one search result")
        return _err("unknown_document", "no earlier search result returned this document_id with a table; search first, then use the document_id and table_id of one search result")


# ------------------------------------------------------------------ for the graders
def grader_messages(messages: list[dict]) -> list[dict]:
    """The graders read the searched document as 'document_id'.  Only that key is renamed back; nothing else is touched."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            o = json.loads(m["content"])
            if isinstance(o, dict) and "searched_document_id" in o:
                o = {("document_id" if k == "searched_document_id" else k): v for k, v in o.items()}
                m = {**m, "content": json.dumps(o, ensure_ascii=False)}
        out.append(m)
    return out


# ------------------------------------------------------------------ consistency of prompt, tool descriptions and runtime (no model)
def strip_descriptions(x):
    if isinstance(x, dict):
        return {k: strip_descriptions(v) for k, v in x.items() if not (k == "description" and isinstance(v, str))}
    return [strip_descriptions(v) for v in x] if isinstance(x, list) else x


def contradictions(system: str, user: str, env: ToolEnvironment, index_id: str, query: str) -> list[str]:
    """Contradictions between what the agent is told and what the tools do.  Uses the documents' structure only."""
    bad, specs = [], {t["name"]: t for t in env.tool_specs}
    sig = {m.group(1): [a.strip() for a in m.group(2).split(",")] for m in re.finditer(r"^- (\w+)\(([^)]*)\):", system, re.M)}
    if set(sig) != set(specs):
        bad.append("tools listed in the system prompt differ from the tool schemas")
    bad += [f"signature of {n} differs from its schema" for n, a in sig.items() if n in specs and a != specs[n]["parameters"]["required"]]
    if strip_descriptions(env.tool_specs) != strip_descriptions(TOOL_SPECS):
        bad.append("parameters, types or limits differ from tools v1")
    if len(env._docs) > 1 and re.search(r"one (financial )?document page", system):
        bad.append("the prompt speaks of one document, the filing has several")
    index_has_table = bool(env._docs[index_id].table_ids)
    if re.search(r"use this document_id in tool calls", user) and not index_has_table:
        bad.append("the prompt tells the agent to use the index id in all tool calls, but the index has no table")
    if re.search(r'"document_id": "%s"' % index_id, user) and not index_has_table:
        bad.append("the index id is given under the name of the read_table argument")
    o = env.call("search_document", {"query": query, "document_id": index_id})
    items = o.get("results", [])
    if not items or not all({"document_id", "table_id"} <= set(x) for x in items):
        bad.append("search results do not return document_id and table_id")
    if o.get("document_id") == index_id and not index_has_table:
        bad.append("the search result shows the index id under the name of the read_table argument")
    if "available" in env.call("read_table", {"document_id": "doc_000000000000", "table_id": "table_0"}).get("error", {}):
        bad.append("an error message lists document ids that no search returned")
    if not all(re.search(p, system) for p in (r"index_document_id", r"Never invent", r"identical failed call", r"inspect the preceding")):
        bad.append("identifier or recovery rules are missing from the system prompt")
    return bad
