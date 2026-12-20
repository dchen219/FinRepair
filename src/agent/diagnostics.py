"""Per-episode tool-navigation diagnostics (no gold, no reference) and the four failure classes.

Diagnostics read only the recorded messages.  classify() adds the assessment of evaluation.verdict; nothing here changes a VERIFIED / INVALID / UNRESOLVED verdict or a training label,
and no class is a confirmed cause: financial reasoning failures are 'suspected' until adjudicated.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from .prompts import NUDGE_NO_TOOL
from .tools.environment import TOOL_NAMES

SCHEMA_CODES = ("malformed_tool_call", "unknown_tool", "malformed_arguments", "invalid_arguments")
ID_CODES = ("table_not_found", "unknown_document")                                # both also count as invalid calls in the reference grader
CLASSES = ("Harness/Environment Failure", "Tool Navigation Failure", "Financial Reasoning Failure", "Evaluation Uncertainty")
FINANCIAL = ("metric", "period", "sign", "unit", "arithmetic")
MILESTONES = ("index_searched", "table_found", "table_read", "calculated_after_read", "submitted_after_read")


def calls_of(messages: list[dict]) -> list[dict]:
    """[{name, arguments, observation}] in order, from recorded messages."""
    out, pend = [], []
    for m in messages:
        if m["role"] == "assistant":
            pend = list(m.get("tool_calls") or [])
        elif m["role"] == "tool" and pend:
            c = pend.pop(0)
            out.append({"name": c["name"], "arguments": c["arguments"], "observation": json.loads(m["content"])})
    return out


def returned(obs: dict) -> list[tuple[str, str | None]]:
    """(document_id, table_id) pairs of a search observation.  Observations of the plain v1 tools have no such fields: there the ids named in the text count, with an unknown table ('*')."""
    out = []
    for x in obs.get("results") or []:
        if "document_id" in x:
            if x["document_id"]:
                out.append((x["document_id"], x.get("table_id")))
        else:
            out += [(d, "*") for d in re.findall(r"doc_[0-9a-f]{12}", x.get("text", ""))]
    return out


def malformed(obs: dict) -> bool:
    r = obs.get("results")
    return not isinstance(r, list) or any(not isinstance(x, dict) or "evidence_id" not in x or "text" not in x for x in r)


def diagnose(messages: list[dict], index_id: str, termination: str | None = None, submission: dict | None = None) -> dict:
    calls = calls_of(messages)
    n, errors, harness, miles = Counter(), [], [], {}
    docs, pairs, failed, trace = set(), set(), {}, []
    shown, info, prev = set(), 0, None                                           # info counts observations that showed something new
    for i, c in enumerate(calls):
        name, a, o = c["name"], c["arguments"] if isinstance(c["arguments"], dict) else {}, c["observation"]
        ok, code = bool(o.get("ok")), (o.get("error") or {}).get("code")
        sig = (name, json.dumps(a, sort_keys=True))
        n["calls"] += 1
        n["selected_" + (name if name in TOOL_NAMES else "unknown_or_unparsed")] += 1
        n["schema_invalid"] += code in SCHEMA_CODES
        n["identical_consecutive"] += sig == prev
        prev = sig
        if not ok:
            if sig in failed:
                n["repeated_failed"] += 1
                n["repeated_failed_without_new_information"] += failed[sig] == info
            failed[sig] = info
            errors.append((i, name, code))
        n["invalid_identifier"] += code in ID_CODES
        if name == "search_document" and code not in SCHEMA_CODES:
            d = a.get("document_id")
            n["search_on_index"] += d == index_id
            n["search_on_returned_document"] += d != index_id and d in docs
            n["search_on_ungrounded_document"] += d != index_id and d not in docs
            if ok and malformed(o):
                harness.append("malformed_search_result")
            elif ok:
                got = returned(o)
                n["searches_returning_a_table"] += any(t for _, t in got)
                n["searches_without_result"] += not o["results"]
                docs |= {x for x, _ in got}
                pairs |= {(x, t) for x, t in got if t}
                if d == index_id:
                    miles.setdefault("index_searched", i)
                if pairs:
                    miles.setdefault("table_found", i)
                key = json.dumps([x["text"] for x in o["results"]])
                info += key not in shown
                shown.add(key)
        if name == "read_table" and code not in SCHEMA_CODES:
            d, t = a.get("document_id"), a.get("table_id")
            doc_ok, pair_ok = any(x == d for x, _ in pairs), bool({(d, t), (d, "*")} & pairs)
            n["read"] += 1
            n["read_document_id_from_search"] += doc_ok
            n["read_grounded_pair"] += pair_ok
            n["read_index_id"] += d == index_id and not pair_ok
            n["read_returned_document_wrong_table"] += doc_ok and not pair_ok
            n["read_ungrounded_document"] += not doc_ok and d != index_id
            n["read_ok"] += ok
            if (d, t) in pairs and not ok:
                harness.append("granted_table_refused")
            if ok and not pair_ok:
                harness.append("ungrounded_read_accepted")
            if ok:
                n["read_repeated"] += (d, t) in trace
                info += (d, t) not in trace
                trace.append((d, t))
                miles.setdefault("table_read", i)
        if name == "calculate" and ok:
            n["calculate_ok"] += 1
            if "table_read" in miles:
                miles.setdefault("calculated_after_read", i)
        if name == "submit_answer" and ok:
            n["submitted_without_table_read"] += "table_read" not in miles
            if "table_read" in miles:
                miles.setdefault("submitted_after_read", i)
    rec = [any(x["name"] == nm and x["observation"].get("ok") for x in calls[i + 1:]) for i, nm, _ in errors]
    idrec = [r for (_, _, c), r in zip(errors, rec) if c in ID_CODES]
    div = lambda x, y: None if not y else round(x / y, 4)  # noqa: E731
    n["turns_without_tool_call"] = sum(m["role"] == "assistant" and not m.get("tool_calls") for m in messages)
    n["nudges"] = sum(m["role"] == "user" and m["content"] == NUDGE_NO_TOOL for m in messages[2:])
    return {"counts": {k: v for k, v in sorted(n.items()) if v}, "schema_validity": div(n["calls"] - n["schema_invalid"], n["calls"]),
            "search_grounding": div(n["search_on_index"] + n["search_on_returned_document"], n["selected_search_document"]), "document_id_propagation": div(n["read_document_id_from_search"], n["read"]),
            "table_id_propagation": div(n["read_grounded_pair"], n["read_document_id_from_search"]), "read_success": div(n["read_ok"], n["read"]), "tables_read": len(set(trace)),
            "error_codes": dict(Counter(c for _, _, c in errors)), "errors_recovered": [sum(rec), len(rec)], "identifier_errors_recovered": [sum(idrec), len(idrec)],
            "evidence_acquired": "table_read" in miles, "evidence_acquired_before_submission": "submitted_after_read" in miles if submission else None,
            "milestones": {k: miles.get(k) for k in MILESTONES}, "harness": sorted(set(harness)), "termination": termination}


def classify(nav: dict, a: dict) -> dict:
    """One primary class (None if VERIFIED) with codes; 'observed' or 'suspected', never confirmed."""
    fin = [f for f in a["failures"] if f["kind"] in FINANCIAL]

    def out(cls, codes, status="observed"):
        return {"class": cls, "codes": list(codes), "status": status, "financial_signs": fin}
    harness, navigation, financial, uncertain = CLASSES
    if nav["harness"]:
        return out(harness, nav["harness"])
    if a["technical"]:
        return out(harness, ["technical_failure"])
    if a["verdict"] == "VERIFIED":
        return out(None, [])
    if not nav["evidence_acquired"]:
        return out(uncertain, ["right_number_without_table_read"]) if a["verdict"] == "UNRESOLVED" else out(navigation, ["no_table_read"])
    if a["verdict"] == "UNRESOLVED":
        return out(uncertain, a["why"])
    if a["why"] == ["no_submission"]:
        return out(uncertain, ["evidence_read_but_no_submission"])               # the cause is not established
    if "cited_evidence_never_shown" in a["why"]:
        return out(navigation, ["cited_evidence_never_shown"])
    if any(f["code"] == "reference_table_not_read" for f in a["failures"]):      # a missed table or another route: not decided here
        return out(uncertain, ["wrong_answer_but_evidence_possibly_incomplete"], "suspected")
    return out(financial, a["why"], "suspected")


def summary(rows: list[dict]) -> dict:
    """rows: {'nav': diagnose(), 'class': classify() or None}.  Sums over episodes."""
    tot, codes = Counter(), Counter()
    for r in rows:
        tot.update(r["nav"]["counts"])
        codes.update(r["nav"]["error_codes"])
    return {"episodes": len(rows), "counts": dict(sorted(tot.items())), "milestones": {m: sum(r["nav"]["milestones"][m] is not None for r in rows) for m in MILESTONES}, "error_codes": dict(codes),
            "identifier_errors_recovered": [sum(r["nav"]["identifier_errors_recovered"][j] for r in rows) for j in (0, 1)], "episodes_with_harness_fault": sum(bool(r["nav"]["harness"]) for r in rows),
            "terminations": dict(Counter(str(r["nav"]["termination"]) for r in rows)), "classes": dict(Counter(str(r["class"]["class"]) for r in rows if r.get("class")))}
