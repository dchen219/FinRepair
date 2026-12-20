"""One episode -> separate reports and one of VERIFIED / INVALID / UNRESOLVED.

VERIFIED    the outcome is right AND the identity grader proves the route AND the evidence is exact
INVALID     something is PROVEN wrong: the outcome, a copied withheld total, or cited evidence that was never shown
UNRESOLVED  neither: the outcome is right but the route or the evidence is not established by the automatic rules (also if a step was not recorded:
            a number never shown or an answer no calculation gives may be mental arithmetic).  It is not a failure and never a negative training label.

"Incorrect evidence" (proof against) and "insufficient evidence" (no proof for) are different states and stay different.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from agent.diagnostics import calls_of

from . import failures as FL, grade as GR, reference_grader as RG

VERDICTS = ("VERIFIED", "INVALID", "UNRESOLVED")
TECHNICAL = ("backend_error", "timeout", "budget_exceeded")
NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?<![\w.])\.\d+")


# ------------------------------------------------------------------ outcome
def lenient_value(s) -> Decimal | None:
    """The only number in a text, if there is exactly one.  Used only to tell an unreadable right answer from a wrong one."""
    m = NUM.findall(str(s))
    if len(m) != 1:
        return None
    v = Decimal(m[0].replace(",", ""))
    return -v if re.search(r"-\s*\$?\s*[\d.]", str(s)) or re.search(r"\(\s*\$?\s*[\d.,]+\s*\)", str(s)) else v


def outcome(t: dict, sub: dict | None) -> dict:
    if not sub:
        return {"state": "no_submission", "value": None}
    v = GR.answer_value(sub.get("answer", ""), t)
    want = Decimal(t["answer"])
    if v is not None:
        return {"state": "correct" if v == want else "incorrect", "value": str(v)}
    return {"state": "unreadable", "value": None, "lenient_match": lenient_value(sub.get("answer", "")) == want}


# ------------------------------------------------------------------ what the agent was shown
def shown_numbers(calls: list[dict], first_messages: list[dict], upto: int | None = None) -> set[Decimal]:
    """Every magnitude in the question, overview, and search or table results before call number `upto`."""
    import json
    out: set[Decimal] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("score", "n_rows", "n_cols", "n_results", "column", "n_text_passages"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif x is not None and not isinstance(x, bool):
            for m in NUM.findall(str(x)):
                out.add(Decimal(m.replace(",", "")))
    for m in first_messages:
        walk(m["content"])
    for c in calls[:upto]:
        if c["name"] in ("search_document", "read_table") and c["observation"].get("ok"):
            walk(json.loads(json.dumps(c["observation"])))
    return out


# ------------------------------------------------------------------ process
def atoms_of(tr: dict) -> list[list]:
    return [tr["num"], tr["den"]] if "num" in tr else [tr["lin"]]


def tool_value(c) -> Decimal | None:
    try:
        return Decimal(str(c["observation"]["value_rounded"]))
    except (KeyError, InvalidOperation):
        return None


def process(t, calls, first_messages, ans: Decimal | None, g: dict, sys_) -> dict:
    """state: VERIFIED | REFUTED | UNPROVEN, with codes."""
    calcs = [c for c in calls if c["name"] == "calculate" and c["observation"].get("ok")]
    if not calcs:
        return {"state": "UNPROVEN", "codes": ["no_calculation"]}
    idx, trees = GR.supporting(t, calls, ans)
    if idx is None:
        same = lambda v: v is not None and ans is not None and (v == ans or (t["form"] == "ratio" and v.quantize(Decimal("0.0001")) == ans))  # noqa: E731
        if any(same(tool_value(c)) for c in calcs):
            return {"state": "UNPROVEN", "codes": ["calculation_not_readable"]}
        return {"state": "UNPROVEN", "codes": ["answer_is_no_calculation_result"]}
    if g["operand_set"]:
        return {"state": "VERIFIED", "codes": []}
    if g["operand_set_any_cell"]:                                                   # provable, but not for the cells the agent pointed to
        return {"state": "UNPROVEN", "codes": ["route_proven_only_for_uncited_cells"]}
    shown = shown_numbers(calls, first_messages, idx)
    best = None
    for tr in trees:                                                                # the reading of the expression that is kindest to the agent
        miss = sorted({abs(v) for side in atoms_of(tr) for v, c in side if v * c != 0} - shown)
        if best is None or len(miss) < len(best[0]):
            best = (miss, tr)
    miss, tr = best
    sides = GR.targets(t, sys_)
    copied = any(s["hidden"] and len([1 for v, c in a if v * c != 0]) == 1 for s, a in zip(sides, atoms_of(tr))) and t["form"] != "difference"
    if miss:
        return {"state": "UNPROVEN", "codes": ["number_never_shown"]}
    if copied:
        return {"state": "REFUTED", "codes": ["withheld_total_copied"]}
    return {"state": "UNPROVEN", "codes": ["too_many_assignments"] if g["too_many_assignments"] else ["route_not_proven"]}


# ------------------------------------------------------------------ evidence
def evidence(sub: dict | None, g: dict, proc: dict) -> dict:
    """state: VALID | IMPRECISE | INSUFFICIENT | INCORRECT."""
    if not sub:
        return {"state": "INSUFFICIENT", "codes": ["no_submission"]}
    cited = sub.get("evidence_ids") or []
    if not cited:
        return {"state": "INSUFFICIENT", "codes": ["nothing_cited"]}
    if not all(sub.get("evidence_seen_before_submit", [False])):
        return {"state": "INCORRECT", "codes": ["cited_evidence_never_shown"]}
    if g["evidence"]:
        return {"state": "VALID", "codes": []}
    if proc["state"] == "VERIFIED":
        return {"state": "IMPRECISE", "codes": ["more_rows_cited_than_used"]}
    if g["operand_set_any_cell"]:
        return {"state": "INSUFFICIENT", "codes": ["operand_rows_not_all_cited"]}
    return {"state": "INSUFFICIENT", "codes": ["route_not_established"]}


# ------------------------------------------------------------------ all together
def assess(t: dict, messages: list[dict], submission: dict | None, docs: list, sys_, termination: str | None = None, rules: str = "v1") -> dict:
    calls = calls_of(messages)
    g = GR.grade(t, messages, submission, docs, sys_, rules)
    ref = RG.grade(t, messages, submission, docs)
    out = outcome(t, submission)
    ans = None if out["value"] is None else Decimal(out["value"])
    if ans is None and out.get("lenient_match"):
        ans = Decimal(t["answer"])
    proc = process(t, calls, messages[:2], ans, g, sys_)
    ev = evidence(submission, g, proc)
    tools = {"schema_valid": bool(ref["schema_validity"]), "order_valid": bool(ref["tool_selection"]), "calls": len(calls), "errors": [(c["observation"].get("error") or {}).get("code") for c in calls if not c["observation"].get("ok")]}
    technical = termination in TECHNICAL
    if technical:
        verdict, why = "UNRESOLVED", ["technical_failure"]
    elif out["state"] == "no_submission":
        verdict, why = "INVALID", ["no_submission"]
    elif out["state"] == "incorrect" or (out["state"] == "unreadable" and not out["lenient_match"]):
        verdict, why = "INVALID", ["outcome_incorrect"]
    elif ev["state"] == "INCORRECT" or proc["state"] == "REFUTED":
        verdict, why = "INVALID", [*(ev["codes"] if ev["state"] == "INCORRECT" else []), *(proc["codes"] if proc["state"] == "REFUTED" else [])]
    elif out["state"] == "unreadable":
        verdict, why = "UNRESOLVED", ["answer_format", *proc["codes"]]
    elif proc["state"] == "VERIFIED" and ev["state"] == "VALID" and g["final_answer"] and g["metric"] and g["period"] and g["arithmetic"]:
        verdict, why = "VERIFIED", []
    else:
        verdict, why = "UNRESOLVED", [*proc["codes"], *(ev["codes"] if ev["state"] != "VALID" else [])]
    return {"task_id": t["task_id"], "verdict": verdict, "why": why, "technical": technical, "outcome": out, "evidence": ev, "process": proc, "tools": tools, "verified_and_tools_valid": verdict == "VERIFIED" and tools["schema_valid"] and tools["order_valid"],
            "reference_agreement": bool(g["reference_agreement"]), "frozen_end_to_end": bool(g["frozen_end_to_end"]), "vnext": {k: bool(g[k]) for k in GR.ELEMENTS}, "failures": FL.diagnose(t, calls, submission, out, proc, ev, tools, g, sys_, termination)}


def training_label(a: dict) -> str | None:
    """'positive' only if verified with valid tools; 'negative' only with a proof of error; otherwise no label at all.

    An episode without a submission failed the task, but that proves nothing about its steps: no label.
    """
    if a["technical"] or a["why"] == ["no_submission"]:
        return None
    if a["verified_and_tools_valid"]:
        return "positive"
    return "negative" if a["verdict"] == "INVALID" and a["why"] else None
