"""The one process reward of R2: evidence grounding of the submitted calculation, in [0, 1].

  g = m / (n + k - m + e)          and g = 0 if m < 2

  n  numbers in the calculation that gives the submitted answer (earlier calculations expanded by the identity grader's own reader)
  k  operands of the task's accepted derivation
  m  numbers among the n that are an accepted operand with the right sign, stood in a table cell shown BEFORE that calculation, and whose row is cited
  e  cited ids that are no row of a number used in the calculation

Missing lines raise k - m, invented, irrelevant or wrongly signed numbers raise n - m, padding the citations raises e: each lowers g.  There is no reward without a submission, without a
calculation whose exact value is the submitted answer, if a cited id was never shown, or for fewer than two grounded operands (a single copied line is no derivation).
g = 1 for a VERIFIED episode: the identity grader proved its route and its exact citations, also where the route is a valid alternative to the accepted one.

The accepted operands are private training labels.  They enter only this number, after the episode has ended, exactly as the private answer enters the outcome reward: no prompt, tool
result or message contains them.  This module only calls the graders.
"""
from __future__ import annotations

from decimal import Decimal

from agent.diagnostics import calls_of
from evaluation import grade as GR, reference_grader as G1, verdict as BR

ZERO = {"g": 0.0, "used": 0, "accepted": 0, "matched": 0, "extra_citations": 0}


def grounding(t: dict, messages: list[dict], submission: dict | None, docs: list, sys_, verdict: str, termination: str | None = "submitted") -> dict:
    """messages in the form the graders read (agent.navigation.grader_messages)."""
    if t["form"] != "sum" or len(t["parts"]) != 1:
        raise ValueError("defined for sums with one part, which is every training task")
    if not submission or termination in BR.TECHNICAL:
        return {**ZERO, "why": "no_submission"}
    if verdict == "VERIFIED":
        return {**ZERO, "g": 1.0, "why": "verified"}
    cited = set(submission.get("evidence_ids") or [])
    if not cited or not all(submission.get("evidence_seen_before_submit", [False])):
        return {**ZERO, "why": "nothing_cited_or_never_shown"}
    calls = calls_of(messages)
    idx, trees = GR.supporting(t, calls, GR.answer_value(submission.get("answer", ""), t))
    if idx is None:
        return {**ZERO, "why": "answer_is_no_calculation_result"}
    seen = G1.observed_cells(calls[:idx], {d.document_id: d for d in docs})
    rec, best = GR.records(t), None
    for tr in trees:
        atoms = [(v, c) for v, c in tr["lin"] if v * c != 0]
        rows = {f"table_0.row_{r}" for v, _ in atoms for _, r, _, _ in seen.get(abs(v), ())}
        for accepted in t["parts"][0]["accepted"]:
            left = [(sys_.var(o), Decimal(o["contribution"])) for o in accepted]
            m = 0
            for v, c in atoms:
                facts = {sys_.var(rec[d, r, j]) for d, r, j, _ in seen.get(abs(v), ()) if (d, r, j) in rec and f"table_0.row_{r}" in cited}
                hit = next((x for x in left if x[0] in facts and x[1] == v * c), None)
                if hit:
                    left.remove(hit)                                                # an operand counts once
                    m += 1
            e = len(cited - rows)
            g = m / (len(atoms) + len(accepted) - m + e) if m >= 2 else 0.0
            if best is None or g > best["g"]:
                best = {"g": g, "used": len(atoms), "accepted": len(accepted), "matched": m, "extra_citations": e, "why": "graded"}
    return best
