"""Failure instrumentation.  Each entry is {'kind', 'code', 'status'}; status 'observed' = read off the record, 'suspected' = fits the record but is not proven.  Only facts of the task and the episode are used."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal

from . import identities as ID

KINDS = ("tool", "evidence", "metric", "period", "sign", "unit", "arithmetic", "completion")


def other_values(t, sys_):
    """Filed values near the target: {'period': target concept in other periods, 'metric': other withheld totals in the asked period}, in the question's scale."""
    per, met = set(), set()
    cells = [x for x in t["target_cells"] if x is not None]
    recs = [(d, v) for d, vs in t["values"].items() for v in vs if v["value"] is not None]
    tv = [v for d, v in recs for c in cells if [d, v["row"], v["column"]] == list(c)]
    for v in tv:
        me = sys_.var(v)
        for _, w in recs:
            x, val = sys_.var(w), abs(Decimal(w["value"])).scaleb(-t["scale"])
            if x[0] == me[0] and ID.period(x[1]) != ID.period(me[1]):
                per.add(val)
            elif w["withheld"] and x[0] != me[0] and ID.period(x[1]) == ID.period(me[1]):
                met.add(val)
    return per, met


def diagnose(t, calls, sub, out, proc, ev, tools, g, sys_, termination) -> list[dict]:
    f = []

    def add(kind, code, status="observed"):
        e = {"kind": kind, "code": code, "status": status}
        if e not in f:
            f.append(e)
    # completion and tools
    if termination not in (None, "submitted"):
        add("completion", termination)
    for code, n in Counter(x for x in tools["errors"] if x).items():
        add("tool", code)
    sigs = Counter((c["name"], str(sorted(c["arguments"].items()))) for c in calls)
    if any(n > 1 for n in sigs.values()):
        add("tool", "repeated_identical_call")
    if sub and not any(c["name"] == "calculate" and c["observation"].get("ok") for c in calls):
        add("tool", "no_successful_calculation")
    if calls and not any(c["name"] == "read_table" and c["observation"].get("ok") for c in calls):
        add("tool", "no_table_read")
    need = {o["document"] for p in t["parts"] for o in p["accepted"][0]}
    read = {c["arguments"].get("document_id") for c in calls if c["name"] == "read_table" and c["observation"].get("ok")}
    if calls and need - read:
        add("evidence", "reference_table_not_read", "suspected")                  # another table may do; a hint for reading, not a fault
    # evidence
    if ev["state"] == "INCORRECT":
        add("evidence", ev["codes"][0])
    elif ev["state"] == "INSUFFICIENT":
        add("evidence", ev["codes"][0], "observed" if ev["codes"][0] in ("nothing_cited", "operand_rows_not_all_cited") else "suspected")
    # answer
    if sub and out["state"] in ("incorrect", "unreadable") and not out.get("lenient_match"):
        want = Decimal(t["answer"])
        v = Decimal(out["value"]) if out["value"] is not None else None
        if out["state"] == "unreadable":
            add("unit", "answer_format_or_stated_scale")
        if v is not None:
            if t["form"] != "ratio" and want and v and any(v == want.scaleb(k) for k in (3, -3, 6, -6, 9, -9)):
                add("unit", "answer_in_another_scale")
            if t["form"] == "ratio" and (v == want * 100 or v == (want * 100).quantize(Decimal("0.01"))):
                add("unit", "ratio_given_as_percent")
            if want and v == -want:
                add("sign", "answer_has_opposite_sign")
            per, met = other_values(t, sys_)
            if abs(v) in per:
                add("period", "answer_is_the_target_in_another_period", "suspected")
            if abs(v) in met:
                add("metric", "answer_is_another_withheld_total", "suspected")
            if proc["codes"] == ["answer_is_no_calculation_result"]:
                add("arithmetic", "answer_differs_from_every_calculation")
            if g["arithmetic"]:
                if g["metric"] and not g["period"]:
                    add("period", "operands_of_another_period")
                elif g["metric"] and g["period"] and not g["final_answer"]:
                    add("sign", "right_lines_wrong_signs_or_scale", "suspected")
                elif not g["metric"]:
                    ids = {sys_.var(o) for p in t["parts"] for o in p["accepted"][0]}
                    add("metric", "operands_do_not_derive_the_target")
                    nums = {abs(Decimal(o["printed_units_value"])) for p in t["parts"] for o in p["accepted"][0]}
                    used = {abs(x) for c in calls if c["name"] == "calculate" for x in numbers(c["arguments"].get("expression", ""))}
                    if nums & used and nums - used and ids:
                        add("metric", "some_reference_lines_missing", "suspected")
                    if nums <= used:
                        add("sign", "all_reference_lines_used_but_wrong_combination", "suspected")
    if "number_never_shown" in proc["codes"]:
        add("evidence", "number_never_shown")                                     # not shown by a tool; mental arithmetic is possible
    if proc["state"] == "REFUTED" and proc["codes"][0] == "withheld_total_copied":
        add("evidence", "withheld_total_copied")
    return f


def numbers(s) -> list[Decimal]:
    import re
    return [Decimal(x) for x in re.findall(r"\d+(?:\.\d+)?|\.\d+", str(s))]
