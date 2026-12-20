"""Grader counterexamples on one synthetic filing (examples/synthetic_tasks.json): valid alternative routes must pass, wrong work must fail.

The cases were written before the identity grader was run on any real trajectory.  Ported from the project's grader test suite.
"""
import copy
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from agent.backends import ModelTurn, parse_hermes_tool_calls
from agent.filing import make_document, restore
from agent.prompts import get_prompt
from agent.runtime import AgentTask, RuntimeConfig, run_episode
from agent.tools.environment import ToolEnvironment
from agent.trajectory_logger import TrajectoryLogger
from evaluation import grade as GR, identities as ID

DATA = json.loads((Path(__file__).resolve().parents[1] / "examples/synthetic_tasks.json").read_text(encoding="utf-8"))
TASKS = {f"{t['task_family']}:{t['target_concept']}": t for t in DATA["tasks"]}
PACK = DATA["packs"]["1"]
SYS = ID.System(PACK)
F1, F2 = DATA["tasks_with_every_table"]["F1:AssetsCurrent:all_tables"], DATA["tasks_with_every_table"]["F2:AssetsCurrent:all_tables"]


def call(tool, args):
    return '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (tool, json.dumps(args))


class Turns:
    deterministic, name, checkpoint = True, "x", "x"

    def __init__(self, raws):
        self.raws, self.i, self.messages = raws, 0, []

    def generate(self, messages, tools):
        self.messages = messages
        raw = self.raws[min(self.i, len(self.raws) - 1)]
        self.i += 1
        v, c = parse_hermes_tool_calls(raw, f"s{self.i - 1}")
        return ModelTurn(v, c, raw, {}, 0.0, 0.0, "stop")


def episode(t, backend):
    """Plain tools and the single-page prompt; the grader reads only the calls and observations."""
    docs = restore(t)
    res = run_episode(AgentTask(t["task_id"], t["question"], docs[0].overview()), ToolEnvironment(docs), backend, RuntimeConfig(max_steps=10), TrajectoryLogger(None), episode_id=t["task_id"], prompt=get_prompt("p2-v1"))
    return res, backend.messages


def at(t, concept, ctx="c1", scale=3, nth=0, withheld=False):
    """(document, row) where a fact is printed."""
    main = t["parts"][0]["accepted"][0][0]["document"]                                  # the reference's table first
    return [(d, v["row"]) for d, vs in sorted(t["values"].items(), key=lambda x: x[0] != main) for v in vs if v["concept"] == "us-gaap:" + concept and v["context"] == ctx and v["scale"] == scale and v["withheld"] == withheld][nth]


def run(t, cells, exprs, answer, ids=None, extra=(), raw=None):
    """Reads the tables of `cells`, makes the calculations, submits."""
    docs = list(dict.fromkeys(d for d, _ in cells))
    turns = [call("read_table", {"document_id": d, "table_id": "table_0"}) for d in docs] + list(extra) + [call("calculate", {"expression": e}) for e in exprs]
    turns.append(call("submit_answer", {"answer": answer, "evidence_ids": ids if ids is not None else list(dict.fromkeys(f"table_0.row_{r}" for _, r in cells))}))
    res, msgs = episode(t, Turns(raw or turns))
    return GR.grade(t, msgs, res.submission, restore(t), SYS)


CASH, REC, PRE = (lambda t=F1, c="c1": at(t, "Cash", c)), (lambda t=F1, c="c1": at(t, "Receivables", c)), (lambda t=F1, c="c1": at(t, "Prepaid", c))


# ------------------------------------------------------------------ identities
def test_only_links_that_hold_and_complete_partitions_are_admitted():
    c1, usd = "@2023-12-31|", "USD"
    v = lambda n, c=c1: (n, c, usd)  # noqa: E731
    span = lambda **k: SYS.reduce({v(n): Fraction(w) for n, w in k.items()})  # noqa: E731
    assert span(AssetsCurrent=1, Cash=-1, Receivables=-1, Prepaid=-1) == {} and span(AssetsCurrent=1, Cash=-1, ReceivablesGross=-1, Allowance=1, PrepaidInsurance=-1, PrepaidRent=-1) == {}
    assert span(Backlog=1, DepositsHeld=-1, Reserve=-1) != {} and span(Backlog=1, Cash=-1) != {} and span(AssetsCurrent=1, Backlog=-1, Receivables=-1, Prepaid=-1) != {}
    e, w = v("Receivables", c1 + "us-gaap:RegionAxis=co:EastMember"), v("Receivables", c1 + "us-gaap:RegionAxis=co:WestMember")
    assert SYS.reduce({v("Receivables"): Fraction(1), e: Fraction(-1), w: Fraction(-1)}) == {} != SYS.reduce({v("Receivables"): Fraction(1), e: Fraction(-1)})
    pe, pw = v("Prepaid", c1 + "us-gaap:RegionAxis=co:EastMember"), v("Prepaid", c1 + "us-gaap:RegionAxis=co:WestMember")
    assert SYS.reduce({v("Prepaid"): Fraction(1), pe: Fraction(-1), pw: Fraction(-1)}) != {}               # 44 + 30 is not 75
    assert SYS.reduce({v("Cash"): Fraction(1), v("Cash", "@2022-12-31|"): Fraction(-1)}) != {}
    assert list(v("Suspense")) in PACK["zeros"] and PACK["kinds"]["I4 member sum"] == 1


def test_span_agrees_with_a_dense_rank_check():
    import random
    rng = random.Random(4)
    for _ in range(200):
        n = 7
        rows = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(4)]
        s = ID.System({"contexts": {}, "zeros": [], "rows": [[[["c", "x", str(i)], str(w)] for i, w in enumerate(r) if w] for r in rows]})
        comb = [sum(k * r[i] for k, r in zip([rng.randint(-3, 3) for _ in rows], rows)) for i in range(n)] if rng.random() < .5 else [rng.randint(-2, 2) for _ in range(n)]

        def rank(m):
            m, k = [[Fraction(x) for x in r] for r in m], 0
            for c in range(n):
                p = next((i for i in range(k, len(m)) if m[i][c]), None)
                if p is not None:
                    m[k], m[p] = m[p], m[k]
                    m = [r if i == k else [a - b * r[c] / m[k][c] for a, b in zip(r, m[k])] for i, r in enumerate(m)]
                    k += 1
            return k
        assert (s.reduce({("c", "x", str(i)): Fraction(w) for i, w in enumerate(comb) if w}) == {}) is (rank(rows) == rank(rows + [comb]))


# ------------------------------------------------------------------ positive
@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_reference_trajectory_passes(name):
    t = TASKS[name]
    res, msgs = episode(t, Turns(t["reference"]["raw_outputs"]))
    g = GR.grade(t, msgs, res.submission, restore(t), SYS)
    assert all(g[k] for k in GR.ELEMENTS) and g["reference_agreement"] and g["frozen_end_to_end"]
    assert GR.grade(t, msgs, res.submission, restore(t), SYS, "v2.1") == g


def test_v21_admits_a_boundary_balance_only_for_a_duration_target_and_a_balance_concept():
    cash = "CashAndCashEquivalentsAtCarryingValue"
    year = ["2023-01-01~2023-12-31"]
    end, start = (cash, "@2023-12-31|", "USD"), (cash, "@2022-12-31|", "USD")
    flow = ("NetCashProvidedByUsedInOperatingActivities", "2023-01-01~2023-12-31|", "USD")
    assert GR.period_ok([flow, end, start], year, "v2.1") and not GR.period_ok([flow, end], year, "v1")
    assert not GR.period_ok([("Receivables", "@2023-12-31|", "USD")], year, "v2.1")              # not a balance concept of the list
    assert not GR.period_ok([(cash, "@2023-06-30|", "USD")], year, "v2.1")                       # not a boundary date
    assert not GR.period_ok([flow], ["@2023-12-31"], "v2.1")                                     # an instant target admits no duration


def parts_of_prepaid(t=F1):
    return [CASH(t), REC(t), at(t, "PrepaidInsurance"), at(t, "PrepaidRent")]


POSITIVE = {
    "reference": lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325"),
    "subtotal from its parts": lambda: run(F1, parts_of_prepaid(), ["910 + 340 + 50 + 25"], "1,325"),
    "another table, same fact": lambda: run(F1, [at(F1, "Cash", nth=1), REC(), PRE()], ["910 + 340 + 75"], "1325"),
    "subtractive identity": lambda: run(F1, [CASH(), at(F1, "ReceivablesGross"), at(F1, "Allowance"), PRE()], ["910 + 361 - 21 + 75"], "$1,325"),
    "member partition": lambda: run(F1, [CASH(), at(F1, "Receivables", "e1"), at(F1, "Receivables", "w1"), PRE()], ["910 + 203 + 137 + 75"], "1325"),
    "everything expanded": lambda: run(F1, [CASH(), at(F1, "ReceivablesGross"), at(F1, "Allowance"), at(F1, "PrepaidInsurance"), at(F1, "PrepaidRent")], ["910 + 361 - 21 + 50 + 25"], "1325 thousand"),
    "multi-step": lambda: run(F1, parts_of_prepaid(), ["50 + 25", "75 + 340", "415 + 910"], "1325"),
    "multi-step, other order and a check at the end": lambda: run(F1, parts_of_prepaid(), ["910 + 340", "1250 + 50 + 25", "50 + 25"], "1325"),
    "scale conversion": lambda: run(F1, [at(F1, "Cash", scale=0), REC(), PRE()], ["910000 / 1000 + 340 + 75"], "1325"),
    "minus a negated sum": lambda: run(F1, [CASH(), REC(), PRE()], ["910 - (-340 - 75)"], "1325"),
    "difference, parts in one year": lambda: run(F2, [CASH(F2), REC(F2), PRE(F2), at(F2, "PrepaidInsurance", "c0"), at(F2, "PrepaidRent", "c0")], ["(910 + 340 + 75) - (820 + 310 + 41 + 19)"], "135"),
    "difference, line by line": lambda: run(F2, [CASH(F2), REC(F2), PRE(F2)], ["(910 - 820) + (340 - 310) + (75 - 60)"], "135")}


@pytest.mark.parametrize("k", POSITIVE)
def test_positive(k):
    g = POSITIVE[k]()
    assert all(g[x] for x in GR.ELEMENTS), {x: g[x] for x in GR.ELEMENTS}


def test_the_reference_grader_rejects_most_of_these_alternatives():
    got = {k: f() for k, f in POSITIVE.items()}
    assert got["reference"]["frozen_end_to_end"] and not any(got[k]["frozen_end_to_end"] for k in ("subtotal from its parts", "subtractive identity", "member partition", "everything expanded"))


# ------------------------------------------------------------------ negative
def leaked_task():
    """The total is printed in another table although it should be withheld."""
    t = copy.deepcopy(F1)
    d = at(t, "Reserve")[0]
    v = next(x for x in t["values"][d] if x["concept"] == "us-gaap:Reserve" and x["context"] == "c1")
    hid = next(x for vs in t["values"].values() for x in vs if x["concept"] == "us-gaap:AssetsCurrent" and x["context"] == "c1")
    v.update(concept=hid["concept"], value=hid["value"], printed="1,325")
    doc = next(x for x in t["documents"] if x["document_id"] == d)
    doc["table"][v["row"]][v["column"]] = "1,325"
    new = make_document(t["filing"], doc["pre_text"], doc["table"]).document_id
    t["values"][new] = t["values"].pop(d)
    doc["document_id"] = new
    return t, (new, v["row"])


def text_task():
    t = copy.deepcopy(F1)
    d = t["documents"][0]
    d["pre_text"] = [*d["pre_text"], "The total was 1325 and the cash pool 910."]
    new = make_document(t["filing"], d["pre_text"], d["table"]).document_id
    d["document_id"] = new
    return t


def search(t, q):
    return call("search_document", {"query": q, "document_id": t["documents"][0]["document_id"]})


def leak_case(expr):
    t, c = leaked_task()
    return run(t, [c], [expr], "1325")


def text_case():
    t = text_task()
    return run(t, [REC(t), PRE(t)], ["910 + 340 + 75"], "1325", extra=[search(t, "total cash pool")])


def note(concept, beside):
    """The row of `concept` in the table that also prints `beside`."""
    d, n = at(F1, beside)[0], sum(v["concept"] == "us-gaap:" + concept and v["context"] == "c1" and not v["withheld"] for vs in F1["values"].values() for v in vs)
    return next(x for x in (at(F1, concept, nth=k) for k in range(n)) if x[0] == d)


NEGATIVE = {
    "other metric with the same number": (lambda: run(F1, [at(F1, "Backlog"), note("Receivables", "Allowance"), note("Prepaid", "PrepaidRent")], ["910 + 340 + 75"], "1325"), "operand_set"),
    "three other metrics, right sum": (lambda: run(F1, [at(F1, "Backlog"), at(F1, "DepositsHeld"), at(F1, "Reserve")], ["910 + 340 + 75"], "1325"), "operand_set"),
    "arbitrary pair with the right difference": (lambda: run(F1, [at(F1, "Goodwill"), REC(), at(F1, "OtherAssets"), CASH()], ["910 + 480 + 120 - 340 + 155"], "1325"), "operand_set"),
    "wrong year": (lambda: run(F1, [CASH(F1, "c0"), REC(F1, "c0"), PRE(F1, "c0")], ["820 + 310 + 60"], "1190"), "final_answer"),
    "one operand of the wrong year, answer forced": (lambda: run(F1, [CASH(), REC(F1, "c0"), PRE()], ["910 + 310 + 75"], "1325"), "arithmetic"),
    "wrong scale word": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325 million"), "final_answer"),
    "dollars instead of thousands": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325 dollars"), "final_answer"),
    "answer converted to another scale": (lambda: run(F1, [CASH(), REC(), PRE()], ["(910 + 340 + 75) / 1000"], "1.325"), "final_answer"),
    "percent": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325%"), "final_answer"),
    "unsupported number": (lambda: run(F1, [CASH(), REC()], ["910 + 340 + 75"], "1325"), "operand_set"),
    "number invented to fit": (lambda: run(F1, [CASH(), REC()], ["910 + 340 + 74 + 1"], "1325"), "operand_set"),
    "mixed scales without conversion": (lambda: run(F1, [at(F1, "Cash", scale=0), REC(), PRE()], ["910000 + 340 + 75"], "910415"), "final_answer"),
    "right answer, wrong arithmetic": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 - 75"], "1325"), "arithmetic"),
    "right answer, no calculation": (lambda: run(F1, [CASH(), REC(), PRE()], [], "1325"), "arithmetic"),
    "right calculation, other answer": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1326"), "final_answer"),
    "copied leaked total": (lambda: leak_case("1325"), "operand_set"),
    "copied leaked total in disguise": (lambda: leak_case("1325 + 0"), "operand_set"),
    "leaked total as an operand": (lambda: leak_case("1325 + 1325 - 1325"), "operand_set"),
    "number seen in text only": (text_case, "operand_set"),
    "incomplete member partition": (lambda: run(F1, [CASH(), at(F1, "Receivables", "e1"), PRE()], ["910 + 203 + 75"], "1325"), "arithmetic"),
    "incomplete member partition, gap filled": (lambda: run(F1, [CASH(), at(F1, "Receivables", "e1"), PRE()], ["910 + 203 + 75 + 136 + 1"], "1325"), "operand_set"),
    "member sum that does not hold": (lambda: run(F1, [CASH(), REC(), at(F1, "Prepaid", "e1"), at(F1, "Prepaid", "w1")], ["910 + 340 + 44 + 30 + 1"], "1325"), "operand_set"),
    "operand twice": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75 + 75 - 75 + 0.5 - 0.5"], "1325"), "operand_set"),
    "wrong evidence": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325", ids=["table_0.row_1"]), "evidence"),
    "missing evidence": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325", ids=[f"table_0.row_{CASH()[1]}"]), "evidence"),
    "evidence never shown": (lambda: run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325", ids=[*[f"table_0.row_{x[1]}" for x in (CASH(), REC(), PRE())], "table_0.row_99"]), "evidence"),
    "difference with the sides swapped": (lambda: run(F2, [CASH(F2), REC(F2), PRE(F2)], ["(820 + 310 + 60) - (910 + 340 + 75)"], "-135"), "final_answer"),
    "difference, same year on both sides": (lambda: run(F2, [CASH(F2), REC(F2), PRE(F2)], ["910 + 340 + 75 - 910 - 340 - 75"], "135"), "arithmetic")}


@pytest.mark.parametrize("k", NEGATIVE)
def test_negative(k):
    f, must_fail = NEGATIVE[k]
    g = f()
    assert not g["end_to_end"] and not g[must_fail], {x: g[x] for x in GR.ELEMENTS}


BAD_TURNS = {"malformed json": "<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \n</tool_call>", "unknown tool": call("lookup", {"x": "1"}), "wrong argument": call("calculate", {"formula": "1"}),
             "unknown document": call("read_table", {"document_id": "doc_000000000000", "table_id": "table_0"})}


@pytest.mark.parametrize("k", BAD_TURNS)
def test_bad_tool_calls_fail_even_if_the_rest_is_right(k):
    g = run(F1, [CASH(), REC(), PRE()], ["910 + 340 + 75"], "1325", extra=[BAD_TURNS[k]])
    assert not g["tool_calls"] and not g["end_to_end"] and g["operand_set"] and g["final_answer"]


def test_calculation_before_reading_and_nothing_submitted():
    t = F1
    d = CASH()[0]
    res, msgs = episode(t, Turns([call("calculate", {"expression": "910 + 340 + 75"}), call("read_table", {"document_id": d, "table_id": "table_0"})]))
    g = GR.grade(t, msgs, res.submission, restore(t), SYS)
    assert not any(g[k] for k in ("final_answer", "arithmetic", "operand_set", "evidence", "tool_calls", "end_to_end"))


def test_wrong_year_with_the_same_number_is_a_wrong_period():
    t = copy.deepcopy(F1)
    for d, vs in t["values"].items():
        for v in vs:
            if v["concept"] == "us-gaap:Cash" and v["context"] == "c1" and v["scale"] == 3:
                v["context"] = "c0"                                                     # the printed 910 now belongs to the earlier year
    g = run(t, [at(t, "Cash", "c0"), REC(t), PRE(t)], ["910 + 340 + 75"], "1325")
    assert g["final_answer"] and g["metric"] and not g["period"] and not g["operand_set"] and not g["end_to_end"]


def test_wrong_metric_and_wrong_period_are_told_apart():
    g = run(F1, [CASH(F1, "c0"), REC(F1, "c0"), PRE(F1, "c0")], ["820 + 310 + 60"], "1190")
    assert g["metric"] and not g["period"] and g["arithmetic"] and not g["final_answer"]
    g = run(F1, [at(F1, "Backlog"), at(F1, "DepositsHeld"), at(F1, "Reserve")], ["910 + 340 + 75"], "1325")
    assert not g["metric"] and g["final_answer"] and g["arithmetic"]


def test_known_limit_row_ids_carry_no_document():
    """A right calculation whose citation misses one row passes if another table's cited row has the same number (tool evidence ids)."""
    e, w = at(F1, "Receivables", "e1"), at(F1, "Receivables", "w1")
    ids = [f"table_0.row_{x[1]}" for x in (CASH(), e, PRE())]
    g = run(F1, [CASH(), e, w, PRE()], ["910 + 203 + 137 + 75"], "1325", ids=ids)
    assert g["operand_set"] is g["evidence"] is (f"table_0.row_{w[1]}" in ids)


def test_a_withheld_fact_is_never_an_operand_but_a_task_may_print_one_elsewhere():
    t = next((x for k, x in TASKS.items() if k.startswith("G1")), None)
    bad = GR.forbidden(F1, SYS)
    assert ("AssetsCurrent", "@2023-12-31|", "USD") in bad
    if t is not None:
        gold = {SYS.var(o) for o in t["parts"][0]["accepted"][0]}
        assert not gold & GR.forbidden(t, SYS)


@pytest.mark.parametrize("s,v", [("1325", "1325"), ("1,325", "1325"), ("(1,325)", "-1325"), ("-1325", "-1325"), ("$1,325", "1325"), (".5", "0.5"), ("1325.0", "1325.0"), ("1,325 thousand", "1325"), ("1325 thousands of U.S. dollars", "1325"), ("", None),
                                 ("1325 million", None), ("1e3", None), ("13,25", None), ("1325 or 1326", None), ("about 1325", None), ("1325%", None), ("(1325", None), ("--5", None), ("1325 USD", None)])
def test_answer_format(s, v):
    assert GR.answer_value(s, {"form": "sum", "scale": 3}) == (None if v is None else Decimal(v))


def test_answer_format_ratio_and_whole_dollars():
    assert GR.answer_value("0.5", {"form": "ratio", "scale": 3}) == Decimal("0.5") and GR.answer_value("0.5 thousand", {"form": "ratio", "scale": 3}) is None and GR.answer_value("$0.5", {"form": "ratio", "scale": 3}) is None
    assert GR.answer_value("5 dollars", {"form": "sum", "scale": 0}) == 5 and GR.answer_value("5 thousand", {"form": "sum", "scale": 0}) is None


def test_too_many_assignments_are_rejected_and_flagged(monkeypatch):
    monkeypatch.setattr(GR, "MAX_ASSIGNMENTS", 1)
    g = run(F1, [CASH(), at(F1, "Cash", nth=1), REC(), PRE()], ["910 + 340 + 75"], "1325")
    assert g["too_many_assignments"] and not g["operand_set"] and not g["end_to_end"]


def test_reference_agreement_is_only_a_diagnostic():
    assert "reference_agreement" not in GR.ELEMENTS
    g = POSITIVE["subtotal from its parts"]()
    assert g["end_to_end"] and not g["reference_agreement"]
