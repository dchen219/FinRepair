"""Identity grader: accepts every calculation that the filing's own accounting identities prove, not only the reference route.

It reads recorded calls, observations, the private value records and the filing's identities; the reference operand set is used only for the separate diagnostic.

Two rule sets.  "v1" was the grader of the GRPO training reward.  "v2.1" produced the reported VERIFIED rates; it adds one period rule: for a target that
covers a duration, a cash balance at the start or end date is an admissible operand.  (v2.1 evaluation also used identity packs with roll-forward rows.)
"""
from __future__ import annotations

import ast
import datetime as dt
import itertools
import re
from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

from agent.diagnostics import calls_of

from . import reference_grader as RG
from .identities import System, combine, period, with_period

RULES = ("v1", "v2.1")
BALANCES = frozenset(("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations",
                      "CashAndCashEquivalentsAtCarryingValue"))
ELEMENTS = ("final_answer", "metric", "period", "evidence", "operand_set", "arithmetic", "tool_calls", "end_to_end")
MAX_ASSIGNMENTS = 20_000
NUMBER = re.compile(r"(\()?\s*([-+])?\s*\$?\s*([-+])?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)\s*(\))?\s*(?:(?:in\s+)?(thousand|million|billion)s?)?\s*(?:of\s+)?(?:u\.?s\.?\s+dollars|usd|dollars)?\s*", re.I)
SCALE = {"thousand": 3, "million": 6, "billion": 9}


# ------------------------------------------------------------------ answer
def answer_value(s, t: dict) -> Decimal | None:
    """The submitted number in the question's unit and scale; None if the form or the stated scale is wrong."""
    s = str(s).strip()
    m = NUMBER.fullmatch(s)
    if not m or bool(m.group(1)) != bool(m.group(5)) or (m.group(2) and m.group(3)):
        return None
    if t["form"] == "ratio":
        if m.group(6) or "$" in s or re.search(r"dollar|usd", s, re.I):
            return None
    else:
        says_unit = re.search(r"dollar|usd", s, re.I)
        stated = SCALE[m.group(6).lower()] if m.group(6) else 0 if says_unit else t["scale"]
        if stated != t["scale"]:
            return None
    v = Decimal(m.group(4).replace(",", "").rstrip(".") or "0")
    return -v if m.group(1) or "-" in (m.group(2), m.group(3)) else v


# ------------------------------------------------------------------ expressions
class Unreadable(Exception):
    pass


def ten(v: Decimal) -> bool:
    return v > 0 and v.normalize().as_tuple().digits == (1,)


def tree(node, earlier: dict):
    """{'lin': [(value, coefficient)]} or {'num': ..., 'den': ...}; results of earlier calculations are expanded if `earlier` holds them."""
    if isinstance(node, ast.Expression):
        return tree(node.body, earlier)
    if isinstance(node, ast.Constant):
        v = Decimal(str(node.value))
        return earlier[v] if v in earlier else {"lin": [(v, Decimal(1))]}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and -Decimal(str(node.operand.value)) in earlier:
            return earlier[-Decimal(str(node.operand.value))]
        return times(tree(node.operand, earlier), Decimal(-1 if isinstance(node.op, ast.USub) else 1))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round" and node.args:
        return tree(node.args[0], earlier)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        a, b = tree(node.left, earlier), tree(node.right, earlier)
        if "lin" not in a or "lin" not in b:
            raise Unreadable("sum of ratios")
        return {"lin": a["lin"] + times(b, Decimal(1 if isinstance(node.op, ast.Add) else -1))["lin"]}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for x, y in ((node.left, node.right), (node.right, node.left)):
            sign, z = (-1, y.operand) if isinstance(y, ast.UnaryOp) and isinstance(y.op, ast.USub) else (1, y)
            if isinstance(z, ast.Constant) and ten(Decimal(str(z.value))):
                return times(tree(x, earlier), sign * Decimal(str(z.value)))
        raise Unreadable("product that is not a scale conversion")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if isinstance(node.right, ast.Constant) and ten(Decimal(str(node.right.value))) and Decimal(str(node.right.value)) not in earlier:
            return times(tree(node.left, earlier), 1 / Decimal(str(node.right.value)))
        a, b = tree(node.left, earlier), tree(node.right, earlier)
        if "lin" in a and "lin" in b:
            return {"num": a["lin"], "den": b["lin"]}
        raise Unreadable("nested ratio")
    raise Unreadable(type(node).__name__)


def times(x: dict, k: Decimal) -> dict:
    if "lin" in x:
        return {"lin": [(v, c * k) for v, c in x["lin"]]}
    return {"num": [(v, c * k) for v, c in x["num"]], "den": x["den"]}


def total(atoms) -> Decimal:
    return sum((v * c for v, c in atoms), Decimal(0))


def quotient(tr: dict, digits: int = 4) -> Decimal | None:
    d = total(tr["den"])
    c = Context(prec=60, rounding=ROUND_HALF_EVEN)
    return None if d == 0 else c.divide(total(tr["num"]), d).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_EVEN, c)


def supporting(t: dict, calls: list[dict], ans: Decimal | None):
    """(index of the latest successful calculation whose exact value is the answer, its readable trees)."""
    earlier, found = {}, (None, [])
    for i, c in enumerate(calls):
        if c["name"] != "calculate" or not c["observation"].get("ok"):
            continue
        try:
            node = ast.parse(str(c["arguments"]["expression"]).strip(), mode="eval")
        except SyntaxError:
            continue
        trees = []
        for e in (earlier, {}):
            try:
                x = tree(node, e)
            except Unreadable:
                continue
            if x not in trees:
                trees.append(x)
        if trees:
            first = trees[0]
            earlier = {**earlier, Decimal(str(c["observation"]["value_rounded"])): first}
        good = [x for x in trees if ans is not None and ((t["form"] == "ratio" and "num" in x and quotient(x) == ans) or (t["form"] != "ratio" and "lin" in x and total(x["lin"]) == ans))]
        if good:
            found = (i, good)
    return found


# ------------------------------------------------------------------ targets and operands
def records(t: dict) -> dict:
    return {(d, v["row"], v["column"]): v for d, vs in t["values"].items() for v in vs}


def targets(t: dict, sys_: System) -> list[dict]:
    """Per side: {vector, periods, hidden}.  A difference is one side."""
    rec, per_part = records(t), []
    for k, p in enumerate(t["parts"]):
        cell = t["target_cells"][k] if k < len(t["target_cells"]) else None
        if cell is not None:
            per_part.append((sys_.var(rec[tuple(cell)]), True))
        else:
            o = p["accepted"][0][0]
            if len(p["accepted"][0]) != 1:
                raise ValueError("a part without a target cell has one operand")
            per_part.append((sys_.var(o), False))
    if t["form"] == "difference":
        (a, _), (b, _) = per_part
        return [{"vector": combine([(Fraction(1), {a: Fraction(1)}), (Fraction(-1), {b: Fraction(1)})]), "vars": [a, b], "hidden": True}]
    return [{"vector": {v: Fraction(1)}, "vars": [v], "hidden": h} for v, h in per_part]


def forbidden(t: dict, sys_: System) -> set:
    """Withheld facts, except those the task itself prints elsewhere as an operand."""
    gold = {sys_.var(o) for p in t["parts"] for a in p["accepted"] for o in a}
    return {sys_.var(v) for vs in t["values"].values() for v in vs if v["withheld"]} - gold


def options(t, sys_, atoms, seen, bad) -> list[list[tuple]] | None:
    """Per number: the shown cells it can stand for, as (coefficient on the fact in the question's scale, symbol, row)."""
    rec, out = records(t), []
    for v, c in atoms:
        if v * c == 0:
            continue
        o = []
        for d, r, j, _ in seen.get(abs(v), ()):
            x = rec.get((d, r, j))
            if x is None or x["withheld"] or x["value"] is None or x["unit"] != "USD" or Decimal(x["value"]) == 0:
                continue
            f = Decimal(x["value"])
            if abs(f).scaleb(-x["scale"]) != abs(v) or sys_.var(x) in bad:
                continue
            k = Fraction(c * (v / abs(v))) * (1 if f > 0 else -1) * Fraction(Decimal(1).scaleb(t["scale"] - x["scale"]))
            e = (k, sys_.var(x), r)
            if e not in o:
                o.append(e)
        if not o:
            return None
        out.append(o)
    return out


def period_ok(symbols: list[tuple], periods: list[str], rules: str) -> bool:
    """Every operand is of a target period; under v2.1 a balance concept may also be dated at a boundary of a target duration."""
    allowed = set()
    for p in periods:
        if rules == "v2.1" and "~" in p:
            s, e = p.split("~")
            allowed |= {f"@{e}", f"@{(dt.date.fromisoformat(s) - dt.timedelta(days=1)).isoformat()}"}
    return all(period(v[1]) in periods or (period(v[1]) in allowed and v[0] in BALANCES) for v in symbols)


def side_result(t, sys_: System, side: dict, atoms, seen, bad, factors=(Fraction(1),), rules: str = "v1") -> list[dict]:
    """Every assignment's verdicts (metric, period, identity, rows), best first.  `factors`: common factors allowed on a ratio's sides."""
    opt = options(t, sys_, atoms, seen, bad)
    if opt is None or not opt or (side["hidden"] and len(opt) < 2):
        return []
    n = 1
    for o in opt:
        n *= len(o)
    if n > MAX_ASSIGNMENTS:
        return [{"too_many": True, "operand": False, "metric": False, "period": False, "rows": frozenset(), "factor": None}]
    want = {f: sys_.reduce({k: w * f for k, w in side["vector"].items()}) for f in factors}
    periods = sorted({period(v[1]) for v in side["vars"]})
    red: dict = {}

    def r(v):
        if v not in red:
            red[v] = sys_.reduce({v: Fraction(1)})
        return red[v]
    out = []
    for a in itertools.product(*opt):
        got = combine([(k, r(v)) for k, v, _ in a])
        fac = next((f for f in factors if got == want[f]), None)
        ps = sorted({period(v[1]) for _, v, _ in a}, key=lambda x: (x.split("~")[-1].lstrip("@"), x))
        per_ok = period_ok([v for _, v, _ in a], periods, rules)
        metric = fac is not None
        if not metric:
            tp = sorted(periods, key=lambda x: (x.split("~")[-1].lstrip("@"), x))
            m = dict(zip(ps, tp)) if len(ps) == len(tp) else {x: tp[0] for x in ps} if len(tp) == 1 else None
            if m:
                moved = combine([(k, r((v[0], with_period(v[1], m[period(v[1])]), v[2]))) for k, v, _ in a])
                metric = any(moved == w for w in want.values())
        out.append({"operand": fac is not None, "metric": metric, "period": per_ok, "rows": frozenset(x for _, _, x in a), "factor": fac, "too_many": False})
    return out


# ------------------------------------------------------------------ grade
def grade(t: dict, messages: list[dict], submission: dict | None, docs: list, sys_: System, rules: str = "v1") -> dict:
    if rules not in RULES:
        raise ValueError(rules)
    ref = RG.grade(t, messages, submission, docs)                                             # tool rules and the diagnostic only
    calls, sub = calls_of(messages), submission or {}
    ans = answer_value(sub.get("answer", ""), t) if sub else None
    g = dict.fromkeys(ELEMENTS, False)
    g["final_answer"] = ans is not None and ans == Decimal(t["answer"])
    g["tool_calls"] = bool(ref["schema_validity"] and ref["tool_selection"])
    idx, trees = supporting(t, calls, ans)
    g["arithmetic"] = idx is not None
    g.update(too_many_assignments=False, operand_set_any_cell=False, reference_agreement=bool(ref["operand_selection"] and ref["evidence_cited"]), frozen_operand_accuracy=bool(ref["operand_selection"]), frozen_end_to_end=bool(ref["end_to_end"]))
    cited = list(sub.get("evidence_ids", []))
    rows = {int(x.rsplit("_", 1)[1]) for x in cited if re.fullmatch(r"table_0\.row_\d+", x)}
    clean = bool(cited) and len(rows) == len(set(cited)) and all(sub.get("evidence_seen_before_submit", [False]))
    if idx is not None:
        seen = RG.observed_cells(calls[:idx], {d.document_id: d for d in docs})
        bad, sides = forbidden(t, sys_), targets(t, sys_)
        for tr in trees:
            atoms = [tr["num"], tr["den"]] if t["form"] == "ratio" else [tr["lin"]]
            fac = tuple(Fraction(s) * Fraction(Decimal(10) ** e) for e in (0, 3, -3, 6, -6) for s in (1, -1)) if t["form"] == "ratio" else (Fraction(1),)
            res = [side_result(t, sys_, s, a, seen, bad, fac, rules) for s, a in zip(sides, atoms)]
            if any(not x for x in res):
                continue
            g["too_many_assignments"] |= any(x["too_many"] for xs in res for x in xs)
            g["metric"] |= all(any(x["metric"] for x in xs) for xs in res)
            g["period"] |= all(any(x["period"] and (x["metric"] or not any(y["metric"] for y in xs)) for x in xs) for xs in res)
            good = [[x for x in xs if x["operand"] and x["period"]] for xs in res]
            combos = [c for c in itertools.islice(itertools.product(*[{(x["factor"], x["rows"]) for x in xs} for xs in good]), MAX_ASSIGNMENTS) if len({f for f, _ in c}) == 1]
            g["operand_set_any_cell"] |= bool(combos)
            exact = any(frozenset().union(*(r for _, r in c)) == rows for c in combos)
            within = any(frozenset().union(*(r for _, r in c)) <= rows for c in combos)
            g["operand_set"] |= within
            g["evidence"] |= exact and clean
    g["end_to_end"] = all(g[k] for k in ELEMENTS[:-1])
    return g
