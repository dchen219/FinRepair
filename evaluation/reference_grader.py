"""Deterministic step grader that compares an episode with the task's accepted operand cells.

It reads only recorded calls, observations and the private task record.  Three layers, each refining the one before:
  _grade_cells     operand, metric and period selection, arithmetic, tool order and citations
  _grade_headings  the same on documents whose column label is the period alone, plus a check of the column heading
  grade            accepted operand sets matched one by one; a ratio rounded once from the exact quotient
evaluation.grade is the more permissive grader that also accepts other routes the filing itself proves.
"""
from __future__ import annotations

import ast
import copy
import json
import re
from collections import Counter
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation

from agent.diagnostics import calls_of
from agent.tools.environment import _VALIDATORS

RATIO_DECIMALS = 4
NUM = re.compile(r"\(?-?\$?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)\s*\)?")
INVALID = {"malformed_tool_call", "unknown_tool", "malformed_arguments", "invalid_arguments", "unknown_document", "table_not_found", "unknown_evidence_id"}
PERIOD = re.compile(r"\[([^\[\]]*)\]$")


def number(s) -> Decimal | None:
    s = str(s).strip()
    neg = s.startswith("(") or s.lstrip("$ ").startswith("-")
    try:
        v = Decimal(re.sub(r"[^0-9.]", "", s))
    except InvalidOperation:
        return None
    return -v if neg else v


class Unreadable(Exception):
    pass


def linear(node, earlier: dict) -> dict:
    """Expression tree -> {'lin': Counter{Decimal magnitude atom: coefficient list}} or ratio.  Results of earlier calculations are expanded."""
    if isinstance(node, ast.Expression):
        return linear(node.body, earlier)
    if isinstance(node, ast.Constant):
        v = Decimal(str(node.value))
        if v in earlier:
            return earlier[v]
        return {"lin": [(v, Decimal(1))]}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and -Decimal(str(node.operand.value)) in earlier:
            return earlier[-Decimal(str(node.operand.value))]
        x = linear(node.operand, earlier)
        return scale(x, Decimal(-1) if isinstance(node.op, ast.USub) else Decimal(1))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round" and node.args:
        return linear(node.args[0], earlier)
    if isinstance(node, ast.BinOp):
        a, b = linear(node.left, earlier), linear(node.right, earlier)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if "lin" not in a or "lin" not in b:
                raise Unreadable("sum of ratios")
            return {"lin": a["lin"] + scale(b, Decimal(1) if isinstance(node.op, ast.Add) else Decimal(-1))["lin"]}
        if isinstance(node.op, ast.Mult):
            for x, y in ((a, b), (b, a)):
                if "lin" in y and len(y["lin"]) == 1:
                    return scale(x, y["lin"][0][0] * y["lin"][0][1])
            raise Unreadable("product")
        if isinstance(node.op, ast.Div):
            if "lin" in a and "lin" in b:
                return {"num": a["lin"], "den": b["lin"]}
            raise Unreadable("nested ratio")
    raise Unreadable(type(node).__name__)


def scale(x: dict, k: Decimal) -> dict:
    if "lin" in x:
        return {"lin": [(v, c * k) for v, c in x["lin"]]}
    return {"num": [(v, c * k) for v, c in x["num"]], "den": x["den"]}


def observed_cells(calls: list[dict], docs: dict) -> dict:
    """magnitude -> [(document, row, column, column label)] for every number the agent was shown before it was used."""
    seen: dict[Decimal, list] = {}
    for c in calls:
        o = c["observation"]
        if not o.get("ok") or c["name"] not in ("read_table", "search_document"):
            continue
        rows = [(x["evidence_id"], x["cells"]) for x in o["rows"]] if c["name"] == "read_table" else \
               [(x["evidence_id"], x["text"].split(" | ")) for x in o["results"] if x["kind"] == "table_row"]
        head = docs[o["document_id"]].table[0] if o["document_id"] in docs and docs[o["document_id"]].table else []
        for eid, cells in rows:
            r = int(eid.rsplit("_", 1)[1])
            if r == 0:
                continue
            for j, cell in enumerate(cells):
                if j == 0:
                    continue
                for m in NUM.findall(cell):
                    v = number(m)
                    if v is not None:
                        seen.setdefault(abs(v), []).append((o["document_id"], r, j, head[j] if j < len(head) else ""))
    return seen


def parse_used(calls: list[dict]) -> tuple[dict | None, str, dict | None]:
    """Structure of the last successful calculation: (tree, note, call)."""
    earlier, last, note = {}, None, ""
    for c in calls:
        if c["name"] == "calculate" and c["observation"].get("ok"):
            try:
                tree = linear(ast.parse(c["arguments"]["expression"].strip(), mode="eval"), earlier)
                note = ""
            except (Unreadable, SyntaxError) as e:
                tree, note = None, f"unreadable: {e}"
            last = (tree, c)
            if tree is not None:
                v = Decimal(str(c["observation"]["value_rounded"]))
                earlier[v] = tree
    return (last[0] if last else None), note if last else "no calculation", (last[1] if last else None)


def sides(t: dict, tree: dict) -> list[list] | None:
    """Atoms per gold part: [value] | [later - earlier combined] | [numerator, denominator]."""
    if t["form"] == "ratio":
        return [tree["num"], tree["den"]] if "num" in tree else None
    return [tree["lin"]] if "lin" in tree else None


def golds(t: dict) -> list[list[list[dict]]]:
    """Accepted operand sets per side; a difference is one side whose earlier part is negated."""
    if t["form"] == "difference":
        e = [[{**o, "contribution": str(-Decimal(o["contribution"]))} for o in a] for a in t["parts"][1]["accepted"]]
        return [[a + b for a in t["parts"][0]["accepted"] for b in e]]
    return [x["accepted"] for x in t["parts"]]


def contributions(atoms) -> Counter:
    return Counter((v * c).normalize() for v, c in atoms if v * c != 0)


def _grade_cells(t: dict, messages: list[dict], submission: dict | None, docs: dict) -> dict:
    calls = calls_of(messages)
    codes = [(c["observation"].get("error") or {}).get("code") for c in calls]
    n_invalid = sum(k in INVALID for k in codes)
    g = {"schema_validity": bool(calls) and n_invalid == 0 and all(c["name"] in _VALIDATORS and not list(_VALIDATORS[c["name"]].iter_errors(c["arguments"])) for c in calls)}
    # tool selection
    ok, seen_numbers, calc_ok, prev = True, False, False, []
    for i, c in enumerate(calls):
        sig = (c["name"], json.dumps(c["arguments"], sort_keys=True))
        ok &= sig not in prev
        prev.append(sig)
        if c["name"] == "calculate":
            ok &= seen_numbers
            calc_ok |= bool(c["observation"].get("ok"))
        elif c["name"] in ("read_table", "search_document"):
            seen_numbers |= bool(c["observation"].get("ok")) and bool(observed_cells([c], docs))
        elif c["name"] == "submit_answer":
            ok &= calc_ok and i == len(calls) - 1
        else:
            ok = False
    g["tool_selection"] = bool(calls) and ok and calls[-1]["name"] == "submit_answer"
    tree, note, last = parse_used(calls)
    side = sides(t, tree) if tree else None
    gold = golds(t)
    g.update(metric_selection=False, period_selection=False, operand_selection=False, ambiguous=False, note=note)
    matched = None
    if side is not None:
        before = calls[:next(i for i, c in enumerate(calls) if c is last)]
        seen = observed_cells(before, docs)
        metric, period, operand, matched = True, True, True, []
        for atoms, accepted in zip(side, gold):
            rows_all = [{(o["document"], o["row"]) for o in a} for a in accepted]
            gold_cells = {(o["document"], o["row"], o["column"]) for a in accepted for o in a}
            gold_rows = set().union(*rows_all)
            labels = {o["period"] for a in accepted for o in a}
            used_rows, per_ok, taken = [], True, set()
            for v, _ in atoms:
                cells = seen.get(abs(v), [])
                g["ambiguous"] |= len({x[:3] for x in cells}) > 1
                pick = (next((x for x in cells if x[:3] in gold_cells and x[:3] not in taken), None) or next((x for x in cells if x[:3] in gold_cells), None)
                        or next((x for x in cells if x[:2] in gold_rows), None) or (cells[0] if cells else None))
                if pick is not None:
                    taken.add(pick[:3])                         # two operands of equal size claim two different cells
                if pick is None:
                    used_rows.append(None)
                    per_ok = False
                    continue
                used_rows.append(pick[:2])
                per_ok &= pick[3] in labels
            metric &= any(set(used_rows) == r for r in rows_all) and None not in used_rows
            period &= per_ok
            c = contributions(atoms)
            hit = [a for a in accepted if Counter(Decimal(o["contribution"]).normalize() for o in a) == c]
            # the earlier period must be the subtracted one: contributions already carry the sign
            operand &= bool(hit) and all(abs(v) in seen for v, _ in atoms)
            matched += hit[:1]
        g.update(metric_selection=metric, period_selection=period, operand_selection=operand and metric and period)
    sub = submission or {}
    ans = number(sub.get("answer", "")) if sub else None
    want = Decimal(t["answer"])
    if t["form"] == "ratio":
        q = Decimal(1).scaleb(-RATIO_DECIMALS)
        same = lambda x: x is not None and x.quantize(q, ROUND_HALF_EVEN) == want  # noqa: E731
    else:
        same = lambda x: x is not None and x == want  # noqa: E731
    g["final_answer"] = same(ans)
    val = Decimal(str(last["observation"]["value_rounded"])) if last else None
    if ans is None or val is None:
        g["arithmetic"] = False
    elif t["form"] == "ratio":
        g["arithmetic"] = ans.quantize(q, ROUND_HALF_EVEN) == val.quantize(q, ROUND_HALF_EVEN)
    else:
        g["arithmetic"] = ans == val
    g["arithmetic"] = g["arithmetic"] and tree is not None
    cited = False
    if sub and matched and len(matched) == len(gold):
        want_ids = {f"table_0.row_{o['row']}" for a in matched for o in a}
        cited = set(sub.get("evidence_ids", [])) == want_ids and all(sub.get("evidence_seen_before_submit", [False]))
    g["evidence_cited"] = cited
    g["end_to_end"] = all(g[k] for k in ("schema_validity", "tool_selection", "metric_selection", "period_selection", "operand_selection", "arithmetic", "final_answer", "evidence_cited"))
    return g


def period_of(label: str) -> str:
    m = PERIOD.search(label)
    return m.group(1) if m else label


def grader_docs(docs: list) -> dict:
    out = {}
    for d in docs:
        d = copy.copy(d)
        if d.table:
            d.table = [[d.table[0][0], *[period_of(x) for x in d.table[0][1:]]], *d.table[1:]]
        out[d.document_id] = d
    return out


def _grade_headings(t: dict, messages: list[dict], submission: dict | None, docs: list) -> dict:
    by = grader_docs(docs)
    g = _grade_cells(t, messages, submission, by)
    calls = calls_of(messages)
    tree, _, last = parse_used(calls)
    side = sides(t, tree) if tree else None
    ok = False
    if side is not None:
        seen = observed_cells(calls[:next(i for i, c in enumerate(calls) if c is last)], by)
        head = {d.document_id: [x.split(" [")[0] for x in d.table[0]] for d in docs if d.table}
        ok = True
        for atoms, accepted in zip(side, golds(t)):
            want = {(o["document"], head[o["document"]][o["column"]]) for a in accepted for o in a}
            ok &= all(any((c[0], head[c[0]][c[2]]) in want for c in seen.get(abs(v), [])) for v, _ in atoms)
    g["measure_selection"] = ok
    g["end_to_end"] = g["end_to_end"] and ok
    return g


def match_set(atoms, accepted: list[dict], seen: dict) -> tuple[bool, bool, bool]:
    """(operand, metric, period) of one accepted set on its own."""
    cells = {(o["document"], o["row"], o["column"]) for o in accepted}
    rows, labels = {(o["document"], o["row"]) for o in accepted}, {o["period"] for o in accepted}
    used, taken, period = [], set(), True
    for v, _ in atoms:
        shown = seen.get(abs(v), [])
        pick = (next((x for x in shown if x[:3] in cells and x[:3] not in taken), None) or next((x for x in shown if x[:3] in cells), None)
                or next((x for x in shown if x[:2] in rows), None) or (shown[0] if shown else None))
        if pick is None:
            used.append(None)
            period = False
            continue
        taken.add(pick[:3])
        used.append(pick[:2])
        period &= pick[3] in labels
    metric = None not in used and set(used) == rows
    same = Counter(Decimal(o["contribution"]).normalize() for o in accepted) == contributions(atoms)
    return same and all(abs(v) in seen for v, _ in atoms) and metric and period, metric, period


def grade(t: dict, messages: list[dict], submission: dict | None, docs: list) -> dict:
    """_grade_headings with two corrections: each accepted operand set is matched on its own, and a ratio is compared with the exact quotient rounded once."""
    g = dict(_grade_headings(t, messages, submission, docs))
    by = grader_docs(docs)
    calls = calls_of(messages)
    tree, _, last = parse_used(calls)
    side = sides(t, tree) if tree else None
    if side is not None:
        seen = observed_cells(calls[:next(i for i, c in enumerate(calls) if c is last)], by)
        best, matched = [], []
        for atoms, accepted in zip(side, golds(t)):
            scored = sorted(((match_set(atoms, a, seen), -i) for i, a in enumerate(accepted)), reverse=True)
            best.append(scored[0][0])
            if scored[0][0][0]:
                matched.append(accepted[-scored[0][1]])
        g["operand_selection"] = all(b[0] for b in best)
        g["metric_selection"] = all(b[1] for b in best)
        g["period_selection"] = all(b[2] for b in best)
        sub = submission or {}
        g["evidence_cited"] = bool(sub) and len(matched) == len(best) and set(sub.get("evidence_ids", [])) == {f"table_0.row_{o['row']}" for a in matched for o in a} and all(sub.get("evidence_seen_before_submit", [False]))
    if t["form"] == "ratio" and tree is not None and "num" in tree:
        ans = number((submission or {}).get("answer", "")) if submission else None
        den = sum((v * c for v, c in tree["den"]), Decimal(0))
        ctx = Context(prec=60, rounding=ROUND_HALF_EVEN)
        q = Decimal(1).scaleb(-RATIO_DECIMALS)
        g["arithmetic"] = ans is not None and den != 0 and ans == ctx.divide(sum((v * c for v, c in tree["num"]), Decimal(0)), den).quantize(q, ROUND_HALF_EVEN, ctx)
    g["end_to_end"] = all(g[k] for k in ("schema_validity", "tool_selection", "metric_selection", "measure_selection", "period_selection", "operand_selection", "arithmetic", "final_answer", "evidence_cited"))
    return g
