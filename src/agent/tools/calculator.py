"""Restricted arithmetic evaluator for the `calculate` tool.

Accepts only: numeric literals, + - * / **, unary +/-, parentheses, and the
functions abs/round/min/max.  The expression is parsed with `ast` and walked by
hand; `eval`/`exec` are never called.
"""
from __future__ import annotations

import ast
import math
import operator
import re

MAX_EXPR_CHARS = 300
MAX_ABS_EXPONENT = 64
MAX_NODES = 200

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


class CalcError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _walk(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _walk(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > MAX_ABS_EXPONENT:
            raise CalcError("exponent_too_large", f"|exponent| must be <= {MAX_ABS_EXPONENT}")
        if isinstance(node.op, ast.Div) and b == 0:
            raise CalcError("division_by_zero", "division by zero")
        try:
            v = _BIN[type(node.op)](a, b)
        except OverflowError:
            raise CalcError("overflow", "numeric overflow") from None
        if isinstance(v, complex):
            raise CalcError("complex_result", "result is not a real number")
        return v
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_walk(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and node.args):
        args = [_walk(a) for a in node.args]
        if node.func.id == "round":
            if len(args) > 2:
                raise CalcError("bad_arguments", "round takes 1 or 2 arguments")
            return float(round(args[0], int(args[1])) if len(args) == 2 else round(args[0]))
        return float(_FUNCS[node.func.id](*args))
    raise CalcError("disallowed_syntax", f"unsupported element: {type(node).__name__}")


def evaluate(expression: str) -> float:
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("empty_expression", "expression must be a non-empty string")
    if len(expression) > MAX_EXPR_CHARS:
        raise CalcError("expression_too_long", f"expression longer than {MAX_EXPR_CHARS} characters")
    if "$" in expression:
        raise CalcError("disallowed_syntax", "remove currency symbols; use plain numbers")
    if "%" in expression:
        raise CalcError("disallowed_syntax", "'%' is not supported; write percentages as decimals (5% -> 0.05)")
    if re.search(r"\d,\d{3}", expression):
        raise CalcError("disallowed_syntax", "remove thousands separators (1,200 -> 1200)")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise CalcError("syntax_error", f"cannot parse expression: {e.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError("expression_too_long", "expression too complex")
    v = _walk(tree)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        raise CalcError("non_finite", "result is not finite")
    return v
