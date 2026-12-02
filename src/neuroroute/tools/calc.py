"""Safe arithmetic calculator.

Parses an expression with :mod:`ast` and evaluates only numeric literals, arithmetic operators
and a short list of math functions, using exact :class:`fractions.Fraction` arithmetic where
possible. No names, attributes, calls to anything else, or huge powers are accepted, so it cannot
run code or hang.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from fractions import Fraction

MAX_EXPR_CHARS = 300
MAX_EXPONENT = 64
MAX_MAGNITUDE = 10**30

Number = Fraction | float

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_FUNCS = {
    "sqrt": lambda x: math.sqrt(float(x)),
    "abs": abs,
    "round": lambda x, n=0: round(float(x), int(n)),
    "floor": lambda x: Fraction(math.floor(x)),
    "ceil": lambda x: Fraction(math.ceil(x)),
    "min": min,
    "max": max,
}
_CONSTS = {"pi": math.pi, "e": math.e}


class CalcError(ValueError):
    pass


def _check(value: Number) -> Number:
    if isinstance(value, float) and not math.isfinite(value):
        raise CalcError("result is not finite")
    if abs(value) > MAX_MAGNITUDE:
        raise CalcError("result too large")
    return value


def _eval(node: ast.AST) -> Number:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise CalcError("booleans are not numbers here")
        return Fraction(node.value) if isinstance(node.value, int) else node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalcError("exponent too large")
            if isinstance(right, Fraction) and right.denominator == 1:
                return _check(left**right)  # type: ignore[operator]
            return _check(float(left) ** float(right))
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise CalcError(f"operator {type(node.op).__name__} not allowed")
        try:
            return _check(op(left, right))
        except ZeroDivisionError as exc:
            raise CalcError("division by zero") from exc
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise CalcError(f"function {node.func.id!r} not allowed")
        return _check(fn(*[_eval(a) for a in node.args]))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise CalcError(f"unsupported syntax: {type(node).__name__}")


def _prepare(expr: str) -> str:
    expr = expr.strip().strip("`").strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # 1,200 -> 1200
    # "15%" -> (15/100), but "7 % 3" stays modulo: percent only when no operand follows.
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", expr)
    expr = expr.replace("$", "")
    return expr


def evaluate(expr: str) -> Number:
    expr = _prepare(expr)
    if not expr or len(expr) > MAX_EXPR_CHARS:
        raise CalcError("empty or too long expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"not an arithmetic expression: {exc.msg}") from exc
    return _eval(tree)


def format_number(value: Number) -> str:
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        value = float(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6g}" if abs(value) < 1e-4 or abs(value) >= 1e9 else f"{round(value, 6):g}"


def calc(expr: str) -> str:
    """Tool entry point: returns the formatted result or raises :class:`CalcError`."""
    return format_number(evaluate(expr))


_WORDS = {
    "plus": "+",
    "minus": "-",
    "times": "*",
    "multiplied by": "*",
    "divided by": "/",
    "over": "/",
    "to the power of": "**",
    "squared": "**2",
    "cubed": "**3",
    "x": "*",
}
_ARITH_ONLY = re.compile(r"^[\d\s\.\+\-\*/\(\)%\^×÷,]+$")


def as_arithmetic(question: str) -> str | None:
    """If a question is just arithmetic ("what is 17 times 23?"), return the expression.

    This is what lets the planner answer such queries with the calculator alone, no model call.
    """
    q = question.lower().strip().rstrip("?.! ")
    q = re.sub(r"^(what is|what's|calculate|compute|evaluate|how much is|solve)\s+", "", q)
    q = q.replace("the square root of", "sqrt").replace("square root of", "sqrt")
    for word, sym in sorted(_WORDS.items(), key=lambda kv: -len(kv[0])):
        q = re.sub(rf"(?<=[\d\s\)]){re.escape(word)}(?=[\s\d\(]|$)", f" {sym} ", q)
    q = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", q)
    candidate = q.replace("sqrt", "")
    if not re.search(r"\d", q) or not _ARITH_ONLY.match(
        candidate.replace("(", "").replace(")", "")
    ):
        return None
    if not re.search(r"[\+\-\*/%\^×÷]|sqrt", q):
        return None
    try:
        evaluate(q)
    except CalcError:
        return None
    return " ".join(q.split())
