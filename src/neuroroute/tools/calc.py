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
from decimal import Decimal, localcontext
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
        if isinstance(node.value, int):
            return _check(Fraction(node.value))
        if not math.isfinite(node.value):
            raise CalcError("number too large")
        # repr gives the literal as written ("0.1"), so decimal literals stay exact too.
        return _check(Fraction(repr(node.value)))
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
    try:
        return _eval(tree)
    except CalcError:
        raise
    except (ArithmeticError, ValueError, TypeError) as exc:  # sqrt(-4), 0^-1, overflow
        raise CalcError(f"cannot evaluate: {exc}") from exc


SIG_DIGITS = 12  # for results with no exact decimal form (1/3, sqrt(2), pi)


def _plain(d: Decimal) -> str:
    """Positional notation, never scientific, with no trailing zeros."""
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def format_number(value: Number) -> str:
    """Exact where the result has a finite decimal form (49999999.5, 0.3), otherwise rounded to
    12 significant digits (3333333.33333). Never in scientific notation."""
    if isinstance(value, float):  # sqrt, pi, a fractional power: already inexact
        if value.is_integer() and abs(value) < 2**53:
            return str(int(value))
        return _plain(Decimal(f"{value:.{SIG_DIGITS}g}"))
    if value.denominator == 1:
        return str(value.numerator)
    den = value.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    # A denominator of only 2s and 5s terminates: give every digit. Otherwise round.
    digits = max(SIG_DIGITS, len(str(value.numerator)) + len(str(value.denominator)) + 2)
    with localcontext() as ctx:
        ctx.prec = digits if den == 1 else SIG_DIGITS
        return _plain(Decimal(value.numerator) / Decimal(value.denominator))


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
    # "-" or "/" between digits with no spaces reads as a date, phone number or phrase as often as
    # a sum (12/25/2024, 9-1-1, 24/7), so leave those to the model. "17 - 4", "1 / 3" and
    # "17 minus 4" still count.
    if re.search(r"\d[-/]\d", q):
        return None
    # "200 + 15%" could mean 200.15 or 230; leave it to the model. "15% * 80" and "7 % 3" stay.
    if re.search(r"[-+]\s*\d+(?:\.\d+)?\s*%", q):
        return None
    try:
        evaluate(q)
    except CalcError:
        return None
    return " ".join(q.split())
