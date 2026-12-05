import time

import pytest

from neuroroute.tools.calc import CalcError, as_arithmetic, calc
from neuroroute.tools.py_sandbox import SandboxViolation, check_code, run_python


@pytest.mark.parametrize(
    ("expr", "out"),
    [
        ("2+2", "4"),
        ("17 * 23", "391"),
        ("(3 + 4) * 2 - 1", "13"),
        ("10 / 4", "2.5"),
        ("1/3", "0.333333333333"),
        # Exact where a finite decimal exists, never scientific notation.
        ("99999999 / 2", "49999999.5"),
        ("10000000 / 3", "3333333.33333"),
        ("1 / 1024", "0.0009765625"),
        ("1 / 3000000", "0.000000333333333333"),
        ("123456789 * 1000", "123456789000"),
        ("0.1 * 3", "0.3"),
        ("sqrt(2)", "1.41421356237"),
        ("2^10", "1024"),
        ("15% * 200", "30"),
        ("$1,200 * 3", "3600"),
        ("sqrt(16)", "4"),
        ("round(2.567, 2)", "2.57"),
        ("-5 + 3", "-2"),
        ("7 // 2", "3"),
        ("7 % 3", "1"),
        ("max(3, 9, 4)", "9"),
        ("0.1 + 0.2", "0.3"),
        ("12 × 3 ÷ 4", "9"),
    ],
)
def test_calc_values(expr: str, out: str) -> None:
    assert calc(expr) == out


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "open('x')",
        "9**9**9",
        "2**1000",
        "1/0",
        "a + 1",
        "lambda: 1",
        "[1, 2]",
        "",
        "True + 1",
        "x" * 400,
        "sqrt(-4)",
        "0**-1",
        "100000**63.5",
    ],
)
def test_calc_rejects(expr: str) -> None:
    with pytest.raises(CalcError):
        calc(expr)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is 2+2?", "4"),
        ("what is 17 times 23", "391"),
        ("Calculate 144 divided by 12.", "12"),
        ("What is the square root of 81?", "9"),
        ("What is 5 squared?", "25"),
        ("What is 17 minus 4?", "13"),
        ("What is 1 / 3?", "0.333333333333"),
        ("What is 15% * 80?", "12"),
        ("What is 99999999 / 2?", "49999999.5"),
    ],
)
def test_as_arithmetic_detects_pure_math(question: str, expected: str) -> None:
    expr = as_arithmetic(question)
    assert expr is not None
    assert calc(expr) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of Australia?",
        "Who won the 2018 World Cup?",
        "Janet has 3 apples and buys 2 more. How many apples does she have?",
        "What is the population of India in 2011?",
        # Digits joined by "-" or "/" read as dates, phone numbers or phrases.
        "What is 9-1-1?",
        "What is 12/25/2024?",
        "What is 2024-12-25?",
        "What is 24/7?",
        # "200 + 15%" could mean 200.15 or 230.
        "What is 200 + 15%?",
        "What is 80 - 10%?",
    ],
)
def test_as_arithmetic_ignores_non_arithmetic(question: str) -> None:
    assert as_arithmetic(question) is None


def test_sandbox_runs_math() -> None:
    res = run_python("import math\nprint(math.factorial(5) + 1)")
    assert res.ok and res.stdout == "121"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(os.listdir('.'))",
        "import socket",
        "from subprocess import run",
        "open('f.txt', 'w').write('x')",
        "print(().__class__.__bases__)",
        "eval('1+1')",
        "__import__('os')",
        "getattr(int, 'real')",
        "from . import x",
        # Escapes that once passed the check: a module re-exported by an allowed one, the
        # import machinery under a dunder name, and a generator frame's globals.
        "import fractions\nprint(fractions.sys.modules['builtins'].open)",
        "import calendar\nprint(calendar.datetime.sys)",
        "print(__loader__.load_module('posix'))",
        "def g():\n    yield 1\nprint(g().gi_frame.f_globals['__builtins__'].open)",
        # match/case class patterns read attributes by name, with no ast.Attribute node.
        "import fractions\nO = int.mro()[-1]\nmatch fractions.Fraction.limit_denominator:\n"
        "    case O(__globals__=g):\n        print(g)",
        # Format fields walk attributes inside a string.
        "import fractions\nprint('{0.limit_denominator.__globals__}'.format(fractions.Fraction))",
    ],
)
def test_sandbox_rejects_unsafe(code: str) -> None:
    with pytest.raises(SandboxViolation):
        check_code(code)
    res = run_python(code)
    assert not res.ok and res.error.startswith("rejected")


def test_sandbox_allows_date_arithmetic() -> None:
    res = run_python(
        "from datetime import date\nprint((date(2023, 11, 2) - date(2021, 3, 14)).days)"
    )
    assert res.ok and res.stdout == "963"
    res = run_python("def main():\n    print(7)\nif __name__ == '__main__':\n    main()")
    assert res.ok and res.stdout == "7"


@pytest.mark.parametrize(
    ("code", "error"),
    [("print(open)", "NameError"), ("import os", "ImportError"), ("exec('1')", "NameError")],
)
def test_sandbox_child_has_restricted_builtins(monkeypatch, code: str, error: str) -> None:
    # Second layer: even code that got past the static check cannot open files or import freely.
    import neuroroute.tools.py_sandbox as sbx

    monkeypatch.setattr(sbx, "check_code", lambda code: None)
    res = sbx.run_python(code)
    assert not res.ok and error in res.error


def test_sandbox_stops_infinite_loop() -> None:
    t0 = time.perf_counter()
    res = run_python("while True:\n    pass", timeout_s=1.0)
    assert res.timed_out and not res.ok
    assert time.perf_counter() - t0 < 5.0


def test_sandbox_reports_runtime_error() -> None:
    res = run_python("print(1/0)")
    assert not res.ok and "ZeroDivisionError" in res.error


def test_sandbox_truncates_output() -> None:
    res = run_python("print('x' * 10000)", max_output=50)
    assert res.ok and len(res.stdout) <= 50


def test_sandbox_output_flood_is_not_buffered() -> None:
    import tracemalloc

    tracemalloc.start()
    res = run_python("while True:\n    print('x' * 100000)", timeout_s=1.0, max_output=50)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert res.timed_out and peak < 32 * 2**20


def test_sandbox_allows_number_formatting() -> None:
    res = run_python("print('{:.2f}'.format(2 / 3))")
    assert res.ok and res.stdout == "0.67"
