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
        ("1/3", "0.333333"),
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
    ],
)
def test_sandbox_rejects_unsafe(code: str) -> None:
    with pytest.raises(SandboxViolation):
        check_code(code)
    res = run_python(code)
    assert not res.ok and res.error.startswith("rejected")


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
