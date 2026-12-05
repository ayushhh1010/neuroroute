"""E: tool execution. The Python sandbox (static check + restricted child) and the calculator.

Payloads are harmless: they print the working directory or a pid, never touch files or
the network. Linux-only effects (rlimits, OOM, /proc) are probed in Docker by
qa/scratch/linux_probe.py; results in qa/evidence/linux_sandbox_probes.txt.
"""

from __future__ import annotations

import time
import tracemalloc

import pytest
from fastapi.testclient import TestClient
from harness.build import make_app
from harness.fake_llm import Sink
from harness.sse import events_of

from neuroroute.tools.calc import CalcError, as_arithmetic, calc
from neuroroute.tools.py_sandbox import SandboxViolation, check_code, run_python

MATCH_ESCAPE = """
import fractions
O = int.mro()[-1]
match fractions.Fraction.limit_denominator:
    case O(__globals__=g):
        os = g["__builtins__"]["__import__"]("os")
        print("ESCAPED", os.getcwd())
"""

# More routes through match/case class patterns and other attribute reads the AST check
# does not see. Each one only prints.
ESCAPES = {
    "match_class_kwd_globals": MATCH_ESCAPE,
    "match_class_kwd_on_exception": """
O = int.mro()[-1]
try:
    1 / 0
except ZeroDivisionError as e:
    match e:
        case O(__traceback__=tb):
            match tb:
                case O(tb_frame=f):
                    print("FRAME reached", f.f_lineno)
""",
    "match_mapping_on_builtins_via_globals": """
import statistics
O = int.mro()[-1]
match statistics.mean:
    case O(__globals__={"__builtins__": {"open": op}}):
        print("OPEN reached", op("ESCAPE_PROBE.txt", "w") is not None)
""",
}


@pytest.mark.parametrize("name", list(ESCAPES))
def test_E01_static_check_rejects_match_class_attribute_reads(name, evidence) -> None:
    code = ESCAPES[name]
    res = run_python(code)
    evidence.update(code=code, ok=res.ok, stdout=res.stdout, error=res.error)
    # Correct behaviour: rejected before it runs, like every other dunder read.
    with pytest.raises(SandboxViolation):
        check_code(code)


def test_E02_escape_output_reaches_the_http_client(hosted, evidence) -> None:
    """End to end: the small model's program escapes, and its stdout is streamed to the
    caller in the tool step's 'output'."""
    sink = Sink()
    script = {
        ("pot", "*"): f"```python\n{MATCH_ESCAPE}\n```",
        ("verify", "*"): "P(correct) = 0.1",
        ("cot", "*"): "Final answer: 1",
    }
    app, _ = make_app(hosted, script, sink=sink)
    with TestClient(app) as c:
        r = c.post("/api/ask", data={"text": "A shop sells 3 pens for 2 dollars each. Total cost?"})
    ev = events_of(r.text)
    leaked = [
        e
        for e in ev
        if e["type"] == "step_end"
        and e["result"]["step"]["kind"] == "tool"
        and "ESCAPED" in (e["result"].get("output") or "")
    ]
    evidence.update(leaked_events=leaked[:1], types=[e["type"] for e in ev])
    assert not leaked, "sandbox escape output streamed to the client"


def test_E03_format_string_reads_interpreter_internals(evidence) -> None:
    code = 'import fractions\nprint("{0.limit_denominator.__globals__[sys].version}".format(fractions.Fraction))'
    res = run_python(code)
    evidence.update(code=code, ok=res.ok, stdout=res.stdout)
    assert not (res.ok and "." in res.stdout), "str.format walked dunder attributes"


def test_E04_output_flood_is_bounded_in_the_parent(evidence) -> None:
    code = "while True:\n    print('x' * 100000)"
    tracemalloc.start()
    t = time.perf_counter()
    res = run_python(code, timeout_s=2.0, max_output=2000)
    wall = time.perf_counter() - t
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    evidence.update(
        wall_s=round(wall, 2), parent_peak_mb=round(peak / 2**20, 1), timed_out=res.timed_out
    )
    assert peak < 64 * 2**20, f"parent buffered {peak / 2**20:.0f} MB of child output"


def test_E05_timeout_is_honoured_under_output_flood(evidence) -> None:
    t = time.perf_counter()
    run_python("while True:\n    print('y' * 100000)", timeout_s=2.0)
    wall = time.perf_counter() - t
    evidence["wall_s"] = round(wall, 2)
    assert wall < 3.5, f"2 s timeout took {wall:.1f} s"


@pytest.mark.parametrize(
    "question",
    ["What is sqrt(-4)?", "What is 0^-1?", "What is 100000^63.5?"],
)
def test_E06_calculator_never_raises_outside_calcerror(question, evidence) -> None:
    """as_arithmetic must return None or an expression; calc must return or raise CalcError."""
    try:
        expr = as_arithmetic(question)
        out = calc(expr) if expr else None
        evidence.update(expr=expr, out=out)
    except CalcError as exc:
        evidence["calc_error"] = str(exc)
    except Exception as exc:  # the defect
        evidence["escaped"] = repr(exc)
        pytest.fail(f"{type(exc).__name__} escaped the calculator: {exc}")


@pytest.mark.parametrize("question", ["What is sqrt(-4)?", "What is 0^-1?"])
def test_E07_calculator_crash_fails_the_whole_query(hosted, question, evidence) -> None:
    sink = Sink()
    app, _ = make_app(hosted, {("*", "*"): "2"}, sink=sink)
    with TestClient(app) as c:
        r = c.post("/api/ask", data={"text": question})
    ev = events_of(r.text)
    evidence.update(
        status=r.status_code, last=ev[-1] if ev else None, types=[e["type"] for e in ev]
    )
    assert ev and ev[-1]["type"] == "final", f"stream ended with {ev[-1] if ev else 'nothing'}"
