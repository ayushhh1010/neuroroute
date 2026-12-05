"""L: property-based fuzzing (Hypothesis; run with `uv run --with hypothesis`). Invariants:
no parser raises outside its declared error type, probabilities stay in [0, 1], and the
estimator+planner never crash or take long on hostile text."""

from __future__ import annotations

import time

import pytest

hyp = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from neuroroute.answers import clean_short_answer, extract_code, math_answer, parse_probability  # noqa: E402
from neuroroute.tools.calc import CalcError, as_arithmetic, calc  # noqa: E402

ARITH = st.text(alphabet="0123456789 +-*/^%().,$×÷−", max_size=40)
WORDY = st.lists(
    st.sampled_from(
        [
            "what is",
            "sqrt",
            "the square root of",
            "plus",
            "minus",
            "times",
            "divided by",
            "squared",
            "cubed",
            "over",
            "x",
            "-",
            "^",
            "(",
            ")",
            "0",
            "1",
            "2",
            "9",
            "100000",
            "63.5",
            "-1",
            "1e9",
            "%",
            ".",
            "?",
        ]
    ),
    max_size=10,
).map(" ".join)

failures: dict[str, list] = {}


def _note(kind: str, value, exc) -> None:
    failures.setdefault(kind, [])
    if len(failures[kind]) < 5:
        failures[kind].append((value, f"{type(exc).__name__}: {exc}"))


@settings(max_examples=3000, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.one_of(ARITH, WORDY))
def test_L01_calculator_raises_only_calcerror(expr) -> None:
    for fn in (calc, as_arithmetic):
        try:
            fn(expr)
        except CalcError:
            pass
        except Exception as exc:
            _note(fn.__name__, expr, exc)
            raise


@settings(max_examples=3000, deadline=None)
@given(st.text(max_size=200))
def test_L02_parse_probability_in_unit_interval(text) -> None:
    p = parse_probability(text)
    assert p is None or 0.0 <= p <= 1.0


@settings(max_examples=2000, deadline=None)
@given(st.text(max_size=400))
def test_L03_answer_extractors_never_raise(text) -> None:
    clean_short_answer(text)
    extract_code(text)
    math_answer(text)


def test_L04_estimator_and_planner_on_hostile_text(hosted, evidence) -> None:
    """ReDoS / crash probe: 1000-char adversarial inputs through scoring and planning."""
    from neuroroute.core.types import Query
    from neuroroute.estimator import Estimator
    from neuroroute.planner import TunedPolicy, make_plan

    est = Estimator.from_dir(hosted.path("models_dir"))
    pol = TunedPolicy("tuned")
    cases = {
        "digits_ops": "1+" * 499 + "1",
        "spaces_digits": "9 " * 500,
        "sqrt_chain": "sqrt" * 250,
        "nested_parens": "(" * 500 + ")" * 500,
        "percent_storm": "1%" * 500,
        "unicode_mix": "𝟙+𝟚=" * 200,
        "words_ops": "what is 1 plus " * 66,
        "rtl_zero_width": "‮​" * 500,
        "newlines": "\n" * 1000,
        "comma_digits": "1,000," * 166,
    }
    times = {}
    for name, text in cases.items():
        t = time.perf_counter()
        q = Query(id=name, text=text[:1000])
        s = est.score(q)
        make_plan(pol, q, s, hosted)
        try:
            e = as_arithmetic(text[:1000])
            if e:
                calc(e)
        except CalcError:
            pass
        times[name] = round((time.perf_counter() - t) * 1000, 1)
    evidence["ms"] = times
    assert max(times.values()) < 500, times


def test_L05_fuzz_failures_summary(evidence) -> None:
    evidence["failures"] = failures
