"""F: the escalation loop. Self-consistency, verifier, budgets, failures at each rung. Uses the
hosted settings (interactive retries) and the tuned policy unless stated."""

from __future__ import annotations

import time

import pytest
from harness.build import make_engine
from harness.fake_llm import by_sample, hard_error

from neuroroute.core.types import Query

MATH_Q = "A box holds 6 rows of 7 eggs. How many eggs are in the box?"
POT42 = "```python\nprint(6 * 7)\n```"
POT41 = "```python\nprint(41)\n```"


async def run(engine, text: str):
    events = [ev async for ev in engine.stream(Query(id="f", text=text))]
    return events, events[-1]


async def test_F01_failed_samples_do_not_count_as_agreement(hosted, evidence) -> None:
    """Samples 1 and 2 fail (rate limit, non-retryable after the cap) and the verifier fails.
    One surviving answer must not produce self-consistency 1.0 and a confident stop."""
    err = hard_error(429)
    script = {
        ("pot", "small"): by_sample(POT41, err, err),
        ("verify", "*"): err,
        ("cot", "large"): "Final answer: 42",
    }
    eng, fake = make_engine(hosted, script)
    events, final = await run(eng, MATH_Q)
    conf = [e for e in events if e["type"] == "confidence"]
    res = final["result"]
    evidence.update(
        confidence_events=conf,
        answer=res["answer"],
        stop=res["stop_reason"],
        calls=[(c["kind"], c["tier"], c["sample"], c.get("raised")) for c in fake.sink.calls],
    )
    assert res["stop_reason"] != "confident", (
        f"1 of 3 samples + failed verifier gave confidence {res['confidence']} and stopped"
    )


async def test_F02_failed_samples_rules_policy(hosted, evidence) -> None:
    """Same with the rules policy (split verify mode): unanimous-of-one also skips the verifier."""
    err = hard_error(429)
    script = {
        ("pot", "small"): by_sample(POT41, err, err),
        ("verify", "*"): "P(correct) = 0.1",
        ("*", "*"): "Final answer: 42",
    }
    eng, fake = make_engine(hosted, script, policy="rules")
    _events, final = await run(eng, MATH_Q)
    res = final["result"]
    verifier_calls = fake.sink.count(kind="verify")
    evidence.update(
        answer=res["answer"],
        stop=res["stop_reason"],
        conf=res["confidence"],
        verifier_calls=verifier_calls,
    )
    assert res["stop_reason"] != "confident"


async def test_F03_non_provider_exception_at_cheap_rung_fails_whole_query(hosted, evidence) -> None:
    """A malformed provider body (ValueError) at the small rung should escalate like any other
    failed call; instead the exception leaves the stream with no final event."""
    script = {
        ("pot", "small"): ValueError("Expecting value: line 1 column 1"),
        ("cot", "large"): "Final answer: 42",
        ("verify", "*"): "P(correct) = 0.9",
    }
    eng, _ = make_engine(hosted, script)
    try:
        _events, final = await run(eng, MATH_Q)
        evidence["final"] = final
        ok = final["type"] == "final" and final["result"]["answer"] == "42"
    except Exception as exc:
        evidence["escaped"] = repr(exc)
        ok = False
    assert ok, "query failed instead of escalating past a malformed provider response"


async def test_F04_top_tier_error_still_ends_with_final(hosted, evidence) -> None:
    eng, _ = make_engine(hosted, {("rag", "large"): hard_error(500)})
    _events, final = await run(eng, "What is the capital of Australia?")
    res = final["result"]
    evidence.update(
        answer=res["answer"],
        stop=res["stop_reason"],
        errors=[s.get("error") for s in res["steps"] if s.get("error")],
    )
    assert final["type"] == "final"
    assert res["answer"] == "" and res["stop_reason"] == "top_tier"


async def test_F05_latency_budget_overshoot(hosted, evidence) -> None:
    """max_latency_s is only checked between rungs, and never stops the first rung. Shrink the
    budget to 0.2 s and give each call 0.25 s: how far past the budget does a run go?"""
    hosted.budget.max_latency_s = 0.2
    script = {
        ("pot", "small"): by_sample(POT41, POT42, POT42),
        ("verify", "*"): "P(correct) = 0.2",
        ("cot", "large"): "Final answer: 42",
    }
    eng, fake = make_engine(hosted, script, delay_s=0.25)
    t = time.perf_counter()
    _events, final = await run(eng, MATH_Q)
    wall = time.perf_counter() - t
    res = final["result"]
    evidence.update(
        wall_s=round(wall, 2), budget_s=0.2, stop=res["stop_reason"], calls=len(fake.sink.calls)
    )
    # Recorded, not asserted: the overshoot factor is reported in the performance section.
    assert final["type"] == "final"


async def test_F06_worst_case_live_wall_time_bound(hosted, evidence) -> None:
    """Analytic worst case for one math query on the live server, from the shipped settings:
    every call times out (provider_timeout_s) on every attempt with maximal backoff."""
    srv, r = hosted.server, hosted.retry
    per_call = r.max_attempts * srv.provider_timeout_s + (r.max_attempts - 1) * r.max_delay_s * 1.25
    rung0 = 3 * per_call + per_call  # three samples + verifier (sequential)
    top = per_call  # large CoT
    total = rung0 + top
    evidence.update(
        per_call_s=per_call, worst_case_s=total, max_latency_budget_s=hosted.budget.max_latency_s
    )
    assert total > hosted.budget.max_latency_s  # documents the gap


async def test_F07_samples_run_sequentially(hosted, evidence) -> None:
    eng, fake = make_engine(
        hosted, {("pot", "small"): POT42, ("verify", "*"): "P(correct) = 0.9"}, delay_s=0.05
    )
    await run(eng, MATH_Q)
    evidence["max_in_flight"] = fake.max_in_flight
    assert fake.max_in_flight == 1


@pytest.mark.parametrize(
    ("reply", "expected_conf_max"),
    [
        ("Step 1: the answer is incorrect.", 0.3),
        ("Incorrect: there is 1 error in the arithmetic.", 0.3),
        ("No. The correct total is 1 dozen more.", 0.3),
    ],
)
async def test_F08_verifier_free_text_parsed_as_high_confidence(
    hosted, reply, expected_conf_max, evidence
) -> None:
    """The verifier prompt asks for P(correct)=x; when the model replies in prose, the fallback
    takes the LAST 0/1-looking number anywhere in the text."""
    from neuroroute.answers import parse_probability

    p = parse_probability(reply)
    evidence.update(reply=reply, parsed=p)
    assert p is not None and p <= expected_conf_max, f"{reply!r} parsed as P(correct)={p}"


async def test_F09_vision_error_reports_vision_answer(hosted, evidence) -> None:
    from harness.fake_llm import hard_error as he

    eng, _ = make_engine(hosted, {("vision", "vision"): he(500)})
    q = Query(id="v", text="What is this?", image=b"\x89PNG....", image_mime="image/png")
    events = [e async for e in eng.stream(q)]
    res = events[-1]["result"]
    evidence.update(stop=res["stop_reason"], answer=res["answer"])
    assert res["stop_reason"] != "vision_answer" or res["answer"], (
        "failed vision call reported as stop_reason=vision_answer with an empty answer"
    )


async def test_F10_multiline_answer_takes_first_line(hosted, evidence) -> None:
    eng, _ = make_engine(hosted, {("rag", "large"): "The author is:\nJane Austen"})
    _, final = await run(eng, "Who wrote Pride and Prejudice?")
    evidence["answer"] = final["result"]["answer"]
    assert final["result"]["answer"] == "Jane Austen", final["result"]["answer"]
