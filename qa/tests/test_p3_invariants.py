"""Phase 3: invariants, differential and self-report checks. The trace the app streams is
compared with what the fake LLM actually saw (the side-effect sink), not trusted."""

from __future__ import annotations

import math

import pytest
from harness.build import make_engine
from harness.fake_llm import by_call, by_sample, hard_error, rate_limited

from neuroroute.core.types import Query

POT42 = "```python\nprint(6 * 7)\n```"
POT41 = "```python\nprint(41)\n```"
SCENARIOS = {
    "fact_ok": ("What is the capital of Australia?", {("rag", "large"): "Canberra"}),
    "math_agree": (
        "A box holds 6 rows of 7 eggs. How many eggs?",
        {("pot", "small"): POT42, ("verify", "*"): "P(correct) = 0.9"},
    ),
    "math_split_escalate": (
        "A box holds 6 rows of 7 eggs. How many eggs?",
        {
            ("pot", "small"): by_sample(POT41, POT42, POT41),
            ("verify", "*"): "P(correct) = 0.2",
            ("cot", "large"): "Final answer: 42",
        },
    ),
    "math_retry_then_ok": (
        "A box holds 6 rows of 7 eggs. How many eggs?",
        {("pot", "small"): by_call(rate_limited(0.01), POT42), ("verify", "*"): "P(correct) = 0.9"},
    ),
    "multihop": (
        "In which country was the founder of Alpha Band born?",
        {("rag", "*"): "Delta Country"},
    ),
    "top_error": ("What is the capital of Australia?", {("rag", "large"): hard_error(500)}),
    "calc": ("What is 12 times 12?", {}),
}


@pytest.mark.parametrize("policy", ["tuned", "tuned-budget", "rules"])
@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_P3_01_trace_invariants(hosted, name, policy, evidence) -> None:
    text, script = SCENARIOS[name]
    eng, fake = make_engine(hosted, script, policy=policy)
    events = [e async for e in eng.stream(Query(id=name, text=text))]
    res = events[-1]["result"]
    steps = res["steps"]
    problems = []

    if events[0]["type"] != "start" or events[-1]["type"] != "final":
        problems.append("stream not start..final")
    if [s["index"] for s in steps] != list(range(len(steps))):
        problems.append("step indexes not contiguous")
    if not math.isclose(res["cost_usd"], sum(s.get("cost_usd", 0) for s in steps), abs_tol=1e-12):
        problems.append(f"total cost {res['cost_usd']} != sum of steps")
    if steps[-1]["step"]["kind"] != "stop" or steps[-1]["output"] != res["answer"]:
        problems.append("final answer differs from the stop step")
    c = res["confidence"]
    if c is not None and not 0 <= c <= 1:
        problems.append(f"confidence {c} outside [0,1]")
    starts = [e["index"] for e in events if e["type"] == "step_start"]
    ends = [e["result"]["index"] for e in events if e["type"] == "step_end"]
    if starts != ends:
        problems.append(f"step_start {starts} vs step_end {ends}")

    # Self-report vs reality: tiers the trace says it used vs tiers the fake was called on.
    ok_calls = [x for x in fake.sink.calls if "reply" in x]
    trace_tiers = sorted(
        s["step"]["target"] for s in steps if s["step"]["kind"] == "model" and not s.get("error")
    )
    real_first = sorted(
        x["tier"]
        for x in ok_calls
        if x["sample"] == 0 and x["kind"] in ("closed", "rag", "pot", "cot")
    )
    if trace_tiers != real_first:
        problems.append(f"trace model tiers {trace_tiers} != calls made {real_first}")
    trace_tokens_in = sum(s.get("tokens_in", 0) for s in steps)
    real_tokens_in = sum(
        max(1, len("\n".join(m["content"] for m in x["prompt"])) // 4) for x in ok_calls
    )
    if trace_tokens_in != real_tokens_in:
        problems.append(f"trace tokens_in {trace_tokens_in} != provider-reported {real_tokens_in}")

    evidence.update(
        policy=policy,
        stop=res["stop_reason"],
        answer=res["answer"],
        problems=problems,
        calls=[(x["kind"], x["tier"], x["sample"], "raised" in x) for x in fake.sink.calls],
    )
    assert not problems, problems
