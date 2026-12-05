"""Integration tests: the full estimate -> plan -> execute -> check -> escalate loop with a
scripted stub model (no GPU, no network)."""

from __future__ import annotations

from neuroroute import prompts
from neuroroute.core.types import Query
from neuroroute.planner import FixedRungPolicy

from .conftest import FakeWiki, system_of, tier_of

JANET = (
    "Janet has 3 boxes with 4 apples each and buys 6 more apples. How many apples does she have?"
)


def kinds(result) -> list[str]:
    return [f"{s.step.kind}:{s.step.target}" for s in result.steps]


async def test_pure_arithmetic_uses_calculator_only(make_engine) -> None:
    engine, stub = make_engine(lambda req: "should not be called")
    res = await engine.run(Query(id="a", text="What is 17 times 23?"))
    assert res.answer == "391"
    assert res.stop_reason == "deterministic_tool"
    assert kinds(res) == ["tool:calc", "stop:deterministic_tool"]
    assert stub.calls == []
    assert res.cost_usd == 0.0


async def test_easy_fact_stops_at_small_when_samples_agree(make_engine, settings) -> None:
    engine, stub = make_engine(lambda req: "Canberra")
    res = await engine.run(Query(id="b", text="What is the capital of Australia?"))
    assert res.answer == "Canberra"
    assert res.stop_reason == "confident"
    assert res.route == "small:closed>self_consistency"
    assert res.large_calls == 0
    # Unanimous samples on a low-risk query: the paid verifier is skipped.
    assert all(tier_of(r, settings) != "verifier" for r in stub.calls)


async def test_disagreement_escalates_to_retrieval(make_engine, settings) -> None:
    def script(req):
        tier = tier_of(req, settings)
        if tier == "small" and system_of(req) == prompts.SHORT_ANSWER:
            return ["Sydney", "Melbourne", "Perth"][req.sample]
        return "Canberra"

    wiki = FakeWiki()
    engine, _ = make_engine(script, wiki=wiki)
    res = await engine.run(Query(id="c", text="What is the capital of Australia?"))
    assert res.answer == "Canberra"
    assert wiki.calls == 1
    assert "wiki" in res.route
    assert res.route.startswith("small:closed>self_consistency>wiki>small:rag")


async def test_split_samples_call_the_verifier(make_engine, settings) -> None:
    def script(req):
        tier = tier_of(req, settings)
        if tier == "verifier":
            return "P(correct) = 0.9"
        return ["Canberra", "Canberra", "Sydney"][req.sample]

    engine, stub = make_engine(script)
    res = await engine.run(Query(id="d", text="What is the capital of Australia?"))
    assert any(tier_of(r, settings) == "verifier" for r in stub.calls)
    # 0.6 * 0.9 + 0.4 * (2/3) = 0.8067 >= floor 0.7
    assert res.confidence is not None and abs(res.confidence - 0.8067) < 1e-3
    assert res.stop_reason == "confident"


async def test_high_risk_always_verified(make_engine, settings) -> None:
    def script(req):
        return "P(correct) = 0.95" if tier_of(req, settings) == "verifier" else "500 mg"

    engine, stub = make_engine(script)
    await engine.run(Query(id="e", text="What is the maximum daily dosage of paracetamol?"))
    assert any(tier_of(r, settings) == "verifier" for r in stub.calls)


async def test_math_program_of_thought(make_engine) -> None:
    code = "```python\nprint(3 * 4 + 6)\n```"
    engine, _ = make_engine(lambda req: code)
    q = JANET
    res = await engine.run(Query(id="f", text=q))
    assert res.answer == "18"
    assert "python" in res.route
    assert res.stop_reason == "confident"


async def test_broken_programs_escalate_to_large(make_engine, settings) -> None:
    def script(req):
        if tier_of(req, settings) == "large":
            return "Step 1 ... Final answer: 18"
        return "```python\nimport os\nprint(os.getcwd())\n```"  # rejected by the sandbox

    engine, _ = make_engine(script)
    q = JANET
    res = await engine.run(Query(id="g", text=q))
    assert res.answer == "18"
    assert res.large_calls == 1
    assert res.stop_reason == "top_tier"
    tool_steps = [s for s in res.steps if s.step.target == "python"]
    assert tool_steps and all(s.error and "rejected" in s.error for s in tool_steps)


async def test_time_budget_never_ends_without_an_answer(make_engine, settings) -> None:
    # Every small-model program fails and the time budget is already spent: the run still takes
    # one more rung rather than returning nothing. With an answer in hand, it stops on time.
    settings.budget.max_latency_s = 0.0

    def script(req):
        if tier_of(req, settings) == "large":
            return "Step 1 ... Final answer: 18"
        return "```python\nimport os\nprint(os.getcwd())\n```"  # rejected by the sandbox

    engine, _ = make_engine(script)
    res = await engine.run(Query(id="tb", text=JANET))
    assert res.answer == "18" and res.large_calls == 1

    engine, _ = make_engine(lambda req: ["Sydney", "Perth", "Hobart"][req.sample])
    res = await engine.run(Query(id="tb2", text="What is the capital of Australia?"))
    assert res.answer and res.stop_reason == "budget_time"


async def test_multihop_uses_bm25(make_engine) -> None:
    engine, _ = make_engine(lambda req: "Gamma City")
    res = await engine.run(
        Query(id="h", text="In which city was the founder of Alpha Band born, and which country?")
    )
    retrieve = [s for s in res.steps if s.step.kind == "retrieve"]
    assert retrieve and retrieve[0].step.target == "bm25"
    assert "Alpha Band" in retrieve[0].detail["titles"]


async def test_step_budget_is_never_exceeded(make_engine, settings) -> None:
    settings.budget.max_steps = 4

    def script(req):
        return ["a", "b", "c"][req.sample]  # never agrees -> always wants to escalate

    engine, _ = make_engine(script)
    res = await engine.run(Query(id="i", text="Who painted the Mona Lisa?"))
    non_stop = [s for s in res.steps if s.step.kind != "stop"]
    assert len(non_stop) <= 4
    assert res.stop_reason == "budget_steps"


async def test_cost_budget_blocks_paid_escalation(make_engine, settings) -> None:
    settings.budget.max_cost_usd = 1e-9  # any paid call would exceed it

    engine, _ = make_engine(lambda req: "Canberra" if req.sample == 0 else "Sydney")
    res = await engine.run(
        Query(id="j", text="What is the capital of Australia?"),
    )
    assert res.large_calls == 0
    assert res.cost_usd <= 1e-9 or res.stop_reason == "budget_cost"


async def test_image_routes_to_vision(make_engine, settings) -> None:
    engine, stub = make_engine(lambda req: "A red bicycle.")
    res = await engine.run(
        Query(
            id="k", text="What is in this picture?", image=b"\x89PNG fake", image_mime="image/png"
        )
    )
    assert res.answer == "A red bicycle."
    assert kinds(res)[0] == "vision:vision"
    assert tier_of(stub.calls[0], settings) == "vision"


async def test_audio_is_transcribed_then_planned(make_engine, settings) -> None:
    def script(req):
        if tier_of(req, settings) == "audio":
            return "What is 2 plus 2?"
        return "unused"

    engine, _ = make_engine(script)
    res = await engine.run(Query(id="l", text="", audio=b"RIFF....", audio_filename="q.wav"))
    assert kinds(res)[:2] == ["transcribe:audio", "tool:calc"]
    assert res.answer == "4"


async def test_stream_event_order(make_engine) -> None:
    engine, _ = make_engine(lambda req: "Canberra")
    types = [ev["type"] async for ev in engine.stream(Query(id="m", text="Capital of Australia?"))]
    assert types[0] == "start" and types[-1] == "final"
    assert types.index("scores") < types.index("plan") < types.index("step_start")


async def test_fixed_rung_policy_starts_at_large(make_engine) -> None:
    engine, _ = make_engine(lambda req: "Canberra", policy=FixedRungPolicy(9, "top"))
    res = await engine.run(Query(id="n", text="What is the capital of Australia?"))
    assert res.large_calls == 1
    assert res.stop_reason == "top_tier"


async def test_tier_policy_is_one_call_without_checks(make_engine, settings) -> None:
    engine, stub = make_engine(lambda req: ["Sydney", "Perth", "Hobart"][req.sample])
    res = await engine.run(Query(id="o", text="What is the capital of Australia?"))
    assert res.route.startswith("small")  # sanity: the rules policy escalates on disagreement
    from neuroroute.planner import TierPolicy

    engine, stub = make_engine(lambda req: "Sydney", policy=TierPolicy("small"))
    res = await engine.run(Query(id="p", text="What is the capital of Australia?"))
    # Strongest small rung on the fact ladder is small + Wikipedia; one call, no checks.
    assert res.route == "wiki>small:rag"
    assert res.stop_reason == "fixed_rung"
    assert len(stub.calls) == 1
    assert res.confidence is None


async def test_single_rung_sweep_keeps_checks(make_engine, settings) -> None:
    def script(req):
        if tier_of(req, settings) == "verifier":
            return "P(correct) = 0.2"
        return ["Canberra", "Canberra", "Sydney"][req.sample]

    engine, _ = make_engine(script, policy=FixedRungPolicy(0, "rung0", max_rungs=1))
    res = await engine.run(Query(id="q", text="What is the capital of Australia?"))
    assert res.stop_reason == "fixed_rung"  # low confidence, but the sweep never escalates
    assert res.route == "small:closed>self_consistency>verifier"


async def test_offline_cache_miss_is_an_error(settings, tmp_path) -> None:
    import pytest

    from neuroroute.llm.base import ProviderError
    from neuroroute.llm.cache import DiskCache
    from neuroroute.llm.client import LLMClient

    llm = LLMClient(settings, cache=DiskCache(tmp_path), offline=True)
    with pytest.raises(ProviderError, match="offline"):
        await llm.complete("large", [{"role": "user", "content": "hi"}])


def test_parse_reset() -> None:
    from neuroroute.llm.client import parse_reset

    assert abs(parse_reset("825ms") - 0.825) < 1e-9
    assert parse_reset("7.66s") == 7.66
    assert abs(parse_reset("2m59.56s") - 179.56) < 1e-9
    assert parse_reset(None) == 0.0


async def test_tuned_policy_verifies_always_and_jumps_to_top(
    make_engine, settings, tmp_path
) -> None:
    import json as _json

    from neuroroute.planner import TunedPolicy

    cfg = {"start": 0, "verify": "always", "theta": 0.9, "escalate": "top"}
    path = tmp_path / "tuned.json"
    path.write_text(
        _json.dumps({"points": {"tuned": {"tasks": {"fact": cfg, "multihop": cfg, "math": cfg}}}})
    )

    def script(req):
        tier = tier_of(req, settings)
        if tier == "verifier":
            return "P(correct) = 0.1"  # unanimous samples, but the verifier says no
        return "Step ... Final answer: 18" if tier == "large" else "Sydney"

    engine, _ = make_engine(script, policy=TunedPolicy("tuned", path))
    res = await engine.run(Query(id="t", text="What is the capital of Australia?"))
    # verify="always" calls the verifier even on unanimous samples; escalate="top" skips the
    # small+wiki and medium+wiki rungs and goes straight to large + Wikipedia.
    assert res.route == "small:closed>self_consistency>verifier>wiki>large:rag"
    assert res.large_calls == 1
    assert res.plan is not None and res.plan.confidence_floor == 0.9


async def test_failed_samples_are_missing_votes_not_agreement(make_engine, settings) -> None:
    # Two of three samples fail (e.g. rate limited): the one answer left is not unanimous, so the
    # run must not stop "confident" on it.
    from neuroroute.llm.base import ProviderError

    def script(req):
        tier = tier_of(req, settings)
        if tier == "large":
            return "Canberra"
        if tier == "verifier":
            raise ProviderError("verifier down", retryable=False)
        if req.sample > 0:
            raise ProviderError("rate limited", retryable=False)
        return "Sydney"

    engine, stub = make_engine(script)
    res = await engine.run(Query(id="sc", text="What is the capital of Australia?"))
    sc = next(s for s in res.steps if s.step.target == "self_consistency")
    assert sc.confidence is not None and sc.confidence < 0.5
    assert res.stop_reason != "confident"
    assert any(tier_of(r, settings) == "large" for r in stub.calls) or res.stop_reason.startswith(
        "budget"
    )


async def test_malformed_provider_body_escalates(make_engine, settings) -> None:
    # A 200 whose body is not the expected JSON surfaces as a retryable ProviderError.
    settings.retry.max_attempts = 1  # no backoff waits in the test

    def script(req):
        if tier_of(req, settings) == "large":
            return "Step 1 ... Final answer: 18"
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    engine, _ = make_engine(script)
    res = await engine.run(Query(id="mb", text=JANET))
    assert res.answer == "18" and res.stop_reason == "top_tier"
