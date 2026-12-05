"""G: provider layer. The real Groq/Gemini provider classes and the real LLMClient, with the
HTTP transport mocked (no network). Retry sleeps are recorded instead of waited."""

from __future__ import annotations

import asyncio
import math
import types

import httpx
import pytest
from harness.fake_http import gemini_ok, groq_ok, install, raw, sequence
from harness.fake_llm import rate_limited

import neuroroute.llm.client as client_mod
from neuroroute.llm.base import Completion, ProviderError
from neuroroute.llm.cache import DiskCache, cache_key
from neuroroute.llm.client import LLMClient
from neuroroute.llm.providers import GeminiProvider, GroqProvider


@pytest.fixture
def sleeps(monkeypatch):
    rec: list[float] = []

    async def fake_sleep(s: float) -> None:
        rec.append(s)

    proxy = types.SimpleNamespace(
        **{k: getattr(asyncio, k) for k in dir(asyncio) if not k.startswith("__")}
    )
    proxy.sleep = fake_sleep
    monkeypatch.setattr(client_mod, "asyncio", proxy)
    return rec


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_QAdummyNotARealKey000000")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaQAdummyNotARealKey0000000000")


def llm_with(hosted, groq_handler=None, gemini_handler=None, log=None):
    groq = GroqProvider(hosted.providers["groq"])
    gem = GeminiProvider(hosted.providers["gemini"])
    if groq_handler:
        install(groq, groq_handler, log)
    if gemini_handler:
        install(gem, gemini_handler, log)
    return LLMClient(
        hosted, {"groq": groq, "gemini": gem}, DiskCache(hosted.path("cache_dir"), False)
    )


MSG = [{"role": "user", "content": "q"}]


@pytest.mark.parametrize(
    ("label", "resp"),
    [
        ("html_200", raw(200, "<html>502 Bad Gateway</html>", {"content-type": "text/html"})),
        ("json_list_200", raw(200, "[]", {"content-type": "application/json"})),
        (
            "choices_null_entry",
            raw(200, '{"choices":[null]}', {"content-type": "application/json"}),
        ),
        ("empty_body_200", raw(200, "")),
    ],
)
async def test_G01_malformed_200_body_is_a_provider_error(
    hosted, keys, sleeps, label, resp, evidence
) -> None:
    """A 200 with a body that is not the expected JSON must surface as ProviderError, the only
    exception the engine catches to escalate or degrade."""
    llm = llm_with(hosted, groq_handler=sequence(resp))
    try:
        await llm.complete("large", MSG)
        evidence["result"] = "returned"
    except ProviderError as exc:
        evidence["result"] = f"ProviderError: {exc}"
    except Exception as exc:  # the defect
        evidence["result"] = f"{type(exc).__name__}: {exc}"
        pytest.fail(f"{label}: {type(exc).__name__} escaped instead of ProviderError")


async def test_G02_gemini_null_text_part(hosted, keys, sleeps, evidence) -> None:
    resp = raw(
        200,
        '{"candidates":[{"content":{"parts":[{"text":null}]}}]}',
        {"content-type": "application/json"},
    )
    llm = llm_with(hosted, gemini_handler=sequence(resp))
    try:
        c = await llm.complete("small", MSG)
        evidence["text"] = c.text
    except ProviderError as exc:
        evidence["error"] = str(exc)
    except Exception as exc:
        evidence["escaped"] = repr(exc)
        pytest.fail(f"{type(exc).__name__} escaped instead of ProviderError")


@pytest.mark.parametrize("value", ["nan", "-5", "inf", "Wed, 21 Oct 2026 07:28:00 GMT", "1e9"])
async def test_G03_retry_after_values(hosted, keys, sleeps, value, evidence) -> None:
    llm = llm_with(
        hosted, groq_handler=sequence(raw(429, "slow down", {"retry-after": value}), groq_ok("ok"))
    )
    outcome = "?"
    try:
        c = await llm.complete("large", MSG)
        outcome = f"ok after {c.attempts} attempts"
    except ProviderError as exc:
        outcome = f"ProviderError: {str(exc)[:80]}"
    except Exception as exc:
        outcome = f"ESCAPED {type(exc).__name__}: {exc}"
    evidence.update(value=value, sleeps=sleeps, outcome=outcome)
    assert not outcome.startswith("ESCAPED"), outcome
    assert all(isinstance(s, float) and math.isfinite(s) and 0 <= s <= 12.5 for s in sleeps), sleeps


async def test_G04_retries_are_capped_for_the_live_server(hosted, keys, sleeps, evidence) -> None:
    log: list[httpx.Request] = []
    llm = llm_with(hosted, groq_handler=sequence(raw(503, "down")), log=log)
    with pytest.raises(ProviderError):
        await llm.complete("large", MSG)
    evidence.update(attempts=len(log), sleeps=sleeps)
    assert len(log) == 3 and sum(sleeps) <= 2 * 12.5


async def test_G05_grown_retry_with_single_attempt(hosted, keys, sleeps, evidence) -> None:
    """Reasoning model spends the budget (empty text, finish_reason=length) with
    retry.max_attempts=1: the client must raise ProviderError or return, never AssertionError."""
    hosted.retry.max_attempts = 1
    llm = llm_with(hosted, groq_handler=sequence(groq_ok("", finish="length")))
    try:
        c = await llm.complete("large", MSG)
        evidence["result"] = f"returned {c.text!r}"
    except ProviderError as exc:
        evidence["result"] = f"ProviderError {exc}"
    except BaseException as exc:
        evidence["result"] = f"{type(exc).__name__}"
        pytest.fail(f"{type(exc).__name__} escaped")


async def test_G06_grown_retry_on_last_attempt_is_never_sent(
    hosted, keys, sleeps, evidence
) -> None:
    """429, 429, then empty/length on attempt 3: the doubled-token retry is set up but the loop
    ends, and the caller gets the stale 429 instead of the model's actual outcome."""
    log: list[httpx.Request] = []
    llm = llm_with(
        hosted,
        groq_handler=sequence(
            raw(429, "rl"), raw(429, "rl"), groq_ok("", finish="length"), groq_ok("42")
        ),
        log=log,
    )
    try:
        c = await llm.complete("large", MSG)
        evidence["result"] = f"returned {c.text!r} after {len(log)} requests"
    except ProviderError as exc:
        evidence["result"] = f"ProviderError {exc} after {len(log)} requests"
    assert evidence["result"].startswith("returned"), evidence["result"]


async def test_G07_wrong_shape_cache_entry_is_a_miss(hosted, keys, sleeps, evidence) -> None:
    """A cache file holding valid JSON of the wrong shape (e.g. from an older version) must be
    treated as a miss like a torn write, not raise on every later identical question."""
    cache = DiskCache(hosted.path("cache_dir"), True)
    groq = GroqProvider(hosted.providers["groq"])
    install(groq, sequence(groq_ok("fresh")))
    llm = LLMClient(hosted, {"groq": groq}, cache)
    from neuroroute.llm.base import Message, Request

    spec = hosted.tier("large")
    req = Request(
        model=spec.model,
        messages=[Message(role="user", content="q")],
        temperature=0.0,
        max_tokens=hosted.generation.answer_max_tokens,
        seed=hosted.seed,
        sample=0,
        params=dict(spec.params),
    )
    path = cache._path(cache_key("groq", req))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"unexpected": true}', encoding="utf-8")
    try:
        c = await llm.complete("large", MSG)
        evidence["result"] = c.text
    except Exception as exc:
        evidence["result"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        pytest.fail(f"{type(exc).__name__} from a wrong-shape cache entry")


async def test_G08_provider_error_bodies_are_streamed_to_clients(
    hosted, keys, sleeps, evidence
) -> None:
    """A real Groq 429 body (organisation id, quota details) through the real provider and
    engine: the step 'error' streamed to the client must not carry the body."""
    from harness.build import FakeWiki, tiny_bm25

    from neuroroute.core.types import Query
    from neuroroute.engine import Engine
    from neuroroute.estimator import Estimator
    from neuroroute.planner import TunedPolicy

    body = (
        "Rate limit reached for model `openai/gpt-oss-120b` in organization "
        "`org_01QADUMMYORG` service tier `on_demand` on tokens per day"
    )
    llm = llm_with(hosted, groq_handler=sequence(raw(429, body, {"retry-after": "600"})))
    eng = Engine(
        hosted,
        llm,
        Estimator.from_dir(hosted.path("models_dir")),
        TunedPolicy("tuned"),
        bm25=tiny_bm25(),
        wiki=FakeWiki(),
    )
    events = [e async for e in eng.stream(Query(id="g8", text="What is the capital of Australia?"))]
    text = str(events)
    errors = [s.get("error") for s in events[-1]["result"]["steps"] if s.get("error")]
    evidence.update(errors=errors, leaked="org_01QADUMMYORG" in text)
    assert "org_01QADUMMYORG" not in text, (
        "provider error body (organisation id) streamed to the client"
    )


async def test_G09_fallback_used_for_verifier_only(hosted, keys, sleeps, evidence) -> None:
    llm = llm_with(
        hosted,
        groq_handler=sequence(raw(429, "rl", {"retry-after": "120"})),
        gemini_handler=sequence(gemini_ok("P(correct) = 0.8")),
    )
    c = await llm.complete("verifier", MSG)
    evidence.update(fallback=c.fallback_used, model=c.completion.model)
    assert c.fallback_used and c.text.startswith("P(correct)")
    with pytest.raises(ProviderError):
        await llm.complete("large", MSG)  # large has no fallback: must raise, not hang


def test_G10_completion_model_reports_cost_on_cache_hit(hosted, evidence) -> None:
    """Design check (not asserted as a defect): a cached completion is priced as if paid."""
    llm = LLMClient(hosted, {}, DiskCache(hosted.path("cache_dir"), False))
    comp = Completion(
        text="x",
        tokens_in=1000,
        tokens_out=1000,
        model=hosted.tier("large").model,
        provider="groq",
        cache_hit=True,
    )
    evidence["cost_usd_on_cache_hit"] = llm.cost(comp)


async def test_G11_rate_limit_from_sample_reported(hosted, evidence) -> None:
    """Sanity: the fake's retryable error goes through the real retry loop."""
    from harness.build import make_engine
    from harness.fake_llm import by_call

    eng, fake = make_engine(hosted, {("rag", "large"): by_call(rate_limited(0.01), "Canberra")})
    res = await eng.run(
        __import__("neuroroute.core.types", fromlist=["Query"]).Query(
            id="g11", text="What is the capital of Australia?"
        )
    )
    evidence.update(answer=res.answer, calls=len(fake.sink.calls))
    assert res.answer == "Canberra" and len(fake.sink.calls) == 2
