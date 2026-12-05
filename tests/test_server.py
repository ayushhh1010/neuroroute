"""HTTP API: SSE streaming, guard rails and input validation, with a stub-model engine."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from neuroroute.config import Settings
from neuroroute.engine import Engine
from neuroroute.estimator import Estimator
from neuroroute.llm.client import LLMClient
from neuroroute.llm.providers import StubProvider
from neuroroute.planner import RulesPolicy
from neuroroute.server.app import create_app
from neuroroute.server.guard import DailyQuota, RateLimiter

from .conftest import FakeWiki


def events_of(body: str) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


@pytest.fixture
def client_for(settings: Settings, tmp_path):
    def _make(**server_overrides) -> TestClient:
        for k, v in server_overrides.items():
            setattr(settings.server, k, v)

        def factory(s: Settings) -> Engine:
            llm = LLMClient.with_stub(s, StubProvider(rules=[(r"^", lambda req: "Canberra")]))
            return Engine(
                s, llm, Estimator.from_dir(s.path("models_dir")), RulesPolicy(s), wiki=FakeWiki()
            )

        app = create_app(settings, factory, warmup=False, static_dir=tmp_path / "none")
        return TestClient(app)

    return _make


def test_health(client_for) -> None:
    with client_for() as c:
        r = c.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and body["ready"] is True
        assert "large" in body["tiers"]


def test_ask_streams_events_until_final(client_for) -> None:
    with client_for() as c:
        r = c.post("/api/ask", data={"text": "What is the capital of Australia?"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        evs = events_of(r.text)
        assert evs[0]["type"] == "start" and evs[-1]["type"] == "final"
        assert evs[-1]["result"]["answer"] == "Canberra"


def test_calculator_route_over_http(client_for) -> None:
    with client_for() as c:
        evs = events_of(c.post("/api/ask", data={"text": "What is 12 times 12?"}).text)
        assert evs[-1]["result"]["answer"] == "144"


def test_empty_and_oversized_questions_rejected(client_for) -> None:
    with client_for(max_text_chars=20) as c:
        assert c.post("/api/ask", data={"text": "  "}).status_code == 400
        r = c.post("/api/ask", data={"text": "x" * 21})
        assert r.status_code == 413 and "error" in r.json()


def test_bad_upload_type_rejected(client_for) -> None:
    with client_for() as c:
        r = c.post(
            "/api/ask",
            data={"text": "what is this"},
            files={"image": ("a.svg", b"<svg/>", "image/svg+xml")},
        )
        assert r.status_code == 415


def test_per_client_rate_limit(client_for) -> None:
    with client_for(rate_per_minute=2) as c:
        codes = [
            c.post("/api/ask", data={"text": "What is 1 plus 1?"}).status_code for _ in range(3)
        ]
        assert codes == [200, 200, 429]


def test_rate_limit_keys_on_edge_ip_header(client_for, monkeypatch) -> None:
    monkeypatch.setenv("NEUROROUTE_CLIENT_IP_HEADER", "CF-Connecting-IP")
    monkeypatch.setenv("NEUROROUTE_TRUST_PROXY", "1")
    with client_for(rate_per_minute=1) as c:

        def ask(edge_ip: str, spoof: str) -> int:
            headers = {"cf-connecting-ip": edge_ip, "x-forwarded-for": spoof}
            return c.post(
                "/api/ask", data={"text": "What is 1 plus 1?"}, headers=headers
            ).status_code

        # A fresh fake X-Forwarded-For per request does not reset the limit...
        assert [ask("203.0.113.7", "10.0.0.1"), ask("203.0.113.7", "10.0.0.2")] == [200, 429]
        # ...while a different client (as the edge reports it) has its own allowance.
        assert ask("198.51.100.9", "10.0.0.1") == 200

        # Health says whether the edge header arrived, so a deploy can be checked from outside.
        seen = c.get("/api/health", headers={"cf-connecting-ip": "203.0.113.7"}).json()
        assert seen["client_ip_header"] == {"name": "cf-connecting-ip", "present": True}
        assert c.get("/api/health").json()["client_ip_header"]["present"] is False


def test_global_daily_quota(client_for) -> None:
    with client_for(daily_queries=1) as c:
        assert c.post("/api/ask", data={"text": "What is 1 plus 1?"}).status_code == 200
        r = c.post("/api/ask", data={"text": "What is 2 plus 2?"})
        assert r.status_code == 429 and "budget" in r.json()["error"]
        assert c.get("/api/health").json()["daily_queries_remaining"] == 0


def test_concurrency_slots_are_released(client_for) -> None:
    with client_for(max_concurrency=1) as c:
        for _ in range(3):  # would block on the second request if a slot leaked
            assert c.post("/api/ask", data={"text": "What is 3 plus 3?"}).status_code == 200


def test_rate_limiter_window_slides() -> None:
    now = [0.0]
    rl = RateLimiter(per_minute=1, per_day=10, clock=lambda: now[0])
    assert rl.check("a").allowed
    assert not rl.check("a").allowed
    assert rl.check("b").allowed  # limits are per client
    now[0] = 61.0
    assert rl.check("a").allowed


def test_daily_quota_counts_down() -> None:
    q = DailyQuota(limit=2)
    assert q.take().allowed and q.take().allowed
    assert not q.take().allowed
    assert q.remaining == 0


def test_live_server_fails_slow_calls_fast() -> None:
    from neuroroute.config import load_settings
    from neuroroute.server.app import interactive_settings

    base = load_settings()
    live = interactive_settings(base)
    assert live.retry.max_attempts == base.server.max_retry_attempts
    assert live.retry.max_delay_s == base.server.max_retry_wait_s
    assert max(p.timeout_s for p in live.providers.values()) <= base.server.provider_timeout_s
    # The eval's settings are untouched.
    assert base.retry.max_delay_s == 60.0 and base.providers["ollama"].timeout_s == 120
