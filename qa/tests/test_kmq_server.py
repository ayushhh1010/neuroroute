"""K / M / Q: guard rails, API contract and limits through the real app (ASGI test client)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from harness.build import make_app
from harness.fake_llm import Sink
from harness.sse import events_of

from neuroroute.server.guard import DailyQuota, RateLimiter

FACT = {("rag", "large"): "Canberra"}
Q = "What is the capital of Australia?"


def client(hosted, script=FACT, **server):
    for k, v in server.items():
        setattr(hosted.server, k, v)
    app, holder = make_app(hosted, script, sink=Sink())
    return TestClient(app), holder


# ---- Q: limits at the boundaries --------------------------------------------------------
@pytest.mark.parametrize(("n", "status"), [(999, 200), (1000, 200), (1001, 413)])
def test_Q01_text_length_boundary(hosted, n, status, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=100)
    with c:
        r = c.post("/api/ask", data={"text": "a" * n})
    evidence.update(n=n, status=r.status_code)
    assert r.status_code == status


def test_Q02_text_length_counts_after_strip_and_in_code_points(hosted, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=100)
    with c:
        r1 = c.post("/api/ask", data={"text": "  " + "é" * 1000 + "  "})
        r2 = c.post("/api/ask", data={"text": "😀" * 1000})
    evidence.update(padded=r1.status_code, emoji=r2.status_code)
    assert r1.status_code == 200 and r2.status_code == 200


def test_Q03_daily_quota_boundary(hosted, evidence) -> None:
    c, _holder = client(hosted, daily_queries=3, rate_per_minute=100)
    with c:
        codes = [c.post("/api/ask", data={"text": Q}).status_code for _ in range(4)]
        remaining = c.get("/api/health").json()["daily_queries_remaining"]
    evidence.update(codes=codes, remaining=remaining)
    assert codes == [200, 200, 200, 429] and remaining == 0


def test_Q04_per_minute_boundary_and_retry_after(hosted, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=6, rate_per_day=60)
    with c:
        rs = [c.post("/api/ask", data={"text": Q}) for _ in range(7)]
    codes = [r.status_code for r in rs]
    evidence.update(codes=codes, retry_after=rs[-1].headers.get("retry-after"), body=rs[-1].json())
    assert codes == [200] * 6 + [429]
    assert 1 <= int(rs[-1].headers["retry-after"]) <= 61


def test_Q05_rejections_consume_the_callers_rate_budget(hosted, evidence) -> None:
    """After the global quota is spent, every further request is refused, but each refusal
    also uses one of the caller's per-minute and per-day slots."""
    c, _ = client(hosted, daily_queries=1, rate_per_minute=3, rate_per_day=60)
    with c:
        codes = []
        for _ in range(4):
            r = c.post("/api/ask", data={"text": Q})
            codes.append(
                (r.status_code, r.json().get("error", "")[:40] if r.status_code != 200 else "")
            )
    evidence["codes"] = codes
    reasons = [x[1] for x in codes]
    assert not any("too many requests" in r for r in reasons), (
        "quota refusals counted against the caller's rate limit"
    )


def test_Q06_failed_query_consumes_quota(hosted, evidence) -> None:
    from harness.fake_llm import hard_error

    c, _ = client(hosted, {("rag", "large"): hard_error(500)}, daily_queries=5, rate_per_minute=100)
    with c:
        c.post("/api/ask", data={"text": Q})
        rem = c.get("/api/health").json()["daily_queries_remaining"]
    evidence["remaining_after_failed_query"] = rem
    # Recorded: design choice (a failed query still spent provider calls).


# ---- K: guard rails -------------------------------------------------------------------------
def test_K01_rate_limiter_memory_is_bounded_under_distinct_addresses(evidence) -> None:
    """30,000 distinct addresses over 30 simulated minutes (one new address every 60 ms): keys
    idle for over a minute should be forgotten, so at most ~a minute's worth stay tracked."""
    now = [0.0]
    rl = RateLimiter(per_minute=6, per_day=60, clock=lambda: now[0])
    t = time.perf_counter()
    for i in range(30_000):
        now[0] += 0.06
        rl.check(f"10.{i // 65536}.{(i // 256) % 256}.{i % 256}")
    took = time.perf_counter() - t
    evidence.update(keys_tracked=len(rl._recent), daily_keys=len(rl._daily), seconds=round(took, 2))
    assert len(rl._recent) <= 12_000, f"{len(rl._recent)} keys kept; cleanup removed nothing"


def test_K02_rate_limiter_cost_per_check_after_10k_keys(evidence) -> None:
    rl = RateLimiter(per_minute=6, per_day=60)
    for i in range(10_500):
        rl.check(f"k{i}")
    t = time.perf_counter()
    for i in range(2_000):
        rl.check(f"n{i}")
    per = (time.perf_counter() - t) / 2_000 * 1e6
    evidence["us_per_check"] = round(per, 1)
    assert per < 200, f"{per:.0f} µs per check: the cleanup scan runs on every request"


def test_K03_rate_limiter_window_boundary(evidence) -> None:
    now = [1000.0]
    rl = RateLimiter(per_minute=2, per_day=100, clock=lambda: now[0])
    seq = []
    for dt in (0, 0, 59.999, 0.001, 0):
        now[0] += dt
        seq.append(rl.check("a").allowed)
    evidence["sequence"] = seq
    assert seq == [True, True, False, True, True]


def test_K04_daily_quota_resets_on_utc_day_change(monkeypatch, evidence) -> None:
    import neuroroute.server.guard as g

    day = ["2026-12-05"]
    monkeypatch.setattr(g, "_today", lambda: day[0])
    qd = DailyQuota(limit=1)
    a = qd.take().allowed, qd.take().allowed
    day[0] = "2026-12-06"
    b = qd.take().allowed
    evidence.update(first_day=a, next_day=b)
    assert a == (True, False) and b is True


def test_K05_security_headers(hosted, tmp_path, evidence) -> None:
    (tmp_path / "index.html").write_text("<html><body>x</body></html>")
    app, _ = make_app(hosted, FACT, static_dir=tmp_path)
    with TestClient(app) as c:
        r = c.get("/")
        h = {k.lower(): v for k, v in r.headers.items()}
    wanted = [
        "x-content-type-options",
        "content-security-policy",
        "x-frame-options",
        "referrer-policy",
    ]
    missing = [
        w
        for w in wanted
        if w not in h
        and not (
            w == "x-frame-options" and "frame-ancestors" in h.get("content-security-policy", "")
        )
    ]
    evidence.update(headers=h, missing=missing)
    assert not missing, f"missing security headers: {missing}"


def test_K06_upload_is_fully_received_before_size_check(hosted, evidence) -> None:
    """A 40 MB image is parsed (spooled to disk) before the 4 MB check runs; there is no
    request-body limit. Record time and status."""
    c, _ = client(hosted, rate_per_minute=100)
    blob = b"\x89PNG" + b"\x00" * (40 * 2**20)
    with c:
        t = time.perf_counter()
        r = c.post("/api/ask", data={"text": "what"}, files={"image": ("x.png", blob, "image/png")})
        took = time.perf_counter() - t
    evidence.update(status=r.status_code, seconds=round(took, 2), body=r.json())
    assert r.status_code == 413


def test_K07_oversized_text_field_rejected_cleanly(hosted, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=100)
    with c:
        r = c.post("/api/ask", data={"text": "a" * (2 * 2**20)})
    evidence.update(status=r.status_code, body=r.text[:200])
    assert r.status_code in (400, 413) and "Traceback" not in r.text


def test_K08_image_type_is_trusted_from_the_client(hosted, evidence) -> None:
    c, holder = client(hosted, {("vision", "vision"): "seen"}, rate_per_minute=100)
    with c:
        r = c.post(
            "/api/ask",
            data={"text": "x"},
            files={"image": ("a.png", b"#!/bin/sh\necho not an image", "image/png")},
        )
    sent = [x for x in holder["fake"].sink.calls if x["kind"] == "vision"]
    evidence.update(status=r.status_code, forwarded_to_vision=len(sent))
    # Recorded: content-type is not checked against magic bytes; the bytes go to Gemini.


def test_K09_engine_exception_message_not_leaked(hosted, evidence) -> None:
    c, _ = client(
        hosted,
        {("rag", "large"): RuntimeError("secret internal path C:/srv/x")},
        rate_per_minute=100,
    )
    with c:
        r = c.post("/api/ask", data={"text": Q})
    ev = events_of(r.text)
    evidence["last"] = ev[-1]
    assert ev[-1]["type"] == "error" and "C:/srv" not in r.text


# ---- M: API contract ----------------------------------------------------------------------
def test_M01_error_schema_is_consistent(hosted, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=100)
    with c:
        cases = {
            "empty": c.post("/api/ask", data={"text": ""}),
            "both_media": c.post(
                "/api/ask",
                data={"text": "x"},
                files={
                    "image": ("a.png", b"x", "image/png"),
                    "audio": ("a.wav", b"x", "audio/wav"),
                },
            ),
            "bad_image_type": c.post("/api/ask", files={"image": ("a.txt", b"x", "text/plain")}),
            "bad_audio_type": c.post("/api/ask", files={"audio": ("a.exe", b"x", "audio/wav")}),
            "get_on_post_route": c.get("/api/ask"),
            "unknown_route": c.get("/api/nope"),
            "image_as_text_field": c.post("/api/ask", data={"text": "x", "image": "notafile"}),
        }
    shapes = {
        k: (
            r.status_code,
            sorted(r.json().keys())
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text[:40],
        )
        for k, r in cases.items()
    }
    evidence["shapes"] = shapes
    bad = {k: v for k, v in shapes.items() if v[1] != ["error"]}
    assert not bad, f"responses not in the {{'error': ...}} schema: {bad}"


def test_M02_docs_endpoints_exposed(hosted, evidence) -> None:
    c, _ = client(hosted)
    with c:
        codes = {p: c.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")}
    evidence["codes"] = codes
    # Recorded: FastAPI's interactive docs are public on the demo.


def test_M03_status_codes_for_media_errors(hosted, evidence) -> None:
    c, _ = client(hosted, rate_per_minute=100)
    with c:
        big = c.post(
            "/api/ask", files={"audio": ("a.wav", b"\x00" * (10 * 2**20 + 1), "audio/wav")}
        )
        ok = c.post("/api/ask", files={"audio": ("a.wav", b"\x00" * (10 * 2**20), "audio/wav")})
    evidence.update(over=big.status_code, at_limit=ok.status_code)
    assert big.status_code == 413 and ok.status_code == 200
