"""H / J: streaming over a real socket (uvicorn), client disconnects, concurrency cap, and a
load/soak run, all against the fake LLM."""

from __future__ import annotations

import asyncio
import statistics
import time
import tracemalloc

import httpx
import pytest
from harness.build import make_app
from harness.fake_llm import Sink
from harness.live_server import serve
from harness.sse import events_of

MATH_Q = "A box holds 6 rows of 7 eggs. How many eggs are in the box?"
POT42 = "```python\nprint(6 * 7)\n```"
FACT_Q = "What is the capital of Australia?"


def test_H01_disconnect_releases_slot_and_stops_work(hosted, evidence) -> None:
    hosted.server.max_concurrency = 1
    hosted.server.rate_per_minute = 100
    sink = Sink()
    script = {
        ("pot", "small"): POT42,
        ("verify", "*"): "P(correct) = 0.2",
        ("cot", "large"): "Final answer: 42",
    }
    app, _holder = make_app(hosted, script, sink=sink, delay_s=1.0)
    with serve(app) as base:
        with httpx.Client(base_url=base, timeout=30) as c:
            with c.stream("POST", "/api/ask", data={"text": MATH_Q}) as r:
                next(r.iter_bytes())  # first event arrives, then hang up
            t_disc = time.monotonic()
            calls_at_disc = len(sink.calls)
            t = time.monotonic()
            r2 = c.post("/api/ask", data={"text": "What is 2+2?"})
            wait_b = time.monotonic() - t
        time.sleep(4.5)
        after = [x for x in sink.calls if x["t"] > t_disc + 0.2]
    evidence.update(
        second_status=r2.status_code,
        second_wait_s=round(wait_b, 2),
        calls_at_disconnect=calls_at_disc,
        calls_after_disconnect=len(after),
        kinds_after=[(x["kind"], x["tier"], x["sample"]) for x in after],
    )
    assert r2.status_code == 200
    assert wait_b < 2.0, f"next request waited {wait_b:.1f} s for the slot"
    assert len(after) == 0, f"{len(after)} provider calls made after the client hung up"


def test_H02_every_stream_ends_with_final_or_error(hosted, evidence) -> None:
    hosted.server.rate_per_minute = 1000
    texts = [
        FACT_Q,
        MATH_Q,
        "What is 17 times 23?",
        "In which country was the founder of Alpha Band born?",
        "日本の首都はどこですか？",
        "x" * 1000,
        "‮\u0000odd﻿",
        "What is sqrt(-4)?",
    ]
    script = {("pot", "*"): POT42, ("verify", "*"): "P(correct) = 0.9", ("*", "*"): "Canberra"}
    app, _ = make_app(hosted, script)
    out = []
    with serve(app) as base, httpx.Client(base_url=base, timeout=30) as c:
        for t in texts:
            r = c.post("/api/ask", data={"text": t})
            ev = events_of(r.text) if r.status_code == 200 else []
            out.append(
                {
                    "text": t[:30],
                    "status": r.status_code,
                    "last": ev[-1]["type"] if ev else None,
                    "first": ev[0]["type"] if ev else None,
                }
            )
    evidence["streams"] = out
    bad = [o for o in out if o["status"] == 200 and (o["first"] != "start" or o["last"] != "final")]
    assert not bad, f"streams without start..final: {bad}"


def test_H03_concurrency_cap_holds(hosted, evidence) -> None:
    hosted.server.max_concurrency = 4
    hosted.server.rate_per_minute = 1000
    sink = Sink()
    app, holder = make_app(hosted, {("rag", "large"): "Canberra"}, sink=sink, delay_s=0.5)

    async def go(base):
        async with httpx.AsyncClient(base_url=base, timeout=60) as c:
            rs = await asyncio.gather(
                *[c.post("/api/ask", data={"text": FACT_Q}) for _ in range(12)]
            )
        return [r.status_code for r in rs]

    with serve(app) as base:
        codes = asyncio.run(go(base))
    evidence.update(codes=codes, max_in_flight=holder["fake"].max_in_flight)
    assert all(c == 200 for c in codes) and holder["fake"].max_in_flight <= 4


@pytest.mark.parametrize("n", [1, 10, 50])
def test_J01_load_against_fake(hosted, n, evidence) -> None:
    hosted.server.rate_per_minute = 100_000
    hosted.server.rate_per_day = 100_000
    hosted.server.daily_queries = 100_000
    app, _holder = make_app(hosted, {("rag", "large"): "Canberra"}, delay_s=0.05)

    async def one(c):
        t = time.perf_counter()
        r = await c.post("/api/ask", data={"text": FACT_Q})
        return r.status_code, time.perf_counter() - t

    async def go(base):
        async with httpx.AsyncClient(
            base_url=base, timeout=120, limits=httpx.Limits(max_connections=n)
        ) as c:
            t = time.perf_counter()
            res = await asyncio.gather(*[one(c) for _ in range(n * 4)])
            return res, time.perf_counter() - t

    with serve(app) as base:
        res, wall = asyncio.run(go(base))
    lat = sorted(x[1] for x in res)
    codes = {s: sum(1 for x in res if x[0] == s) for s in {x[0] for x in res}}
    evidence.update(
        concurrency=n,
        requests=len(res),
        codes=codes,
        wall_s=round(wall, 2),
        rps=round(len(res) / wall, 1),
        p50_ms=round(statistics.median(lat) * 1000),
        p95_ms=round(lat[int(len(lat) * 0.95) - 1] * 1000),
    )
    assert codes.get(200, 0) == len(res), codes


def test_J02_soak_memory(hosted, evidence) -> None:
    """600 sequential queries in-process; Python heap growth between the first and last 100."""
    hosted.server.rate_per_minute = 100_000
    hosted.server.rate_per_day = 100_000
    hosted.server.daily_queries = 100_000
    app, _ = make_app(
        hosted, {("pot", "*"): POT42, ("verify", "*"): "P(correct) = 0.9", ("*", "*"): "Canberra"}
    )
    qs = [FACT_Q, MATH_Q, "What is 17 times 23?"]
    tracemalloc.start()
    marks = []
    with serve(app) as base, httpx.Client(base_url=base, timeout=30) as c:
        for i in range(600):
            c.post("/api/ask", data={"text": qs[i % 3] + f" #{i}"})
            if i in (99, 599):
                marks.append(tracemalloc.get_traced_memory()[0])
    tracemalloc.stop()
    growth = (marks[1] - marks[0]) / 2**20
    evidence.update(
        heap_at_100_mb=round(marks[0] / 2**20, 1),
        heap_at_600_mb=round(marks[1] / 2**20, 1),
        growth_mb=round(growth, 2),
    )
    assert growth < 20, f"heap grew {growth:.1f} MB over 500 queries"
