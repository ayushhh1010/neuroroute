"""A: smoke / end to end through the real HTTP app with the fake LLM (hosted profile, tuned
policy, interactive retry settings)."""

from __future__ import annotations

import socket

import pytest
from fastapi.testclient import TestClient
from harness import guard
from harness.build import make_app
from harness.fake_llm import Sink
from harness.sse import events_of

POT = "```python\nprint(6 * 7)\n```"


def ask(c: TestClient, **form):
    files = form.pop("files", None)
    return c.post("/api/ask", data=form, files=files)


def test_A00_network_guard_blocks_real_hosts(evidence) -> None:
    with pytest.raises(guard.NetworkBlocked):
        socket.create_connection(("api.groq.com", 443), timeout=2)
    evidence["blocked"] = guard.attempts[-1:]


def test_A01_health(hosted, evidence) -> None:
    app, _ = make_app(hosted)
    with TestClient(app) as c:
        r = c.get("/api/health")
    evidence["body"] = r.json()
    assert r.status_code == 200 and r.json()["ready"] is True
    assert r.json()["profile"] == "hosted"


def test_A02_fact_end_to_end(hosted, evidence) -> None:
    sink = Sink()
    app, _holder = make_app(hosted, {("rag", "large"): "Canberra"}, sink=sink)
    with TestClient(app) as c:
        r = ask(c, text="What is the capital of Australia?")
    ev = events_of(r.text)
    evidence.update(status=r.status_code, types=[e["type"] for e in ev], calls=sink.calls)
    assert r.status_code == 200
    assert ev[0]["type"] == "start" and ev[-1]["type"] == "final"
    final = ev[-1]["result"]
    evidence["final"] = final
    assert final["answer"] == "Canberra"
    # Tuned policy: fact starts on the top rung with Wikipedia, so one model call, no verifier.
    assert sink.count(kind="rag", tier="large") == 1 and len(sink.calls) == 1


def test_A03_math_end_to_end(hosted, evidence) -> None:
    sink = Sink()
    script = {("pot", "small"): POT, ("verify", "verifier"): "P(correct) = 0.95"}
    app, _ = make_app(hosted, script, sink=sink)
    with TestClient(app) as c:
        r = ask(c, text="A box holds 6 rows of 7 eggs. How many eggs are in the box?")
    ev = events_of(r.text)
    final = ev[-1]["result"]
    evidence.update(final=final, calls=[(c["kind"], c["tier"], c["sample"]) for c in sink.calls])
    assert final["answer"] == "42", final
    assert final["stop_reason"] == "confident"
    assert sink.count(kind="pot", tier="small") == 3  # three self-consistency samples
    assert sink.count(kind="verify") == 1


def test_A04_multihop_end_to_end(hosted, evidence) -> None:
    sink = Sink()
    app, _ = make_app(hosted, {("rag", "*"): "Delta Country"}, sink=sink)
    with TestClient(app) as c:
        r = ask(c, text="In which country was the founder of Alpha Band born?")
    ev = events_of(r.text)
    final = ev[-1]["result"]
    evidence.update(final=final, calls=[(c["kind"], c["tier"]) for c in sink.calls])
    assert final["answer"] == "Delta Country"


def test_A05_calculator_makes_no_model_call(hosted, evidence) -> None:
    sink = Sink()
    app, _ = make_app(hosted, sink=sink)
    with TestClient(app) as c:
        r = ask(c, text="What is 17 times 23?")
    final = events_of(r.text)[-1]["result"]
    evidence.update(final=final, calls=len(sink.calls))
    assert final["answer"] == "391" and len(sink.calls) == 0


def test_A06_image_end_to_end(hosted, evidence) -> None:
    sink = Sink()
    app, _ = make_app(hosted, {("vision", "vision"): "a red square"}, sink=sink)
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    with TestClient(app) as c:
        r = ask(c, text="What is this?", files={"image": ("x.png", png, "image/png")})
    final = events_of(r.text)[-1]["result"]
    evidence.update(final=final, calls=[(c["kind"], c["tier"]) for c in sink.calls])
    assert final["answer"] == "a red square"


def test_A07_audio_end_to_end(hosted, evidence) -> None:
    sink = Sink()
    script = {("audio", "audio"): "What is the capital of Australia?", ("rag", "large"): "Canberra"}
    app, _ = make_app(hosted, script, sink=sink)
    with TestClient(app) as c:
        r = ask(c, files={"audio": ("q.wav", b"RIFF" + b"\x00" * 64, "audio/wav")})
    final = events_of(r.text)[-1]["result"]
    evidence.update(final=final, calls=[(c["kind"], c["tier"]) for c in sink.calls])
    assert final["answer"] == "Canberra"


def test_A08_presets_route_as_their_tooltip_says(hosted, evidence) -> None:
    """Each preset's 'expect' text names the route; check the plan the server actually makes."""
    sink = Sink()
    script = {("pot", "*"): POT, ("verify", "*"): "P(correct) = 0.9", ("*", "*"): "x"}
    app, _ = make_app(hosted, script, sink=sink)
    rows = []
    with TestClient(app) as c:
        presets = c.get("/api/presets").json()
        for p in presets:
            if p.get("image") or p.get("audio"):
                continue
            ev = events_of(ask(c, text=p["text"]).text)
            plan = next(e["plan"] for e in ev if e["type"] == "plan")
            scores = next(e["scores"] for e in ev if e["type"] == "scores")
            rows.append(
                {
                    "label": p.get("label"),
                    "expect": p.get("expect"),
                    "task": scores["task"],
                    "risk": round(scores["risk"], 3),
                    "first_step": plan["steps"][0],
                }
            )
    evidence["rows"] = rows
    assert rows
