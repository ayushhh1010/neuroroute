"""The plan's rationale must describe what the executor will actually do."""

from __future__ import annotations

import json

from neuroroute.config import Settings
from neuroroute.core.types import Query, Scores
from neuroroute.planner import RulesPolicy, TunedPolicy, make_plan


def scores(task: str, risk: float) -> Scores:
    return Scores(
        difficulty=0.3,
        needs_retrieval=0.1,
        needs_tool=0.0,
        risk=risk,
        task=task,  # type: ignore[arg-type]
    )


def tuned(tmp_path, **fact: object) -> TunedPolicy:
    cfg = {"start": 0, "verify": "never", "theta": 1.01, "escalate": "next"} | fact
    path = tmp_path / "policy.json"
    tasks = {"fact": cfg, "multihop": cfg, "math": cfg}
    path.write_text(json.dumps({"points": {"tuned": {"tasks": tasks}}}), "utf-8")
    return TunedPolicy("tuned", path)


def rationale(policy, task: str, risk: float, settings: Settings) -> str:
    return make_plan(policy, Query(id="q", text="q"), scores(task, risk), settings).rationale


def test_high_risk_note_matches_whether_the_verifier_runs(settings: Settings, tmp_path) -> None:
    # The rules policy verifies high-risk answers from the small model.
    rules = RulesPolicy(settings)
    assert "the verifier checks the answer" in rationale(rules, "fact", 0.5, settings)
    # The top tier has no checks at all, so no verifier, whatever the risk.
    top = tuned(tmp_path, start=3, verify="always")
    assert "no verifier on this rung" in rationale(top, "fact", 0.5, settings)
    # A tuned "never verify" setting overrides the high-risk rule on lower rungs too.
    never = tuned(tmp_path, start=0, verify="never")
    assert "no verifier on this rung" in rationale(never, "fact", 0.5, settings)
    always = tuned(tmp_path, verify="always")
    assert "the verifier checks" in rationale(always, "fact", 0.5, settings)
    # Low risk: no note.
    assert "risk" not in rationale(rules, "fact", 0.0, settings)
