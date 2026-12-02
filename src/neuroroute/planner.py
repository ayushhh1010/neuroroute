"""Planner: Scores -> Plan.

A plan is a starting *rung* on a task-specific *ladder*, plus the verification and budget rules
the executor enforces. A rung fixes the model tier, the prompting mode, and any retriever or tool:

  fact      small closed-book -> small + Wikipedia -> medium + Wikipedia -> large + Wikipedia
  multihop  small + BM25(2-hop) -> medium + BM25 -> large + BM25
  math      small writes Python (sandbox runs it) -> medium writes Python -> large chain-of-thought

Special routes skip the ladder entirely: pure arithmetic goes to the calculator with no model,
images go to the vision model, audio is transcribed and then planned as text.

The rule policy picks the start rung from the estimator's scores. The learned policy
(``policies.learned``) predicts it from dev-set outcomes instead. Both share this ladder, so the
comparison isolates the routing decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from neuroroute.config import Settings
from neuroroute.core.types import Plan, Query, Scores, Step

Mode = Literal["closed", "rag", "pot", "cot"]


@dataclass(frozen=True)
class Rung:
    tier: str
    mode: Mode
    retriever: str | None = None  # "bm25" | "wiki"

    @property
    def label(self) -> str:
        extra = f"+{self.retriever}" if self.retriever else ""
        return f"{self.tier}:{self.mode}{extra}"

    def steps(self, retrieved: set[str]) -> list[Step]:
        out: list[Step] = []
        if self.retriever and self.retriever not in retrieved:
            out.append(Step(kind="retrieve", target=self.retriever, reason="needs evidence"))
        out.append(
            Step(kind="model", target=self.tier, params={"mode": self.mode}, reason=self.label)
        )
        if self.mode == "pot":
            out.append(Step(kind="tool", target="python", reason="run the generated program"))
        return out


LADDERS: dict[str, list[Rung]] = {
    "fact": [
        Rung("small", "closed"),
        Rung("small", "rag", "wiki"),
        Rung("medium", "rag", "wiki"),
        Rung("large", "rag", "wiki"),
    ],
    "multihop": [
        Rung("small", "rag", "bm25"),
        Rung("medium", "rag", "bm25"),
        Rung("large", "rag", "bm25"),
    ],
    "math": [
        Rung("small", "pot"),
        Rung("medium", "pot"),
        Rung("large", "cot"),
    ],
}


class Policy(Protocol):
    """Picks the start rung. Optional attributes the executor honours:
    ``max_rungs`` (int | None, default None = escalate freely) and ``checks`` (bool, default
    True = self-consistency and verifier after small/medium rungs)."""

    name: str

    def start_rung(self, q: Query, s: Scores) -> int: ...


def make_plan(policy: Policy, q: Query, s: Scores, settings: Settings) -> Plan:
    b, r = settings.budget, settings.router
    common = {
        "max_cost_usd": b.max_cost_usd,
        "max_steps": b.max_steps,
        "max_latency_s": b.max_latency_s,
        "confidence_floor": r.confidence_floor,
        "policy": policy.name,
    }
    if q.modality == "image":
        return Plan(
            steps=[Step(kind="vision", target="vision", reason="image input")],
            rationale="Image input: route to the vision model.",
            **common,
        )
    if s.features.get("arithmetic_only"):
        return Plan(
            steps=[Step(kind="tool", target="calc", reason="pure arithmetic")],
            rationale="Pure arithmetic: the calculator is exact, so no model is needed.",
            **common,
        )
    start = policy.start_rung(q, s)
    rung = LADDERS[s.task][start]
    why = [f"task={s.task} (p={s.features.get('p_' + s.task, 0):.2f})"]
    why.append(f"difficulty={s.difficulty:.2f}")
    if s.risk >= 0.5:
        why.append("high risk: always verify")
    return Plan(
        steps=rung.steps(set()),
        rationale=f"Start at {rung.label} on the {s.task} ladder ({', '.join(why)}).",
        **common,
    )


class RulesPolicy:
    """Hand-written thresholds from configs/default.yaml (tuned on dev only)."""

    name = "rules"

    def __init__(self, settings: Settings) -> None:
        self.r = settings.router

    def start_rung(self, q: Query, s: Scores) -> int:
        ladder = LADDERS[s.task]
        start = 0
        if s.task == "multihop":
            start = 1  # two-hop evidence is hard for a 1.7B model; begin at medium
        if s.difficulty >= self.r.hard_threshold:
            start += 1
        return min(start, len(ladder) - 1)


class FixedRungPolicy:
    """Always start at the same rung index.

    ``FixedRungPolicy(0, "cascade")`` is the FrugalGPT-style cascade: start cheapest, escalate on
    low confidence. With ``max_rungs=1`` it runs exactly one rung (the rung sweep that the eval
    replays every policy from)."""

    def __init__(
        self,
        index: int,
        name: str | None = None,
        *,
        max_rungs: int | None = None,
        checks: bool = True,
    ) -> None:
        self.index = index
        self.name = name or f"rung{index}"
        self.max_rungs = max_rungs
        self.checks = checks

    def start_rung(self, q: Query, s: Scores) -> int:
        return min(self.index, len(LADDERS[s.task]) - 1)


def tier_rung(task: str, tier: str) -> int:
    """Index of the strongest rung that uses ``tier`` on the task's ladder."""
    idx = [i for i, r in enumerate(LADDERS[task]) if r.tier == tier]
    if not idx:
        raise ValueError(f"no {tier} rung on the {task} ladder")
    return idx[-1]


class TierPolicy:
    """Baseline "always <tier>": one call on that tier's strongest rung (with its retriever or
    tool), no self-consistency, no verifier, no escalation."""

    max_rungs = 1
    checks = False

    def __init__(self, tier: str) -> None:
        self.tier = tier
        self.name = f"always-{tier}"

    def start_rung(self, q: Query, s: Scores) -> int:
        return tier_rung(s.task, self.tier)
