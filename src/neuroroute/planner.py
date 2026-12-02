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
    """Always start at the same rung index (used for ablations and oracle label collection)."""

    def __init__(self, index: int, name: str | None = None) -> None:
        self.index = index
        self.name = name or f"rung{index}"

    def start_rung(self, q: Query, s: Scores) -> int:
        return min(self.index, len(LADDERS[s.task]) - 1)
