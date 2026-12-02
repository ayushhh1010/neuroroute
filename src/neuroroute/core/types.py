"""Typed objects every module talks through.

The pipeline is: Query -> Scores (estimator) -> Plan (planner) -> StepResult* (executor),
and every StepResult is also written as one trace line.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Slice = Literal["easy", "multihop", "math", "live"]
Modality = Literal["text", "image", "audio"]
StepKind = Literal["transcribe", "vision", "retrieve", "tool", "model", "verify", "stop"]


class Query(BaseModel):
    id: str
    text: str
    slice: Slice = "live"
    context: list[str] | None = None  # source paragraphs, if the dataset ships them
    gold: list[str] | None = None  # accepted answers (aliases), for scoring only
    image: bytes | None = Field(default=None, repr=False)
    image_mime: str | None = None
    audio: bytes | None = Field(default=None, repr=False)
    audio_filename: str | None = None

    @property
    def modality(self) -> Modality:
        if self.image is not None:
            return "image"
        if self.audio is not None:
            return "audio"
        return "text"


class Scores(BaseModel):
    """Estimator output. All probabilities are in [0, 1]."""

    difficulty: float
    needs_retrieval: float
    needs_tool: float
    risk: float
    modality: Modality = "text"
    task: Literal["fact", "multihop", "math"] = "fact"
    features: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0


class Step(BaseModel):
    kind: StepKind
    target: str  # tier name, retriever name or tool name
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""  # human-readable why, shown in the UI trace


class Plan(BaseModel):
    steps: list[Step]
    max_cost_usd: float
    max_steps: int
    max_latency_s: float
    confidence_floor: float
    policy: str = "rules"
    rationale: str = ""


class StepResult(BaseModel):
    index: int
    step: Step
    output: str = ""
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_proxy_usd: float = 0.0
    confidence: float | None = None
    cache_hit: bool = False
    model: str | None = None
    provider: str | None = None
    error: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    """Final outcome of one query under one policy."""

    query_id: str
    policy: str
    answer: str
    confidence: float | None
    steps: list[StepResult]
    scores: Scores | None = None
    plan: Plan | None = None
    stop_reason: str = ""
    latency_ms: float = 0.0  # warm latency = wall time minus local model-load time
    compute_ms: float = 0.0  # sum of recorded step latencies (warm); used for cached replays
    wall_ms: float = 0.0
    load_ms: float = 0.0
    cost_usd: float = 0.0
    cost_proxy_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    large_calls: int = 0
    route: str = ""  # compact signature, e.g. "retrieve>medium>verify"

    @classmethod
    def from_steps(
        cls,
        *,
        query_id: str,
        policy: str,
        answer: str,
        confidence: float | None,
        steps: list[StepResult],
        stop_reason: str,
        wall_ms: float,
        scores: Scores | None = None,
        plan: Plan | None = None,
    ) -> RunResult:
        route_parts = []
        for s in steps:
            if s.step.kind == "stop":
                continue
            if s.step.kind == "model":
                route_parts.append(f"{s.step.target}:{s.step.params.get('mode', '')}".rstrip(":"))
            elif s.step.kind in ("retrieve", "tool", "verify"):
                route_parts.append(s.step.target)
            else:
                route_parts.append(s.step.kind)
        load_ms = sum(float(s.detail.get("load_ms", 0.0)) for s in steps)
        return cls(
            query_id=query_id,
            policy=policy,
            answer=answer,
            confidence=confidence,
            steps=steps,
            scores=scores,
            plan=plan,
            stop_reason=stop_reason,
            latency_ms=max(0.0, wall_ms - load_ms),
            compute_ms=sum(s.latency_ms for s in steps),
            wall_ms=wall_ms,
            load_ms=load_ms,
            cost_usd=sum(s.cost_usd for s in steps),
            cost_proxy_usd=sum(s.cost_proxy_usd for s in steps),
            tokens_in=sum(s.tokens_in for s in steps),
            tokens_out=sum(s.tokens_out for s in steps),
            large_calls=sum(
                1 for s in steps if s.step.kind == "model" and s.step.target == "large"
            ),
            route=">".join(route_parts),
        )
