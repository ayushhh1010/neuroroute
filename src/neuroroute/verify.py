"""Confidence estimation: self-consistency first, a separate verifier model only when needed.

``decide`` returns what the executor should do with a candidate answer:
  * unanimous self-consistency on a low-risk query -> accept without a paid verifier call,
  * total disagreement -> escalate without a verifier call,
  * anything in between (or a high-risk query) -> ask the verifier and blend the two signals.
"""

from __future__ import annotations

from dataclasses import dataclass

from neuroroute import prompts
from neuroroute.answers import parse_probability
from neuroroute.config import Settings
from neuroroute.llm.base import ProviderError
from neuroroute.llm.client import Call, LLMClient


@dataclass
class VerifyDecision:
    call_verifier: bool
    reason: str


def decide(sc: float | None, risk: float, settings: Settings) -> VerifyDecision:
    r = settings.router
    if risk >= 0.5:
        return VerifyDecision(True, "high-risk query")
    if sc is None:
        return VerifyDecision(True, "no self-consistency signal")
    if sc >= r.sc_skip_verifier_above:
        return VerifyDecision(False, f"samples unanimous (sc={sc:.2f})")
    if sc <= r.sc_force_escalate_below:
        return VerifyDecision(False, f"samples disagree (sc={sc:.2f})")
    return VerifyDecision(True, f"samples split (sc={sc:.2f})")


def combine(sc: float | None, verifier: float | None, settings: Settings) -> float:
    w = settings.router.confidence_weights
    if verifier is None:
        return sc if sc is not None else 0.0
    if sc is None:
        return verifier
    total = w["verifier"] + w["self_consistency"]
    return (w["verifier"] * verifier + w["self_consistency"] * sc) / total


async def verifier_score(
    llm: LLMClient, question: str, answer: str, passages: list[str] | None
) -> tuple[float | None, Call | None, str | None]:
    """(probability, call, error). A failed verifier never fails the query."""
    if not answer.strip():
        return 0.0, None, None
    try:
        call = await llm.complete(
            "verifier",
            prompts.verify(question, answer, passages),
            max_tokens=llm.settings.generation.verifier_max_tokens,
        )
    except ProviderError as exc:
        return None, None, str(exc)
    return parse_probability(call.text), call, None
