"""A deterministic, scriptable fake LLM that plugs in where a real provider would.

Every request is classified by its system prompt (closed, rag, pot, cot, verify, vision, audio,
fixed) and by tier, then answered by a script. A script entry can return text, raise a
``ProviderError`` or any other exception, return a full ``Completion`` (to fake
``finish_reason='length'`` or odd token counts), or sleep first. Every call is logged to the
side-effect sink with the full prompt and the raw reply.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from neuroroute import prompts
from neuroroute.config import Settings
from neuroroute.llm.base import Completion, ProviderError, Request

KINDS = {
    prompts.SHORT_ANSWER: "closed",
    prompts.RAG: "rag",
    prompts.PROGRAM_OF_THOUGHT: "pot",
    prompts.CHAIN_OF_THOUGHT_MATH: "cot",
    prompts.VERIFY: "verify",
    prompts.VISION: "vision",
    prompts.FIXED_PIPELINE: "fixed",
}


@dataclass
class Ctx:
    kind: str
    tier: str
    sample: int
    req: Request
    n: int  # how many calls of this kind+tier came before this one

    @property
    def user(self) -> str:
        return next((m.content for m in reversed(self.req.messages) if m.role == "user"), "")


Reply = str | Completion | BaseException | Callable[[Ctx], Any]


@dataclass
class Sink:
    """Records every side effect the fakes see: model calls, network attempts."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(self, **kw: Any) -> None:
        self.calls.append({"t": time.monotonic(), **kw})

    def count(self, **match: Any) -> int:
        return sum(all(c.get(k) == v for k, v in match.items()) for c in self.calls)


class FakeLLM:
    """``script`` maps (kind, tier) keys to replies; lookups try (kind, tier), (kind, "*"),
    ("*", tier) and ("*", "*"). Unmatched requests get ``default``."""

    name = "fake"

    def __init__(
        self,
        settings: Settings,
        script: dict[tuple[str, str], Reply] | None = None,
        *,
        default: Reply = "unknown",
        delay_s: float = 0.0,
        sink: Sink | None = None,
    ) -> None:
        self.settings = settings
        self.script = script or {}
        self.default = default
        self.delay_s = delay_s
        self.sink = sink or Sink()
        self._n: dict[tuple[str, str], int] = {}
        self.in_flight = 0
        self.max_in_flight = 0

    def classify(self, req: Request) -> tuple[str, str]:
        system = next((m.content for m in req.messages if m.role == "system"), None)
        if req.audio is not None:
            return "audio", "audio"
        kind = KINDS.get(system or "", "other")
        if kind == "verify":
            return kind, "verifier"
        if kind == "vision":
            return kind, "vision"
        for name in ("small", "medium", "large"):
            if self.settings.tier(name).model == req.model:
                return kind, name
        for fb in self.settings.fallbacks.values():
            if fb.model == req.model:
                return kind, "fallback"
        return kind, "?"

    def _lookup(self, kind: str, tier: str) -> Reply:
        for key in ((kind, tier), (kind, "*"), ("*", tier), ("*", "*")):
            if key in self.script:
                return self.script[key]
        return self.default

    async def complete(self, req: Request) -> Completion:
        kind, tier = self.classify(req)
        n = self._n.get((kind, tier), 0)
        self._n[(kind, tier)] = n + 1
        ctx = Ctx(kind, tier, req.sample, req, n)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            reply = self._lookup(kind, tier)
            if callable(reply) and not isinstance(reply, BaseException):
                reply = reply(ctx)
                if asyncio.iscoroutine(reply):
                    reply = await reply
            if isinstance(reply, BaseException):
                self.sink.record(
                    kind=kind,
                    tier=tier,
                    sample=req.sample,
                    model=req.model,
                    prompt=[m.model_dump() for m in req.messages],
                    raised=repr(reply),
                    max_tokens=req.max_tokens,
                )
                raise reply
            if isinstance(reply, Completion):
                comp = reply
            else:
                text = str(reply)
                prompt = "\n".join(m.content for m in req.messages)
                comp = Completion(
                    text=text,
                    tokens_in=max(1, len(prompt) // 4),
                    tokens_out=max(1, len(text) // 4),
                    latency_ms=1.0,
                    model=req.model,
                    provider=self.name,
                    finish_reason="stop",
                    audio_seconds=1.0 if req.audio else None,
                )
            self.sink.record(
                kind=kind,
                tier=tier,
                sample=req.sample,
                model=req.model,
                prompt=[m.model_dump() for m in req.messages],
                reply=comp.text,
                temperature=req.temperature,
                seed=req.seed,
                max_tokens=req.max_tokens,
            )
            return comp
        finally:
            self.in_flight -= 1

    async def aclose(self) -> None:
        return None


def rate_limited(retry_after: float | None = None, status: int = 429) -> ProviderError:
    return ProviderError(
        f"fake HTTP {status}", retryable=True, retry_after_s=retry_after, status=status
    )


def hard_error(status: int = 400) -> ProviderError:
    return ProviderError(f"fake HTTP {status}", retryable=False, status=status)


def by_sample(*replies: Reply) -> Callable[[Ctx], Any]:
    """Reply i for sample i (self-consistency samples 0, 1, 2)."""

    def pick(ctx: Ctx) -> Any:
        r = replies[min(ctx.sample, len(replies) - 1)]
        return r(ctx) if callable(r) and not isinstance(r, BaseException) else r

    return pick


def by_call(*replies: Reply) -> Callable[[Ctx], Any]:
    """Reply i for the i-th call of this kind and tier (retries included)."""

    def pick(ctx: Ctx) -> Any:
        r = replies[min(ctx.n, len(replies) - 1)]
        return r(ctx) if callable(r) and not isinstance(r, BaseException) else r

    return pick
