"""The single entry point for every model call in NeuroRoute.

Responsibilities: resolve a tier name to a provider+model from the active profile, consult the
disk cache, call with bounded concurrency, retry with exponential backoff (honouring
``retry-after``), fall back to a named backup model when a tier is rate-limited for longer than
the backoff cap, and attach the estimated cost of the call.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from typing import Any

from pydantic import BaseModel

from neuroroute.config import Settings, TierSpec
from neuroroute.llm.base import Completion, Message, Provider, ProviderError, Request
from neuroroute.llm.cache import DiskCache, cache_key
from neuroroute.llm.providers import PROVIDERS

log = logging.getLogger(__name__)

_CONCURRENCY = {"ollama": 1, "groq": 4, "groq_audio": 2, "gemini": 4}
# When a response says fewer than this many tokens remain in the current minute, later calls to
# that model wait for the window to reset instead of provoking a burst of 429s.
_TPM_RESERVE = 3000


def parse_reset(value: str | None) -> float:
    """Groq reset headers look like '825ms', '7.66s' or '2m59.56s'. Returns seconds."""
    if not value:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", value):
        total += float(num) * {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    return total


class Call(BaseModel):
    """A completion plus the routing facts the executor and the trace need."""

    completion: Completion
    tier: str
    cost_usd: float
    cost_proxy_usd: float
    fallback_used: bool = False
    attempts: int = 1

    @property
    def text(self) -> str:
        return self.completion.text


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        providers: dict[str, Provider] | None = None,
        cache: DiskCache | None = None,
        *,
        offline: bool = False,
        allow_fallback: bool = True,
    ) -> None:
        self.settings = settings
        self._providers: dict[str, Provider] = dict(providers or {})
        self.cache = cache or DiskCache(settings.path("cache_dir"))
        self._sems: dict[str, asyncio.Semaphore] = {}
        # offline: serve from the cache only; a miss is an error (cached eval replays).
        self.offline = offline
        # The eval disables fallbacks so one result set never mixes two judges or two models.
        self.allow_fallback = allow_fallback
        self._not_before: dict[str, float] = {}
        self.calls_made = 0

    # -- construction helpers -------------------------------------------------------------
    @classmethod
    def with_stub(cls, settings: Settings, stub: Provider) -> LLMClient:
        """Route every provider name to one stub (tests, offline demos)."""
        names = set(settings.providers) | {"stub"}
        return cls(settings, {n: stub for n in names}, DiskCache(settings.path("cache_dir"), False))

    def provider(self, name: str) -> Provider:
        if name not in self._providers:
            if name not in PROVIDERS:
                raise ValueError(f"unknown provider {name!r}")
            self._providers[name] = PROVIDERS[name](self.settings.providers[name])
        return self._providers[name]

    def _sem(self, name: str) -> asyncio.Semaphore:
        if name not in self._sems:
            self._sems[name] = asyncio.Semaphore(_CONCURRENCY.get(name, 8))
        return self._sems[name]

    async def aclose(self) -> None:
        for p in {id(p): p for p in self._providers.values()}.values():
            await p.aclose()

    # -- pricing ----------------------------------------------------------------------------
    def cost(self, comp: Completion, view: str = "headline") -> float:
        price = self.settings.price(comp.model, view)
        if comp.audio_seconds is not None and price.per_hour is not None:
            return price.per_hour * comp.audio_seconds / 3600.0
        return (price.in_ * comp.tokens_in + price.out * comp.tokens_out) / 1_000_000

    # -- calls ------------------------------------------------------------------------------
    async def complete(
        self,
        tier: str,
        messages: list[Message] | list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        sample: int = 0,
        image: bytes | None = None,
        image_mime: str | None = None,
        audio: bytes | None = None,
        audio_filename: str | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> Call:
        spec = self.settings.tier(tier)
        msgs = [m if isinstance(m, Message) else Message(**m) for m in messages]
        req = Request(
            model=spec.model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens or self.settings.generation.answer_max_tokens,
            seed=self.settings.seed,
            sample=sample,
            params={**spec.params, **(extra_params or {})},
            image=image,
            image_mime=image_mime,
            audio=audio,
            audio_filename=audio_filename,
        )
        try:
            comp, attempts = await self._call_with_retry(spec, req)
            fallback_used = False
        except ProviderError as exc:
            fb = self.settings.fallbacks.get(spec.fallback or "")
            if fb is None or not self.allow_fallback:
                raise
            log.warning("tier %s failed (%s); falling back to %s", tier, exc, fb.model)
            fb_req = req.model_copy(update={"model": fb.model, "params": dict(fb.params)})
            comp, attempts = await self._call_with_retry(fb, fb_req)
            fallback_used = True
        return Call(
            completion=comp,
            tier=tier,
            cost_usd=self.cost(comp, "headline"),
            cost_proxy_usd=self.cost(comp, "proxy"),
            fallback_used=fallback_used,
            attempts=attempts,
        )

    def _pace(self, model: str, comp: Completion) -> None:
        remaining = comp.rate_limit.get("x-ratelimit-remaining-tokens")
        if remaining is None:
            return
        try:
            left = float(remaining)
        except ValueError:
            return
        if left < _TPM_RESERVE:
            reset = parse_reset(comp.rate_limit.get("x-ratelimit-reset-tokens"))
            self._not_before[model] = time.monotonic() + reset + 0.25

    async def _call_with_retry(self, spec: TierSpec, req: Request) -> tuple[Completion, int]:
        key = cache_key(spec.provider, req)
        cached = self.cache.get(key)
        if cached is not None:
            return cached, 0
        if self.offline:
            raise ProviderError(
                f"cache miss for {spec.model} in offline mode", retryable=False, status=None
            )

        provider = self.provider(spec.provider)
        retry = self.settings.retry
        last: ProviderError | None = None
        grown = False
        for attempt in range(1, retry.max_attempts + 1):
            try:
                async with self._sem(spec.provider):
                    wait = self._not_before.get(req.model, 0.0) - time.monotonic()
                    if wait > 0:
                        await asyncio.sleep(wait)
                    comp = await provider.complete(req)
                    self.calls_made += 1
                    self._pace(req.model, comp)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as bad:
                # A 200 whose body is not the expected JSON (an HTML error page, a list, nulls).
                exc = ProviderError(
                    f"{spec.provider} returned a malformed response: {bad!r}"[:300], retryable=True
                )
                last = exc
                delay = min(retry.max_delay_s, retry.base_delay_s * 2 ** (attempt - 1))
                await asyncio.sleep(delay)
                continue
            except ProviderError as exc:
                last = exc
                if not exc.retryable:
                    raise
                delay = exc.retry_after_s or min(
                    retry.max_delay_s, retry.base_delay_s * 2 ** (attempt - 1)
                )
                if delay > retry.max_delay_s:
                    # e.g. a daily quota: waiting will not help within this run.
                    raise
                delay += random.uniform(0, 0.25 * delay)
                log.info("%s retry %d in %.1fs: %s", spec.provider, attempt, delay, exc)
                await asyncio.sleep(delay)
                continue

            if not comp.text and comp.finish_reason == "length" and not grown:
                # Reasoning models can spend the whole budget thinking. Give them one larger try.
                grown = True
                req = req.model_copy(update={"max_tokens": req.max_tokens * 2})
                continue
            if comp.text:
                self.cache.put(key, comp)
            return comp, attempt
        if last is None:  # every attempt returned no text (token budget spent on reasoning)
            raise ProviderError(f"{spec.model} returned no text", retryable=False)
        raise last
