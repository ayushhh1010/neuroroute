"""HTTP providers: Ollama (local GPU), Groq (chat + Whisper), Gemini, and a scripted stub.

Each provider turns a :class:`Request` into a :class:`Completion` and classifies failures as
retryable (429, 5xx, timeouts, connection errors) or not. Retrying is the client's job.
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from neuroroute.config import ProviderSpec
from neuroroute.llm.base import Completion, ProviderError, Request

log = logging.getLogger(__name__)
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if value:
        try:
            seconds = float(value)
        except ValueError:
            return None
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    return None


def _raise_for(resp: httpx.Response, provider: str) -> None:
    if resp.status_code < 400:
        return
    # The body (quota details, account ids) goes to the server log, not to the client stream.
    log.warning("%s HTTP %s: %s", provider, resp.status_code, resp.text[:500])
    raise ProviderError(
        f"{provider} HTTP {resp.status_code}",
        retryable=resp.status_code in _RETRYABLE_STATUS,
        retry_after_s=_retry_after(resp),
        status=resp.status_code,
    )


async def _send(
    client: httpx.AsyncClient, provider: str, method: str, url: str, **kw: Any
) -> httpx.Response:
    try:
        resp = await client.request(method, url, **kw)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise ProviderError(f"{provider} transport error: {exc!r}", retryable=True) from exc
    _raise_for(resp, provider)
    return resp


def _api_key(spec: ProviderSpec, provider: str) -> str:
    env = spec.api_key_env or ""
    key = os.environ.get(env, "")
    if not key:
        raise ProviderError(f"{provider}: environment variable {env} is not set", retryable=False)
    return key


class OllamaProvider:
    name = "ollama"

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self.client = httpx.AsyncClient(base_url=spec.base_url, timeout=spec.timeout_s)

    async def complete(self, req: Request) -> Completion:
        options: dict[str, Any] = {
            "temperature": req.temperature,
            "num_predict": req.max_tokens,
            "seed": req.seed + req.sample,
        }
        if self.spec.num_ctx:
            options["num_ctx"] = self.spec.num_ctx
        body: dict[str, Any] = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": False,
            "options": options,
        }
        if "think" in req.params:
            body["think"] = req.params["think"]
        if self.spec.keep_alive:
            body["keep_alive"] = self.spec.keep_alive
        t0 = time.perf_counter()
        resp = await _send(self.client, self.name, "POST", "/api/chat", json=body)
        wall = (time.perf_counter() - t0) * 1000
        data = resp.json()
        text = (data.get("message") or {}).get("content", "") or ""
        # Ollama reports nanoseconds. Weight loading (a model swap on a 4 GB GPU) is reported
        # separately so warm latency stays comparable with always-resident API models.
        load_ms = float(data.get("load_duration") or 0) / 1e6
        load_ms = load_ms if load_ms > 250 else 0.0  # ignore the few-ms "already loaded" check
        return Completion(
            text=text.strip(),
            tokens_in=int(data.get("prompt_eval_count") or 0),
            tokens_out=int(data.get("eval_count") or 0),
            latency_ms=max(0.0, wall - load_ms),
            load_ms=load_ms,
            model=req.model,
            provider=self.name,
            finish_reason=data.get("done_reason"),
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class GroqProvider:
    """OpenAI-compatible chat completions on Groq."""

    name = "groq"

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self.client = httpx.AsyncClient(base_url=spec.base_url, timeout=spec.timeout_s)

    async def complete(self, req: Request) -> Completion:
        key = _api_key(self.spec, self.name)
        body: dict[str, Any] = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "temperature": req.temperature,
            "max_completion_tokens": req.max_tokens,
            "seed": req.seed + req.sample,
        }
        body.update(req.params)
        t0 = time.perf_counter()
        resp = await _send(
            self.client,
            self.name,
            "POST",
            "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
        )
        latency = (time.perf_counter() - t0) * 1000
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_ms=latency,
            model=req.model,
            provider=self.name,
            finish_reason=choice.get("finish_reason"),
            rate_limit={
                k: v for k, v in resp.headers.items() if k.lower().startswith("x-ratelimit")
            },
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class GroqAudioProvider:
    """Whisper transcription on Groq. ``Completion.text`` is the transcript."""

    name = "groq_audio"

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self.client = httpx.AsyncClient(base_url=spec.base_url, timeout=spec.timeout_s)

    async def complete(self, req: Request) -> Completion:
        if not req.audio:
            raise ProviderError("groq_audio: request has no audio", retryable=False)
        key = _api_key(self.spec, self.name)
        files = {"file": (req.audio_filename or "audio.wav", req.audio)}
        form = {"model": req.model, "response_format": "verbose_json", "temperature": "0"}
        t0 = time.perf_counter()
        resp = await _send(
            self.client,
            self.name,
            "POST",
            "/audio/transcriptions",
            data=form,
            files=files,
            headers={"Authorization": f"Bearer {key}"},
        )
        latency = (time.perf_counter() - t0) * 1000
        data = resp.json()
        return Completion(
            text=(data.get("text") or "").strip(),
            latency_ms=latency,
            model=req.model,
            provider=self.name,
            finish_reason="stop",
            audio_seconds=float(data.get("duration") or 0.0),
        )

    async def aclose(self) -> None:
        await self.client.aclose()


class GeminiProvider:
    name = "gemini"

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self.client = httpx.AsyncClient(base_url=spec.base_url, timeout=spec.timeout_s)

    async def complete(self, req: Request) -> Completion:
        key = _api_key(self.spec, self.name)
        system = "\n".join(m.content for m in req.messages if m.role == "system")
        contents: list[dict[str, Any]] = []
        for m in req.messages:
            if m.role == "system":
                continue
            role = "model" if m.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m.content}]})
        if req.image and contents:
            contents[-1]["parts"].append(
                {
                    "inline_data": {
                        "mime_type": req.image_mime or "image/png",
                        "data": base64.b64encode(req.image).decode("ascii"),
                    }
                }
            )
        gen: dict[str, Any] = {
            "temperature": req.temperature,
            "maxOutputTokens": req.max_tokens,
            "seed": req.seed + req.sample,
        }
        # Thinking controls differ by model generation (2.x: thinkingBudget, 3.x: thinkingLevel),
        # so they come from the tier's params in configs/default.yaml, not from code.
        gen.update(req.params.get("generationConfig", {}))
        body: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        t0 = time.perf_counter()
        resp = await _send(
            self.client,
            self.name,
            "POST",
            f"/models/{req.model}:generateContent",
            json=body,
            headers={"x-goog-api-key": key},
        )
        latency = (time.perf_counter() - t0) * 1000
        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        return Completion(
            text=text.strip(),
            tokens_in=int(usage.get("promptTokenCount") or 0),
            tokens_out=int(usage.get("candidatesTokenCount") or 0)
            + int(usage.get("thoughtsTokenCount") or 0),
            latency_ms=latency,
            model=req.model,
            provider=self.name,
            finish_reason=cand.get("finishReason"),
        )

    async def aclose(self) -> None:
        await self.client.aclose()


Responder = Callable[[Request], str]


class StubProvider:
    """Deterministic scripted provider for tests: no GPU, no network.

    ``rules`` maps a regex (searched in the last user message) to a reply string or a callable.
    Unmatched requests get ``default``.
    """

    name = "stub"

    def __init__(
        self,
        rules: list[tuple[str, str | Responder]] | None = None,
        default: str = "unknown",
        latency_ms: float = 1.0,
    ) -> None:
        self.rules = [(re.compile(p, re.I | re.S), r) for p, r in (rules or [])]
        self.default = default
        self.latency_ms = latency_ms
        self.calls: list[Request] = []

    async def complete(self, req: Request) -> Completion:
        self.calls.append(req)
        prompt = "\n".join(m.content for m in req.messages)
        reply: str = self.default
        for pattern, response in self.rules:
            if pattern.search(prompt):
                reply = response(req) if callable(response) else response
                break
        return Completion(
            text=reply,
            tokens_in=max(1, len(prompt) // 4),
            tokens_out=max(1, len(reply) // 4),
            latency_ms=self.latency_ms,
            model=req.model,
            provider=self.name,
            finish_reason="stop",
            audio_seconds=1.0 if req.audio else None,
        )

    async def aclose(self) -> None:
        return None


PROVIDERS: dict[str, type] = {
    "ollama": OllamaProvider,
    "groq": GroqProvider,
    "groq_audio": GroqAudioProvider,
    "gemini": GeminiProvider,
}
