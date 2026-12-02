"""Provider-neutral request/response types and errors for model calls."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    role: Role
    content: str


class Request(BaseModel):
    """One model call. Everything that changes the output is part of the cache key."""

    model: str
    messages: list[Message]
    temperature: float = 0.0
    max_tokens: int = 256
    seed: int = 42
    sample: int = 0  # index of a self-consistency sample; distinct samples get distinct keys
    params: dict[str, Any] = Field(default_factory=dict)
    image: bytes | None = Field(default=None, repr=False)
    image_mime: str | None = None
    audio: bytes | None = Field(default=None, repr=False)
    audio_filename: str | None = None


class Completion(BaseModel):
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0  # warm latency: wall time minus any model-load time
    load_ms: float = 0.0  # time the local server spent loading weights into VRAM
    model: str
    provider: str
    finish_reason: str | None = None
    cache_hit: bool = False
    audio_seconds: float | None = None  # transcription only, for per-hour pricing
    rate_limit: dict[str, str] = Field(default_factory=dict)


class ProviderError(Exception):
    """A call failed. ``retryable`` tells the client whether backing off can help."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.status = status


class Provider(Protocol):
    name: str

    async def complete(self, req: Request) -> Completion: ...

    async def aclose(self) -> None: ...
