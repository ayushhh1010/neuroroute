"""Fault injection at the HTTP layer: the real provider and Wikipedia classes, but their
``httpx.AsyncClient`` is swapped for one backed by ``httpx.MockTransport``.

This exercises the code the fake LLM skips: status handling, ``retry-after`` parsing, JSON
parsing of provider bodies and transport errors.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

Handler = Callable[[httpx.Request], httpx.Response]


def mock_client(
    handler: Handler,
    *,
    base_url: str = "",
    timeout: float = 5.0,
    log: list[httpx.Request] | None = None,
) -> httpx.AsyncClient:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(request)
        return handler(request)

    return httpx.AsyncClient(
        transport=httpx.MockTransport(wrapped), base_url=base_url, timeout=timeout
    )


def install(provider: Any, handler: Handler, log: list[httpx.Request] | None = None) -> None:
    """Swap a real provider's (or WikiRetriever's) client for a mocked one."""
    old = provider.client
    provider.client = mock_client(handler, base_url=str(old.base_url), log=log)


def groq_ok(
    text: str = "Canberra", finish: str = "stop", headers: dict | None = None
) -> httpx.Response:
    body = {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }
    return httpx.Response(200, json=body, headers=headers or {})


def gemini_ok(text: str = "Canberra") -> httpx.Response:
    body = {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3},
    }
    return httpx.Response(200, json=body)


def raw(status: int, body: str | bytes, headers: dict | None = None) -> httpx.Response:
    content = body.encode() if isinstance(body, str) else body
    return httpx.Response(status, content=content, headers=headers or {})


def wiki_ok(pages: list[tuple[str, str]]) -> httpx.Response:
    body = {
        "query": {
            "pages": [{"title": t, "extract": e, "index": i} for i, (t, e) in enumerate(pages)]
        }
    }
    return httpx.Response(200, content=json.dumps(body).encode())


def sequence(*responses: httpx.Response | BaseException) -> Handler:
    """Return responses in order (the last one repeats). An exception is raised instead."""
    state = {"i": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        r = responses[min(state["i"], len(responses) - 1)]
        state["i"] += 1
        if isinstance(r, BaseException):
            raise r
        return r

    return handler
