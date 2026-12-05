"""HTTP API for the NeuroRoute demo.

  GET  /api/health    profile, tier models, remaining daily live queries
  GET  /api/presets   example questions for the UI
  POST /api/ask       multipart form (text, optional image or audio file); the response is a
                      server-sent event stream of executor events, ending with ``final``
                      (or ``error``)

If ``web/dist`` exists (the built React app) it is served at ``/``, so one container hosts both.

Guard rails for a public instance: per-client rate limit, a global daily cap on live queries,
a concurrency cap, and input size limits (all in ``configs/default.yaml`` under ``server``).

Environment:
  NEUROROUTE_PROFILE       "hosted" on a GPU-less host (API-only tiers)
  NEUROROUTE_POLICY        "tuned" (default), "tuned-budget" or "rules"
  NEUROROUTE_CORS_ORIGINS  comma-separated allowed origins (default "*": no cookies are used)
  NEUROROUTE_TRUST_PROXY   "1" behind a reverse proxy: rate-limit by the first X-Forwarded-For
                           (only safe where the proxy overwrites that header)
  NEUROROUTE_CLIENT_IP_HEADER  header set by the platform edge that holds the client IP, e.g.
                           "cf-connecting-ip" on Render; takes precedence over the two above
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException

from neuroroute import __version__
from neuroroute.config import ROOT, Settings, load_settings
from neuroroute.core.types import Query
from neuroroute.engine import Engine
from neuroroute.estimator import Estimator
from neuroroute.llm.client import LLMClient
from neuroroute.planner import Policy, RulesPolicy, TunedPolicy
from neuroroute.server.guard import DailyQuota, RateLimiter

log = logging.getLogger(__name__)

IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".mp4", ".mpeg", ".mpga"}


def server_policy(settings: Settings) -> Policy:
    """NEUROROUTE_POLICY: "tuned" (default), "tuned-budget" or "rules"."""
    name = os.environ.get("NEUROROUTE_POLICY", "tuned")
    return RulesPolicy(settings) if name == "rules" else TunedPolicy(name)


def interactive_settings(settings: Settings) -> Settings:
    """A copy with the server's shorter retries and timeouts (``server:`` in the config)."""
    srv = settings.server
    s = settings.model_copy(deep=True)
    s.retry.max_attempts = min(s.retry.max_attempts, srv.max_retry_attempts)
    s.retry.max_delay_s = min(s.retry.max_delay_s, srv.max_retry_wait_s)
    for spec in s.providers.values():
        spec.timeout_s = min(spec.timeout_s, srv.provider_timeout_s)
    return s


def default_engine(settings: Settings) -> Engine:
    settings = interactive_settings(settings)
    return Engine(
        settings,
        LLMClient(settings, allow_fallback=True),
        Estimator.from_dir(settings.path("models_dir")),
        server_policy(settings),
    )


def _sse(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n".encode()


def create_app(
    settings: Settings | None = None,
    engine_factory: Callable[[Settings], Engine] = default_engine,
    *,
    warmup: bool = True,
    static_dir: Path | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    srv = settings.server
    limiter = RateLimiter(srv.rate_per_minute, srv.rate_per_day)
    quota = DailyQuota(srv.daily_queries)
    slots = asyncio.Semaphore(srv.max_concurrency)
    trust_proxy = os.environ.get("NEUROROUTE_TRUST_PROXY") == "1"
    ip_header = os.environ.get("NEUROROUTE_CLIENT_IP_HEADER", "").strip().lower()
    state: dict[str, Engine] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine = engine_factory(settings)
        if warmup:
            await engine.warmup()
        state["engine"] = engine
        try:
            yield
        finally:
            await engine.aclose()

    app = FastAPI(title="NeuroRoute", version=__version__, lifespan=lifespan)
    origins = [o.strip() for o in os.environ.get("NEUROROUTE_CORS_ORIGINS", "*").split(",")]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    def client_key(request: Request) -> str:
        if ip_header:
            # A header the platform's edge sets itself (e.g. cf-connecting-ip on Render), so a
            # caller cannot choose it. Preferred over X-Forwarded-For, which some edges append to.
            value = request.headers.get(ip_header, "").strip()
            if value:
                return value
        if trust_proxy:
            fwd = request.headers.get("x-forwarded-for", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "profile": settings.profile,
            "tiers": {k: v.model for k, v in settings.tiers().items()},
            "daily_queries_remaining": quota.remaining,
            "ready": "engine" in state,
        }
        if ip_header:
            # Whether the edge set the client-IP header on this request (never the IP itself):
            # without it, every visitor falls back to the proxy's address and shares one limit.
            out["client_ip_header"] = {
                "name": ip_header,
                "present": bool(request.headers.get(ip_header, "").strip()),
            }
        return out

    @app.get("/api/presets")
    async def presets() -> list[dict[str, Any]]:
        path = ROOT / "configs" / "presets.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/ask")
    async def ask(
        request: Request,
        text: Annotated[str, Form()] = "",
        image: Annotated[UploadFile | None, File()] = None,
        audio: Annotated[UploadFile | None, File()] = None,
    ) -> StreamingResponse:
        text = text.strip()
        if len(text) > srv.max_text_chars:
            raise HTTPException(413, f"question longer than {srv.max_text_chars} characters")
        if image is not None and audio is not None:
            raise HTTPException(400, "send an image or an audio clip, not both")
        q = Query(id=f"live-{uuid.uuid4().hex[:10]}", text=text)
        if image is not None:
            if image.content_type not in IMAGE_TYPES:
                raise HTTPException(415, f"unsupported image type {image.content_type!r}")
            q.image = await _read_limited(image, srv.max_image_mb)
            q.image_mime = image.content_type
        if audio is not None:
            if Path(audio.filename or "").suffix.lower() not in AUDIO_SUFFIXES:
                raise HTTPException(415, "unsupported audio file type")
            q.audio = await _read_limited(audio, srv.max_audio_mb)
            q.audio_filename = Path(audio.filename or "audio.wav").name
        if not text and q.image is None and q.audio is None:
            raise HTTPException(400, "empty question")

        if quota.remaining == 0:  # refuse before charging the caller's own rate limit
            raise HTTPException(429, quota.take().reason)
        decision = limiter.check(client_key(request))
        if not decision.allowed:
            raise HTTPException(
                429, decision.reason, headers={"Retry-After": str(int(decision.retry_after_s) + 1)}
            )
        if "engine" not in state:
            raise HTTPException(503, "engine is starting; retry in a few seconds")
        try:
            await asyncio.wait_for(slots.acquire(), timeout=15)
        except TimeoutError as exc:
            raise HTTPException(503, "busy; retry shortly", headers={"Retry-After": "10"}) from exc
        allowed = quota.take()
        if not allowed.allowed:
            slots.release()
            raise HTTPException(429, allowed.reason)

        engine = state["engine"]
        released = False

        def release() -> None:
            # Idempotent: runs from the generator's finally *and* as a background task, so a
            # client that disconnects before the stream starts cannot leak a slot.
            nonlocal released
            if not released:
                released = True
                slots.release()

        async def events() -> AsyncIterator[bytes]:
            try:
                async for ev in engine.stream(q):
                    yield _sse(ev)
            except Exception as exc:  # report, never leak a traceback to the client
                log.exception("query %s failed", q.id)
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: query failed"})
            finally:
                release()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(release),
        )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self' https:; img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "invalid request"}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def starlette_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": exc.detail}, status_code=exc.status_code, headers=exc.headers or {}
        )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": exc.detail}, status_code=exc.status_code, headers=exc.headers or {}
        )

    web = static_dir or ROOT / "web" / "dist"
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


async def _read_limited(upload: UploadFile, max_mb: float) -> bytes:
    limit = int(max_mb * 1024 * 1024)
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file larger than {max_mb:g} MB")
    return data


def main() -> None:
    import uvicorn

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(create_app(), host=os.environ.get("HOST", "0.0.0.0"), port=port)


if __name__ == "__main__":
    main()
