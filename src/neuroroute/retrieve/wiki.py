"""Live Wikipedia retrieval for open factual questions (no API key needed).

One MediaWiki API call: full-text search, then the plain-text intro of the top pages. Results
are cached on disk by query, so eval reruns are reproducible and make no network calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from pathlib import Path

import httpx
import orjson

from neuroroute.retrieve.bm25 import Passage

API = "https://en.wikipedia.org/w/api.php"
# Wikimedia User-Agent policy: client name/version, contact info, then the HTTP library.
USER_AGENT = f"NeuroRoute/0.1 (https://github.com/ayushhh1010/neuroroute) httpx/{httpx.__version__}"


MAX_RETRY_WAIT_S = 5.0  # the global lock is held while waiting


def _wait(retry_after: str | None, attempt: int) -> float:
    try:
        value = float(retry_after) if retry_after else 1.5 * (attempt + 1)
    except ValueError:
        value = 1.5 * (attempt + 1)
    if value != value or value < 0:  # NaN or negative
        value = 1.5 * (attempt + 1)
    return min(value, MAX_RETRY_WAIT_S)


class WikiRetriever:
    def __init__(self, cache_dir: Path, timeout_s: float = 10.0) -> None:
        self.cache_dir = cache_dir
        self.client = httpx.AsyncClient(
            timeout=timeout_s, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        )
        # Wikimedia robot policy: unauthenticated Action API clients keep concurrency at 1.
        self._lock = asyncio.Lock()

    def _cache_path(self, query: str, k: int) -> Path:
        key = hashlib.sha256(f"{k}|{query}".encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"

    async def search(self, query: str, k: int = 3) -> tuple[list[Passage], bool, float]:
        """Return (passages, cache_hit, fetch_ms). On a cache hit, fetch_ms is the latency that
        was measured when the page was first fetched (0.0 for entries cached before that was
        recorded)."""
        path = self._cache_path(query, k)
        data = None
        if path.exists():
            try:
                data = orjson.loads(path.read_bytes())
            except orjson.JSONDecodeError:  # torn or corrupt entry: fetch again
                data = None
        if data is not None:
            if isinstance(data, list):  # older entries: passages only
                return [Passage(**p) for p in data], True, 0.0
            return [Passage(**p) for p in data["passages"]], True, float(data["fetch_ms"])
        t0 = time.perf_counter()
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": str(k),
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": str(k),
            "redirects": "1",
        }
        last_exc: Exception | None = None
        async with self._lock:
            for attempt in range(3):
                try:
                    resp = await self.client.get(API, params=params)
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_exc = RuntimeError(f"HTTP {resp.status_code}")
                    await asyncio.sleep(_wait(resp.headers.get("retry-after"), attempt))
                    continue
                if resp.status_code >= 400:  # e.g. 403 robot policy: retrying will not help
                    raise RuntimeError(
                        f"wikipedia search failed: HTTP {resp.status_code}: {resp.text[:160]}"
                    )
                break
            else:
                raise RuntimeError(f"wikipedia search failed: {last_exc!r}")
        pages = (resp.json().get("query") or {}).get("pages") or []
        pages = sorted(pages, key=lambda p: p.get("index", 99))
        passages = [
            Passage(title=p["title"], text=(p.get("extract") or "").strip(), score=float(k - i))
            for i, p in enumerate(pages)
            if (p.get("extract") or "").strip()
        ]
        fetch_ms = (time.perf_counter() - t0) * 1000
        if passages:  # an empty result may be transient; do not pin it forever
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(
                orjson.dumps({"passages": [p.__dict__ for p in passages], "fetch_ms": fetch_ms})
            )
            tmp.replace(path)
        return passages, False, fetch_ms

    async def aclose(self) -> None:
        await self.client.aclose()
