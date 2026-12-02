"""Live Wikipedia retrieval for open factual questions (no API key needed).

One MediaWiki API call: full-text search, then the plain-text intro of the top pages. Results
are cached on disk by query, so eval reruns are reproducible and make no network calls.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import httpx
import orjson

from neuroroute.retrieve.bm25 import Passage

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "NeuroRoute/0.1 (adaptive-inference research prototype)"


class WikiRetriever:
    def __init__(self, cache_dir: Path, timeout_s: float = 10.0) -> None:
        self.cache_dir = cache_dir
        self.client = httpx.AsyncClient(timeout=timeout_s, headers={"User-Agent": USER_AGENT})

    def _cache_path(self, query: str, k: int) -> Path:
        key = hashlib.sha256(f"{k}|{query}".encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"

    async def search(self, query: str, k: int = 3) -> tuple[list[Passage], bool]:
        """Return (passages, cache_hit)."""
        path = self._cache_path(query, k)
        if path.exists():
            data = orjson.loads(path.read_bytes())
            return [Passage(**p) for p in data], True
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
        for attempt in range(3):
            try:
                resp = await self.client.get(API, params=params)
                resp.raise_for_status()
                break
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                last_exc = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"wikipedia search failed: {last_exc!r}")
        pages = (resp.json().get("query") or {}).get("pages") or []
        pages = sorted(pages, key=lambda p: p.get("index", 99))
        passages = [
            Passage(title=p["title"], text=(p.get("extract") or "").strip(), score=float(k - i))
            for i, p in enumerate(pages)
            if (p.get("extract") or "").strip()
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(orjson.dumps([p.__dict__ for p in passages]))
        return passages, False

    async def aclose(self) -> None:
        await self.client.aclose()
