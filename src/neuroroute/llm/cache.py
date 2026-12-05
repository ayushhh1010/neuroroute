"""Content-addressed disk cache for model calls.

Key = SHA-256 over provider, model and every request field that changes the output (messages,
temperature, max tokens, seed, sample index, provider params, media bytes). A full eval rerun
therefore costs no API quota and reproduces the same numbers.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import orjson

from neuroroute.llm.base import Completion, Request


def cache_key(provider: str, req: Request) -> str:
    payload = {
        "provider": provider,
        "model": req.model,
        "messages": [m.model_dump() for m in req.messages],
        "temperature": round(req.temperature, 4),
        "max_tokens": req.max_tokens,
        "seed": req.seed,
        "sample": req.sample,
        "params": req.params,
        "image": hashlib.sha256(req.image).hexdigest() if req.image else None,
        "audio": hashlib.sha256(req.audio).hexdigest() if req.audio else None,
    }
    blob = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(blob).hexdigest()


class DiskCache:
    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = root
        self.enabled = enabled and os.environ.get("NEUROROUTE_NO_CACHE", "") != "1"
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        if not self.enabled:
            return None
        path = self._path(key)
        try:
            data = orjson.loads(path.read_bytes())
        except FileNotFoundError:
            self.misses += 1
            return None
        except orjson.JSONDecodeError:
            # A torn write from a crashed run: treat as a miss and let it be rewritten.
            self.misses += 1
            return None
        try:
            comp = Completion(**data)
        except (TypeError, ValueError):  # an entry from another version: treat as a miss
            self.misses += 1
            return None
        self.hits += 1
        comp.cache_hit = True
        return comp

    def put(self, key: str, comp: Completion) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = comp.model_dump(exclude={"cache_hit", "rate_limit"})
        # Atomic write so a crash mid-run never leaves a half-written entry behind.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(orjson.dumps(data))
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
