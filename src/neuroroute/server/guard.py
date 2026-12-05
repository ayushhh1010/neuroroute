"""Guard rails for the public demo: a per-client rate limiter and a global daily query cap.

Both are in-memory. That is deliberate: the hosted demo is a single free instance, and losing
the counters on a restart only ever makes the limits looser for one day, never stricter.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


@dataclass
class Decision:
    allowed: bool
    reason: str = ""
    retry_after_s: float = 0.0


@dataclass
class RateLimiter:
    """Sliding-window limits per client key: at most ``per_minute`` in any 60 s and
    ``per_day`` per UTC day."""

    per_minute: int
    per_day: int
    clock: Callable[[], float] = time.monotonic
    _recent: dict[str, deque[float]] = field(default_factory=dict)
    _daily: dict[str, int] = field(default_factory=dict)
    _day: str = field(default_factory=_today)
    _swept: float = float("-inf")

    def check(self, key: str) -> Decision:
        today = _today()
        if today != self._day:
            self._day, self._daily = today, {}
        if self._daily.get(key, 0) >= self.per_day:
            return Decision(False, "daily limit for your address reached; try tomorrow", 3600.0)
        now = self.clock()
        q = self._recent.setdefault(key, deque())
        while q and now - q[0] >= 60.0:
            q.popleft()
        if len(q) >= self.per_minute:
            return Decision(False, "too many requests; slow down", 60.0 - (now - q[0]))
        q.append(now)
        self._daily[key] = self._daily.get(key, 0) + 1
        if len(self._recent) > 10_000 and now - self._swept >= 1.0:
            # Bound memory under a flood of distinct addresses: forget keys idle for 60 s (a
            # deque that is never checked again is never emptied, so test the last timestamp).
            self._swept = now
            for k in [k for k, v in self._recent.items() if not v or now - v[-1] >= 60.0]:
                del self._recent[k]
        return Decision(True)


@dataclass
class DailyQuota:
    """Global cap on live queries per UTC day, across all clients."""

    limit: int
    used: int = 0
    _day: str = field(default_factory=_today)

    def take(self) -> Decision:
        today = _today()
        if today != self._day:
            self._day, self.used = today, 0
        if self.used >= self.limit:
            return Decision(
                False, "the demo's daily live-query budget is used up; recorded runs still work"
            )
        self.used += 1
        return Decision(True)

    @property
    def remaining(self) -> int:
        if _today() != self._day:
            return self.limit
        return max(0, self.limit - self.used)
