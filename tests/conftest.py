from __future__ import annotations

from collections.abc import Callable

import pytest

from neuroroute.config import Settings, load_settings
from neuroroute.engine import Engine
from neuroroute.estimator import Estimator
from neuroroute.llm.base import Request
from neuroroute.llm.client import LLMClient
from neuroroute.llm.providers import StubProvider
from neuroroute.planner import RulesPolicy
from neuroroute.retrieve.bm25 import BM25Index, Passage


class FakeWiki:
    def __init__(self, passages: list[Passage] | None = None) -> None:
        self.passages = passages or [
            Passage("Canberra", "Canberra is the capital of Australia.", 1.0)
        ]
        self.calls = 0

    async def search(self, query: str, k: int = 3) -> tuple[list[Passage], bool, float]:
        self.calls += 1
        return self.passages[:k], False, 0.0

    async def aclose(self) -> None:
        return None


Script = Callable[[Request], str]


def system_of(req: Request) -> str:
    return next((m.content for m in req.messages if m.role == "system"), "")


def tier_of(req: Request, settings: Settings) -> str:
    for name, spec in settings.tiers().items():
        if spec.model == req.model and name not in ("verifier", "vision", "audio"):
            return name
    for name in ("verifier", "vision", "audio"):
        if settings.tier(name).model == req.model:
            return name
    return "?"


@pytest.fixture
def settings() -> Settings:
    s = load_settings()
    # Distinct model ids per tier so a stub can tell tiers apart (hosted reuses gpt-oss-20b).
    s.profile = "local"
    return s


@pytest.fixture
def make_engine(settings: Settings):
    def _make(script: Script, *, wiki: FakeWiki | None = None, policy=None):
        stub = StubProvider(rules=[(r"^", script)])  # "^" also matches empty prompts
        llm = LLMClient.with_stub(settings, stub)
        bm25 = BM25Index(
            ["Alpha Band", "Beta Person", "Gamma City"],
            [
                "Alpha Band was formed by Beta Person in 1990.",
                "Beta Person was born in Gamma City.",
                "Gamma City is a city in Delta Country.",
            ],
        )
        estimator = Estimator.from_dir(settings.path("models_dir"))
        engine = Engine(
            settings,
            llm,
            estimator,
            policy or RulesPolicy(settings),
            bm25=bm25,
            wiki=wiki or FakeWiki(),
        )
        return engine, stub

    return _make
