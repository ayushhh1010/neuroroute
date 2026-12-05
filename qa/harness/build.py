"""Builders: hosted-profile settings pointed at temp dirs, an engine on the fake LLM, and the
real FastAPI app wired to that engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neuroroute.config import Settings, load_settings
from neuroroute.engine import Engine
from neuroroute.estimator import Estimator
from neuroroute.llm.cache import DiskCache
from neuroroute.llm.client import LLMClient
from neuroroute.planner import Policy, RulesPolicy, TunedPolicy
from neuroroute.retrieve.bm25 import BM25Index, Passage
from neuroroute.server.app import create_app, interactive_settings

from .fake_llm import FakeLLM, Sink


class FakeWiki:
    def __init__(self, passages: list[Passage] | None = None, *, fail: BaseException | None = None):
        self.passages = (
            passages
            if passages is not None
            else [Passage("Canberra", "Canberra is the capital city of Australia.", 3.0)]
        )
        self.fail = fail
        self.queries: list[str] = []

    async def search(self, query: str, k: int = 3):
        self.queries.append(query)
        if self.fail:
            raise self.fail
        return self.passages[:k], False, 12.0

    async def aclose(self) -> None:
        return None


def tiny_bm25() -> BM25Index:
    return BM25Index(
        ["Alpha Band", "Beta Person", "Gamma City"],
        [
            "Alpha Band was formed by Beta Person in 1990.",
            "Beta Person was born in Gamma City.",
            "Gamma City is a city in Delta Country.",
        ],
    )


def hosted_settings(tmp: Path, *, interactive: bool = True) -> Settings:
    s = load_settings(profile="hosted")
    s.paths.cache_dir = str(tmp / "cache" / "llm")
    return interactive_settings(s) if interactive else s


def make_policy(settings: Settings, name: str = "tuned") -> Policy:
    return RulesPolicy(settings) if name == "rules" else TunedPolicy(name)


def make_engine(
    settings: Settings,
    script: dict | None = None,
    *,
    policy: str | Policy = "tuned",
    wiki: Any = None,
    cache: bool = False,
    sink: Sink | None = None,
    allow_fallback: bool = True,
    **fake_kw: Any,
) -> tuple[Engine, FakeLLM]:
    fake = FakeLLM(settings, script, sink=sink, **fake_kw)
    names = set(settings.providers) | {"fake"}
    llm = LLMClient(
        settings,
        {n: fake for n in names},
        DiskCache(settings.path("cache_dir"), cache),
        allow_fallback=allow_fallback,
    )
    pol = make_policy(settings, policy) if isinstance(policy, str) else policy
    engine = Engine(
        settings,
        llm,
        Estimator.from_dir(settings.path("models_dir")),
        pol,
        bm25=tiny_bm25(),
        wiki=wiki if wiki is not None else FakeWiki(),
    )
    return engine, fake


def make_app(
    settings: Settings,
    script: dict | None = None,
    *,
    static_dir: Path | None = None,
    policy: str = "tuned",
    wiki: Any = None,
    **kw: Any,
):
    """The real app; the engine factory returns a fake-LLM engine. Returns (app, holder) where
    holder['fake'] is filled once the app's lifespan has started."""
    holder: dict[str, Any] = {}

    def factory(s: Settings) -> Engine:
        engine, fake = make_engine(s, script, policy=policy, wiki=wiki, **kw)
        holder["engine"], holder["fake"] = engine, fake
        return engine

    app = create_app(
        settings, factory, warmup=False, static_dir=static_dir or Path("Z:/qa-no-static-dir")
    )
    return app, holder
