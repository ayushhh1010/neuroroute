"""Configuration loading.

All tunable numbers live in ``configs/default.yaml``. Environment variables may override the
active profile and the config path; API keys are only ever read from the environment.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

# Repo root (configs/, data/, models/ live here). Overridable for installed/containerised runs.
ROOT = Path(os.environ.get("NEUROROUTE_ROOT") or Path(__file__).resolve().parents[2])
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

TierName = Literal["small", "medium", "large", "verifier", "vision", "audio"]
MODEL_TIERS: tuple[str, ...] = ("small", "medium", "large")


class TierSpec(BaseModel):
    provider: str
    model: str
    params: dict[str, Any] = Field(default_factory=dict)
    fallback: str | None = None


class ProviderSpec(BaseModel):
    base_url: str
    api_key_env: str | None = None
    timeout_s: float = 60.0
    num_ctx: int | None = None
    keep_alive: str | None = None


class RetrySpec(BaseModel):
    max_attempts: int = 6
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0


class Price(BaseModel):
    in_: float = Field(0.0, alias="in")
    out: float = 0.0
    per_hour: float | None = None


class GenerationSpec(BaseModel):
    answer_max_tokens: int = 256
    reasoning_max_tokens: int = 1536
    math_max_tokens: int = 768
    verifier_max_tokens: int = 512
    self_consistency_samples: int = 3
    self_consistency_temperature: float = 0.7


class RetrievalSpec(BaseModel):
    corpus_path: str = "data/corpus.jsonl"
    bm25_k: int = 4
    max_chars_per_passage: int = 900


class ToolsSpec(BaseModel):
    sandbox_timeout_s: float = 2.0
    sandbox_max_output_chars: int = 2000


class RouterSpec(BaseModel):
    needs_tool_threshold: float = 0.5
    needs_retrieval_threshold: float = 0.5
    hard_threshold: float = 0.75
    confidence_floor: float = 0.7
    sc_skip_verifier_above: float = 0.99
    sc_force_escalate_below: float = 0.34
    confidence_weights: dict[str, float] = Field(
        default_factory=lambda: {"verifier": 0.6, "self_consistency": 0.4}
    )


class BudgetSpec(BaseModel):
    max_steps: int = 8
    max_cost_usd: float = 0.01
    max_latency_s: float = 60.0


class ServerSpec(BaseModel):
    """Public demo guard rails (per-IP rate limit, global daily cap, input size limits)."""

    rate_per_minute: int = 6
    rate_per_day: int = 60
    daily_queries: int = 300  # global cap: keeps a public demo inside free API quotas
    max_concurrency: int = 4
    max_text_chars: int = 1000
    max_image_mb: float = 4.0
    max_audio_mb: float = 10.0
    # Someone is waiting on a live query: fail a slow or rate-limited call fast and let the router
    # escalate, instead of waiting out a long retry-after. The eval keeps the patient defaults.
    max_retry_attempts: int = 3
    max_retry_wait_s: float = 10.0
    provider_timeout_s: float = 30.0


class PathsSpec(BaseModel):
    cache_dir: str = ".cache/llm"
    data_dir: str = "data"
    results_dir: str = "results"
    models_dir: str = "models"


class Settings(BaseModel):
    seed: int = 42
    profile: str = "local"
    profiles: dict[str, dict[str, TierSpec]]
    fallbacks: dict[str, TierSpec] = Field(default_factory=dict)
    providers: dict[str, ProviderSpec]
    retry: RetrySpec = Field(default_factory=RetrySpec)
    pricing: dict[str, dict[str, Price]]
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    retrieval: RetrievalSpec = Field(default_factory=RetrievalSpec)
    tools: ToolsSpec = Field(default_factory=ToolsSpec)
    router: RouterSpec = Field(default_factory=RouterSpec)
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    server: ServerSpec = Field(default_factory=ServerSpec)
    paths: PathsSpec = Field(default_factory=PathsSpec)
    config_hash: str = ""

    def tiers(self) -> dict[str, TierSpec]:
        try:
            return self.profiles[self.profile]
        except KeyError as exc:
            raise ValueError(f"unknown profile {self.profile!r}") from exc

    def tier(self, name: str) -> TierSpec:
        tiers = self.tiers()
        if name not in tiers:
            raise ValueError(f"tier {name!r} not defined in profile {self.profile!r}")
        return tiers[name]

    def price(self, model: str, view: str = "headline") -> Price:
        table = self.pricing.get(view, {})
        if model in table:
            return table[model]
        # The proxy view only overrides local models; everything else uses headline prices.
        if view != "headline" and model in self.pricing.get("headline", {}):
            return self.pricing["headline"][model]
        return Price(**{"in": 0.0, "out": 0.0})

    def path(self, key: str) -> Path:
        p = Path(getattr(self.paths, key))
        return p if p.is_absolute() else ROOT / p


def _read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()[:8]


def load_settings(path: str | Path | None = None, profile: str | None = None) -> Settings:
    cfg_path = Path(path or os.environ.get("NEUROROUTE_CONFIG") or DEFAULT_CONFIG)
    data, digest = _read(cfg_path)
    settings = Settings(**data, config_hash=digest)
    chosen = profile or os.environ.get("NEUROROUTE_PROFILE")
    if chosen:
        settings.profile = chosen
    settings.tiers()  # validate the profile exists
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
