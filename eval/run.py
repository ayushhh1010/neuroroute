"""Evaluation runner: the rung sweep, the baselines and NeuroRoute, all on the frozen split.

Two phases, so the free API quotas are spent once:

1. ``--policies sweep``: every question runs through every rung of its ladder once, with the
   same checks NeuroRoute would apply (self-consistency, and the verifier when the decision rule
   asks for it). Every model call lands in the disk cache. Rungs run grouped by tier (all
   small rungs, then medium, then large), so the local GPU does not swap models per question.
   ``--tiers small,medium`` restricts the sweep to the local, free tiers.

2. ``--policies rules,cascade,always-small,... --offline``: every policy replays against the
   cache. Each policy's calls are a subset of the sweep's (same prompts, same sample indices,
   same retrieval), so a replay costs no quota. ``--offline`` turns any cache miss into an
   error instead of a live call. Latency in replays is ``compute_ms``: the sum of each step's
   *recorded* latency (warm model time, original network fetch time), not replay wall time.

Rows are appended to results/runs/<policy>.jsonl and the run resumes where it stopped: a row is
only written when no step failed for a transient reason (429, 5xx, transport, cache miss), so a
daily quota cut-off just leaves those questions for the next run.

  uv run python eval/run.py --policies sweep --split dev --tiers small,medium
  uv run python eval/run.py --policies sweep --split dev --tiers large
  uv run python eval/run.py --policies rules,cascade,always-small,always-medium,always-large \\
      --split dev --offline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroroute import prompts  # noqa: E402
from neuroroute.config import Settings, load_settings  # noqa: E402
from neuroroute.core.types import Query, RunResult  # noqa: E402
from neuroroute.engine import Engine  # noqa: E402
from neuroroute.estimator import Estimator  # noqa: E402
from neuroroute.llm.client import LLMClient  # noqa: E402
from neuroroute.planner import (  # noqa: E402
    LADDERS,
    FixedRungPolicy,
    Policy,
    RulesPolicy,
    TierPolicy,
    TunedPolicy,
)
from neuroroute.retrieve.bm25 import get_index  # noqa: E402
from neuroroute.retrieve.wiki import WikiRetriever  # noqa: E402
from neuroroute.scoring import score  # noqa: E402

log = logging.getLogger("eval.run")
TIER_ORDER = ["small", "medium", "large"]
TRANSIENT = re.compile(
    r"HTTP (408|409|425|429|5\d\d)|transport error|cache miss|timed out|"
    r"wikipedia search failed",
    re.I,
)
STOP_AFTER_DEFERRED = 8  # consecutive transient failures => quota is gone for today; stop


def load_questions(split: str, slices: set[str] | None, limit: int | None) -> list[dict]:
    data = ROOT / "data"
    rows = [json.loads(line) for line in (data / "questions.jsonl").open(encoding="utf-8")]
    split_ids = json.loads((data / "split_ids.json").read_text(encoding="utf-8"))
    keep = (
        set(split_ids["dev"]) | set(split_ids["test"]) if split == "all" else set(split_ids[split])
    )
    out = [r for r in rows if r["id"] in keep and (not slices or r["slice"] in slices)]
    for r in out:
        r["split"] = "dev" if r["id"] in split_ids["dev"] else "test"
    return out[:limit] if limit else out


def to_query(row: dict) -> Query:
    # The dataset's context paragraphs are deliberately NOT passed: they contain the gold
    # supporting facts. Multi-hop questions must retrieve from the pooled 66k-paragraph corpus.
    return Query(id=row["id"], text=row["text"], slice=row["slice"], gold=row["gold"])


def make_policy(name: str, settings: Settings) -> Policy:
    if name == "rules":
        return RulesPolicy(settings)
    if name == "cascade":
        return FixedRungPolicy(0, "cascade")
    if name.startswith("tuned"):
        return TunedPolicy(name)
    if name.startswith("always-"):
        return TierPolicy(name.removeprefix("always-"))
    raise SystemExit(f"unknown policy {name!r}")


def transient_error(res: RunResult) -> str | None:
    for s in res.steps:
        if s.error and TRANSIENT.search(s.error):
            return s.error[:200]
    return None


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.settings = load_settings(profile=args.profile)
        self.llm = LLMClient(self.settings, offline=args.offline, allow_fallback=False)
        self.estimator = Estimator.from_dir(self.settings.path("models_dir"))
        self.wiki = WikiRetriever(self.settings.path("cache_dir").parent / "wiki")
        self.out_dir = ROOT / self.settings.paths.results_dir / "runs"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bm25 = None
        self.deferred_streak: dict[str, int] = {}
        self.stopped_groups: set[str] = set()

    async def engine(self, policy: Policy) -> Engine:
        if self.bm25 is None:
            self.bm25 = await asyncio.to_thread(
                get_index, self.settings.path("data_dir") / "corpus.jsonl"
            )
        return Engine(
            self.settings, self.llm, self.estimator, policy, bm25=self.bm25, wiki=self.wiki
        )

    # -- persistence ------------------------------------------------------------------------
    def _path(self, policy: str) -> Path:
        return self.out_dir / f"{policy}.jsonl"

    def done_keys(self, policy: str) -> set[tuple[str, int]]:
        path = self._path(policy)
        if not path.exists():
            return set()
        keys = set()
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                keys.add((r["id"], r.get("rung", -1)))
        return keys

    def write(self, policy: str, row: dict, res: RunResult, rung: int, label: str) -> None:
        metrics = score(row["slice"], res.answer, row["gold"])
        out = {
            "id": row["id"],
            "slice": row["slice"],
            "split": row["split"],
            "policy": policy,
            "rung": rung,
            "rung_label": label,
            "task_pred": res.scores.task if res.scores else None,
            "answer": res.answer,
            "gold": row["gold"],
            **metrics,
            "confidence": res.confidence,
            "stop_reason": res.stop_reason,
            "route": res.route,
            "cost_usd": res.cost_usd,
            "cost_proxy_usd": res.cost_proxy_usd,
            "compute_ms": res.compute_ms,
            "latency_ms": res.latency_ms,
            "load_ms": res.load_ms,
            "tokens_in": res.tokens_in,
            "tokens_out": res.tokens_out,
            "large_calls": res.large_calls,
            "n_steps": sum(1 for s in res.steps if s.step.kind != "stop"),
            "fallback_used": any(s.detail.get("fallback") for s in res.steps),
            "result": res.model_dump(mode="json"),
        }
        with self._path(policy).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    # -- one unit of work -----------------------------------------------------------------
    async def run_one(
        self,
        sem: asyncio.Semaphore,
        policy_name: str,
        policy: Policy,
        row: dict,
        rung: int,
        label: str,
        group: str = "policies",
    ) -> None:
        async with sem:
            if group in self.stopped_groups:
                return
            engine = await self.engine(policy)
            res = await engine.run(to_query(row))
        err = transient_error(res)
        if err:
            streak = self.deferred_streak.get(group, 0) + 1
            self.deferred_streak[group] = streak
            log.warning("deferred %s rung %s: %s", row["id"], rung, err)
            if streak >= STOP_AFTER_DEFERRED and group not in self.stopped_groups:
                log.error("%s: %d transient failures in a row; stopping it (quota?)", group, streak)
                self.stopped_groups.add(group)
            return
        self.deferred_streak[group] = 0
        self.write(policy_name, row, res, rung, label)

    # -- phases -----------------------------------------------------------------------------
    async def sweep(self, rows: list[dict]) -> None:
        """Local tiers (one GPU: small, then medium) and the API tier run side by side, in one
        process so a single writer appends to sweep.jsonl."""
        done = self.done_keys("sweep")
        local = [t for t in ("small", "medium") if t in self.args.tiers]
        remote = [t for t in ("large",) if t in self.args.tiers]
        await asyncio.gather(
            self._sweep_tiers(local, rows, done, "local"),
            self._sweep_tiers(remote, rows, done, "api"),
        )

    async def _sweep_tiers(
        self, tiers: list[str], rows: list[dict], done: set[tuple[str, int]], group: str
    ) -> None:
        sem = asyncio.Semaphore(self.args.concurrency)
        for tier in tiers:
            jobs = []
            for row in rows:
                s = self.estimator.score(to_query(row))
                if s.features.get("arithmetic_only"):
                    continue  # calculator route: no ladder, covered by the policy runs
                for i, rung in enumerate(LADDERS[s.task]):
                    if rung.tier != tier or (row["id"], i) in done:
                        continue
                    if self.args.no_wiki and rung.retriever == "wiki":
                        continue
                    policy = FixedRungPolicy(i, f"rung{i}", max_rungs=1, checks=True)
                    jobs.append(self.run_one(sem, "sweep", policy, row, i, rung.label, group))
            log.info("sweep tier=%s: %d rung runs to do", tier, len(jobs))
            t0 = time.perf_counter()
            await self._gather(jobs, f"sweep {tier}")
            log.info("sweep tier=%s finished in %.0fs", tier, time.perf_counter() - t0)
            if group in self.stopped_groups:
                return

    async def policies(self, names: list[str], rows: list[dict]) -> None:
        sem = asyncio.Semaphore(self.args.concurrency)
        for name in names:
            policy = make_policy(name, self.settings)
            done = self.done_keys(name)
            jobs = [
                self.run_one(sem, name, policy, row, -1, name)
                for row in rows
                if (row["id"], -1) not in done
            ]
            log.info("policy %s: %d questions to do", name, len(jobs))
            await self._gather(jobs, name)
            if "policies" in self.stopped_groups:
                return

    async def _gather(self, jobs: list, label: str) -> None:
        total = len(jobs)
        for finished, coro in enumerate(asyncio.as_completed(jobs), start=1):
            await coro
            if finished % 10 == 0 or finished == total:
                log.info("  %s %d/%d", label, finished, total)

    def write_meta(self) -> None:
        meta = {
            "config_hash": self.settings.config_hash,
            "prompt_version": prompts.PROMPT_VERSION,
            "profile": self.settings.profile,
            "tiers": {k: v.model for k, v in self.settings.tiers().items()},
            "argv": sys.argv[1:],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "live_calls": self.llm.calls_made,
            "cache_hits": self.llm.cache.hits,
        }
        with (self.out_dir / "meta.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta) + "\n")

    async def aclose(self) -> None:
        await self.llm.aclose()
        await self.wiki.aclose()


def summarize(out_dir: Path, names: list[str], split: str) -> None:
    for name in names:
        path = out_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        rows = [r for r in rows if split == "all" or r["split"] == split]
        if not rows:
            continue
        if name == "sweep":
            by: dict[str, list[dict]] = {}
            for r in rows:
                by.setdefault(f"{r['slice']:9s} rung{r['rung']} {r['rung_label']}", []).append(r)
            print(f"\nsweep ({split})")
            for k in sorted(by):
                rs = by[k]
                acc = statistics.mean(r.get("correct", 0) for r in rs)
                print(
                    f"  {k:40s} n={len(rs):3d} acc={acc:.3f} "
                    f"cost=${statistics.mean(r['cost_usd'] for r in rs):.6f} "
                    f"p50={statistics.median(r['compute_ms'] for r in rs):7.0f}ms"
                )
            continue
        acc = statistics.mean(r.get("correct", 0) for r in rows)
        per = {
            s: statistics.mean(r.get("correct", 0) for r in rows if r["slice"] == s)
            for s in ("easy", "multihop", "math")
            if any(r["slice"] == s for r in rows)
        }
        lat = sorted(r["compute_ms"] for r in rows)
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        print(
            f"{name:14s} n={len(rows):3d} acc={acc:.3f} "
            + " ".join(f"{k}={v:.2f}" for k, v in per.items())
            + f" cost/q=${statistics.mean(r['cost_usd'] for r in rows):.6f}"
            f" p50={statistics.median(lat):.0f}ms p95={p95:.0f}ms"
            f" large={statistics.mean(r['large_calls'] for r in rows):.2f}"
        )


async def main_async(args: argparse.Namespace) -> None:
    rows = load_questions(
        args.split, set(args.slices.split(",")) if args.slices else None, args.limit
    )
    runner = Runner(args)
    names = [n.strip() for n in args.policies.split(",") if n.strip()]
    try:
        if "sweep" in names:
            await runner.sweep(rows)
        others = [n for n in names if n != "sweep"]
        if others:
            await runner.policies(others, rows)
    finally:
        runner.write_meta()
        await runner.aclose()
    summarize(runner.out_dir, names, args.split)
    print(f"\nlive calls {runner.llm.calls_made}, cache hits {runner.llm.cache.hits}")


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroRoute evaluation runner")
    ap.add_argument(
        "--policies",
        required=True,
        help="comma list: sweep, rules, cascade, always-small, always-medium, always-large",
    )
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--slices", help="comma list of easy,multihop,math")
    ap.add_argument("--tiers", default="small,medium,large", help="sweep only")
    ap.add_argument("--no-wiki", action="store_true", help="sweep: skip Wikipedia rungs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--offline", action="store_true", help="cache only; a miss is an error")
    ap.add_argument("--profile", choices=["local", "hosted"])
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    args.tiers = set(args.tiers.split(","))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
