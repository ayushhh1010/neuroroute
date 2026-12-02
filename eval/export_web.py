"""Export eval results for the web UI (static replay mode).

Writes web/public/data/summary.json (per-policy accuracy with a bootstrap 95% CI, per-slice
accuracy, estimated cost, warm latency percentiles, large-call rate) and
web/public/data/traces.json (one recorded NeuroRoute run per question, for replay).

  uv run python eval/export_web.py --split test
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "web" / "public" / "data"
ORDER = [
    "tuned",
    "tuned-budget",
    "rules",
    "cascade",
    "always-small",
    "always-medium",
    "always-large",
]
SEED = 42


def load(policy: str, split: str) -> list[dict]:
    path = RUNS / f"{policy}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return [r for r in rows if split == "all" or r["split"] == split]


def bootstrap_ci(values: list[float], n: int = 2000) -> tuple[float, float]:
    rng = random.Random(SEED)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def summarize(policy: str, rows: list[dict]) -> dict:
    correct = [float(r.get("correct", 0.0)) for r in rows]
    lo, hi = bootstrap_ci(correct)
    lat = [r["compute_ms"] for r in rows]
    per_slice = {
        s: statistics.mean(float(r.get("correct", 0.0)) for r in rows if r["slice"] == s)
        for s in ("easy", "multihop", "math")
        if any(r["slice"] == s for r in rows)
    }
    return {
        "name": policy,
        "n": len(rows),
        "accuracy": statistics.mean(correct),
        "ci_low": lo,
        "ci_high": hi,
        "per_slice": per_slice,
        "cost_per_query": statistics.mean(r["cost_usd"] for r in rows),
        "cost_proxy_per_query": statistics.mean(r["cost_proxy_usd"] for r in rows),
        "p50_ms": statistics.median(lat),
        "p95_ms": pct(lat, 0.95),
        "large_call_rate": statistics.mean(r["large_calls"] for r in rows),
    }


def slim(result: dict) -> dict:
    """Drop bulky raw model text from step details; keep what the trace view shows."""
    for s in result["steps"]:
        s["detail"] = {k: v for k, v in s.get("detail", {}).items() if k != "raw"}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--trace-policy", default="tuned")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    policies = [summarize(p, rows) for p in ORDER if (rows := load(p, args.split))]
    summary = {
        "split": args.split,
        "generated": time.strftime("%Y-%m-%d"),
        "note": (
            "Accuracy: exact match or containment for QA, numeric match for GSM8K. Cost: estimated "
            "from list prices, local models at $0. Latency: sum of recorded warm step latencies "
            "(local model-load time excluded and reported separately). CI: bootstrap, 2,000 "
            "resamples. NeuroRoute tuned / budget: settings fitted on the 100-question dev split "
            "only (eval/tune.py); these numbers are the single run on the 200 held-out test "
            "questions. Untuned rules: the hand-set thresholds before tuning."
        ),
        "policies": policies,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    questions = {
        json.loads(line)["id"]: json.loads(line)
        for line in (ROOT / "data" / "questions.jsonl").open(encoding="utf-8")
    }
    traces = [
        {
            "id": r["id"],
            "slice": r["slice"],
            "split": r["split"],
            "text": questions[r["id"]]["text"],
            "gold": r["gold"],
            "correct": r.get("correct", 0.0),
            "result": slim(r["result"]),
        }
        for r in load(args.trace_policy, args.split)
    ]
    slice_order = {"easy": 0, "multihop": 1, "math": 2}
    traces.sort(key=lambda t: (slice_order[t["slice"]], t["id"]))
    (OUT / "traces.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    size = (OUT / "traces.json").stat().st_size / 1e6
    print(f"summary: {len(policies)} policies; traces: {len(traces)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
