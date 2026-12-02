"""Paired comparison of each policy against a reference policy on the same questions.

Accuracy difference with a paired bootstrap 95% CI (2,000 resamples, seed 42) and McNemar's
exact test on the discordant pairs. "Not significantly different" is not equivalence: read the
CI.

  uv run python eval/stats.py --split test --reference always-large
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
POLICIES = [
    "tuned",
    "tuned-budget",
    "rules",
    "cascade",
    "always-small",
    "always-medium",
    "always-large",
]


def load(policy: str, split: str) -> dict[str, dict]:
    path = RUNS / f"{policy}.jsonl"
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    return {r["id"]: r for r in rows if split == "all" or r["split"] == split}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: dict[str, dict], ref: dict[str, dict], n_boot: int = 2000) -> dict:
    ids = sorted(set(a) & set(ref))
    x = [float(a[i].get("correct", 0)) for i in ids]
    y = [float(ref[i].get("correct", 0)) for i in ids]
    d = [xi - yi for xi, yi in zip(x, y, strict=True)]
    rng = random.Random(42)
    boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n_boot))
    b = sum(1 for xi, yi in zip(x, y, strict=True) if xi and not yi)
    c = sum(1 for xi, yi in zip(x, y, strict=True) if yi and not xi)
    cost_a = sum(a[i]["cost_usd"] for i in ids) / len(ids)
    cost_r = sum(ref[i]["cost_usd"] for i in ids) / len(ids)
    return {
        "n": len(ids),
        "accuracy": sum(x) / len(x),
        "reference_accuracy": sum(y) / len(y),
        "diff": sum(d) / len(d),
        "diff_ci": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
        "wins": b,
        "losses": c,
        "mcnemar_p": mcnemar_exact(b, c),
        "cost_per_query": cost_a,
        "cost_ratio": cost_a / cost_r if cost_r else None,
        "large_call_rate": sum(a[i]["large_calls"] for i in ids) / len(ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--reference", default="always-large")
    args = ap.parse_args()
    ref = load(args.reference, args.split)
    out = {}
    for p in POLICIES:
        rows = load(p, args.split)
        if not rows or p == args.reference:
            continue
        r = compare(rows, ref)
        out[p] = r
        print(
            f"{p:14s} n={r['n']} acc={r['accuracy']:.3f} vs {r['reference_accuracy']:.3f} "
            f"diff={r['diff']:+.3f} CI[{r['diff_ci'][0]:+.3f},{r['diff_ci'][1]:+.3f}] "
            f"W/L={r['wins']}/{r['losses']} McNemar p={r['mcnemar_p']:.3f} "
            f"cost={r['cost_ratio']:.2f}x large/q={r['large_call_rate']:.2f}"
        )
    dest = ROOT / "results" / "report"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"paired_{args.split}_vs_{args.reference}.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
