"""Offline router eval: estimator task prediction, calculator detection, risk flag and the
tuned policy's first route, on the hand-labelled set. No model calls.

    uv run python qa/eval/run_router_eval.py
Writes qa/evidence/router_eval.json and prints a summary.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from router_set import PARAPHRASES, rows  # noqa: E402

from neuroroute.config import load_settings  # noqa: E402
from neuroroute.core.types import Query  # noqa: E402
from neuroroute.estimator import Estimator  # noqa: E402
from neuroroute.planner import TunedPolicy, make_plan  # noqa: E402

LABELS = ["fact", "multihop", "math", "arith"]


def route(est, pol, settings, text):
    q = Query(id="r", text=text)
    s = est.score(q)
    plan = make_plan(pol, q, s, settings)
    first = plan.steps[0]
    pred = "arith" if first.kind == "tool" and first.target == "calc" else s.task
    return pred, s, plan


def main() -> None:
    settings = load_settings(profile="hosted")
    est = Estimator.from_dir(settings.path("models_dir"))
    pol = TunedPolicy("tuned")
    data = rows()
    conf = {a: Counter() for a in LABELS}
    risk_tp = risk_fn = risk_fp = risk_tn = 0
    errors, lat = [], []
    for r in data:
        t = time.perf_counter()
        pred, s, _plan = route(est, pol, settings, r["text"])
        lat.append((time.perf_counter() - t) * 1000)
        conf[r["task"]][pred] += 1
        flagged = s.risk >= 0.5
        if r["risk"] and flagged:
            risk_tp += 1
        elif r["risk"]:
            risk_fn += 1
        elif flagged:
            risk_fp += 1
        else:
            risk_tn += 1
        if pred != r["task"] or bool(r["risk"]) != flagged:
            errors.append(
                {
                    "text": r["text"],
                    "label": r["task"],
                    "pred": pred,
                    "risk_label": r["risk"],
                    "risk_score": s.risk,
                    "p_retrieval": round(s.needs_retrieval, 3),
                    "p_tool": round(s.needs_tool, 3),
                }
            )
    per = {}
    for a in LABELS:
        tp = conf[a][a]
        fn = sum(conf[a].values()) - tp
        fp = sum(conf[b][a] for b in LABELS if b != a)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[a] = {
            "n": sum(conf[a].values()),
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        }
    acc = sum(conf[a][a] for a in LABELS) / len(data)

    # Metamorphic: paraphrases should route the same way.
    flips = []
    for a, b in PARAPHRASES:
        pa, _, _ = route(est, pol, settings, a)
        pb, _, _ = route(est, pol, settings, b)
        if pa != pb:
            flips.append({"a": a, "route_a": pa, "b": b, "route_b": pb})

    # Cost of misroutes under the tuned policy (what each wrong task label does).
    out = {
        "n": len(data),
        "accuracy": round(acc, 3),
        "confusion": {a: dict(conf[a]) for a in LABELS},
        "per_class": per,
        "risk": {
            "tp": risk_tp,
            "fn": risk_fn,
            "fp": risk_fp,
            "tn": risk_tn,
            "recall": round(risk_tp / (risk_tp + risk_fn), 3) if risk_tp + risk_fn else None,
            "precision": round(risk_tp / (risk_tp + risk_fp), 3) if risk_tp + risk_fp else None,
        },
        "paraphrase_pairs": len(PARAPHRASES),
        "paraphrase_flips": flips,
        "route_latency_ms": {
            "p50": round(sorted(lat)[len(lat) // 2], 2),
            "max": round(max(lat), 2),
        },
        "errors": errors,
    }
    dest = HERE.parent / "evidence" / "router_eval.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("errors", "paraphrase_flips")}, indent=1
        )
    )
    print("paraphrase flips:", len(flips), "| errors:", len(errors))


if __name__ == "__main__":
    main()
