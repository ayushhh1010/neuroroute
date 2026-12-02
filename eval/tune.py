"""Tune the routing policy on the DEV split only, by simulation over the rung sweep.

Policy family (chosen independently per predicted task: fact, multihop, math), four settings:
  start     rung index to begin at
  verify    "never" | "split" | "always": when the paid verifier is called after a checked
            (small/medium) rung. "split" = the default rule (samples disagree, or high risk).
  theta     stop at a checked rung once confidence >= theta (confidence = the engine's combine()
            of self-consistency and verifier). theta > 1 means never stop early.
  escalate  "next" rung, or straight to the "top" rung

Every candidate's outcome per question is read from the sweep (each rung was run once with
self-consistency; verifier scores come from the sweep or from eval/verify_extra.py). The
simulation walks the ladder exactly as Engine.stream does, including its step and time budgets.
Only a few settings per task are free, because dev has ~33 questions per slice.

Selection, and how it was arrived at (all on dev; test untouched throughout):
  * First dev run: per task, best accuracy within one question, then cheapest. That picked a
    medium-model start for math at ~22.6 s per question, unusable interactively on this 4 GB GPU.
  * Rule as revised after that run: a candidate is eligible only if its mean warm latency per
    question on that task is at most 10 s (Nielsen's limit for keeping a user's attention).
  * "tuned" (accuracy parity): per task, best eligible dev accuracy within one question, then
    cheapest, then fastest.
  * "tuned-budget": over all combinations of each task's non-dominated eligible configs, the
    cheapest combination whose overall dev accuracy is within 5 points of "tuned".

  uv run python eval/tune.py            -> configs/tuned_policy.json, results/tuning/*.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroroute.config import load_settings  # noqa: E402
from neuroroute.planner import LADDERS  # noqa: E402
from neuroroute.verify import combine, decide  # noqa: E402

RUNS = ROOT / "results" / "runs"
THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
SETTINGS = load_settings()
MAX_MEAN_MS = 10_000.0  # eligibility: mean warm latency per question on a task
BUDGET_POINTS = 0.05  # tuned-budget: within 5 accuracy points of tuned


@dataclass(frozen=True)
class Cfg:
    start: int
    verify: str
    theta: float
    escalate: str


@dataclass
class RungObs:
    correct: float
    answer: str
    base_cost: float  # model + tool
    base_ms: float
    retrieve_ms: float
    retriever: str | None
    sc: float | None
    sc_cost: float
    sc_ms: float
    v: float | None  # verifier score if known
    v_cost: float
    v_ms: float
    large: int
    risk: float


def load_obs() -> tuple[dict[str, dict[int, RungObs]], dict[str, dict]]:
    extra: dict[tuple[str, int], dict] = {}
    path = RUNS / "sweep_verify.jsonl"
    if path.exists():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            extra[(r["id"], r["rung"])] = r
    obs: dict[str, dict[int, RungObs]] = {}
    meta: dict[str, dict] = {}
    for line in (RUNS / "sweep.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        res = r["result"]
        base_cost = base_ms = retrieve_ms = sc_cost = sc_ms = v_cost = v_ms = 0.0
        sc = v = None
        retriever = None
        for s in res["steps"]:
            kind, target = s["step"]["kind"], s["step"]["target"]
            if kind == "retrieve":
                retriever, retrieve_ms = target, s["latency_ms"]
            elif kind == "verify" and target == "self_consistency":
                sc, sc_cost, sc_ms = s["confidence"], s["cost_usd"], s["latency_ms"]
            elif kind == "verify":
                v, v_cost, v_ms = s["confidence"], s["cost_usd"], s["latency_ms"]
            elif kind in ("model", "tool"):
                base_cost += s["cost_usd"]
                base_ms += s["latency_ms"]
        if v is None and (r["id"], r["rung"]) in extra:
            e = extra[(r["id"], r["rung"])]
            v, v_cost, v_ms = e["verifier"], e["cost_usd"], e["latency_ms"]
        obs.setdefault(r["id"], {})[r["rung"]] = RungObs(
            correct=float(r.get("correct", 0.0)),
            answer=r["answer"],
            base_cost=base_cost,
            base_ms=base_ms,
            retrieve_ms=retrieve_ms,
            retriever=retriever,
            sc=sc,
            sc_cost=sc_cost,
            sc_ms=sc_ms,
            v=v,
            v_cost=v_cost,
            v_ms=v_ms,
            large=res["large_calls"],
            risk=(res.get("scores") or {}).get("risk", 0.0),
        )
        meta[r["id"]] = {"split": r["split"], "slice": r["slice"], "task": r["task_pred"]}
    return obs, meta


class Unavailable(Exception):
    """The candidate needs a verifier score the sweep does not have."""


def _n_rung_steps(task: str, idx: int, fetched: set[str]) -> int:
    return len(LADDERS[task][idx].steps(fetched)) + 1  # + confidence check (Engine._budget_block)


def simulate(rungs: dict[int, RungObs], task: str, c: Cfg) -> dict:
    """Walk the ladder like Engine.stream does, including its step and time budgets."""
    ladder = LADDERS[task]
    top = len(ladder) - 1
    b = SETTINGS.budget
    idx = min(c.start, top)
    cost = ms = 0.0
    large = n_steps = 0
    fetched: set[str] = set()
    path: list[int] = []
    correct = 0.0
    while True:
        if path:  # the first rung always runs
            if n_steps + _n_rung_steps(task, idx, fetched) > b.max_steps:
                break
            if ms / 1000.0 >= b.max_latency_s:
                break
        o = rungs[idx]
        path.append(idx)
        cost += o.base_cost
        ms += o.base_ms
        n_steps += 2 if ladder[idx].mode == "pot" else 1  # model (+ python tool)
        if o.retriever and o.retriever not in fetched:
            ms += o.retrieve_ms
            fetched.add(o.retriever)
            n_steps += 1
        large += o.large
        correct = o.correct
        if idx == top or o.sc is None:
            break
        cost += o.sc_cost
        ms += o.sc_ms
        n_steps += 1
        if c.verify == "never":
            call_v = False
        elif c.verify == "always":
            call_v = True
        else:  # the engine's default rule
            call_v = decide(o.sc, o.risk, SETTINGS).call_verifier
        v = None
        if call_v:
            if o.v is None:
                raise Unavailable
            v = o.v
            cost += o.v_cost
            ms += o.v_ms
            n_steps += 1
        if combine(o.sc, v, SETTINGS) >= c.theta:
            break
        idx = top if c.escalate == "top" else idx + 1
    return {"correct": correct, "cost": cost, "ms": ms, "large": large, "path": path}


def candidates(task: str) -> list[Cfg]:
    n = len(LADDERS[task])
    out = []
    for start, verify, theta, esc in itertools.product(
        range(n), ("never", "split", "always"), THETAS, ("next", "top")
    ):
        if start == n - 1 and (verify, theta, esc) != ("never", 1.01, "next"):
            continue  # starting at the top rung: the other settings are irrelevant
        out.append(Cfg(start, verify, theta, esc))
    return out


def evaluate(obs, ids: list[str], task: str, c: Cfg) -> dict | None:
    sims = []
    for q in ids:
        try:
            sims.append(simulate(obs[q], task, c))
        except Unavailable:
            return None
    return {
        "n": len(sims),
        "correct": sum(s["correct"] for s in sims),
        "cost": sum(s["cost"] for s in sims),
        "ms": sum(s["ms"] for s in sims),
        "large": sum(s["large"] for s in sims),
    }


def nondominated(rows: list[dict]) -> list[dict]:
    def dominated(r: dict) -> bool:
        return any(
            o["correct"] >= r["correct"]
            and o["cost"] <= r["cost"]
            and o["ms"] <= r["ms"]
            and (o["correct"], o["cost"], o["ms"]) != (r["correct"], r["cost"], r["ms"])
            for o in rows
        )

    seen, out = set(), []
    for r in rows:
        key = (r["correct"], round(r["cost"], 12), round(r["ms"], 3))
        if not dominated(r) and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tolerance", type=float, default=1.0, help="questions of slack")
    args = ap.parse_args()
    obs, meta = load_obs()
    dev = sorted(q for q, m in meta.items() if m["split"] == "dev")
    n_dev = len(dev)
    eligible: dict[str, list[dict]] = {}
    tuned: dict[str, dict] = {}
    for task in LADDERS:
        ids = [q for q in dev if meta[q]["task"] == task]
        rows = []
        for c in candidates(task):
            ev = evaluate(obs, ids, task, c)
            if ev is not None and ev["ms"] / len(ids) <= MAX_MEAN_MS:
                rows.append({"cfg": asdict(c), **ev})
        eligible[task] = rows
        best = max(r["correct"] for r in rows)
        near = [r for r in rows if r["correct"] >= best - args.tolerance]
        pick = min(near, key=lambda r: (round(r["cost"], 12), r["ms"]))
        tuned[task] = pick
        print(
            f"{task:9s} n={len(ids):3d} eligible={len(rows):3d} best={best:.0f} "
            f"tuned={pick['cfg']} -> {pick['correct']:.0f} ${pick['cost'] / len(ids):.6f}/q "
            f"{pick['ms'] / len(ids):.0f} ms/q"
        )

    def total(picks: dict[str, dict]) -> dict:
        t = {k: sum(p[k] for p in picks.values()) for k in ("correct", "cost", "ms", "large")}
        return {
            "accuracy": t["correct"] / n_dev,
            "cost_per_query": t["cost"] / n_dev,
            "ms_per_query": t["ms"] / n_dev,
            "large_per_query": t["large"] / n_dev,
            "configs": {k: v["cfg"] for k, v in picks.items()},
        }

    tuned_tot = total(tuned)
    fronts = {t: nondominated(eligible[t]) for t in LADDERS}
    combos = [dict(zip(LADDERS, c, strict=True)) for c in itertools.product(*fronts.values())]
    curve = sorted((total(c) for c in combos), key=lambda x: x["cost_per_query"])
    pareto, best_acc = [], -1.0
    for pt in curve:  # the dev Pareto frontier in (cost, accuracy)
        if pt["accuracy"] > best_acc + 1e-12:
            pareto.append(pt)
            best_acc = pt["accuracy"]
    ok = [p for p in curve if p["accuracy"] >= tuned_tot["accuracy"] - BUDGET_POINTS - 1e-12]
    budget = min(ok, key=lambda p: (p["cost_per_query"], p["ms_per_query"]))

    out = ROOT / "results" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_candidates.json").write_text(json.dumps(eligible, indent=1), encoding="utf-8")
    (out / "pareto_dev.json").write_text(
        json.dumps({"pareto": pareto, "tuned": tuned_tot, "tuned-budget": budget}, indent=1),
        encoding="utf-8",
    )
    policy = {
        "fitted_on": "dev (100 questions); test untouched",
        "eligibility": f"mean warm latency <= {MAX_MEAN_MS / 1000:g} s per question per task; "
        "engine step and time budgets simulated exactly",
        "history": "a first dev run used cost-only tie-breaks and chose a medium-model math "
        "start at ~22.6 s/question; the latency eligibility rule was added after that run",
        "points": {
            "tuned": {
                "selection": f"per task: best dev accuracy within {args.tolerance:g} question, "
                "then cheapest, then fastest",
                "tasks": tuned_tot["configs"],
            },
            "tuned-budget": {
                "selection": f"cheapest combination within {BUDGET_POINTS * 100:g} accuracy "
                "points of tuned on dev",
                "tasks": budget["configs"],
            },
        },
    }
    (ROOT / "configs" / "tuned_policy.json").write_text(
        json.dumps(policy, indent=1), encoding="utf-8"
    )
    for name, pt in (("tuned", tuned_tot), ("tuned-budget", budget)):
        print(
            f"\n{name:13s} dev acc={pt['accuracy']:.3f} cost/q=${pt['cost_per_query']:.6f} "
            f"ms/q={pt['ms_per_query']:.0f} large/q={pt['large_per_query']:.2f}\n  {pt['configs']}"
        )
    print(f"\ndev Pareto frontier ({len(pareto)} points of {len(curve)} combinations):")
    for p in pareto:
        print(
            f"  acc={p['accuracy']:.3f} cost/q=${p['cost_per_query']:.6f} "
            f"ms/q={p['ms_per_query']:.0f}"
        )


if __name__ == "__main__":
    main()
