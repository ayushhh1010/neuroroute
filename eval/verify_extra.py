"""Add verifier scores to sweep rows the sweep did not verify, so the tuner can test policies
that verify every answer of a given kind (e.g. unanimous small-model math answers).

It calls ``verifier_score`` with exactly the arguments the engine would use for that rung
(question, majority answer, the rung's passages), so a later engine replay of a policy that
verifies these answers hits the same cache entries.

  uv run python eval/verify_extra.py --tasks math
Appends to results/runs/sweep_verify.jsonl; resumable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroroute.config import load_settings  # noqa: E402
from neuroroute.llm.client import LLMClient  # noqa: E402
from neuroroute.verify import verifier_score  # noqa: E402

RUNS = ROOT / "results" / "runs"


def signals(row: dict) -> tuple[float | None, float | None, list[str] | None]:
    sc = v = None
    passages = None
    for s in row["result"]["steps"]:
        if s["step"]["kind"] == "verify":
            if s["step"]["target"] == "self_consistency":
                sc = s["confidence"]
            else:
                v = s["confidence"]
    return sc, v, passages


async def main_async(tasks: set[str]) -> None:
    settings = load_settings()
    llm = LLMClient(settings, allow_fallback=False)
    questions = {
        json.loads(line)["id"]: json.loads(line)["text"]
        for line in (ROOT / "data" / "questions.jsonl").open(encoding="utf-8")
    }
    out = RUNS / "sweep_verify.jsonl"
    done = set()
    if out.exists():
        done = {(r["id"], r["rung"]) for r in map(json.loads, out.open(encoding="utf-8"))}
    todo = []
    for line in (RUNS / "sweep.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        sc, v, _ = signals(r)
        if r["task_pred"] not in tasks or sc is None or v is not None:
            continue  # top rungs (no checks) and rows already verified are skipped
        if (r["id"], r["rung"]) in done:
            continue
        if r["rung_label"].endswith(("wiki", "bm25")):
            raise SystemExit("retrieval rungs need their passages; extend this script first")
        todo.append(r)
    print(f"{len(todo)} rows to verify")
    sem = asyncio.Semaphore(2)

    async def one(r: dict) -> None:
        async with sem:
            v, call, err = await verifier_score(llm, questions[r["id"]], r["answer"], None)
        if err:
            print(f"  {r['id']} rung {r['rung']}: {err[:120]}")
            return
        rec = {
            "id": r["id"],
            "rung": r["rung"],
            "verifier": v,
            "cost_usd": call.cost_usd if call else 0.0,
            "latency_ms": call.completion.latency_ms if call else 0.0,
        }
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    try:
        await asyncio.gather(*(one(r) for r in todo))
    finally:
        await llm.aclose()
    print(f"live calls {llm.calls_made}, cache hits {llm.cache.hits}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", default="math")
    asyncio.run(main_async(set(ap.parse_args().tasks.split(","))))
