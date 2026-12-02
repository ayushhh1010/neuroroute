"""Command line: `neuroroute ask "question"` runs one query and prints its route."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import mimetypes
from pathlib import Path

from neuroroute.config import load_settings
from neuroroute.core.types import Query
from neuroroute.engine import Engine
from neuroroute.estimator import Estimator
from neuroroute.llm.client import LLMClient
from neuroroute.planner import Policy, RulesPolicy, TunedPolicy


def build_engine(profile: str | None = None, policy: str = "tuned") -> Engine:
    settings = load_settings(profile=profile)
    chosen: Policy = RulesPolicy(settings) if policy == "rules" else TunedPolicy(policy)
    return Engine(
        settings,
        LLMClient(settings),
        Estimator.from_dir(settings.path("models_dir")),
        chosen,
    )


def _query(args: argparse.Namespace) -> Query:
    q = Query(id="cli", text=args.question or "")
    if args.image:
        q.image = Path(args.image).read_bytes()
        q.image_mime = mimetypes.guess_type(args.image)[0] or "image/png"
    if args.audio:
        q.audio = Path(args.audio).read_bytes()
        q.audio_filename = Path(args.audio).name
    return q


async def _ask(args: argparse.Namespace, q: Query) -> None:
    engine = build_engine(args.profile, args.policy)
    try:
        async for ev in engine.stream(q):
            t = ev["type"]
            if args.json:
                print(json.dumps(ev, default=str))
            elif t == "plan":
                print(f"plan  : {ev['plan']['rationale']}")
            elif t == "step_end":
                r = ev["result"]
                s = r["step"]
                label = f"{s['kind']}:{s['target']}" + (
                    f":{s['params']['mode']}" if s["params"].get("mode") else ""
                )
                extra = f" conf={r['confidence']:.2f}" if r["confidence"] is not None else ""
                err = f"  ERROR {r['error'][:80]}" if r["error"] else ""
                print(
                    f"  {r['index']:>2} {label:28s} {r['latency_ms']:8.0f} ms  "
                    f"${r['cost_usd']:.6f}{extra}  -> {str(r['output'])[:60]!r}{err}"
                )
            elif t == "escalate":
                print(f"  ^^ escalate {ev['from']} -> {ev['to']} (confidence {ev['confidence']})")
            elif t == "final":
                r = ev["result"]
                print(
                    f"answer: {r['answer']!r}  confidence={r['confidence']}  "
                    f"stop={r['stop_reason']}"
                    f"\nroute : {r['route']}\ntotal : {r['latency_ms']:.0f} ms warm "
                    f"(+{r['load_ms']:.0f} ms model load), ${r['cost_usd']:.6f}, "
                    f"large calls={r['large_calls']}"
                )
    finally:
        await engine.aclose()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="neuroroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="route one query and print its trace")
    ask.add_argument("question", nargs="?", default="")
    ask.add_argument("--image")
    ask.add_argument("--audio")
    ask.add_argument("--profile", choices=["local", "hosted"])
    ask.add_argument(
        "--policy",
        choices=["tuned", "tuned-budget", "rules"],
        default="tuned",
        help="routing policy (tuned settings come from configs/tuned_policy.json)",
    )
    ask.add_argument("--json", action="store_true", help="print raw events")
    args = ap.parse_args()
    if args.cmd == "ask":
        asyncio.run(_ask(args, _query(args)))


if __name__ == "__main__":
    main()
