"""Package the web UI as a static Hugging Face Space.

The Space serves the built React app with the recorded test traces and results. It makes no model
calls. If ``--api-url`` names a live backend (the Render service), the app's "Ask live" tab sends
questions there; otherwise the app stays in replay mode.

    uv run python scripts/build_space.py [--api-url https://<service>.onrender.com]

Output: ``build/space/`` (git-ignored), ready to upload as the Space's whole repository:

    hf upload <user>/<space> build/space . --repo-type space

The backend URL lives in ``config.json`` in the output, so it can be changed later on the Space
without rebuilding.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
REPO_URL = "https://github.com/ayushhh1010/neuroroute"

SPACE_README = """---
title: NeuroRoute
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
license: mit
short_description: Adaptive inference router, with recorded eval traces
datasets:
  - google-research-datasets/nq_open
  - hotpotqa/hotpot_qa
  - openai/gsm8k
---

# NeuroRoute

An adaptive inference router: for each question it picks the model tier, whether to retrieve
evidence or run a tool, whether to verify, and when to stop.

This Space shows:

- **Recorded runs**: the route the tuned policy took on each of the 200 held-out test questions,
  replayed step by step from the evaluation logs.
- **Results**: accuracy, cost and latency of every policy on the test split.
{live_line}
Code, evaluation and how the numbers were produced: {repo}
"""

LIVE_LINE = (
    "- **Ask live**: your own question, answered by the live backend on free-tier APIs. It sleeps "
    "when idle, so the first question can take a minute or two. The page falls back to replay mode "
    "if the backend is unreachable.\n"
)


def npm() -> str:
    exe = shutil.which("npm")
    if exe is None:
        sys.exit("npm not found: install Node 22 to build the web UI")
    return exe


def build(api_url: str, out: Path) -> None:
    if not (WEB / "public" / "data" / "traces.json").exists():
        sys.exit("web/public/data/traces.json is missing: run eval/export_web.py first")
    if not (WEB / "node_modules").exists():
        subprocess.run([npm(), "ci"], cwd=WEB, check=True)
    # VITE_API_URL must be unset so the app reads config.json at run time.
    env = {k: v for k, v in os.environ.items() if k != "VITE_API_URL"}
    subprocess.run([npm(), "run", "build"], cwd=WEB, check=True, env=env)

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB / "dist", out)
    (out / "config.json").write_text(json.dumps({"api_url": api_url}, indent=2) + "\n", "utf-8")
    readme = SPACE_README.format(live_line=LIVE_LINE if api_url else "", repo=REPO_URL)
    (out / "README.md").write_text(readme, "utf-8")

    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    size = sum((out / f).stat().st_size for f in files)
    print(f"wrote {len(files)} files ({size / 1e6:.1f} MB) to {out}")
    print(f"live backend: {api_url or 'none (replay only)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--api-url", default="", help="live backend base URL, e.g. the Render service")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "space")
    args = ap.parse_args()
    url = args.api_url.strip().rstrip("/")
    if url and not url.startswith("https://"):
        sys.exit("--api-url must be an https:// URL (the Space is served over https)")
    build(url, args.out)


if __name__ == "__main__":
    main()
