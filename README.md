# NeuroRoute

<p align="center">
  <a href="https://huggingface.co/spaces/ayushhh1010/neuroroute"><img alt="Hugging Face Space" src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-live%20demo-FFD21E"></a>
  <a href="https://neuroroute-uhh2.onrender.com"><img alt="Render" src="https://img.shields.io/badge/Render-API-46E3B7?logo=render&logoColor=white"></a>
  <a href="https://github.com/ayushhh1010/neuroroute/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ayushhh1010/neuroroute/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="Free tiers only" src="https://img.shields.io/badge/cost-free%20tiers%20only-brightgreen">
  <img alt="SNH'26 AI track" src="https://img.shields.io/badge/SNH'26-SNH--AI--02-8A2BE2">
</p>

An adaptive inference router. NeuroRoute decides, for each query:

- which model tier to use;
- whether to retrieve evidence or run a tool;
- whether to verify the answer;
- when to stop.

It records the cost and latency of every step. Built for SNH'26 (AI track, problem SNH-AI-02).

[Live demo](https://huggingface.co/spaces/ayushhh1010/neuroroute) · [Results](#results) ·
[Run it locally](#run-it-locally) · [Disclosure](DISCLOSURE.md) · [QA report](qa/report/REPORT.md)

<p align="center">
  <a href="https://huggingface.co/spaces/ayushhh1010/neuroroute"><img src="docs/demo_trace.jpg" alt="A recorded math run in the demo: plan, small-model program, sandbox, self-consistency, verifier, then the answer with latency and cost"></a>
</p>

Everything runs on free tiers. Small and medium models run locally through Ollama. The large model
and the verifier run on Groq's free tier, and vision uses Gemini's.

## Results

Test split: 200 held-out questions (67 NQ-Open fact, 67 HotpotQA multi-hop, 66 GSM8K math).
Accuracy has a 95% bootstrap CI. Cost is estimated at list prices; local models count as $0.
Latency is warm compute time.

| Policy | Accuracy (95% CI) | Fact | Multi-hop | Math | Cost / 1k q | p50 | p95 | Large calls / q |
|---|---|---|---|---|---|---|---|---|
| **NeuroRoute (tuned)** | **63.5%** (56.5–70.5) | 39% | 57% | 95% | $0.225 | 1.35 s | 4.84 s | 0.83 |
| **NeuroRoute (budget)** | **61.5%** (54.5–68.0) | 39% | 51% | 95% | $0.153 | 1.60 s | 5.70 s | 0.53 |
| Always large | 63.5% (57.0–70.0) | 39% | 57% | 95% | $0.233 | 0.79 s | 2.08 s | 1.00 |
| NeuroRoute (untuned rules) | 50.0% (43.5–57.0) | 15% | 52% | 83% | $0.048 | 1.56 s | 40.4 s | 0.12 |
| Always medium | 43.5% (36.5–50.5) | 25% | 46% | 59% | $0 | 1.87 s | 13.8 s | 0 |
| Cascade (start small) | 42.0% (35.5–49.0) | 15% | 37% | 74% | $0.027 | 0.74 s | 29.2 s | 0.03 |
| Always small | 36.5% (30.0–43.0) | 18% | 37% | 55% | $0 | 0.83 s | 2.39 s | 0 |

Paired comparison against always-large on the same 200 questions (`eval/stats.py`):

| Policy | Accuracy difference (95% CI) | Questions it wins / loses | McNemar p | Cost vs always-large |
|---|---|---|---|---|
| tuned | +0.0 pts (0.0, 0.0) | 0 / 0 | 1.0 | 0.97× |
| budget | −2.0 pts (−5.0, +0.5) | 2 / 6 | 0.29 | 0.65× |
| untuned rules | −13.5 pts (−19.0, −8.5) | 2 / 29 | <0.001 | 0.21× |

What these numbers say:

- **At equal accuracy, routing saves almost nothing on this set.** The tuned policy answers
  exactly the questions always-large answers. On fact and multi-hop questions, tuning found that
  agreement among the small model's three samples does not predict whether the answer is right, and
  every cheaper setting scored more than one question lower on dev. So the tuned policy starts
  those questions on the large model. It routes only on math: the small
  model writes Python, the verifier checks every answer, and a failed check jumps straight to the
  large model. That saves 3% of cost and adds latency.
- **The budget point is where routing pays.** It gives up 2 points, which is not a significant
  difference, for 35% lower cost. It does so by starting multi-hop questions on the medium model.
- **The untuned rules were overconfident.** The small model often gave the same wrong answer in all
  three samples. The rules treated that as certainty, stopped early and skipped the verifier, which
  cost 13.5 points.
- **There is little headroom at the top.** A perfect router choosing among these rungs would score
  at most 67% on test.

All settings were fitted on the 100-question dev split, and test was run once. See
[DISCLOSURE.md](DISCLOSURE.md) for exactly what was held out and what was seen when.

## How it works

```
query ─► estimator ─► planner ─► executor ─► checks ─► stop, or escalate one rung (or to the top)
         task type,   start rung   model /    self-consistency (3 samples),
         difficulty,  on the task  retrieval /  verifier model,
         risk         ladder       tool       step / time / cost budgets
```

- **Estimator** (`src/neuroroute/estimator.py`): a TF-IDF and logistic-regression task classifier.
  It is trained only on rows outside the eval set. Hand-written features add difficulty and risk
  scores.
- **Ladders** (`src/neuroroute/planner.py`):
  - fact: small, closed-book → small + Wikipedia → medium + Wikipedia → large + Wikipedia
  - multi-hop: small, medium, then large, each with two-hop BM25 over the 66,581-paragraph
    HotpotQA corpus
  - math: small writes Python (run in a sandbox) → medium writes Python → large chain-of-thought

  Pure arithmetic skips the ladder and goes to an exact calculator. Images go to the vision model.
  Audio is transcribed, then routed as text.
- **Policies**:
  - `RulesPolicy`: hand-set thresholds.
  - `TunedPolicy`: settings per predicted task, read from `configs/tuned_policy.json`.
- **Executor** (`src/neuroroute/engine.py`): streams one event per step (plan, step start and end,
  escalate, final), so the UI shows the route as it runs.

## Run it locally

Requirements:

- Python 3.11 with [uv](https://docs.astral.sh/uv/);
- [Ollama](https://ollama.com), for the local tiers;
- Node 22, only to build the web UI;
- a free Groq API key and a free Gemini API key.

1. Install the Python dependencies:

   ```powershell
   uv sync
   ```

2. Pull the two local models:

   ```powershell
   ollama pull qwen3:1.7b
   ```
   ```powershell
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ```

3. Set your API keys for this shell:

   ```powershell
   $env:GROQ_API_KEY = "<your Groq key>"; $env:GEMINI_API_KEY = "<your Gemini key>"
   ```

4. Build the BM25 corpus once. It is not in git; the build checks it against the evaluated corpus's
   hash.

   ```powershell
   uv run --group eval python eval/build_sets.py --corpus-only
   ```

5. Ask one question from the command line. It prints the full route:

   ```powershell
   uv run neuroroute ask "Which river flows through the capital of France?"
   ```

6. To use the web UI, build it, then start the API and UI on http://localhost:8000:

   ```powershell
   cd web; npm ci; npm run build; cd ..
   ```
   ```powershell
   uv run neuroroute-server
   ```

`neuroroute ask` also accepts:

- `--policy`: `tuned` (default), `tuned-budget` or `rules`;
- `--profile hosted`: API-only tiers;
- `--image FILE` and `--audio FILE`;
- `--json`: print the raw events.

The web UI has three tabs:

- **Ask live**: send your own question and watch the route stream in.
- **Recorded runs**: replay any test question's recorded trace.
- **Results**: the table above, plus an accuracy-versus-cost chart.

## Reproduce the evaluation

The eval spends free API quota once, then replays everything offline:

1. **Sweep.** Every rung runs on every question, and every model call is cached under `.cache/`.
2. **Replay.** Each policy is replayed from that cache with `--offline`, where a cache miss is an
   error, never a live call.

These are the commands behind the reported numbers, as recorded in `results/runs/meta.jsonl`. Run
them from the repository root, in order:

1. Sweep all 300 questions. The first command runs the rungs that don't use Wikipedia; the second
   adds the Wikipedia rungs. If Groq's daily free quota runs out, run the same command again the
   next day: it resumes where it stopped.

   ```powershell
   uv run python eval/run.py --policies sweep --split all --tiers small,medium,large --no-wiki --concurrency 2
   ```
   ```powershell
   uv run python eval/run.py --policies sweep --split all --tiers small,medium,large --concurrency 2
   ```
2. Add verifier scores for math rows the sweep did not verify:

   ```powershell
   uv run python eval/verify_extra.py --tasks math
   ```
3. Tune on dev only. This writes `configs/tuned_policy.json`:

   ```powershell
   uv run python eval/tune.py
   ```
4. Replay the policies offline. The baselines and untuned rules were replayed before tuning, on all
   300 questions; the tuned policies after tuning, once on dev and once on test:

   ```powershell
   uv run python eval/run.py --policies rules,cascade,always-small,always-medium,always-large --split all --offline --concurrency 4
   ```
   ```powershell
   uv run python eval/run.py --policies tuned,tuned-budget --split dev --offline --concurrency 4
   ```
   ```powershell
   uv run python eval/run.py --policies tuned,tuned-budget --split test --offline --concurrency 4
   ```
5. Run the paired statistics, then export the results for the web UI:

   ```powershell
   uv run python eval/stats.py --split test --reference always-large
   ```
   ```powershell
   uv run python eval/export_web.py --split test
   ```

The raw per-question rows behind every number are in `results/runs/`. Each run's command line,
config hash and live-call count is in `results/runs/meta.jsonl`.

## Hosted demo

There are two pieces, both on free plans:

- **Static demo** ([Hugging Face Space](https://huggingface.co/spaces/ayushhh1010/neuroroute)).
  This is the built web app with the recorded traces and results, and it is always on. It makes no
  model calls itself; its "Ask live" tab sends questions to the Render service below.
- **Live queries** ([Render free web service](https://neuroroute-uhh2.onrender.com)). The
  `Dockerfile` serves the API and the UI from one container. It runs the `hosted` profile, with every tier on a free API because Render has no GPU.
  `render.yaml` is a Render Blueprint: create the Blueprint from this repository and Render asks
  for `GROQ_API_KEY` and `GEMINI_API_KEY`.

Render's free plan has 0.1 CPU and 512 MB of RAM, and the service sleeps after 15 minutes without
traffic. To fit, the image prebuilds the BM25 index at build time instead of at start-up.

Measured locally in the same image with the same limits (`--cpus 0.1 --memory 512m`):

- the server was ready 56–68 s after start, so the first request after a sleep can take Render's
  own wake-up time plus about a minute;
- peak memory was 260 MB across a fact question, a multi-hop question, a math question and an
  image question.

To package the static demo, run:

```powershell
uv run python scripts/build_space.py --api-url https://<your-service>.onrender.com
```

This writes `build/space/`, which is uploaded as the Space's whole repository. Leave out
`--api-url` for a replay-only Space. The backend URL is stored in the Space's `config.json`, so it
can be changed there later without a rebuild. When the page opens, it checks the backend for up to
3 minutes while a sleeping Render instance wakes. Until the backend answers, it stays in replay
mode.

Guards on the public server (all set under `server:` in `configs/default.yaml`):

- 6 queries per minute and 60 per day for each client IP;
- 300 live queries per day across everyone;
- 4 queries at once;
- up to 1,000 characters of text, 4 MB per image and 10 MB per audio file.

These keep the demo from using up the free quotas. On Render, the per-client limits key on the
`CF-Connecting-IP` header (`NEUROROUTE_CLIENT_IP_HEADER` in `render.yaml`). Render's
`X-Forwarded-For` keeps whatever the caller sent, so it can be spoofed. If that header turns out
to be absent on a web service, every visitor shares one client's limit. `/api/health` reports
`client_ip_header.present` (whether the header arrived, never the address itself), so this can be
checked from outside. The global daily cap holds either way.

The hosted profile uses different small and medium models from the evaluated local profile, so its
answers are not the measured system's.

## Repository layout

| Path | Contents |
|---|---|
| `src/neuroroute/` | The router: estimator, planner, engine, LLM client with cache and pacing, retrieval, tools, verifier |
| `src/neuroroute/server/` | FastAPI server: server-sent event streaming, rate limits, quota |
| `web/` | React and TypeScript UI (Vite) |
| `eval/` | Dataset build, sweep and replay runner, tuner, statistics, web export |
| `configs/` | Tiers, prices, thresholds, server limits, tuned policy, UI presets |
| `data/` | Frozen eval questions and split ids (the corpus is rebuilt, not stored) |
| `models/` | Trained estimator |
| `results/` | Per-question eval rows, tuning outputs, paired statistics |
| `tests/` | Offline tests with stub models (`uv run pytest`) |
| `scripts/` | Static Hugging Face Space packaging |
| `.github/workflows/` | CI: ruff, the tests, and the web build, on every push and pull request |

## License

MIT for the code. The datasets keep their own licenses, listed in [DISCLOSURE.md](DISCLOSURE.md).
