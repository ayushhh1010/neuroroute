# Phase 0: system map, feature inventory, risk register, test plan

Target: NeuroRoute at commit `4be5f1a` (the code Render runs). Baseline: `uv run pytest`: 127 passed, ruff clean.

## What NeuroRoute is, and what it is not

NeuroRoute is a fixed-ladder model router, not a general function-calling agent:

- **No tool registry.** It has four built-in tools: an exact calculator, a Python sandbox, Wikipedia search and BM25 search. None can be registered or changed at run time.
- **No JSON tool-call arguments.** The only model-produced "arguments" are:
  - the Python program in program-of-thought mode, which is extracted from a fenced code block;
  - a probability parsed from the verifier's text.
- **No multi-turn conversation.** Each `/api/ask` is a single request with no session or history.

Several prompt categories assume a function-calling agent: B (tool registry and schemas), the JSON half of D, `tool_call_id` integrity in F, and the session and history items. Those are mapped to their closest real counterparts below. Where no counterpart exists, they are reported as not applicable, with the reason.

## Components

| Component | File | Role |
|---|---|---|
| HTTP server | `src/neuroroute/server/app.py` | FastAPI: `/api/health`, `/api/presets`, `POST /api/ask` (multipart, SSE response), static UI at `/` |
| Guard rails | `src/neuroroute/server/guard.py` | In-memory per-client rate limit (per minute and per UTC day), global daily quota |
| Estimator | `src/neuroroute/estimator.py` | TF-IDF + logistic-regression task classifier (`models/estimator.joblib`); hand-written features: difficulty, risk, arithmetic-only |
| Planner and policies | `src/neuroroute/planner.py` | Ladders per task; `RulesPolicy` and `TunedPolicy` (`configs/tuned_policy.json`); plan rationale |
| Engine | `src/neuroroute/engine.py` | Runs rungs: retrieve → model → sandbox → self-consistency → verifier → stop or escalate; budgets |
| LLM client | `src/neuroroute/llm/client.py` | Disk cache, concurrency semaphores, retry with backoff, TPM pacing, named fallbacks, cost |
| Providers | `src/neuroroute/llm/providers.py` | Ollama, Groq chat, Groq Whisper, Gemini, and a stub provider for tests |
| Cache | `src/neuroroute/llm/cache.py` | Content-addressed JSON files keyed by provider, model, messages, params and media hashes |
| Calculator | `src/neuroroute/tools/calc.py` | Arithmetic-only detection and AST arithmetic over exact fractions |
| Sandbox | `src/neuroroute/tools/py_sandbox.py` | AST allowlist plus a `python -I -S` child with restricted builtins, a 2 s timeout and POSIX rlimits |
| Retrieval | `src/neuroroute/retrieve/{bm25,wiki}.py` | BM25 over 66,581 HotpotQA paragraphs (prebuilt index); MediaWiki API with an on-disk cache |
| Answer handling | `src/neuroroute/answers.py`, `scoring.py`, `verify.py` | Short-answer cleanup, number extraction, sample agreement, verifier probability parsing |
| Web UI | `web/src/*` | React: Ask live, Recorded runs, Results; reads `config.json` for the backend URL |
| CLI | `src/neuroroute/cli.py` | `neuroroute ask` |
| Eval | `eval/*.py` | Offline sweep, replay, tune and stats; not exposed to users |

## Request lifecycle (`POST /api/ask`)

1. The multipart body is parsed by Starlette before the handler runs, with files spooled to disk.
2. The handler checks inputs: text length ≤ 1000 characters (413), not both an image and audio (400), the image MIME type (415), the audio file extension (415), and file size via `_read_limited` (413). It returns 400 if all inputs are empty.
3. The per-client rate limit is applied (429). The client key is `NEUROROUTE_CLIENT_IP_HEADER`, then `X-Forwarded-For` when `TRUST_PROXY=1`, then the socket address.
4. Engine readiness is checked (503).
5. A concurrency slot is acquired, waiting up to 15 s (503).
6. The global daily quota is taken (429).
7. A `StreamingResponse` with `engine.stream(q)` starts:
   1. `start` event.
   2. If the input is audio: Whisper transcription.
   3. `scores` event from the estimator.
   4. `plan` event from the planner.
   5. One of three routes:
      - **vision:** one Gemini call, then stop;
      - **calculator:** stop;
      - **ladder:** `[retrieve] → model → [sandbox] → [self-consistency ×2 more samples] → [verifier] → confidence`, then stop or escalate. Budgets on steps, cost and time are checked before each rung.
   6. `final` event.
   7. Any exception becomes an SSE `error` event. The HTTP status is already 200 by then.

The slot is released from the generator's `finally` and from a background task.

## Trust boundaries

1. **Browser → server:** untrusted text, image and audio, plus headers (IP).
2. **Server → model provider:** the user's text goes into prompts. Model output is untrusted: the program-of-thought code runs in the sandbox, and answers are rendered in the UI.
3. **Server → Wikipedia:** fetched passages are untrusted text inside RAG prompts (indirect injection).
4. **Sandbox child ↔ server process:** the most important boundary, because the server process holds the API keys in its environment.
5. **Disk caches** (`.cache/llm`, `.cache/wiki`): shared by every user, and trusted on read.

## Entry points and configuration

- **HTTP endpoints:** `GET /api/health`, `GET /api/presets`, `POST /api/ask`, `GET /*` (static).
- **CLI:** `neuroroute ask`.
- **Scripts:** `scripts/build_space.py`, `eval/*`.
- **Environment variables:** `NEUROROUTE_PROFILE`, `NEUROROUTE_POLICY`, `NEUROROUTE_CORS_ORIGINS`, `NEUROROUTE_TRUST_PROXY`, `NEUROROUTE_CLIENT_IP_HEADER`, `NEUROROUTE_CONFIG`, `NEUROROUTE_ROOT`, `NEUROROUTE_NO_CACHE`, `PORT`, `HOST`, `GROQ_API_KEY`, `GEMINI_API_KEY`, and `VITE_API_URL` (build time).
- **Config** (`configs/default.yaml`): tiers per profile, fallbacks, providers (URL, timeout), retry, generation, router thresholds, budget (8 steps, $0.01, 60 s), server limits, retrieval and tool settings, prices.

## Feature inventory, including paths no normal test reaches

- **Routes:**
  - calculator;
  - vision;
  - audio transcription, then routing as text;
  - fact ladder (closed-book, then Wikipedia RAG);
  - multi-hop ladder (BM25 two-hop RAG);
  - math ladder (program of thought, then chain of thought).
- **Checks:** self-consistency (3 samples), verifier (never, split or always, plus the high-risk rule), and confidence combination.
- **Escalation:** next rung, or straight to the top; policy-specific thresholds.
- **Budgets:**
  - steps, cost and time, checked between rungs;
  - "the first rung always runs";
  - "no answer yet → one more rung", for the time budget only.
- **Client:**
  - cache, including the offline mode the eval uses;
  - retry for retryable statuses (408, 409, 425, 429 and 5xx) and transport errors, honouring `retry-after`, giving up when `retry-after` exceeds the cap;
  - token-based pacing for Groq;
  - fallback to a named model on `ProviderError`;
  - one retry with a doubled token budget for reasoning models that run out of tokens while thinking (empty text, `finish_reason == "length"`).
- **Server:**
  - CORS (`*` by default);
  - client-IP header;
  - shorter live-server retries and timeouts (`interactive_settings`);
  - slot release on client disconnect;
  - static UI.
- **Wikipedia:** global lock (concurrency 1), 3 attempts, `retry-after`, error on HTTP 4xx, on-disk cache including empty results.
- **Sandbox:** AST rules, restricted builtins, import hook, 2 s timeout, output truncation, POSIX rlimits (CPU 2 s, address space 512 MB, file size 0).
- **Rarely reached paths** (priority targets):
  - fallback switching;
  - the doubled-token retry when it lands on the last attempt;
  - the `assert last is not None` path;
  - `tool_failed` from the calculator;
  - `transcription_failed`;
  - a vision error;
  - the corrupt-cache branches (LLM and Wikipedia);
  - the rate-limiter memory cleanup;
  - the day rollover in both guards;
  - an unknown policy name;
  - the heuristic estimator when the model file is missing.

## Risk register (top 15, ranked by likelihood × impact on the public demo)

| # | Risk | Why it is likely |
|---|---|---|
| R1 | Sandbox output flood fills the server's memory | `subprocess.run(capture_output=True)` buffers all child output before truncating; a 2 s child can print hundreds of MB, and the host has 512 MB |
| R2 | Sandbox child memory kills the server container | The child's address-space limit is 512 MB, the container's is 512 MB, and the server already uses about 260 MB; up to 4 concurrent children |
| R3 | A remaining sandbox escape under the new AST rules | Three escapes were found yesterday; a denylist of attribute names is easy to miss something in |
| R4 | A malformed provider response (HTTP 200, not JSON, or the wrong shape) fails the whole query | `resp.json()` and `.get` on a list raise outside `ProviderError`; only `ProviderError` is caught |
| R5 | The verifier probability parser misreads text, giving false confidence | The fallback takes any standalone 0 or 1 ("Step 1"); a wrong answer can be stopped as confident |
| R6 | A client disconnect does not stop provider spending | Relies on Starlette cancelling the generator; the self-consistency loop is sequential |
| R7 | Upload size is enforced only after the whole body is parsed | Starlette spools the full multipart body before `_read_limited` |
| R8 | Wikipedia stalls or poisons fact queries | Unbounded `retry-after` under a global lock; non-atomic cache write; empty results cached forever |
| R9 | Guard-rail accounting is wrong | The memory cleanup can only remove keys with empty deques, which never exist; a 503 or 429 still uses up the per-client limit; failed queries use up the global quota |
| R10 | Retry edge cases | The doubled-token retry and the final `assert`; retry storms across concurrent requests; the verifier's fallback is another provider |
| R11 | Time budget is not a real deadline | It is checked only between rungs; a rung's three samples run one after another |
| R12 | Answer extraction is silently wrong | First line only; last number; commas, negatives, percents |
| R13 | Estimator misroutes or the calculator mis-detects | Weak labels; regex detector |
| R14 | Cost accounting is wrong | Cost is computed from tokens even on cache hits; retried or doubled-token calls are not counted |
| R15 | UI robustness | SSE parsing of multi-line data; an `error` event; double submit; very long output; no security headers |

## Test plan (features × categories)

| Category | Mapped to | Method |
|---|---|---|
| A Smoke / end to end | every route through the HTTP server with fake providers; cold start; health | pytest + ASGI client (`qa/tests/test_a_smoke.py`) |
| B Registry / schemas | config validation: tiers, fallbacks, unknown policy, malformed `tuned_policy.json` and presets | pytest |
| C Routing | estimator and planner over a labelled set; metamorphic paraphrases; threshold boundaries | offline eval (`qa/eval`) |
| D Arguments | code extraction, the calculator expression, verifier probability, answer extraction | pytest + Hypothesis |
| E Tool execution | sandbox escapes, resource floods, timeouts, orphaned children; calculator abuse | pytest (Windows), plus a Linux Docker run for the rlimits |
| F Loop | escalation, budgets, steps and time, the self-consistency loop, and a top-tier error | pytest with the scripted fake |
| G Provider | every HTTP status, non-JSON bodies, timeouts, `retry-after`, fallback | pytest with an `httpx.MockTransport` fake transport (`qa/harness/fake_http.py`) |
| H Streaming | event order, a final or error event every time, disconnect mid-stream, slot release, multi-byte text | pytest + a real uvicorn server |
| I Cache / state | key coverage, cross-request leakage, corrupt files, read-only files | pytest |
| J Performance | concurrency 1/10/50 against fake providers; soak; memory under a 512 MB limit | uvicorn + an async load script; Docker |
| K Security | sandbox, injection (direct and indirect, through fake Wikipedia), SSRF surface, secret leakage, quota exhaustion, ReDoS, CORS, headers, dependency audit | pytest, `pip-audit`, `npm audit` |
| L Fuzzing | the `/api/ask` form fields, Hypothesis over the calculator and parsers | Hypothesis |
| M API contract | status codes, error schema, method errors, docs endpoints | pytest |
| N UI | browser pass against the local server with a fake engine | built-in browser |
| O Config / environment | missing keys, bad environment values, a fresh clone | pytest + a clone (CI already covers the clone) |
| P Observability | error logs, swallowed exceptions, leaked internals | pytest log capture |
| Q Cost / limits | token and cost totals across retries, cache hits and fallbacks; quota boundaries (limit − 1, limit, limit + 1) | pytest |
| Real API | a 5× smoke on the hosted profile, with a budget of at most 60 provider calls | `qa/real/smoke.py` |
