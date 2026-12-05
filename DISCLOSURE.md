# Disclosure

This file states how NeuroRoute was built and evaluated, including the parts that could weaken
the results, so a reader can judge them.

## AI tools used to build it

- **Claude Code** (Anthropic's coding agent) wrote the code, tests, eval scripts, web UI,
  Dockerfile and documentation in this repository, working from the project's PRD and engineering
  plan. It proposed the design choices not listed below.
- **Ayush Kumar** set these requirements and made these choices:
  - build the PRD to production level, using free tiers only, with no assumptions made without
    asking;
  - scope: code, tests and a hosted demo;
  - UI: FastAPI and React;
  - large tier: `gpt-oss-120b`. Ayush first named a Qwen 27B verifier. On the verifier question,
    Ayush's answer was "I need everything free", and the verifier became `gpt-oss-20b` on Groq's
    free tier.
  - approved downloading the models and datasets;
  - approved naming the repository URL in the Wikipedia User-Agent;
  - asked for the routing policy to be tuned.

  Ayush delegated the remaining design decisions to the agent, including the hosting plan
  (static Hugging Face Space plus Render). Ayush created the GitHub repository, the Hugging Face
  Space, all accounts and API keys, and ran every `git commit` and `git push`. The agent never
  commits or pushes.
- The AI agent ran the evaluation commands on Ayush's machine. All numbers in this repository come
  from those logged runs: `results/runs/*.jsonl` and `results/runs/meta.jsonl`, which records the
  command line, config hash and live-call count of every run. None were typed in by hand.

## AI models the system itself calls

NeuroRoute is a router over language models. At run time it calls:

| Role | Local profile (used for all reported results) | Hosted profile (public demo) |
|---|---|---|
| small | `qwen3:1.7b` via Ollama | `gemini-3.5-flash-lite` (Gemini API) |
| medium | `qwen3:4b-instruct-2507-q4_K_M` via Ollama | `openai/gpt-oss-20b` (Groq) |
| large | `openai/gpt-oss-120b` (Groq) | same |
| verifier | `openai/gpt-oss-20b` (Groq) | same |
| vision | `gemini-3.5-flash-lite` | same |
| audio | `whisper-large-v3-turbo` (Groq) | same |

The Gemini tier was first set to `gemini-2.5-flash-lite`. On 2026-12-02 Google's API answered that
model is "no longer available to new users", so it was replaced by `gemini-3.5-flash-lite`. No
evaluated run called Gemini: the eval is text-only and runs with fallbacks off. The run logs in
`results/runs/meta.jsonl` still list the old model name in their tier map.

All calls use free tiers or local hardware. The cost figures are estimates at the providers'
list prices (`configs/default.yaml`, checked 2026-12-02), with local models at $0. Nobody was
billed.

**The hosted demo is not the evaluated system.** Its small and medium tiers are different models,
because the free host has no GPU. Its answers and costs will differ from the results tables.

## Evaluation integrity

What was held out and how:

- **Frozen split.** `eval/build_sets.py` drew 300 questions with a fixed seed: 100 NQ-Open, 100
  HotpotQA and 100 GSM8K. It split them into 100 dev and 200 test questions and wrote the ids to
  `data/split_ids.json`, which is committed. The script refuses to overwrite that file.
- **Fitting.** Every tuned setting was chosen on the **dev** split only:
  - each task's starting rung;
  - when to call the verifier;
  - the stop threshold;
  - the escalation rule.

  `eval/tune.py` filters to dev rows before it searches.
- **One test run.** The tuned and budget policies were each run once on the 200 test questions.
  Those are the numbers reported. Nothing was changed after seeing them.

Ways test information was visible before or during tuning:

1. **Shared sweep.** The rung sweep called every model rung on all 300 questions, dev and test, so
   that every policy could be replayed offline from one cache. That cache holds test answers. The
   tuner does not read them, but they exist.
2. **Combined replays.** Before tuning, the baselines and the untuned rule policy were replayed on
   all 300 questions together. Their combined accuracy was seen, for example 49.3% for the untuned
   rules against 65.0% for always-large. The failure analysis that motivated tuning was done on
   these combined replays. It found that the small model's three samples could agree unanimously
   on a wrong answer, so the policy stopped early and skipped the verifier.
3. **Oracle accuracy.** The best possible accuracy for any policy on these rungs (a question counts
   as correct if any rung answers it correctly) was computed for both splits: 68% on dev and 67% on
   test.
4. **Latency rule.** The first tuning run broke ties by cost alone. On dev it picked a medium-model
   start for math, which takes about 22.6 s per question on the 4 GB laptop GPU. A rule was then
   added: a setting is eligible only if its mean warm latency is at most 10 s per question for that
   task. That rule was a design change made after a dev run, not after a test run. The history is
   recorded in `configs/tuned_policy.json`.

Prompts, retrieval settings and model choices were not changed after the sweep, since any change
would invalidate the cache keys.

Changes made after the test run, for the public demo, none of which changes a reported number:

- **Sandbox hardening.** Three ways for generated code to get past the import check were found and
  closed: a module that an allowed module re-exports (`fractions.sys`), dunder names such as
  `__loader__`, and generator frame attributes. The child process now also runs without `open`,
  `exec` and similar builtins. `datetime` and `calendar` were added to the allowed imports. All
  469 programs in the eval cache were re-run before and after: every output is identical.
- **Time budget.** A run that is out of time but has no answer yet now tries one more rung instead
  of returning nothing. No evaluated run ever stopped on the time budget.
- **Live-server waits.** The demo server caps retries (3 attempts, at most 10 s apart) and provider
  timeouts (30 s), so a rate-limited call fails fast and the router escalates. The eval settings
  are unchanged.
- **Calculator.** Digits joined by `-` or `/` with no spaces (`9-1-1`, `12/25/2024`, `24/7`) and
  `a + b%` no longer count as pure arithmetic; they go to the model. Results print exactly where
  a finite decimal exists, otherwise to 12 significant digits, never in scientific notation. No
  eval question is pure arithmetic under either version, so the calculator never ran in the eval.
- **Plan text.** For high-risk questions, the plan now says whether the verifier will actually
  run, instead of always claiming it will.
- **Fixes from the QA pass** (`qa/report/REPORT.md`). Each was reproduced against the fake LLM
  before the fix and has a regression test after it:
  - *Sandbox.* `match`/`case` statements are rejected (class patterns read attributes by name, a
    way past the attribute check), and so are strings with attribute or index format fields such
    as `'{0.x}'`. Output is read in a bounded way instead of buffered whole, the child's memory
    limit is 256 MB, and only one child runs at a time. All 469 cached eval programs pass the new
    check unchanged.
  - *Self-consistency.* A sample whose call failed now counts as a missing vote, not as agreement,
    so one surviving answer out of three no longer scores 1.0. No logged eval run (3,265 rows) had
    a failed sample.
  - *Provider responses.* A malformed body (bad JSON, missing fields) is a retryable provider error
    and the router escalates past it, instead of the query failing with no final answer. An empty
    reply is an error, not a blank answer. `Retry-After` values that are negative or not finite
    are ignored, and HTTP error bodies go to the log, not to the user.
  - *Verifier parsing.* When the verifier does not answer in the `P(correct)=x` form, only a bare
    number counts; a stray `1` in prose ("there is 1 error") no longer reads as P = 1. Every
    verifier output in the eval cache parses to the same value under both versions.
  - *Caches.* A corrupt model-cache or Wikipedia-cache entry counts as a miss. Empty Wikipedia
    results are not cached, cache files are written atomically, and Wikipedia retry waits are
    capped at 5 s.
  - *Server.* The per-IP rate limiter forgets idle clients, so its memory stays bounded. A request
    over the daily quota is refused before it uses a rate-limit slot. Responses carry security
    headers (CSP, `nosniff`, `no-referrer`, `DENY` framing), and validation errors use the same
    `{"error": ...}` shape as the other errors.
  - *Calculator.* Domain and overflow errors (`sqrt(-4)`, `0**-1`, huge powers) are reported as
    calculator errors and hand the question to the model.
  - *Vision.* A failed vision call stops with `vision_failed`, not `vision_answer`.

  Two QA findings are left open: an answer whose first line is a lead-in ("The author is:") is
  taken as that line, and a retry with doubled output tokens that is set up on the final attempt
  is never sent, so the caller sees the earlier rate-limit error.

## Data

| Dataset | Use | License (from its Hugging Face dataset card) |
|---|---|---|
| NQ-Open (`google-research-datasets/nq_open`) | 100 easy fact questions | CC BY-SA 3.0 |
| HotpotQA distractor (`hotpotqa/hotpot_qa`) | 100 multi-hop questions; BM25 corpus from all validation paragraphs | CC BY-SA 4.0 |
| GSM8K (`openai/gsm8k`) | 100 math word problems | MIT |

The estimator's training rows come only from rows that are not eval questions:
- GSM8K train;
- NQ-Open and HotpotQA validation rows outside the 300.

Fact questions retrieve live Wikipedia passages through the public MediaWiki API. The User-Agent
names this repository, the client is limited to one request at a time, and responses are cached.
