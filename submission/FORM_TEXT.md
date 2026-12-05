# NeuroRoute: submission form text

These go into the form at https://snh.hiringspectov.com/submission/ in its order.

**Field limits are unknown.** The form shows no character or word limits, so each long text also has a short version. If a box cuts the long text off, paste the short one.

| Form field | What to enter |
|---|---|
| Registration ID | yours |
| Project ID | yours (also type it on the deck's cover slide) |
| Full name | Ayush Kumar |
| Email ID, Mobile number | yours (deliberately not written in this file) |
| Problem statement | see below |
| Proposed solution | see below |
| Technologies used | see below |
| PPT (Drive link) | your Google Drive link to the exported PDF or PPTX, shared as "Anyone with the link: Viewer" |
| GitHub / source code repository link | https://github.com/ayushhh1010/neuroroute |
| Demo video | your YouTube (Unlisted) or Drive link, 5 minutes at most |

---

## Problem statement

The box has no hint text. The first line names the official challenge, so the field works whichever way it's meant.

### Long version

SNH-AI-02 · NeuroRoute: Self-Optimizing AI Inference Architecture

Most AI products run every request through one fixed pipeline: the same model, retrieval always on or always off, and no check on the answer. Easy lookups pay for a large model; hard questions never get the retrieval, tool or second opinion they need; and nothing decides when an answer is good enough to stop. The challenge is to design the computational pathway for each input: which model should run, whether retrieval is needed, whether vision, audio or an external tool is needed, whether another model should verify the answer, how much to spend, and when to stop.

Fixed pipelines force a bad trade-off. On our 200 held-out test questions, a fixed small model was right 36.5% of the time and a fixed large model 63.5%, paying the large-model price on every question. Confidence alone can't decide when to stop either: a rule-based router stopped 169 times at 0.99 mean confidence and was right only 47% of the time.

### Short version

SNH-AI-02 · NeuroRoute: Self-Optimizing AI Inference Architecture. AI systems run every request through one fixed pipeline, so easy questions overpay for a large model, hard ones miss retrieval, tools or verification, and nothing decides when to stop. On 200 held-out test questions, a fixed small model scored 36.5% and a fixed large model 63.5%, at full price on every question.

---

## Proposed solution

### Long version

NeuroRoute is an adaptive inference router. For every question it builds a plan, runs it step by step, and stops as soon as the answer can be trusted, or escalates to a stronger step when it can't.

1. **Estimate** (about 3 ms, no model call). A TF-IDF + logistic-regression classifier, trained on 4,500 rows kept apart from the evaluation, predicts the task (fact, multi-hop or math), difficulty and risk. Pure arithmetic goes straight to an exact calculator with no model.
2. **Plan.** Each task has a ladder of rungs from cheap to expensive:
   - Facts: small closed-book, then small, medium or large with live Wikipedia evidence.
   - Multi-hop: small, medium or large with BM25 search over 66,581 HotpotQA paragraphs.
   - Math: a small or medium model writes Python that a locked-down sandbox runs, then the large model with chain of thought.

   The policy picks the start rung, whether to verify, the stop threshold and a hard budget per question (8 steps, $0.01, 60 s).
3. **Execute.** Local Qwen3 1.7B and 4B (Ollama) and gpt-oss-120b (Groq), with Wikipedia or BM25 retrieval, the Python sandbox, the calculator, Gemini for images and Whisper for audio.
4. **Check.** Confidence = 0.6 × the verifier's P(correct) (gpt-oss-20b) + 0.4 × the agreement of 3 samples at temperature 0.7.
5. **Decide.** It stops when confidence reaches the threshold or the top rung has answered; otherwise it escalates (math jumps straight to the large model).

Every step streams to the browser with its model, tokens, cost and latency.

**How it addresses the problem.** Everything was measured on 200 held-out test questions (NQ-Open, HotpotQA, GSM8K). Every setting was fitted on 100 separate dev questions first, and the test split was run once.

- The tuned policy matches the always-large pipeline (63.5%) with 0.83 large-model calls per question instead of 1.00. It beats the fixed medium and fixed small pipelines by 20 and 27 points (paired McNemar test, p < 0.0001).
- The budget policy is 35% cheaper than always-large for 2.0 points less accuracy (not significant, p = 0.29).
- On math, the verifier gate keeps large-only accuracy (92.5%) with 52% fewer large-model calls and 13% lower cost, and all 35 confident early stops were correct.
- Honest limits: it is slower (median 1.35 s against 0.79 s) because the small models run on a 4 GB laptop GPU. Under the tuned policy only math routing is adaptive; facts and multi-hop start at the top rung. The public demo uses different small and medium models because the free host has no GPU.

Live demo: https://huggingface.co/spaces/ayushhh1010/neuroroute
Code: https://github.com/ayushhh1010/neuroroute

### Short version

NeuroRoute plans each question's inference path. A 3 ms classifier predicts task, difficulty and risk. A policy fitted on dev data picks the start rung on a cost ladder (small → medium → large model, with Wikipedia or BM25 retrieval, a Python sandbox or a calculator), whether to verify, a stop threshold and a budget. Confidence combines 3-sample agreement with a verifier model, and the router stops when confident or escalates when not, streaming every step's cost and latency.

On 200 held-out test questions, it matches always-large accuracy (63.5%) with fewer large-model calls and beats fixed medium and small pipelines by 20 and 27 points (p < 0.0001). A budget mode is 35% cheaper than always-large for 2 points less accuracy (not significant).

Demo: https://huggingface.co/spaces/ayushhh1010/neuroroute

---

## Technologies used

### Long version

- **Languages:** Python 3.11, TypeScript
- **Backend and serving:**
  - FastAPI and Uvicorn, with server-sent events
  - Pydantic and pydantic-settings
  - httpx, orjson, PyYAML
- **ML and retrieval:**
  - scikit-learn: the TF-IDF + logistic-regression complexity estimator
  - NumPy
  - BM25: our own implementation on scikit-learn's CountVectorizer
  - Wikipedia through the MediaWiki API
- **Models and providers:**
  - Ollama, local: Qwen3 1.7B, Qwen3 4B Instruct 2507
  - Groq API: gpt-oss-120b, gpt-oss-20b (the verifier), whisper-large-v3-turbo (speech)
  - Google Gemini API: gemini-3.5-flash-lite (vision, and the small tier of the hosted demo)
- **Tools:**
  - Python sandbox: a separate process with an import allow-list and time and memory limits
  - AST calculator with exact fraction arithmetic
- **Data and evaluation:**
  - Hugging Face datasets: NQ-Open, HotpotQA, GSM8K
  - Paired McNemar tests and bootstrap confidence intervals
- **Frontend:** React 18, Vite
- **Quality:** pytest (with pytest-asyncio, pytest-cov and respx), Ruff, GitHub Actions CI
- **Deployment:** Docker, Render (API), Hugging Face Spaces (demo), uv (packaging)
- **Development:** built with Claude Code, an AI coding agent; what was AI-written is disclosed in DISCLOSURE.md

### Short version

Python 3.11, FastAPI (SSE), scikit-learn, NumPy, BM25, Wikipedia API, Ollama (Qwen3 1.7B/4B), Groq (gpt-oss-120b/20b, Whisper), Gemini API, Python sandbox, React + TypeScript + Vite, pytest, Docker, Render, Hugging Face Spaces, GitHub Actions; built with Claude Code (disclosed in DISCLOSURE.md).
