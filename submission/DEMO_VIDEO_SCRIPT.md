# NeuroRoute: demo video script

- **Length:** about 4:35 spoken. The form allows 5 minutes at most ("max 5min").
- **Format:** screen recording with voice-over, 1920×1080.
- **What's on screen:** two browser tabs.
  1. The deck: the slides link, in present mode, or the exported PDF in full screen.
  2. The demo: https://huggingface.co/spaces/ayushhh1010/neuroroute

Slide numbers below follow the deck order:

| # | Slide | # | Slide |
|---|---|---|---|
| 1 | cover | 9 | savings |
| 2 | problem | 10 | impact |
| 3 | architecture | 11 | demo |
| 4 | ladders | 12–15 | checklist |
| 5 | decisions | 16 | limits & links |
| 6 | built | | |
| 7 | AI | | |
| 8 | results | | |

---

## Before you record (10 minutes)

1. **Wake the backend first.** Open the Space 3–5 minutes before you record.
   - Wait until two things show: the badge at the top right reads **"live · hosted profile"**, and an **"Ask live"** tab appears.
   - The page retries by itself for up to 3 minutes. After the backend has been idle, the first wake takes about a minute.
   - If the badge still says "replay mode", reload once.
   - If it's still not live, record with the **fallback** for part 5, at the end of this file.
2. Above the question box, on the right, check that "N live queries left today" is at least 5.
3. **Smoke test:** click the **Arithmetic** preset once. It's calculator-only and makes no model call.
   - **Don't** run **Word problem** before recording. The server caches model replies, so a repeat of the same question comes back instantly and its steps say "cached".
   - If you need a second take, that's fine. Either keep it or say it was cached.
4. **Browser and desktop:**
   - Browser at 1920×1080, zoom 110–125%, bookmarks bar hidden.
   - Windows notifications off (Focus / Do not disturb).
5. Rehearse once with a timer. If you're past 4:50, use the cuts listed at the end.

**On camera, use the preset buttons only. Don't type your own question in Ask live.** These live inputs are known to go wrong on the hosted profile (found in testing):

| Input | What happens | Why |
|---|---|---|
| Code or essay requests | Code comes back cut at its first line ("```python"); an essay gets a refusal | Only the first line of an answer is kept (open QA finding F10); the short-answer prompt clashes with essays |
| Greetings or chit-chat ("hi") | Wikipedia lookup, then the large model | Every input is forced into fact, multi-hop or math |
| Percentages ("What is 15% of 240?") | The answer (36) is right | The calculator misses "X% of Y", so it fetches "U.S. Route 240" from Wikipedia first |
| Medical questions (the ibuprofen test) | Flagged high-risk, but the answer was a bare "No" | Under the tuned policy, fact answers aren't verified |

- Skip the **High risk** preset for the same reason as the medical questions.
- Skip **Harder fact**: its route changes between fact and multi-hop.
- In **Recorded runs**, don't expand the steps. Their details say "cached" because the evaluation replays one recorded sweep of model calls; every policy was compared on the same outputs.

---

## 1. Intro (0:00–0:12)

**Screen:** deck, slide 1 (cover).

**Say:**
> Hi, I'm Ayush Kumar, and this is NeuroRoute, my SNH'26 AI-track entry for challenge SNH-AI-02. For every question, it plans the inference path instead of running one fixed pipeline.

## 2. Problem (0:12–0:45)

**Screen:** slide 2, "One fixed pipeline for every input".

**Say:**
> Most AI products send every request through the same model chain. Easy lookups pay for a large model, hard questions never get retrieval, a tool or a second check, and nothing decides when an answer is good enough to stop. On our 200 held-out test questions, a small model alone was right 36.5 percent of the time. A large model reached 63.5 — but paid the large-model price on every question.

## 3. How it works (0:45–1:32)

**Screen:** slide 3, the architecture. At **[→]**, move to slide 4, the ladders.

**Say:**
> A complexity estimator — a TF-IDF and logistic-regression classifier — predicts the task, difficulty and risk in about 3 milliseconds, without calling a model. The planner picks a start rung on that task's ladder, whether to verify, a stop threshold and a budget. Each step runs a model tier with Wikipedia or BM25 retrieval, a Python sandbox or a calculator. Then the confidence check: do three samples agree, and does a second model think the answer is right? Confident: stop. Not confident: escalate.
>
> **[→]** Fitted on 100 dev questions, facts and multi-hop start on the large model with retrieval, because cheaper starts lost accuracy there. Math starts on a small local model writing Python.

## 4. Recorded runs (1:32–2:32)

**Screen:** the Space, **Recorded runs** tab.

**Do:** in **Filter questions**, type `Miguel` and click the question ("Miguel uses 2 pads of paper a week…").

**Say:**
> This is the live demo on Hugging Face. Recorded runs replays real test questions with the latency, cost and confidence they had in the evaluation. Here's a math word problem. The plan shows the estimator's view. Qwen3 1.7B writes a Python program, the sandbox runs it, all three samples agree, and the verifier scores it 1.0. So it stops: 240, correct, with no large-model call, for under a hundredth of a cent.

**Do:** clear the filter, type `Joseph` and click the question ("Joseph had 3 times as many notebooks as Martha…").

**Say:**
> Same start here, but the three samples give three different answers, and the verifier scores the answer zero. Confidence is below the floor, so the plan jumps straight to gpt-oss-120b — which gets it right.

## 5. Ask live (2:32–3:17)

**Screen:** **Ask live** tab.

**Say:**
> Ask live sends a question to the backend on Render. One honest note: the free host has no GPU, so the live small and medium tiers are Gemini 3.5 Flash-Lite and gpt-oss-20b. Live answers and costs aren't the evaluated system's, and the footer says so.

**Do:** click **Arithmetic**. The answer should be 69,104.

**Say:**
> Pure arithmetic never reaches a model: the calculator answers exactly, at zero cost.

**Do:** click **Word problem**. The expected answer is 18; a live model can differ.

**Say** (while it runs):
> A word problem takes the math ladder. You can watch each step stream in with its model, tokens, cost and latency — the programs, the sandbox, the agreement check and the verifier.

If the live answer is wrong or a step errors, keep it and say: "Live, the hosted models can miss; the evaluated numbers come next." It's honest and it saves a retake.

## 6. Results (3:17–4:07)

**Screen:** the **Results** tab for about 5 seconds, then deck slide 8 (results) at **[→8]**, then slide 9 (savings) at **[→9]**.

**Say:**
> All of this was measured on the 200 test questions, with every setting fitted on dev first. **[→8]** The tuned policy matches always-large at 63.5 percent, with 0.83 large-model calls per question instead of 1, at nearly the same cost. It beats the fixed medium and small pipelines by 20 and 27 points, both significant. The budget policy is 35 percent cheaper than always-large, for 2 points less accuracy, which isn't significant. **[→9]** The savings come from math: the same 92.5 percent as large-only, with 52 percent fewer large calls, and all 35 confident early stops were correct. The cost is speed: a median 1.35 seconds against 0.79, because the small models run on a 4 GB laptop GPU.

## 7. Limits and close (4:07–4:35)

**Screen:** slide 16, "Known limits, and where to check everything".

**Say:**
> The limits are on screen. Under the tuned policy only math routing is adaptive, high-risk questions are flagged but not verified unless they're math, and off-topic input is forced into one of the three task types. The code, the live demo, the run logs, a QA report and a disclosure of how AI tools were used are all public. Thanks for watching.

---

## Fallback for part 5, if the live backend won't wake

If the badge never reaches "live · hosted profile", the Ask live tab doesn't appear. Stay on **Recorded runs** for part 5:

**Do:** type `enigma` and click "who cracked the enigma code in world war 2?".

**Say:**
> The live backend is asleep right now, so here are two more recorded runs. A fact question starts on the large model with Wikipedia evidence: one search, then gpt-oss-120b answers Alan Turing, correct.

**Do:** type `Carrie Coon` and click the question.

**Say:**
> A multi-hop question searches 66,581 HotpotQA paragraphs with BM25 before the large model answers: Missouri, correct. When the backend is awake, an Ask live tab lets you try your own questions.

## Cuts if you run long (each saves about 10–15 seconds)

1. In part 5, skip the Arithmetic preset.
2. In part 3, skip the move to slide 4 and its last two sentences.
3. In part 6, drop the first sentence and go straight to slide 8.

## Recording and upload (all free)

- **Record:** OBS Studio, or the screen-recording mode of the Windows 11 Snipping Tool. Export as 1080p MP4.
- **Upload, either:**
  - YouTube as **Unlisted**, or
  - Google Drive with **"Anyone with the link: Viewer"**.
- Open the link in a private window to confirm it plays without signing in, then paste it into the form's DEMO VIDEO field.

## Where each number comes from

| Number in the script | Source |
|---|---|
| 36.5% small, 63.5% large, 63.5% tuned, 61.5% budget | `results/runs/*.jsonl`, test split, n = 200 |
| +20 / +27 points, significant | paired McNemar, tuned vs always-medium p = 4.6e-10, vs always-small p = 9e-13 |
| 0.83 large calls per question, cost 0.97× | tuned policy run on the test split |
| 35% cheaper, −2.0 points, p = 0.29 | budget vs always-large (paired McNemar) |
| Math: 92.5%, 52% fewer large calls, 35/35 early stops correct | math ablation, 67 test questions routed as math |
| 1.35 s vs 0.79 s | median end-to-end latency, tuned vs always-large |
| 240 / Joseph samples 4.67, 9.67, 10 → 1 | `web/public/data/traces.json` (the recorded runs shown) |
