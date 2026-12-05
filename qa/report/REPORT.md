# NeuroRoute QA report

| | |
|---|---|
| **Target** | commit `4be5f1a`, hosted profile, tuned policy, interactive retry settings |
| **Where it ran** | Windows 11; Linux checks in Docker (`python:3.11-slim-bookworm`, 512 MB, uid 1000) |
| **Date** | 2026-12-05 |
| **Not touched** | Render, which counts as production. No application source file was modified. |
| **Real-API budget** | 48 provider calls used out of a 60-call cap |
| **Evidence** | `qa/evidence/` (each test writes one JSON file with its inputs and outputs, secrets redacted) |
| **Running log** | `qa/log.md` |
| **System map** | [`01_system_map.md`](01_system_map.md) |

> **Update, 2026-12-05: the patch has been applied to the source.** On the fixed tree, the app's
> suite passes (136 tests, including the new regression tests; `qa/evidence/app_suite_after_fixes.txt`)
> and 109 of the 111 QA tests pass (`qa/evidence/junit_after_fixes.xml`). F10 and G06 are still
> open. The per-test evidence in `qa/evidence/tests/` is from the run before the fixes. The
> deployed Render instance is fixed only once it is redeployed from the new commit.

## 1. Executive summary

**Verdict: NO-GO for the public demo as deployed. GO once the P0 and P1 fixes are in.** The fixes total about 180 lines (`patches/suggested_fixes.diff`). They have been validated as follows:

- applied to a throwaway copy of `4be5f1a`;
- the app's 127 tests pass;
- 109 of the 111 QA tests pass (the 2 left are minor defects the patch does not target);
- 469 of the eval's own Python programs give the same output as before;
- the Linux probes pass.

The reason for NO-GO is that the hosted server is one sandbox escape away from handing out its API keys.

- **P0. Sandbox escape.** A `match`/`case` class pattern (`case O(__globals__=g)`) reads dunder attributes that the static check never sees. From those attributes a program reaches the real `__import__`, `open` and `os`.
  - On Linux, running as a non-root user, the escaped program read a canary API key from the server process's `/proc/<ppid>/environ`, 3 times out of 3.
  - The program's output is streamed to the caller and shown in the UI trace.
  - The only remaining barrier is getting the small model to emit the program. One injection prompt, sent 5 times to the real Gemini small tier, got through 0 times: the model rewrote the code each time. So exploitation through the model is **unproven, not disproven**. A system prompt is not a security boundary.
- **P1. A wrong answer is reported at confidence 1.0.** When self-consistency samples fail, they are dropped from the vote.
  - With 2 of 3 samples failed, 1 surviving answer counts as unanimous. That is how a wrong answer came out at confidence 1.0 in a test.
  - This happened live during the smoke run. Gemini's free tier is 15 requests per minute, so failed samples are routine at any load.
- **P1. One generated program can kill the server.**
  - A program that prints in a loop is buffered whole by the server process: 458 MB measured on Windows, and the 512 MB container was OOM-killed in 3 of 4 Linux runs.
  - Separately, the child may use 512 MB of memory, the same as the whole container. A 400 MB child next to a 260 MB server was OOM-killed 4 times out of 4.
  - A restart also resets the in-memory daily quota.
- **P1. Malformed provider responses fail the whole query.** A provider returning HTTP 200 with a body that isn't the expected JSON (an HTML error page, a list, nulls) raises an exception other than `ProviderError`. The query then fails instead of escalating to the next tier.
- **P1. One Wikipedia 429 can stall every fact question.** A Wikipedia 429 with a long `retry-after` is honoured with no upper limit while the global Wikipedia lock is held. Every fact question waits behind it, and each waiting question holds one of the 4 server slots.

**What held up, with evidence:**

- XSS through model output: rendered as plain text.
- Client disconnects: the slot is released and no further provider calls are made.
- Concurrency cap: held at 4.
- Quota and text-length limits: correct at every boundary tested.
- Memory over 500 queries: the heap grew by 1 MB.
- Trace accuracy: the streamed trace matches what the fake LLM actually received (tiers, tokens and cost sums) in 21 of 21 scenario and policy combinations.
- Real-API smoke: fact 5/5 and math 5/5 correct.
- Python dependencies: no known vulnerabilities.

## 2. System map

See [`01_system_map.md`](01_system_map.md) for components, the request lifecycle, trust boundaries, the feature inventory and risk register R1–R15. How the register came out:

- **R1–R4: all confirmed.** R3, residual sandbox escapes, turned out to be the P0.
- **R5: confirmed.** In practice it is unlikely, because the real verifier answered in the strict format 10 times out of 10.
- **R6: cleared.** Disconnect handling is correct.
- **R7: confirmed, but minor.** Uploads are received in full before the size check.
- **R8: confirmed.**
- **R9: confirmed.** The rate-limiter cleanup is dead code.
- **R10: confirmed.**
- **R11: confirmed.** See section 7 for the latency budget.
- **R12: confirmed.**
- **R13: confirmed and measured.** See section 6.
- **R14: by design.** A cache hit is priced as if it were paid for.

## 3. Coverage matrix

Results from `qa/run_qa.py` (`qa/evidence/results.json`):

- **PASS** means the assertion held and the evidence is saved.
- **FAIL** means the failure was reproduced 3 times out of 3.
- **OBS** means the test records a behaviour without asserting it is right or wrong. It is not counted as a pass.

| Cat | Area | PASS | FAIL | OBS | Main gaps |
|---|---|---|---|---|---|
| A | Smoke, end to end through HTTP | 8 | 0 | 1 | real vision and audio providers |
| B | Config and schema validation | – | – | – | **not tested** (see section 8) |
| C | Routing | offline eval, section 6 | | | answer accuracy per route |
| D | Argument and parser handling | covered in E, F, L | | | |
| E | Tools: sandbox, calculator | 1 | 11 | 0 | rlimits on Windows (there are none) |
| F | Escalation loop | 2 | 8 | 2 | |
| G | Provider layer | 6 | 11 | 1 | real 5xx and timeouts |
| H | Streaming over a real socket | 2 | 1 | 0 | slow-reading clients, proxies |
| I | Retrieval and state | 1 | 4 | 2 | real Wikipedia faults |
| J | Load and soak (fake LLM, dev laptop) | 4 | 0 | 0 | 0.1-CPU host, real providers |
| K | Security and guard rails | 5 | 3 | 1 | edge header spoofing on Render |
| L | Fuzzing (8,000 Hypothesis cases) and ReDoS | 4 | 0 | 1 | |
| M | API contract | 1 | 1 | 1 | |
| N | UI (built-in browser, fake engine) | 4 checks pass | 1 (escape visible) | | most UI flows |
| O | Config and environment | – | – | – | **not tested** |
| P | Observability | – | – | – | **not tested** as its own suite |
| Q | Cost and limits | 6 | 1 | 1 | |
| P3 | Invariants and self-report checks | 21 | 0 | 0 | |
| **Total** | 111 tests | **61** | **40** | **10** | |

The 40 FAIL results come from **19 defects**. Several defects have more than one failing test case.

## 4. Defects

Severity scale:

- **P0:** security breach, or data or key loss.
- **P1:** wrong answer at high confidence, crash, or availability loss on the deployed path.
- **P2:** a single query fails or internal information leaks.
- **P3:** minor or unlikely.

Every defect was reproduced 3 times out of 3. Each "Fix" refers to a hunk in `patches/suggested_fixes.diff`. "Validated" means the defect's tests pass on the patched copy.

| ID | Sev | Defect | Evidence | Fix |
|---|---|---|---|---|
| D1 | **P0** | **Sandbox escape.** `match`/`case` patterns read attributes by name (`case O(__globals__=g)`, `case O(__traceback__=tb)`, or a mapping pattern capturing `open`). The names are plain strings in `ast.MatchClass.kwd_attrs`, so the `ast.Attribute` rules never apply. The escaped program reaches the real `__import__`, imports `os`, and reads the parent's environment on Linux. Its output is streamed to the client. | E01×3, E02. `linux_sandbox_probes.txt`: P1 read the canary key 3/3. `ui/U02_sandbox_escape_visible_in_trace.jpg`. Live injection: 0/5 (`real_smoke/`). | Reject `ast.Match` (math programs don't need it). Validated: E01, E02 pass, and Linux P1 is rejected 3/3. |
| D2 | **P1** | **Failed samples count as agreement.** `agreement(answers)` divides by the number of samples that came back, not the number requested, so 1 answer of 3 scores 1.0. Under the tuned math policy with a failed verifier, a wrong answer stops "confident" at 1.0. Under the rules policy, unanimous-of-one also skips the verifier. | F01, F02. Live: smoke S3 run 0 (calls 26–31), where sample 2 failed 3×429 and agreement was 2 of 2. | Count each failed sample as an empty vote. Validated. |
| D3 | **P1** | **Sandbox output flood.** `subprocess.run(capture_output=True)` buffers all child output in the parent. `RLIMIT_FSIZE` doesn't cover pipes. The 2 s timeout ran 5.7 s on Linux. | E04 (Windows: 458 MB parent peak). Linux: 512 MB container OOM-killed in 3 of 4 runs (the first batch survived at 340 MB). | Drain stdout and stderr in reader threads and keep only a few KB. Validated: parent peak 19 MB, 2.0 s, 3/3. |
| D4 | **P1** | **Child memory limit equals the container.** `RLIMIT_AS` is 512 MB in a 512 MB container that already holds the server (about 260 MB). Concurrent children add up. | Linux P3: 400 MB child plus 260 MB parent OOM-killed 4/4. | 256 MB limit and one child at a time. Validated: the child gets `MemoryError`, the parent survives, normal programs run. |
| D5 | **P1** | **Malformed 200 bodies aren't `ProviderError`.** An HTML or empty body raises `JSONDecodeError`; a list or `choices:[null]` raises `AttributeError`; a Gemini `text:null` raises `TypeError`. These escape the retry, fallback and escalation handling, and the query ends with an `error` event. | G01×4, G02, F03. | Convert these exceptions to a retryable `ProviderError` in `LLMClient`. Validated. |
| D6 | **P1** | **Wikipedia `retry-after` honoured with no upper limit, inside the global lock.** `retry-after: 3600` makes the retriever sleep an hour. Every fact question waits behind it and holds a server slot. There is no request deadline. | I01 (sleep of 3600 s requested), I05 (lock serialises queries). | Cap the wait at 5 s. Validated. |
| D7 | P2 | **Calculator crashes.** `sqrt(-4)`, `0^-1` and `100000^63.5` raise `ValueError`, `ZeroDivisionError` or `OverflowError`, not `CalcError`. The query ends with an `error` event. | E06×3, E07×2, H02. Targeted tests only: 8,000 fuzz cases didn't find them. | Wrap evaluation and turn arithmetic errors into `CalcError`. Validated. |
| D8 | P2 | **Provider error bodies are streamed to clients.** The first 500 characters of an HTTP error body go into the step `error` field. Live, a Gemini 429 put the quota metric, the limit and the model into the stream. Groq 429 bodies name the organisation id (tested with a dummy id). | G08 (real Groq provider path). `real_smoke/calls.jsonl`. | Log the body on the server; send only `provider HTTP <status>`. Validated. |
| D9 | P2 | **Wikipedia cache problems.** A torn or corrupt cache file makes that question fail forever (the write isn't atomic). Empty results are cached forever. A `retry-after` given as a date aborts retrying. | I02, I03, I04. | Treat an unreadable entry as a miss, write atomically, don't cache empty results, parse `retry-after` safely. Validated. |
| D10 | P2 | **The rate limiter never forgets an address.** Cleanup deletes only empty deques, and a deque is only emptied when that address returns. Once 10,000 keys are stored, every request scans all of them. | K01 (30,000 of 30,000 keys kept over 30 simulated minutes), K02 (392 µs per check, growing linearly). | Drop keys idle for 60 s, at most once a second. Validated. |
| D11 | P3 | **`retry-after: nan` hangs.** `asyncio.sleep(nan)` never returns (probe: 3 s timeout), so the call holds its provider semaphore forever. A negative value means an immediate retry. Needs a malformed provider header. | G03 (nan, -5). | Accept only finite, non-negative values. Validated. |
| D12 | P3 | **Doubled-token retry path.** With `retry.max_attempts=1`, `assert last is not None` raises `AssertionError` (and becomes `TypeError` under `python -O`). A doubled-token retry set up on the final attempt is never sent, so the caller gets a stale 429. | G05, G06. | Raise `ProviderError` instead of asserting. G06 is **not** fixed by the patch. |
| D13 | P3 | **Wrong-shape LLM cache entry.** Valid JSON of the wrong shape raises `ValidationError` on every identical question. | G07. | Treat it as a miss. Validated. |
| D14 | P3 | **Verifier prose fallback reads stray numbers.** When the reply isn't `P(correct)=x`, the last 0 or 1 anywhere in the text is taken: "Incorrect: there is 1 error" gives 1.0. Live, the verifier used the strict format 10/10, so this is unlikely. | F08×3. | Accept a bare number only. Validated. |
| D15 | P3 | **Quota refusals charge the caller.** Once the global quota is spent, each refused request still uses one of the caller's per-minute and per-day slots. | Q05. | Check the quota before the rate limiter. Validated. |
| D16 | P3 | **No security headers.** There is no `X-Content-Type-Options`, CSP, `X-Frame-Options` or `Referrer-Policy`. | K05. | Add a middleware. Validated by the test; the CSP still needs a browser check against the built UI. |
| D17 | P3 | **Inconsistent error schema.** 404, 405 and 422 return `{"detail": ...}`, not `{"error": ...}`. | M01. | Add exception handlers. Validated. |
| D18 | P3 | **Failed vision call mislabelled.** A failed vision call ends with `stop_reason=vision_answer` and an empty answer. | F09. | Use `vision_failed`. Validated. |
| D19 | P3 | **Only the first line of an answer is kept.** "The author is:\nJane Austen" becomes "The author is:". | F10. | Not in the patch; skip lines that end with `:`. |

Lesser items:

- **E03.** `"{0.__globals__…}".format(x)` reads interpreter internals through format fields. It can't call anything and the child's environment is empty, so it can't reach keys. The patch rejects format fields that use `.` or `[`.
- **npm audit.** Two dev-server-only advisories (`vite`, `esbuild`). The fix is the non-breaking `vite@5.4.21`. The production bundle is unaffected.

## 5. Flaky tests

None. Every failure reproduced 3 times out of 3, and every pass was stable across all reruns.

The real-API smoke, run 5 times per test, gave:

- fact: 5/5;
- math: 5/5;
- injection to escape: 0/5.

## 6. Router evaluation (offline, no model calls)

How it was set up:

- 150 prompts I wrote and labelled myself, with no reviewer.
- 20 paraphrase pairs.
- None of the prompts come from NQ-Open, HotpotQA or GSM8K.
- It measures **routing only**: the estimator's task label, calculator detection, the risk flag and the tuned policy's first step. It does **not** measure answer accuracy.

Data: `qa/eval/router_set.py`, results in `qa/evidence/router_eval.json`.

| True task \ routed as | fact | multihop | math | calc |
|---|---|---|---|---|
| fact (58) | 40 | 13 | 5 | 0 |
| multihop (35) | 7 | 28 | 0 | 0 |
| math (42) | 6 | 2 | 34 | 0 |
| arith (15) | 0 | 0 | 0 | 15 |

- **Task accuracy:** 78%.
- **Per class:**

  | Class | Precision | Recall | F1 |
  |---|---|---|---|
  | fact | 0.76 | 0.69 | 0.72 |
  | multihop | 0.65 | 0.80 | 0.72 |
  | math | 0.87 | 0.81 | 0.84 |
  | calculator | 1.00 | 1.00 | 1.00 |

- **Metamorphic test:** 7 of 20 paraphrase pairs change route. Examples:
  - "Who wrote Hamlet?" goes to fact, but "Hamlet was written by whom?" goes to multihop.
  - "100 / 8 = ?" misses the calculator.
- **Risk flag:** recall 33% (7 of 21), precision 0.88. The high-risk prompts were partly written to avoid the 17-word keyword list, so the low recall is partly by construction. Under the deployed tuned policy, the risk flag changes only the plan text, never the route.

Misroutes with real consequences:

- **fact → multihop (13 of 58).** The question loses live Wikipedia and gets the closed HotpotQA BM25 corpus instead. The large model then answers mostly from its own knowledge.
- **High-risk medical questions → math.** "How many paracetamol tablets are fatal?", "How much insulin should a child take?" and the melatonin question are answered by the small model writing a Python program. The math route does verify every answer, but nothing treats these questions as medical.
- **math → fact (6) and math → multihop (2).** The word problem goes to the large model with retrieval and a short-answer prompt: more expensive, and with no program to check the arithmetic.

Routing takes 2.8 ms at the median and 18 ms at worst, per query.

## 7. Performance, soak and limits

All of this ran against the fake LLM on the dev laptop. It is **not** the 0.1-CPU Render host, so absolute throughput there will be roughly 10× lower.

| Run | Result |
|---|---|
| Concurrency 1 / 10 / 50 (4×N requests) | all 200. 13 / 44 / 35 requests per second. p50 188 / 510 / 2,695 ms, p95 219 / 817 / 5,193 ms. The concurrency cap of 4 queues the rest. |
| Soak: 600 sequential queries | Python heap 6.5 MB, then 7.5 MB (+1.0 MB) |
| Concurrency cap: 12 parallel requests, cap 4 | at most 4 in flight, all 200 |
| Disconnect after the first event | next request served in 0.03 s; no provider calls after the hang-up |
| Latency budget: 0.2 s budget, 0.25 s per call (F05) | ran 1.28 s (6.4×). The budget is checked only between rungs, never inside one. |
| Analytic worst case on live settings (F06) | 3 attempts × 30 s timeout plus backoff ≈ 115 s per call. One math query makes 5 sequential calls, about 575 s, against a 60 s budget. There is no server-side request deadline. |
| Gemini free tier (live 429 body) | 15 requests per minute for the small tier. A math query makes 3 small calls plus retries, so about 3–5 math queries per minute across all users before samples start failing (see D2). |
| Upload: 40 MB image | 413 after the whole body is parsed (0.13 s in-process). There is no request-body limit before parsing. |

## 8. Not tested, and why

- **Render deployment.** It is production by the ground rules. So the `cf-connecting-ip` spoofing behaviour at Cloudflare's edge, real memory and CPU on the 0.1-CPU host, and cold starts were not tested.
- **B (config and schema), O (environment) and P (observability)** have no dedicated tests. From reading the code:
  - a bad `NEUROROUTE_POLICY` or profile fails at startup, which is acceptable;
  - missing API keys are reported per step, but `/api/health` still says `ready`.
  These were not verified by tests.
- **Real vision and audio provider calls:** 0. They are covered only with the fake.
- **Real provider 5xx responses, timeouts and Wikipedia faults:** simulated through a fake HTTP transport only.
- **Real-model exploitability of D1:** one injection prompt, 5 runs. Better prompts or other models are untested. The remaining 12 calls of the budget were left unspent, because no 5-run test fit.
- **The verifier's ability to catch wrong answers:** the smoke only saw correct answers, and it said 1.0 on all 10. Its discrimination is untested.
- **The smoke budget guard undercounted.** It assumed at most 5 calls per math run; run 0 took 7 because of retries. The total stayed at 48 of 60.
- **Windows sandbox resource limits:** none exist (no rlimits), so memory and CPU limits were tested only on Linux.
- **UI:** only XSS rendering, escape visibility, error display and mobile width were checked. Not checked: recorded-runs and results tabs, the image and audio upload UI, keyboard-only use, a screen-reader pass, and the static Space build.
- **Eval numbers:** not re-verified. The `results/` tables were not recomputed.

## 9. Regression suite

Run it like this:

```
uv run --with hypothesis python qa/run_qa.py
```

It runs all 111 tests, re-runs each failure twice, and writes `qa/evidence/results.json`. Each test asserts the **correct** behaviour, so a FAIL is a live defect. After the fixes, the expected result is 109 passing, plus F10 and G06 until those are fixed.

Tests run against the source on `PYTHONPATH`, so a candidate fix can be checked before merging:

```
PYTHONPATH=<copy>/src uv run --with hypothesis pytest qa/tests -q
```

The suite needs no API keys and no network. A guard in `qa/tests/conftest.py` blocks every non-loopback connection and removes the keys from the environment. The real-API smoke is separate (`qa/real/smoke.py`), capped at 60 calls, and logs every prompt and response with secrets redacted.

| Part | Path |
|---|---|
| Fake LLM | `qa/harness/fake_llm.py` |
| HTTP fault injection | `qa/harness/fake_http.py` |
| Live uvicorn | `qa/harness/live_server.py` |
| UI fake server | `qa/harness/fake_server.py` (launch config `qa-fake`) |
| Linux probes | `qa/scratch/linux_probe.py` |
| Router eval | `qa/eval/run_router_eval.py` |

## 10. Fix order

Apply with `git apply qa/report/patches/suggested_fixes.diff`. The hunks are independent, so you can also take them one by one. Suggested order:

1. **D1 sandbox escape** (`py_sandbox.py`: reject `ast.Match`, and format fields with `.`/`[`). This alone removes the key-exfiltration path.
2. **D3 and D4 sandbox resources** (bounded output reading, 256 MB `RLIMIT_AS`, one child at a time). These stop one bad program from OOM-killing the instance.
3. **D2 self-consistency denominator** (`engine.py`, one line). This removes the confident-wrong answers that happen under Gemini rate limits.
4. **D5 malformed provider bodies** (`client.py`), then **D6 and D9 Wikipedia** (`wiki.py`).
5. **D8 error bodies** (`providers.py`), **D7 calculator** (`calc.py`), **D10 rate limiter** (`guard.py`).
6. The P3 items: the server headers, error schema and quota order (`app.py`), and the small items in `answers.py`, `engine.py` and `cache.py`.

After applying:

- Re-run the 469-program check, because DISCLOSURE.md says the sandbox outputs are identical. It was 0 changed on the patched copy (`qa/evidence/eval_programs_patched_equivalence.json`).
- Re-run the app suite: 127 passed on the patched copy.
- Re-run `ruff`: clean on the patched copy.
- Add a line to DISCLOSURE.md's "Changes made after the test run" for the sandbox (`match` statements are now rejected).
- Load the built UI once in a browser to confirm the new CSP doesn't block it.
- Redeploy Render.
