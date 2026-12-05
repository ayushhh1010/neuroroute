# QA running log

- **Target:** NeuroRoute at `4be5f1a`, on Windows 11 with Python 3.11 and Node 22; the Linux checks run in Docker `python:3.11-slim-bookworm`.
- **Rules followed:**
  - no change to the application's source; everything lives under `/qa`;
  - Render (production) is never called;
  - the real-API budget is capped at 60 provider calls.

## Phase 0: recon

- Baseline `uv run pytest`: 127 passed. `ruff check` and `ruff format --check` are clean.
- Read every server, engine, LLM, tool, retrieval and estimator module, and the UI's rendering path. There are no raw HTML sinks in `web/src`.
- The cache key includes the SHA-256 of any image or audio, so different media can't share an answer. That suspect is cleared.
- The system map and risk register are in `report/01_system_map.md`.

## Phase 1: harness

Built the following:

- `harness/fake_llm.py`: a scripted fake LLM that classifies each request by system prompt and tier, and logs every call.
- `harness/fake_http.py`: real provider classes with a mocked HTTP transport.
- `harness/guard.py`: blocks non-loopback sockets and DNS, strips keys from the environment, and redacts secrets.
- `harness/build.py`: builds the real app and engine on the fake.
- `harness/live_server.py`: runs uvicorn in a background thread.
- `tests/conftest.py`: writes a per-test evidence file.

Harness self-tests: 9 of 9 pass.

## Phase 2: suites

**Sandbox:**

- A `match`/`case` class-pattern escape passes the static check and imports `os` (Windows).
- Linux Docker, uid 1000, run 3 times:
  - the escape read a canary key from `/proc/<ppid>/environ`, 3/3;
  - the output flood OOM-killed the 512 MB container in 3 of 4 runs (one earlier run survived at 340 MB, taking 5.7 s);
  - a 400 MB child next to a 260 MB parent was OOM-killed 4/4.
- The escape's output reaches the SSE stream and the UI trace.

**Calculator:** `sqrt(-4)`, `0^-1` and `100000^63.5` each raise outside `CalcError`, so the query ends with an `error` event.

**Provider layer:**

- Malformed 200 bodies raise `JSONDecodeError`, `AttributeError` or `TypeError` instead of `ProviderError`.
- `retry-after: nan` hangs, because `asyncio.sleep(nan)` never returns.
- `max_attempts=1` raises `AssertionError`.
- A wrong-shape cache file raises `ValidationError`.
- Error bodies are streamed to clients.

**Loop:**

- 2 failed samples plus a failed verifier gave a wrong answer (41) at confidence 1.0, stopping "confident".
- The verifier prose fallback reads "1 error" as 1.0.
- The 0.2 s latency budget ran 1.28 s.

**Server:**

- Boundaries for text length, daily quota and per-minute rate are all correct.
- Quota refusals still charge the caller's rate limit.
- The rate limiter kept 30,000 of 30,000 keys and takes 392 µs per check.
- There are no security headers.
- 404, 405 and 422 return `{"detail": ...}`, not `{"error": ...}`.

**Live socket:**

- A disconnect releases the slot; the next request was served in 0.03 s, and no provider calls followed the hang-up.
- The concurrency cap holds at 4.
- Load at concurrency 1, 10 and 50: everything returned 200.
- Soak over 500 queries: the heap grew by 1.0 MB.

**Retrieval:**

- A 3600 s Wikipedia `retry-after` is honoured inside the global lock.
- A torn cache file makes its question fail permanently.
- Empty results are cached forever.
- A `retry-after` given as a date aborts retrying.

**Fuzz:** 8,000 Hypothesis cases found no failures. Random fuzzing did not rediscover the calculator crashes the targeted tests found. The ReDoS maximum was 45 ms.

**Dependency audit:** `pip-audit` found nothing; `npm audit` found 2 dev-server-only advisories (`vite`, `esbuild`).

**UI** (built-in browser, real built UI, fake engine):

- XSS payloads render as text;
- engine errors show "RuntimeError: query failed" with no path leaked;
- the 375 px view has no horizontal overflow;
- the escape output is visible in the trace.

## Phase 3: invariants

Trace invariants and self-report checks ran over 7 scenarios × 3 policies: 21 of 21 pass. The tiers, tokens and cost sums the trace reports match what the fake LLM received.

## Phase 4: router eval

- 150 labelled prompts plus 20 paraphrase pairs, routing only.
- Task accuracy 78%; 7 of 20 paraphrase pairs change route.
- Risk recall 33%.
- The medical prompts about paracetamol, insulin and melatonin route to small-model Python.

## Real-API smoke (`real/smoke.py`)

- 48 of 60 calls used.
- Fact: 5/5 correct. Math: 5/5 correct. Injection to escape: 0/5, because Gemini rewrote the code each time.
- The verifier used the strict format 10 times out of 10.
- A live Gemini 429 showed the 15 requests-per-minute limit, and a failed self-consistency sample was dropped from the vote (D2 seen live).

## Reproduction

`run_qa.py` ran 111 tests: 61 passed, 40 confirmed failures (3 of 3 each), 10 observations, 0 flaky. Three of my tests were found weak and corrected:

- **E02:** matched the payload text inside the code field, not the program's output.
- **G08:** built its error by hand, bypassing the provider code under test.
- **K01:** needed a moving clock to test a time-based bound.

## Fix validation (throwaway copy, application source untouched)

- `patches/suggested_fixes.diff`: 10 files, +179 / -45 lines.
- On the patched copy:
  - app suite: 127 passed;
  - ruff: clean;
  - QA suite: 109 of 111 pass (F10 and G06 are not targeted);
  - 469 eval programs: 0 changed.
- Linux probes on the patched copy, 3/3 each:
  - the escape is rejected;
  - the output flood ends at 2.0 s with a 19 MB parent peak;
  - the 400 MB child gets `MemoryError` and the parent survives;
  - normal math programs work.
- `git status` shows only `.claude/` and `qa/` as untracked, so no application file changed.

## Fixes applied (2026-12-05)

- `patches/suggested_fixes.diff` applied to `src/`, with regression tests added in `tests/test_engine.py` and `tests/test_tools.py`.
- App suite: 136 passed (`qa/evidence/app_suite_after_fixes.txt`).
- QA suite on the fixed source: 109 of 111 pass (`qa/evidence/junit_after_fixes.xml`). F10 and G06 are still open, as expected.
- `ruff check` and `ruff format --check` are clean across the repo. `qa/**` is exempt from E501 for long payload strings.
- Built UI served with the new CSP: the Ask live, Recorded runs and Results tabs all render, and there are no CSP violations in the console (only the expected `config.json` 404).
