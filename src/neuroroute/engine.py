"""Executor: runs a plan, checks confidence after every answer, escalates or stops.

``Engine.stream(query)`` is an async generator of JSON-serialisable events, which both the web UI
(over server-sent events) and the eval runner consume:

  start -> [transcribe] -> scores -> plan -> (step_start, step_end)* -> [escalate ...] -> final

Budget rules are enforced *before* each rung: a rung that would exceed max_steps, the remaining
cost budget (estimated from max tokens and list prices) or the latency budget is not started.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from neuroroute import prompts
from neuroroute.answers import agreement, clean_short_answer, extract_code, math_answer
from neuroroute.config import Settings
from neuroroute.core.types import Plan, Query, RunResult, Scores, Step, StepResult
from neuroroute.estimator import Estimator
from neuroroute.llm.base import Message, ProviderError
from neuroroute.llm.client import Call, LLMClient
from neuroroute.planner import LADDERS, SC_TIERS, Policy, Rung, make_plan
from neuroroute.retrieve.bm25 import BM25Index, get_index
from neuroroute.retrieve.wiki import WikiRetriever
from neuroroute.tools.calc import CalcError, as_arithmetic, calc
from neuroroute.tools.py_sandbox import run_python
from neuroroute.verify import VerifyDecision, combine, decide, verifier_score

Event = dict[str, Any]


@dataclass
class _State:
    query: Query
    question: str
    t0: float = field(default_factory=time.perf_counter)
    steps: list[StepResult] = field(default_factory=list)
    passages: dict[str, list[str]] = field(default_factory=dict)
    answer: str = ""
    confidence: float | None = None

    @property
    def cost(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.t0


class Engine:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        estimator: Estimator,
        policy: Policy,
        *,
        bm25: BM25Index | None = None,
        wiki: WikiRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.estimator = estimator
        self.policy = policy
        self._bm25 = bm25
        self.wiki = wiki or WikiRetriever(settings.path("cache_dir").parent / "wiki")

    # -- public API -------------------------------------------------------------------------
    async def warmup(self) -> None:
        """Build the BM25 index up front so no query pays the one-off index build."""
        if self._bm25 is None:
            self._bm25 = await asyncio.to_thread(
                get_index, self.settings.path("data_dir") / "corpus.jsonl"
            )

    async def aclose(self) -> None:
        await self.llm.aclose()
        await self.wiki.aclose()

    async def run(self, q: Query) -> RunResult:
        final: RunResult | None = None
        async for ev in self.stream(q):
            if ev["type"] == "final":
                final = RunResult(**ev["result"])
        assert final is not None
        return final

    async def stream(self, q: Query) -> AsyncIterator[Event]:
        st = _State(query=q, question=q.text)
        yield {"type": "start", "query_id": q.id, "modality": q.modality, "text": q.text}

        if q.modality == "audio":
            async for ev in self._transcribe(st):
                yield ev
            if not st.question:
                async for ev in self._finish(st, None, None, "transcription_failed"):
                    yield ev
                return

        text_q = q.model_copy(update={"text": st.question, "audio": None})
        scores = self.estimator.score(text_q)
        yield {"type": "scores", "scores": scores.model_dump()}
        plan = make_plan(self.policy, text_q, scores, self.settings)
        yield {"type": "plan", "plan": plan.model_dump()}

        first = plan.steps[0]
        if first.kind == "vision":
            async for ev in self._vision(st, first):
                yield ev
            reason = "vision_answer" if st.answer else "vision_failed"
            async for ev in self._finish(st, scores, plan, reason):
                yield ev
            return
        if first.kind == "tool" and first.target == "calc":
            async for ev in self._calculator(st, first):
                yield ev
            reason = "deterministic_tool" if st.answer else "tool_failed"
            async for ev in self._finish(st, scores, plan, reason):
                yield ev
            return

        ladder = LADDERS[scores.task]
        idx = self.policy.start_rung(text_q, scores)
        # Baselines and the rung sweep run a fixed number of rungs, optionally without checks.
        max_rungs: int | None = getattr(self.policy, "max_rungs", None)
        checks: bool = getattr(self.policy, "checks", True)
        rungs_run = 0
        stop_reason = ""
        while True:
            rung = ladder[idx]
            blocked = self._budget_block(st, plan, rung)
            if blocked:
                stop_reason = blocked
                break
            async for ev in self._run_rung(st, rung, scores, checks=checks):
                yield ev
            rungs_run += 1
            top = idx == len(ladder) - 1
            if st.confidence is not None and st.confidence >= plan.confidence_floor:
                stop_reason = "confident"
                break
            if top:
                stop_reason = "top_tier"
                break
            if max_rungs is not None and rungs_run >= max_rungs:
                stop_reason = "fixed_rung"
                break
            next_rung = getattr(self.policy, "next_rung", None)
            nxt_idx = next_rung(scores.task, idx) if next_rung else idx + 1
            yield {
                "type": "escalate",
                "from": rung.label,
                "to": ladder[nxt_idx].label,
                "confidence": st.confidence,
                "floor": plan.confidence_floor,
            }
            idx = nxt_idx
        async for ev in self._finish(st, scores, plan, stop_reason):
            yield ev

    # -- budget -----------------------------------------------------------------------------
    def _budget_block(self, st: _State, plan: Plan, rung: Rung) -> str | None:
        if not st.steps:  # the first rung always runs: an answer beats an empty response
            return None
        n_new = len(rung.steps(set(st.passages))) + 1  # + confidence check
        if len(st.steps) + n_new > plan.max_steps:
            return "budget_steps"
        # Out of time stops a run that has an answer; with none yet, one more rung beats
        # returning nothing after the wait (e.g. every small-model program failed).
        if st.elapsed_s >= plan.max_latency_s and st.answer.strip():
            return "budget_time"
        spec = self.settings.tier(rung.tier)
        price = self.settings.price(spec.model)
        est = (price.in_ * 1500 + price.out * self._max_tokens(rung.tier, rung.mode)) / 1e6
        if st.cost + est > plan.max_cost_usd:
            return "budget_cost"
        return None

    def _max_tokens(self, tier: str, mode: str) -> int:
        g = self.settings.generation
        if "reasoning_effort" in self.settings.tier(tier).params:
            return g.reasoning_max_tokens
        if mode in ("pot", "cot"):
            return g.math_max_tokens
        return g.answer_max_tokens

    # -- step recording -----------------------------------------------------------------------
    def _result(self, st: _State, step: Step, **kw: Any) -> StepResult:
        res = StepResult(index=len(st.steps), step=step, **kw)
        st.steps.append(res)
        return res

    @staticmethod
    def _from_call(call: Call) -> dict[str, Any]:
        c = call.completion
        return {
            "latency_ms": c.latency_ms,
            "tokens_in": c.tokens_in,
            "tokens_out": c.tokens_out,
            "cost_usd": call.cost_usd,
            "cost_proxy_usd": call.cost_proxy_usd,
            "cache_hit": c.cache_hit,
            "model": c.model,
            "provider": c.provider,
        }

    @staticmethod
    def _start(step: Step, index: int) -> Event:
        return {"type": "step_start", "index": index, "step": step.model_dump()}

    @staticmethod
    def _end(res: StepResult) -> Event:
        return {"type": "step_end", "result": res.model_dump()}

    # -- special routes -----------------------------------------------------------------------
    async def _transcribe(self, st: _State) -> AsyncIterator[Event]:
        step = Step(kind="transcribe", target="audio", reason="audio input")
        yield self._start(step, len(st.steps))
        q = st.query
        try:
            call = await self.llm.complete(
                "audio",
                [Message(role="user", content="")],
                audio=q.audio,
                audio_filename=q.audio_filename,
            )
            st.question = call.text
            res = self._result(st, step, output=call.text, **self._from_call(call))
        except ProviderError as exc:
            st.question = ""
            res = self._result(st, step, error=str(exc))
        yield self._end(res)

    async def _vision(self, st: _State, step: Step) -> AsyncIterator[Event]:
        yield self._start(step, len(st.steps))
        q = st.query
        try:
            call = await self.llm.complete(
                "vision",
                prompts.vision(st.question),
                image=q.image,
                image_mime=q.image_mime,
                max_tokens=self.settings.generation.answer_max_tokens,
            )
            st.answer = call.text
            res = self._result(st, step, output=call.text, **self._from_call(call))
        except ProviderError as exc:
            res = self._result(st, step, error=str(exc))
        yield self._end(res)

    async def _calculator(self, st: _State, step: Step) -> AsyncIterator[Event]:
        yield self._start(step, len(st.steps))
        expr = as_arithmetic(st.question) or ""
        t = time.perf_counter()
        try:
            value = calc(expr)
            st.answer, st.confidence = value, 1.0
            res = self._result(
                st,
                step,
                output=value,
                confidence=1.0,
                latency_ms=(time.perf_counter() - t) * 1000,
                detail={"expression": expr},
            )
        except CalcError as exc:
            res = self._result(st, step, error=str(exc), detail={"expression": expr})
        yield self._end(res)

    # -- ladder rungs -------------------------------------------------------------------------
    async def _retrieve(self, st: _State, retriever: str) -> AsyncIterator[Event]:
        step = Step(kind="retrieve", target=retriever, reason="needs evidence")
        yield self._start(step, len(st.steps))
        t = time.perf_counter()
        max_chars = self.settings.retrieval.max_chars_per_passage
        cache_hit = False
        fetch_ms = 0.0
        try:
            if retriever == "bm25":
                index = self._bm25 or await asyncio.to_thread(
                    get_index, self.settings.path("data_dir") / "corpus.jsonl"
                )
                self._bm25 = index
                hits = index.search_two_hop(st.question, k=self.settings.retrieval.bm25_k + 1)
            else:
                hits, cache_hit, fetch_ms = await self.wiki.search(st.question, k=3)
            passages = [h.render(max_chars) for h in hits]
            error = None
        except Exception as exc:  # retrieval failure degrades to closed-book, never crashes
            passages, error = [], f"{type(exc).__name__}: {exc}"
        st.passages[retriever] = passages
        latency = (time.perf_counter() - t) * 1000
        if cache_hit and fetch_ms:
            # Report the recorded network fetch time, so a cached rerun is not flattered.
            latency = fetch_ms
        res = self._result(
            st,
            step,
            output="\n".join(p[:120] for p in passages),
            latency_ms=latency,
            cache_hit=cache_hit,
            error=error,
            detail={"titles": [p.split(":", 1)[0] for p in passages]},
        )
        yield self._end(res)

    def _messages(self, st: _State, rung: Rung) -> list[Message]:
        if rung.mode == "closed":
            return prompts.closed_book(st.question)
        if rung.mode == "rag":
            return prompts.rag(st.question, st.passages.get(rung.retriever or "", []))
        if rung.mode == "pot":
            return prompts.program_of_thought(st.question)
        return prompts.chain_of_thought_math(st.question)

    async def _attempt(
        self, st: _State, rung: Rung, sample: int
    ) -> tuple[str, Call, dict[str, Any]]:
        """One model call (plus program execution for PoT) -> (answer, call, detail)."""
        temp = 0.0 if sample == 0 else self.settings.generation.self_consistency_temperature
        call = await self.llm.complete(
            rung.tier,
            self._messages(st, rung),
            temperature=temp,
            max_tokens=self._max_tokens(rung.tier, rung.mode),
            sample=sample,
        )
        if rung.mode == "pot":
            code = extract_code(call.text)
            t = time.perf_counter()
            run = await asyncio.to_thread(
                run_python,
                code,
                self.settings.tools.sandbox_timeout_s,
                self.settings.tools.sandbox_max_output_chars,
            )
            answer = math_answer(run.stdout) if run.ok else ""
            return (
                answer,
                call,
                {
                    "code": code,
                    "stdout": run.stdout,
                    "sandbox_error": run.error,
                    "sandbox_ms": (time.perf_counter() - t) * 1000,
                },
            )
        if rung.mode == "cot":
            return math_answer(call.text), call, {"raw": call.text[-400:]}
        return clean_short_answer(call.text), call, {"raw": call.text[:400]}

    async def _run_rung(
        self, st: _State, rung: Rung, scores: Scores, *, checks: bool = True
    ) -> AsyncIterator[Event]:
        if rung.retriever and rung.retriever not in st.passages:
            async for ev in self._retrieve(st, rung.retriever):
                yield ev

        model_step = Step(
            kind="model", target=rung.tier, params={"mode": rung.mode}, reason=rung.label
        )
        yield self._start(model_step, len(st.steps))
        try:
            answer, call, detail = await self._attempt(st, rung, sample=0)
        except ProviderError as exc:
            res = self._result(st, model_step, error=str(exc))
            st.confidence = 0.0
            yield self._end(res)
            return
        c = call.completion
        model_res = self._result(
            st,
            model_step,
            output=answer,
            **self._from_call(call),
            detail={
                "load_ms": c.load_ms,
                "fallback": call.fallback_used,
                **{k: v for k, v in detail.items() if k != "stdout"},
            },
        )
        yield self._end(model_res)

        if rung.mode == "pot":
            tool_step = Step(kind="tool", target="python", reason="run the generated program")
            yield self._start(tool_step, len(st.steps))
            tool_res = self._result(
                st,
                tool_step,
                output=detail.get("stdout", ""),
                error=detail.get("sandbox_error") or None,
                latency_ms=float(detail.get("sandbox_ms", 0.0)),
            )
            yield self._end(tool_res)

        st.answer = answer
        if rung.tier not in SC_TIERS or not checks:
            st.confidence = None  # top tier (nothing to escalate to) or a no-check baseline
            return

        # Self-consistency: extra samples at the same rung.
        n = self.settings.generation.self_consistency_samples
        sc_step = Step(kind="verify", target="self_consistency", reason=f"{n} samples agree?")
        yield self._start(sc_step, len(st.steps))
        answers, extra_calls, errors = [answer], [], []
        for k in range(1, n):
            try:
                a, ec, _ = await self._attempt(st, rung, sample=k)
                answers.append(a)
                extra_calls.append(ec)
            except ProviderError as exc:
                errors.append(str(exc))
        # A failed sample is a missing vote, not an abstention: 1 answer of 3 is not unanimous.
        majority, sc = agreement(answers + [""] * len(errors), scores.task)
        st.answer = majority or answer
        sc_res = self._result(
            st,
            sc_step,
            output=f"{sc:.2f}",
            confidence=sc,
            latency_ms=sum(ec.completion.latency_ms for ec in extra_calls),
            tokens_in=sum(ec.completion.tokens_in for ec in extra_calls),
            tokens_out=sum(ec.completion.tokens_out for ec in extra_calls),
            cost_usd=sum(ec.cost_usd for ec in extra_calls),
            cost_proxy_usd=sum(ec.cost_proxy_usd for ec in extra_calls),
            cache_hit=all(ec.completion.cache_hit for ec in extra_calls) if extra_calls else False,
            error="; ".join(errors) or None,
            detail={
                "samples": answers,
                "majority": st.answer,
                "load_ms": sum(ec.completion.load_ms for ec in extra_calls),
            },
        )
        yield self._end(sc_res)

        verify_mode = getattr(self.policy, "verify_mode", None)
        mode = verify_mode(scores.task) if verify_mode else "split"
        if mode == "always":
            d = VerifyDecision(True, "policy verifies every answer of this task")
        elif mode == "never":
            d = VerifyDecision(False, "policy never verifies this task")
        else:
            d = decide(sc, scores.risk, self.settings)
        v: float | None = None
        if d.call_verifier:
            v_step = Step(kind="verify", target="verifier", reason=d.reason)
            yield self._start(v_step, len(st.steps))
            passages = st.passages.get(rung.retriever or "") if rung.retriever else None
            v, v_call, v_err = await verifier_score(self.llm, st.question, st.answer, passages)
            extra = self._from_call(v_call) if v_call else {}
            v_res = self._result(
                st,
                v_step,
                output="" if v is None else f"{v:.2f}",
                confidence=v,
                error=v_err,
                detail={"reason": d.reason},
                **extra,
            )
            yield self._end(v_res)
        st.confidence = round(combine(sc, v, self.settings), 4)
        yield {
            "type": "confidence",
            "value": st.confidence,
            "self_consistency": sc,
            "verifier": v,
            "decision": d.reason,
        }

    # -- finish -------------------------------------------------------------------------------
    async def _finish(
        self, st: _State, scores: Scores | None, plan: Plan | None, reason: str
    ) -> AsyncIterator[Event]:
        stop = Step(kind="stop", target=reason, reason=reason)
        self._result(st, stop, output=st.answer, confidence=st.confidence)
        result = RunResult.from_steps(
            query_id=st.query.id,
            policy=self.policy.name,
            answer=st.answer,
            confidence=st.confidence,
            steps=st.steps,
            stop_reason=reason,
            wall_ms=st.elapsed_s * 1000,
            scores=scores,
            plan=plan,
        )
        yield {"type": "final", "result": result.model_dump(mode="json")}
