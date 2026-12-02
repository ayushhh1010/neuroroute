import type { EngineEvent, Plan, RunResult, Scores, Step, StepResult } from "./types";

export interface Escalation {
  afterIndex: number; // step index the escalation follows
  from: string;
  to: string;
  confidence: number | null;
  floor: number;
}

export interface TraceState {
  text: string;
  scores: Scores | null;
  plan: Plan | null;
  steps: StepResult[];
  running: { index: number; step: Step } | null;
  escalations: Escalation[];
  final: RunResult | null;
  error: string | null;
}

export const emptyTrace = (text = ""): TraceState => ({
  text,
  scores: null,
  plan: null,
  steps: [],
  running: null,
  escalations: [],
  final: null,
  error: null,
});

export function reduce(s: TraceState, ev: EngineEvent): TraceState {
  switch (ev.type) {
    case "start":
      return { ...emptyTrace(ev.text || s.text) };
    case "scores":
      return { ...s, scores: ev.scores };
    case "plan":
      return { ...s, plan: ev.plan };
    case "step_start":
      return { ...s, running: { index: ev.index, step: ev.step } };
    case "step_end":
      return { ...s, running: null, steps: [...s.steps, ev.result] };
    case "escalate":
      return {
        ...s,
        escalations: [
          ...s.escalations,
          {
            afterIndex: s.steps.length - 1,
            from: ev.from,
            to: ev.to,
            confidence: ev.confidence,
            floor: ev.floor,
          },
        ],
      };
    case "final":
      return { ...s, running: null, final: ev.result };
    case "error":
      return { ...s, running: null, error: ev.message };
    default:
      return s;
  }
}

/** Rebuild the event sequence a recorded RunResult would have streamed. */
export function replayEvents(text: string, r: RunResult): EngineEvent[] {
  const evs: EngineEvent[] = [{ type: "start", query_id: r.query_id, modality: "text", text }];
  if (r.scores) evs.push({ type: "scores", scores: r.scores });
  if (r.plan) evs.push({ type: "plan", plan: r.plan });
  // A rung starts at a retrieval, or at a model call not directly preceded by one. Every rung
  // start after the first is an escalation.
  const steps = r.steps.filter((s) => s.step.kind !== "stop");
  let currentRung: string | null = null;
  let lastConf: number | null = null;
  steps.forEach((st, i) => {
    const prev = steps[i - 1];
    const startsRung =
      st.step.kind === "retrieve" || (st.step.kind === "model" && prev?.step.kind !== "retrieve");
    if (startsRung) {
      const model = steps.slice(i).find((s) => s.step.kind === "model");
      const label = model?.step.reason ?? st.step.target;
      if (currentRung !== null) {
        evs.push({
          type: "escalate",
          from: currentRung,
          to: label,
          confidence: lastConf,
          floor: r.plan?.confidence_floor ?? 0.7,
        });
      }
      currentRung = label;
      lastConf = null;
    }
    if (st.step.kind === "verify" && st.confidence !== null) lastConf = st.confidence;
    evs.push({ type: "step_start", index: st.index, step: st.step });
    evs.push({ type: "step_end", result: st });
  });
  evs.push({ type: "final", result: r });
  return evs;
}

export const fmtMs = (ms: number): string =>
  ms < 1 ? "<1 ms" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;

export const fmtUsd = (usd: number): string =>
  usd === 0 ? "$0" : usd < 0.0001 ? `$${(usd * 1e6).toFixed(1)}µ` : `$${usd.toFixed(5)}`;

export function stepTitle(st: Step): string {
  const mode = typeof st.params?.mode === "string" ? ` · ${st.params.mode}` : "";
  switch (st.kind) {
    case "model":
      return `${st.target} model${mode}`;
    case "retrieve":
      return st.target === "bm25" ? "BM25 search (2-hop)" : "Wikipedia search";
    case "tool":
      return st.target === "calc" ? "Calculator" : "Python sandbox";
    case "verify":
      return st.target === "self_consistency" ? "Self-consistency" : "Verifier";
    case "transcribe":
      return "Speech to text";
    case "vision":
      return "Vision model";
    default:
      return st.kind;
  }
}
