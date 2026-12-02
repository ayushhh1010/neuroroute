// Mirrors neuroroute.core.types (pydantic). Only the fields the UI reads.

export type StepKind = "transcribe" | "vision" | "retrieve" | "tool" | "model" | "verify" | "stop";

export interface Step {
  kind: StepKind;
  target: string;
  params: Record<string, unknown>;
  reason: string;
}

export interface StepResult {
  index: number;
  step: Step;
  output: string;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  confidence: number | null;
  cache_hit: boolean;
  model: string | null;
  error: string | null;
  detail: Record<string, unknown>;
}

export interface Scores {
  difficulty: number;
  needs_retrieval: number;
  needs_tool: number;
  risk: number;
  task: "fact" | "multihop" | "math";
  features: Record<string, number>;
}

export interface Plan {
  rationale: string;
  confidence_floor: number;
  max_cost_usd: number;
  max_steps: number;
}

export interface RunResult {
  query_id: string;
  policy: string;
  answer: string;
  confidence: number | null;
  steps: StepResult[];
  scores: Scores | null;
  plan: Plan | null;
  stop_reason: string;
  latency_ms: number;
  compute_ms: number;
  load_ms: number;
  cost_usd: number;
  large_calls: number;
  route: string;
}

export type EngineEvent =
  | { type: "start"; query_id: string; modality: string; text: string }
  | { type: "scores"; scores: Scores }
  | { type: "plan"; plan: Plan }
  | { type: "step_start"; index: number; step: Step }
  | { type: "step_end"; result: StepResult }
  | { type: "escalate"; from: string; to: string; confidence: number | null; floor: number }
  | { type: "confidence"; value: number; self_consistency: number; verifier: number | null }
  | { type: "final"; result: RunResult }
  | { type: "error"; message: string };

export interface Trace {
  id: string;
  slice: "easy" | "multihop" | "math";
  split: "dev" | "test";
  text: string;
  gold: string[];
  correct: number;
  result: RunResult;
}

export interface PolicyRow {
  name: string;
  n: number;
  accuracy: number;
  ci_low: number;
  ci_high: number;
  per_slice: Record<string, number>;
  cost_per_query: number;
  cost_proxy_per_query: number;
  p50_ms: number;
  p95_ms: number;
  large_call_rate: number;
}

export interface Summary {
  split: string;
  generated: string;
  note: string;
  policies: PolicyRow[];
}

export interface Health {
  status: string;
  profile: string;
  tiers: Record<string, string>;
  daily_queries_remaining: number;
  ready: boolean;
}

export interface Preset {
  label: string;
  text: string;
  expect: string;
}
