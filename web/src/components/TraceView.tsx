import { useState } from "react";
import type { StepResult } from "../types";
import { fmtMs, fmtUsd, stepTitle, type TraceState } from "../trace";

const GLYPH: Record<string, string> = {
  model: "◆",
  retrieve: "⌕",
  tool: "ƒ",
  verify: "✓",
  transcribe: "♪",
  vision: "◉",
};

function Detail({ r }: { r: StepResult }) {
  const d = r.detail ?? {};
  const code = typeof d.code === "string" ? d.code : null;
  const samples = Array.isArray(d.samples) ? (d.samples as string[]) : null;
  const titles = Array.isArray(d.titles) ? (d.titles as string[]) : null;
  return (
    <div className="detail">
      {r.step.reason && <div className="muted">why: {r.step.reason}</div>}
      {r.model && (
        <div className="muted">
          {r.model} · {r.tokens_in} in / {r.tokens_out} out{r.cache_hit ? " · cached" : ""}
        </div>
      )}
      {titles && titles.length > 0 && <div>passages: {titles.join(" · ")}</div>}
      {samples && <div>samples: {samples.map((s) => JSON.stringify(s)).join(", ")}</div>}
      {code && <pre>{code}</pre>}
      {r.output && !code && r.step.kind !== "retrieve" && <pre>{r.output}</pre>}
    </div>
  );
}

function StepRow({ r }: { r: StepResult }) {
  const [open, setOpen] = useState(false);
  const conf = r.confidence;
  return (
    <li className={`step ${r.error ? "step-error" : ""}`}>
      <button className="step-head" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className={`glyph k-${r.step.kind}`} aria-hidden>
          {GLYPH[r.step.kind] ?? "•"}
        </span>
        <span className="step-title">{stepTitle(r.step)}</span>
        <span className="step-out">
          {r.error
            ? `error: ${r.error.slice(0, 70)}`
            : r.step.kind === "retrieve" || r.step.kind === "verify"
              ? ""
              : r.output.slice(0, 60)}
        </span>
        <span className="step-meta">
          {conf !== null && (
            <span className="conf" title="confidence">
              <span className="conf-bar" style={{ width: `${Math.round(conf * 100)}%` }} />
              <span className="conf-num">{conf.toFixed(2)}</span>
            </span>
          )}
          <span>{fmtMs(r.latency_ms)}</span>
          <span>{fmtUsd(r.cost_usd)}</span>
        </span>
      </button>
      {open && <Detail r={r} />}
    </li>
  );
}

export function TraceView({ t, gold, correct }: { t: TraceState; gold?: string[]; correct?: number }) {
  if (!t.text && !t.final && !t.running) return null;
  const rows: JSX.Element[] = [];
  t.steps.forEach((r, i) => {
    rows.push(<StepRow key={`s${r.index}`} r={r} />);
    t.escalations
      .filter((e) => e.afterIndex === i)
      .forEach((e, j) => {
        rows.push(
          <li key={`e${i}-${j}`} className="escalate">
            ↑ escalate {e.from} → {e.to}
            {e.confidence !== null && (
              <span className="muted">
                {" "}
                (confidence {e.confidence.toFixed(2)} below floor {e.floor})
              </span>
            )}
          </li>,
        );
      });
  });
  const f = t.final;
  return (
    <section className="trace" aria-live="polite">
      {t.plan && (
        <div className="plan">
          <div className="plan-head">Plan</div>
          <div>{t.plan.rationale}</div>
          {t.scores && (
            <div className="chips">
              <span className="chip">task {t.scores.task}</span>
              <span className="chip">difficulty {t.scores.difficulty.toFixed(2)}</span>
              <span className="chip">needs retrieval {t.scores.needs_retrieval.toFixed(2)}</span>
              <span className="chip">risk {t.scores.risk.toFixed(2)}</span>
            </div>
          )}
        </div>
      )}
      <ol className="steps">
        {rows}
        {t.running && (
          <li className="step running">
            <div className="step-head">
              <span className="glyph spin" aria-hidden>
                ◌
              </span>
              <span className="step-title">{stepTitle(t.running.step)}</span>
              <span className="step-out muted">running…</span>
            </div>
          </li>
        )}
      </ol>
      {t.error && <div className="banner error">{t.error}</div>}
      {f && (
        <div className="final">
          <div className="final-answer">
            <span className="label">Answer</span>
            <span className="answer">{f.answer || "(no answer)"}</span>
            {correct !== undefined && (
              <span className={`verdict ${correct ? "ok" : "bad"}`}>
                {correct ? "correct" : "wrong"}
              </span>
            )}
          </div>
          {gold && gold.length > 0 && <div className="muted">gold: {gold.slice(0, 3).join(" | ")}</div>}
          <div className="stats">
            <div>
              <b>{fmtMs(f.compute_ms || f.latency_ms)}</b>
              <span>latency (warm)</span>
            </div>
            <div>
              <b>{fmtUsd(f.cost_usd)}</b>
              <span>est. cost</span>
            </div>
            <div>
              <b>{f.large_calls}</b>
              <span>large calls</span>
            </div>
            <div>
              <b>{f.confidence === null ? "–" : f.confidence.toFixed(2)}</b>
              <span>confidence</span>
            </div>
            <div>
              <b>{f.stop_reason.replace(/_/g, " ")}</b>
              <span>stopped because</span>
            </div>
          </div>
          <div className="route">
            route: <code>{f.route}</code>
          </div>
        </div>
      )}
    </section>
  );
}
