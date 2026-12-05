import { Fragment, useState } from "react";
import type { StepKind, StepResult } from "../types";
import { fmtMs, fmtUsd, stepTitle, type TraceState } from "../trace";

// Legend order follows the fixed categorical slot order in styles.css (--k-*).
const KINDS: { kind: StepKind; label: string }[] = [
  { kind: "model", label: "model call" },
  { kind: "retrieve", label: "retrieval" },
  { kind: "tool", label: "tool" },
  { kind: "verify", label: "check" },
  { kind: "vision", label: "vision" },
  { kind: "transcribe", label: "speech" },
];

function Detail({ r }: { r: StepResult }) {
  const d = r.detail ?? {};
  const code = typeof d.code === "string" ? d.code : null;
  const samples = Array.isArray(d.samples) ? (d.samples as string[]) : null;
  const titles = Array.isArray(d.titles) ? (d.titles as string[]) : null;
  return (
    <div className="detail">
      {r.step.reason && <div>why: {r.step.reason}</div>}
      {r.model && (
        <div>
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

/** One step's span on a shared time axis: starts where the previous steps ended. */
function Timeline({ start, dur, total, kind }: { start: number; dur: number; total: number; kind: StepKind }) {
  if (!(total > 0) || kind === "stop") return <span className="tl" aria-hidden />;
  const left = Math.min(100, Math.max(0, (start / total) * 100));
  const width = Math.min(100 - left, Math.max(0, (dur / total) * 100));
  return (
    <span className="tl" aria-hidden>
      <span className={`tl-bar k-${kind}`} style={{ left: `${left}%`, width: `${width}%` }} />
    </span>
  );
}

function StepRow({ r, start, total }: { r: StepResult; start: number; total: number }) {
  const [open, setOpen] = useState(false);
  const conf = r.confidence;
  return (
    <li className={`step ${r.error ? "step-error" : ""}`}>
      <button className="step-head" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="step-title">
          <span className={`sw k-${r.step.kind}`} aria-hidden />
          <span>{stepTitle(r.step)}</span>
        </span>
        <span className="step-out">
          {r.error
            ? `error: ${r.error.slice(0, 70)}`
            : r.step.kind === "retrieve" || r.step.kind === "verify"
              ? ""
              : r.output.slice(0, 60)}
        </span>
        <Timeline start={start} dur={r.latency_ms} total={total} kind={r.step.kind} />
        <span className="num conf-cell">
          {conf !== null ? (
            <span className="conf" title="confidence">
              <span className="conf-track" aria-hidden>
                <span className="conf-bar" style={{ width: `${Math.round(Math.min(1, Math.max(0, conf)) * 100)}%` }} />
              </span>
              <span>{conf.toFixed(2)}</span>
            </span>
          ) : (
            <span className="dim">–</span>
          )}
        </span>
        <span className="num t-cell">{fmtMs(r.latency_ms)}</span>
        <span className="num c-cell dim">{fmtUsd(r.cost_usd)}</span>
      </button>
      {open && <Detail r={r} />}
    </li>
  );
}

export function TraceView({ t, gold, correct }: { t: TraceState; gold?: string[]; correct?: number }) {
  if (!t.text && !t.final && !t.running) return null;
  const dur = (r: StepResult) => (Number.isFinite(r.latency_ms) && r.latency_ms > 0 ? r.latency_ms : 0);
  const total = t.steps.reduce((a, r) => a + dur(r), 0);
  const rows: JSX.Element[] = [];
  let at = 0;
  t.steps.forEach((r, i) => {
    rows.push(<StepRow key={`s${r.index}`} r={r} start={at} total={total} />);
    at += dur(r);
    t.escalations
      .filter((e) => e.afterIndex === i)
      .forEach((e, j) => {
        rows.push(
          <li key={`e${i}-${j}`} className="escalate">
            <b>↑ escalate</b>
            <span>
              {e.from} → {e.to}
            </span>
            {e.confidence !== null && (
              <span className="muted">
                (confidence {e.confidence.toFixed(2)} below floor {e.floor})
              </span>
            )}
          </li>,
        );
      });
  });
  const kinds = KINDS.filter((k) => t.steps.some((r) => r.step.kind === k.kind));
  const f = t.final;
  // Short answers are the headline; a long one reads as body text in a bounded, scrollable block.
  const longAnswer = !!f && (f.answer.length > 80 || f.answer.includes("\n"));
  return (
    <section className="trace" aria-live="polite">
      {t.text && <h2 className="trace-q">{t.text}</h2>}
      {t.plan && (
        <div className="plan">
          <div className="plan-head">Plan</div>
          <p className="plan-text">{t.plan.rationale}</p>
          {t.scores && (
            <dl className="facts">
              <div>
                <dt>task</dt>
                <dd>{t.scores.task}</dd>
              </div>
              <div>
                <dt>difficulty</dt>
                <dd>{t.scores.difficulty.toFixed(2)}</dd>
              </div>
              <div>
                <dt>needs retrieval</dt>
                <dd>{t.scores.needs_retrieval.toFixed(2)}</dd>
              </div>
              <div>
                <dt>risk</dt>
                <dd>{t.scores.risk.toFixed(2)}</dd>
              </div>
            </dl>
          )}
        </div>
      )}
      {(rows.length > 0 || t.running) && (
        <div className="steps-wrap">
          <div className="steps-head" aria-hidden>
            <span>Step</span>
            <span>Output</span>
            <span>Timeline</span>
            <span className="num">Confidence</span>
            <span className="num">Time</span>
            <span className="num">Cost</span>
          </div>
          <ol className="steps">
            {rows}
            {t.running && (
              <li className="step running">
                <div className="step-head">
                  <span className="step-title">
                    <span className="spin" aria-hidden />
                    <span>{stepTitle(t.running.step)}</span>
                  </span>
                  <span className="step-out">running…</span>
                </div>
              </li>
            )}
          </ol>
          {kinds.length > 1 && (
            <div className="legend" aria-label="Step kinds">
              {kinds.map((k) => (
                <span key={k.kind}>
                  <span className={`sw k-${k.kind}`} aria-hidden />
                  {k.label}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
      {t.error && <div className="banner error">{t.error}</div>}
      {f && (
        <div className="final">
          <div className={`final-answer${longAnswer ? " is-long" : ""}`}>
            <span className="label">Answer</span>
            <span className="answer" tabIndex={longAnswer ? 0 : undefined}>
              {f.answer || "(no answer)"}
            </span>
            {correct !== undefined && (
              <span className={`verdict ${correct ? "ok" : "bad"}`}>
                <span aria-hidden>{correct ? "✓ " : "✕ "}</span>
                {correct ? "correct" : "wrong"}
              </span>
            )}
          </div>
          {gold && gold.length > 0 && <div className="gold">gold: {gold.slice(0, 3).join(" | ")}</div>}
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
            route:{" "}
            <code>
              {f.route.split(">").map((seg, i) => (
                <Fragment key={i}>
                  {i > 0 && (
                    <>
                      {">"}
                      <wbr />
                    </>
                  )}
                  {seg}
                </Fragment>
              ))}
            </code>
          </div>
        </div>
      )}
    </section>
  );
}
