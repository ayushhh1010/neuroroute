import { useLayoutEffect, useRef, useState } from "react";
import type { PolicyRow, Summary } from "../types";
import { fmtMs } from "../trace";

const LABEL: Record<string, string> = {
  tuned: "NeuroRoute (tuned)",
  "tuned-budget": "NeuroRoute (budget)",
  rules: "NeuroRoute (untuned rules)",
  cascade: "Cascade (start small)",
  "always-small": "Always small",
  "always-medium": "Always medium",
  "always-large": "Always large",
  oracle: "Oracle (upper bound)",
};
const SLICE: Record<string, string> = { easy: "Easy", multihop: "Multi-hop", math: "Math" };
const OURS = new Set(["tuned", "tuned-budget"]);
const pct = (a: number) => `${(a * 100).toFixed(1)}%`;
// Round half up, as the README and deck do (0.825 -> 0.83); toFixed alone gives 0.82 for 0.825.
const fix2 = (v: number) => (Math.round(v * 100 + 1e-9) / 100).toFixed(2);

/** The element's inner width, kept current, so the chart is drawn at its real size and its text stays readable. */
function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

let measureCtx: CanvasRenderingContext2D | null | undefined;
/** Rendered width of a 13px chart label. */
function labelWidth(s: string, bold: boolean) {
  if (measureCtx === undefined) measureCtx = document.createElement("canvas").getContext("2d");
  if (!measureCtx) return s.length * (bold ? 7.4 : 7);
  measureCtx.font = `${bold ? 600 : 400} 13px "IBM Plex Sans Variable", "IBM Plex Sans", system-ui, sans-serif`;
  return measureCtx.measureText(s).width;
}

/** A round axis: a step of 1, 2, 2.5 or 5 times a power of ten, about five intervals, top at or above max. */
function niceAxis(max: number) {
  if (!(max > 0)) return { step: 0.02, top: 0.1 };
  const raw = max / 5;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw * (1 - 1e-9)) ?? 10 * mag;
  return { step, top: Math.ceil(max / step - 1e-9) * step };
}

function Pareto({ rows }: { rows: PolicyRow[] }) {
  const [ref, measured] = useWidth<HTMLDivElement>();
  const W = Math.max(300, measured || 720);
  // Narrow charts get extra height so dots that are close in accuracy still have room for their labels.
  const H = W < 560 ? 320 : Math.round(Math.min(340, Math.max(280, W * 0.42)));
  const P = { l: 52, r: 26, t: 20, b: 50 };
  // Cost axis in USD per 1,000 queries, with round ticks.
  const { step, top } = niceAxis(Math.max(...rows.map((r) => r.cost_per_query * 1000)));
  const decimals = Math.max(2, (String(+step.toPrecision(2)).split(".")[1] ?? "").length);
  const accs = rows.map((r) => r.accuracy);
  const lo = Math.max(0, Math.floor((Math.min(...accs) - 0.05) * 10) / 10);
  const hi = Math.min(1, Math.ceil((Math.max(...accs) + 0.05) * 10) / 10);
  const x = (perQuery: number) => P.l + ((perQuery * 1000) / top) * (W - P.l - P.r);
  const y = (a: number) => H - P.b - ((a - lo) / (hi - lo)) * (H - P.t - P.b);
  const yTicks = Array.from({ length: Math.round((hi - lo) * 10) + 1 }, (_, i) => lo + i / 10);
  const xTicks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step);
  // Label placement: a label sits after its dot unless it would run off the chart, then before it.
  // Every dot and every placed label is an obstacle; a label that would hit one moves to the first
  // clear line near its dot. Confidence lines pass behind labels (each label has a surface halo).
  type Box = { x0: number; x1: number; y0: number; y1: number };
  const hit = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const obstacles: Box[] = rows.map((r) => {
    const cx = x(r.cost_per_query);
    const cy = y(r.accuracy);
    const rad = (OURS.has(r.name) ? 7 : 5) + 3;
    return { x0: cx - rad, x1: cx + rad, y0: cy - rad, y1: cy + rad };
  });
  const labelPos = new Map<string, { x: number; y: number; before: boolean; leader: boolean }>();
  [...rows]
    .sort((a, b) => y(a.accuracy) - y(b.accuracy))
    .forEach((r) => {
      const cx = x(r.cost_per_query);
      const cy = y(r.accuracy);
      const width = labelWidth(LABEL[r.name] ?? r.name, OURS.has(r.name));
      const before = cx + 10 + width > W - 6;
      const lx = cx + (before ? -10 : 10);
      const x0 = before ? lx - width : lx;
      const x1 = before ? lx : lx + width;
      const box = (ly: number): Box => ({ x0, x1, y0: ly - 11, y1: ly + 4 });
      // Beside the dot, then the line above, then below, then further out.
      const tries = [4, -14, 22, -32, 40, -50, 58];
      const d = tries.find((t) => !obstacles.some((o) => hit(o, box(cy + t)))) ?? 4;
      const ly = Number.isNaN(cy) ? 0 : cy + d;
      obstacles.push(box(ly));
      // A label pushed more than a line away from its dot gets a thin leader back to it.
      labelPos.set(r.name, { x: lx, y: ly, before, leader: Math.abs(d) > 22 });
    });
  return (
    <div className="pareto" ref={ref}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Accuracy versus cost per query">
        {yTicks.map((a) => (
          <g key={a}>
            <line x1={P.l} x2={W - P.r} y1={y(a)} y2={y(a)} className="grid" />
            <text x={P.l - 8} y={y(a) + 4} className="tick" textAnchor="end">
              {Math.round(a * 100)}%
            </text>
          </g>
        ))}
        {xTicks.map((c) => (
          <text key={c} x={x(c / 1000)} y={H - P.b + 20} className="tick" textAnchor="middle">
            ${c.toFixed(decimals)}
          </text>
        ))}
        <text x={(W + P.l) / 2} y={H - 10} className="axis" textAnchor="middle">
          estimated cost per 1,000 queries (USD)
        </text>
        {rows.map((r) => (
          <g key={r.name} className="mark">
            <title>
              {`${LABEL[r.name] ?? r.name}: ${pct(r.accuracy)} (95% CI ${pct(r.ci_low)}–${pct(r.ci_high)}), $${(
                r.cost_per_query * 1000
              ).toFixed(3)} per 1,000 queries`}
            </title>
            <line x1={x(r.cost_per_query)} x2={x(r.cost_per_query)} y1={y(r.ci_low)} y2={y(r.ci_high)} className="ci" />
            <circle
              cx={x(r.cost_per_query)}
              cy={y(r.accuracy)}
              r={OURS.has(r.name) ? 7 : 5}
              className={OURS.has(r.name) ? "dot ours" : r.name === "oracle" ? "dot oracle" : "dot"}
            />
            <circle cx={x(r.cost_per_query)} cy={y(r.accuracy)} r={14} className="hit" />
          </g>
        ))}
        {rows.map((r) => {
          const pos = labelPos.get(r.name)!;
          if (!pos.leader) return null;
          const cx = x(r.cost_per_query);
          const cy = y(r.accuracy);
          const ty = pos.y - 4;
          const k = 9 / Math.hypot(pos.x - cx, ty - cy || 1); // start just outside the dot
          return (
            <line
              key={`l-${r.name}`}
              x1={cx + (pos.x - cx) * k}
              y1={cy + (ty - cy) * k}
              x2={pos.x + (pos.before ? 2 : -2)}
              y2={ty}
              className="leader"
            />
          );
        })}
        {rows.map((r) => {
          const pos = labelPos.get(r.name)!;
          return (
            <text
              key={r.name}
              x={pos.x}
              y={pos.y}
              className={OURS.has(r.name) ? "dot-label ours" : "dot-label"}
              textAnchor={pos.before ? "end" : "start"}
            >
              {LABEL[r.name] ?? r.name}
            </text>
          );
        })}
      </svg>
    </div>
  );
}

/** Plain comparisons against the always-large baseline, computed from the rows shown. */
function Reading({ rows }: { rows: PolicyRow[] }) {
  const large = rows.find((r) => r.name === "always-large");
  const ours = rows.filter((r) => OURS.has(r.name));
  return (
    <ul className="reading">
      <li>
        <b>How to read it</b>
        Each dot is one policy on the same questions. Higher is more accurate, further left is cheaper. The vertical
        line through a dot is its 95% confidence interval.
      </li>
      {large &&
        large.cost_per_query > 0 &&
        ours.map((r) => {
          const diff = (r.accuracy - large.accuracy) * 100;
          return (
            <li key={r.name}>
              <b>{LABEL[r.name]}</b>
              {Math.abs(diff) < 0.05
                ? "Same accuracy as always large"
                : `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)} points against always large`}
              , at {fix2(r.cost_per_query / large.cost_per_query)}× its cost and {fix2(r.large_call_rate)}{" "}
              large-model calls per question.
            </li>
          );
        })}
    </ul>
  );
}

export function Results({ summary }: { summary: Summary | null }) {
  if (!summary) {
    return <p className="muted">No results file found. Run the eval and the export script first.</p>;
  }
  const rows = summary.policies;
  const slices = ["easy", "multihop", "math"].filter((s) => rows.some((r) => s in r.per_slice));
  return (
    <section className="results">
      <p className="lede">
        {rows[0]?.n ?? 0} questions per policy from the {summary.split} split, generated {summary.generated}.
      </p>
      <div className="results-top">
        <Pareto rows={rows} />
        <Reading rows={rows} />
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Policy</th>
              <th>Accuracy (95% CI)</th>
              {slices.map((s) => (
                <th key={s} className="n">
                  {SLICE[s] ?? s}
                </th>
              ))}
              <th className="n">Cost / 1k q</th>
              <th className="n">p50</th>
              <th className="n">p95</th>
              <th className="n">Large calls / q</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className={OURS.has(r.name) ? "ours" : ""}>
                <td>{LABEL[r.name] ?? r.name}</td>
                <td>
                  {pct(r.accuracy)}{" "}
                  <span className="ci-range">
                    ({(r.ci_low * 100).toFixed(1)}–{(r.ci_high * 100).toFixed(1)})
                  </span>
                </td>
                {slices.map((s) => (
                  <td key={s} className="n">
                    {r.per_slice[s] === undefined ? "–" : `${(r.per_slice[s] * 100).toFixed(0)}%`}
                  </td>
                ))}
                <td className="n">${(r.cost_per_query * 1000).toFixed(3)}</td>
                <td className="n">{fmtMs(r.p50_ms)}</td>
                <td className="n">{fmtMs(r.p95_ms)}</td>
                <td className="n">{fix2(r.large_call_rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">{summary.note}</p>
    </section>
  );
}
