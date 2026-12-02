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
const OURS = new Set(["tuned", "tuned-budget"]);

function Pareto({ rows }: { rows: PolicyRow[] }) {
  const W = 560;
  const H = 300;
  const P = { l: 56, r: 16, t: 16, b: 44 };
  const maxCost = Math.max(...rows.map((r) => r.cost_per_query)) * 1.1 || 1e-4;
  const accs = rows.map((r) => r.accuracy);
  const lo = Math.max(0, Math.floor((Math.min(...accs) - 0.05) * 10) / 10);
  const hi = Math.min(1, Math.ceil((Math.max(...accs) + 0.05) * 10) / 10);
  const x = (c: number) => P.l + (c / maxCost) * (W - P.l - P.r);
  const y = (a: number) => H - P.b - ((a - lo) / (hi - lo)) * (H - P.t - P.b);
  const yTicks = Array.from({ length: Math.round((hi - lo) * 10) + 1 }, (_, i) => lo + i / 10);
  const xTicks = [0, maxCost / 3, (2 * maxCost) / 3, maxCost];
  // Label placement: right-edge labels sit left of their dot. Every dot and every placed label
  // is an obstacle box; a label that would hit one moves to the first clear line near its dot.
  type Box = { x0: number; x1: number; y0: number; y1: number };
  const hit = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const obstacles: Box[] = rows.map((r) => {
    const cx = x(r.cost_per_query);
    const cy = y(r.accuracy);
    const rad = (OURS.has(r.name) ? 7 : 5) + 3;
    return { x0: cx - rad, x1: cx + rad, y0: cy - rad, y1: cy + rad };
  });
  const labelPos = new Map<string, { x: number; y: number; right: boolean }>();
  [...rows]
    .sort((a, b) => y(a.accuracy) - y(b.accuracy))
    .forEach((r) => {
      const right = x(r.cost_per_query) > W * 0.62;
      const lx = x(r.cost_per_query) + (right ? -10 : 10);
      const width = (LABEL[r.name] ?? r.name).length * 6.0; // 12px system font measures ~5.5 units per character
      const x0 = right ? lx - width : lx;
      const x1 = right ? lx : lx + width;
      const box = (ly: number): Box => ({ x0, x1, y0: ly - 9, y1: ly + 3 });
      // Try beside the dot, then the line above, then below, then further out.
      const cy = y(r.accuracy);
      const tries = [4, -14, 22, -32, 40, -50, 58];
      let ly = cy + tries.find((d) => !obstacles.some((o) => hit(o, box(cy + d))))!;
      if (Number.isNaN(ly)) ly = cy + 4;
      obstacles.push(box(ly));
      labelPos.set(r.name, { x: lx, y: ly, right });
    });
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="pareto" role="img" aria-label="Accuracy versus cost per query">
      {yTicks.map((a) => (
        <g key={a}>
          <line x1={P.l} x2={W - P.r} y1={y(a)} y2={y(a)} className="grid" />
          <text x={P.l - 8} y={y(a) + 4} className="tick" textAnchor="end">
            {Math.round(a * 100)}%
          </text>
        </g>
      ))}
      {xTicks.map((c) => (
        <text key={c} x={x(c)} y={H - P.b + 18} className="tick" textAnchor="middle">
          ${(c * 1000).toFixed(2)}
        </text>
      ))}
      <text x={(W + P.l) / 2} y={H - 6} className="axis" textAnchor="middle">
        estimated cost per 1,000 queries (USD)
      </text>
      {rows.map((r) => (
        <g key={r.name}>
          <line x1={x(r.cost_per_query)} x2={x(r.cost_per_query)} y1={y(r.ci_low)} y2={y(r.ci_high)} className="ci" />
          <circle
            cx={x(r.cost_per_query)}
            cy={y(r.accuracy)}
            r={OURS.has(r.name) ? 7 : 5}
            className={OURS.has(r.name) ? "dot ours" : r.name === "oracle" ? "dot oracle" : "dot"}
          />
          {(() => {
            const pos = labelPos.get(r.name)!;
            return (
              <text x={pos.x} y={pos.y} className="dot-label" textAnchor={pos.right ? "end" : "start"}>
                {LABEL[r.name] ?? r.name}
              </text>
            );
          })()}
        </g>
      ))}
    </svg>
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
      <p className="muted">
        {summary.split} split · {rows[0]?.n ?? 0} questions per policy · generated {summary.generated}
      </p>
      <Pareto rows={rows} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Policy</th>
              <th>Accuracy (95% CI)</th>
              {slices.map((s) => (
                <th key={s}>{s}</th>
              ))}
              <th>Cost / 1k q</th>
              <th>p50</th>
              <th>p95</th>
              <th>Large calls / q</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className={OURS.has(r.name) ? "ours" : ""}>
                <td>{LABEL[r.name] ?? r.name}</td>
                <td>
                  {(r.accuracy * 100).toFixed(1)}%{" "}
                  <span className="muted">
                    ({(r.ci_low * 100).toFixed(1)}–{(r.ci_high * 100).toFixed(1)})
                  </span>
                </td>
                {slices.map((s) => (
                  <td key={s}>{r.per_slice[s] === undefined ? "–" : `${(r.per_slice[s] * 100).toFixed(0)}%`}</td>
                ))}
                <td>${(r.cost_per_query * 1000).toFixed(3)}</td>
                <td>{fmtMs(r.p50_ms)}</td>
                <td>{fmtMs(r.p95_ms)}</td>
                <td>{r.large_call_rate.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">{summary.note}</p>
    </section>
  );
}
