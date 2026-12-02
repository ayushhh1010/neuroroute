import type { EngineEvent, Health, Preset, Summary, Trace } from "./types";

// Same origin when FastAPI serves the build; a separate backend (e.g. Render) when the static
// Space is built with VITE_API_URL set.
const API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export async function getHealth(timeoutMs = 4000): Promise<Health | null> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`${API}/api/health`, { signal: ctl.signal });
    if (!r.ok) return null;
    return (await r.json()) as Health;
  } catch {
    return null;
  } finally {
    clearTimeout(t);
  }
}

export async function getPresets(): Promise<Preset[]> {
  try {
    const r = await fetch(`${API}/api/presets`);
    return r.ok ? ((await r.json()) as Preset[]) : [];
  } catch {
    return [];
  }
}

export async function loadReplay(): Promise<{ traces: Trace[]; summary: Summary | null }> {
  const [t, s] = await Promise.all([
    fetch("data/traces.json").then((r) => (r.ok ? r.json() : [])).catch(() => []),
    fetch("data/summary.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  return { traces: t as Trace[], summary: s as Summary | null };
}

export class AskError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

/** POST a question and call onEvent for every server-sent event until the stream ends. */
export async function ask(
  form: FormData,
  onEvent: (ev: EngineEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`${API}/api/ask`, { method: "POST", body: form, signal });
  if (!r.ok || !r.body) {
    let msg = `HTTP ${r.status}`;
    try {
      msg = ((await r.json()) as { error?: string }).error ?? msg;
    } catch {
      /* not JSON */
    }
    throw new AskError(msg, r.status);
  }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let cut: number;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data: "))
        .map((l) => l.slice(6))
        .join("\n");
      if (data) onEvent(JSON.parse(data) as EngineEvent);
    }
  }
}
