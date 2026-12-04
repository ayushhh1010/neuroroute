import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ask, AskError, getHealth, getPresets, initApi, loadReplay } from "./api";
import { Results } from "./components/Results";
import { TraceView } from "./components/TraceView";
import { emptyTrace, reduce, replayEvents } from "./trace";
import type { EngineEvent, Health, Preset, Summary, Trace } from "./types";

type Tab = "ask" | "replay" | "results";
type Action = EngineEvent | { type: "reset"; text: string };

function reducer(s: ReturnType<typeof emptyTrace>, a: Action) {
  return a.type === "reset" ? emptyTrace(a.text) : reduce(s, a);
}

export default function App() {
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [traces, setTraces] = useState<Trace[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [tab, setTab] = useState<Tab>("replay");
  const [trace, dispatch] = useReducer(reducer, emptyTrace());
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);
  const [waking, setWaking] = useState(false);
  const [selected, setSelected] = useState<Trace | null>(null);
  const timers = useRef<number[]>([]);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    loadReplay().then(({ traces, summary }) => {
      setTraces(traces);
      setSummary(summary);
    });
    // A backend on a free host sleeps when idle and takes a minute or two to wake. The health
    // request itself wakes it, so keep asking every 10 s for up to 3 minutes before settling on
    // replay mode. Same for a backend that answers but is still loading its index.
    let cancelled = false;
    let tries = 0;
    let timer = 0;
    initApi().then((api) => {
      const check = () =>
        getHealth(api ? 8000 : 4000).then((h) => {
          if (cancelled) return;
          if (h?.ready) {
            setHealth(h);
            setWaking(false);
            setTab("ask");
            getPresets().then(setPresets);
          } else if ((api || h) && ++tries < 18) {
            setWaking(true);
            timer = window.setTimeout(check, 10000);
          } else {
            setHealth(h);
            setWaking(false);
          }
        });
      check();
    });
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  const stopReplay = () => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
  };

  const playTrace = (t: Trace) => {
    stopReplay();
    abort.current?.abort();
    setSelected(t);
    setBanner(null);
    const evs = replayEvents(t.text, t.result);
    // Pace the recorded events (compressed): long steps take longer, capped for watchability.
    let at = 0;
    evs.forEach((ev) => {
      if (ev.type === "step_end") at += Math.min(1400, 250 + ev.result.latency_ms / 8);
      else at += 120;
      timers.current.push(window.setTimeout(() => dispatch(ev), at));
    });
  };

  const submit = async (form: FormData, text: string) => {
    stopReplay();
    abort.current?.abort();
    const ctl = new AbortController();
    abort.current = ctl;
    setSelected(null);
    setBanner(null);
    setBusy(true);
    dispatch({ type: "reset", text });
    try {
      await ask(form, dispatch, ctl.signal);
    } catch (e) {
      if (ctl.signal.aborted) return;
      setBanner(e instanceof AskError ? e.message : "The live backend is unreachable. Recorded runs still work.");
    } finally {
      setBusy(false);
      getHealth().then((h) => h && setHealth(h)); // refresh the remaining-queries counter
    }
  };

  const live = !!health?.ready;
  return (
    <div className="app">
      <header>
        <div className="brand">
          <h1>NeuroRoute</h1>
          <p>Per-question inference planning: which model, which evidence, which tools, which checks, and when to stop.</p>
        </div>
        <span className={`mode ${live ? "live" : ""}`}>
          {live
            ? `live · ${health.profile} profile`
            : waking
              ? "waking live backend…"
              : health === undefined
                ? "checking backend…"
                : "replay mode"}
        </span>
      </header>

      <nav className="tabs" role="tablist">
        {live && (
          <button role="tab" aria-selected={tab === "ask"} onClick={() => setTab("ask")}>
            Ask live
          </button>
        )}
        <button role="tab" aria-selected={tab === "replay"} onClick={() => setTab("replay")}>
          Recorded runs
        </button>
        <button role="tab" aria-selected={tab === "results"} onClick={() => setTab("results")}>
          Results
        </button>
      </nav>

      {tab === "ask" && live && (
        <AskPanel presets={presets} busy={busy} remaining={health!.daily_queries_remaining} onSubmit={submit} />
      )}
      {tab === "replay" && <ReplayPanel traces={traces} selected={selected} onPick={playTrace} />}
      {tab === "results" && <Results summary={summary} />}

      {tab !== "results" && (
        <>
          {banner && <div className="banner error">{banner}</div>}
          <TraceView t={trace} gold={selected?.gold} correct={selected && trace.final ? selected.correct : undefined} />
        </>
      )}

      <footer>
        Evaluated models: small and medium run locally (Qwen3 1.7B / 4B via Ollama); large is gpt-oss-120b and the
        verifier gpt-oss-20b on Groq.
        {live && health.profile !== "local" && (
          <>
            {" "}
            This live backend runs the {health.profile} profile instead: small {health.tiers.small}, medium{" "}
            {health.tiers.medium}, large {health.tiers.large}, so its answers are not the evaluated system's.
          </>
        )}{" "}
        Costs are estimates from list prices.{" "}
        <a href="https://github.com/ayushhh1010/neuroroute" target="_blank" rel="noreferrer">
          Source on GitHub
        </a>
        .
      </footer>
    </div>
  );
}

function AskPanel({
  presets,
  busy,
  remaining,
  onSubmit,
}: {
  presets: Preset[];
  busy: boolean;
  remaining: number;
  onSubmit: (f: FormData, text: string) => void;
}) {
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const go = (q: string) => {
    const f = new FormData();
    f.set("text", q);
    if (file) f.set(file.type.startsWith("image/") ? "image" : "audio", file);
    onSubmit(f, q);
  };
  return (
    <section className="ask">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (text.trim() || file) go(text.trim());
        }}
      >
        <label htmlFor="q" className="sr-only">
          Question
        </label>
        <textarea
          id="q"
          value={text}
          maxLength={1000}
          rows={2}
          placeholder="Ask anything: a fact, a multi-step question, a word problem…"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              if (text.trim() || file) go(text.trim());
            }
          }}
        />
        <div className="row">
          <label className="file">
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,audio/*"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
            {file ? file.name : "Attach image or audio"}
          </label>
          <span className="muted">{remaining} live queries left today</span>
          <button type="submit" disabled={busy || (!text.trim() && !file)}>
            {busy ? "Routing…" : "Ask"}
          </button>
        </div>
      </form>
      {presets.length > 0 && (
        <div className="presets">
          {presets.map((p) => (
            <button
              key={p.label}
              type="button"
              aria-pressed={p.text === text.trim()}
              disabled={busy}
              onClick={() => (setText(p.text), go(p.text))}
              title={p.expect}
            >
              {p.label}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

function ReplayPanel({
  traces,
  selected,
  onPick,
}: {
  traces: Trace[];
  selected: Trace | null;
  onPick: (t: Trace) => void;
}) {
  const [slice, setSlice] = useState<"all" | Trace["slice"]>("all");
  const [query, setQuery] = useState("");
  const shown = useMemo(
    () =>
      traces
        .filter((t) => slice === "all" || t.slice === slice)
        .filter((t) => !query || t.text.toLowerCase().includes(query.toLowerCase()))
        .slice(0, 60),
    [traces, slice, query],
  );
  if (traces.length === 0) return <p className="muted">No recorded runs found.</p>;
  return (
    <section className="replay">
      <p className="muted">
        Real runs from the evaluation (held-out test questions), replayed step by step with their recorded latency,
        cost and confidence.
      </p>
      <div className="row">
        <select value={slice} onChange={(e) => setSlice(e.target.value as typeof slice)} aria-label="Question type">
          <option value="all">All types</option>
          <option value="easy">Easy facts (NQ-Open)</option>
          <option value="multihop">Multi-hop (HotpotQA)</option>
          <option value="math">Math (GSM8K)</option>
        </select>
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Filter questions" aria-label="Filter questions" />
      </div>
      <ul className="qlist">
        {shown.map((t) => (
          <li key={t.id}>
            <button className={selected?.id === t.id ? "active" : ""} onClick={() => onPick(t)}>
              <span className={`tag t-${t.slice}`}>{t.slice}</span>
              <span className="qtext">{t.text}</span>
              <span className={`dotv ${t.correct ? "ok" : "bad"}`} aria-label={t.correct ? "correct" : "wrong"} />
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
