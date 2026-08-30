import { useEffect, useRef, useState } from 'react';
import { EngineClient, type EngineStatus } from './engine/client';
import type { WireReport } from './engine/protocol';
import { Controls } from './ui/Controls';
import { Results } from './ui/Results';
import { DEFAULTS, loadSettings, saveSettings, toPunOptions, type Settings } from './ui/settings';

const EXAMPLES = ['ice cream', 'peer pressure', 'a moment of silence', 'sweet dreams', 'cellar door'];
const DEBOUNCE_MS = 220;

export default function App() {
  const [status, setStatus] = useState<EngineStatus>({ phase: 'loading', loaded: 0, total: 0 });
  const [text, setText] = useState('');
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [report, setReport] = useState<WireReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const client = useRef<EngineClient | null>(null);

  // The stored settings are read here rather than in useState's initialiser so
  // that a build ever rendered on a server would not touch localStorage.
  useEffect(() => { setSettings(loadSettings()); }, []);
  useEffect(() => { saveSettings(settings); }, [settings]);

  useEffect(() => {
    const c = new EngineClient(`${import.meta.env.BASE_URL}lexicon.bin`, setStatus);
    client.current = c;
    return () => { client.current = null; c.dispose(); };
  }, []);

  const ready = status.phase === 'ready';

  useEffect(() => {
    if (!ready) return;
    const query = text.trim();
    if (!query) { setReport(null); setError(null); setBusy(false); return; }

    let live = true;
    setBusy(true);
    const timer = setTimeout(() => {
      client.current?.query(query, toPunOptions(settings))
        .then((r) => { if (live) { setReport(r); setError(null); } })
        .catch((e: Error) => { if (live) { setError(e.message); setReport(null); } })
        .finally(() => { if (live) setBusy(false); });
    }, DEBOUNCE_MS);

    return () => { live = false; clearTimeout(timer); };
  }, [text, settings, ready]);

  return (
    <div className="app">
      <header className="masthead">
        <h1>punmaker</h1>
        <p className="tagline">
          Type a phrase. It gets turned into one stream of sounds and re-cut into different real
          words — that re-cutting is the pun.
        </p>
      </header>

      <div className="search">
        <input
          type="text"
          value={text}
          autoFocus
          spellCheck={false}
          autoComplete="off"
          placeholder={ready ? 'ice cream' : 'loading the pronunciation lexicon…'}
          disabled={!ready}
          onChange={(e) => setText(e.currentTarget.value)}
        />
        <span className={busy ? 'spinner on' : 'spinner'} aria-hidden="true" />
      </div>

      <div className="examples">
        {EXAMPLES.map((e) => (
          <button key={e} type="button" className="chip" disabled={!ready} onClick={() => setText(e)}>
            {e}
          </button>
        ))}
      </div>

      <main className="layout">
        <Controls value={settings} onChange={setSettings} disabled={!ready} />

        <div className="panel">
          {status.phase === 'loading' && <Loading loaded={status.loaded} total={status.total} />}
          {status.phase === 'error' && <p className="error">The engine failed to start: {status.message}</p>}
          {error && <p className="error">{error}</p>}
          {ready && !report && !error && (
            <p className="empty">
              Nothing typed yet. Everything is computed in this tab — no request leaves the page
              after the lexicon has loaded.
            </p>
          )}
          {report && !error && <Results report={report} busy={busy} />}
        </div>
      </main>

      <footer className="footer">
        {status.phase === 'ready' && (
          <span>
            {status.info.words.toLocaleString()} words · {status.info.entries.toLocaleString()} pronunciations ·{' '}
            {status.info.bigrams.toLocaleString()} bigrams · {(status.info.bytes / 1e6).toFixed(1)} MB, parsed in{' '}
            {status.info.loadMs.toFixed(0)} ms
          </span>
        )}
      </footer>
    </div>
  );
}

function Loading({ loaded, total }: { loaded: number; total: number }) {
  const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
  return (
    <div className="loading">
      <div className="bar"><div className="bar-fill" style={{ width: `${pct}%` }} /></div>
      <p className="muted">
        Loading the lexicon — {(loaded / 1e6).toFixed(1)} MB{total > 0 && ` of ${(total / 1e6).toFixed(1)} MB`}.
        It is fetched once; the whole engine then runs in this tab.
      </p>
    </div>
  );
}
