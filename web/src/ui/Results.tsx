import { useState } from 'react';
import type { WireReport, WireResult } from '../engine/protocol';

/** Spellings that sound identical. Long lists ('i' has five) are trimmed. */
function homophones(r: WireResult): string {
  const parts: string[] = [];
  for (let i = 0; i < r.words.length; i++) {
    const others = (r.alternatives[i] ?? []).filter((w) => w !== r.words[i]);
    if (!others.length) continue;
    const shown = others.slice(0, 3).join(', ');
    parts.push(`${r.words[i]} = ${shown}${others.length > 3 ? ` +${others.length - 3}` : ''}`);
  }
  return parts.join(' · ');
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

function Row({ result, rank }: { result: WireResult; rank: number }) {
  const [copied, setCopied] = useState(false);
  const alts = homophones(result);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch { /* clipboard blocked; the text is selectable anyway */ }
  };

  return (
    <li className="result">
      <button type="button" className="result-body" onClick={copy} title={result.arpabet}>
        <span className="rank">{rank}</span>
        <span className="result-text">
          <span className="phrase">{result.text}</span>
          <span className="ipa">/{result.ipa}/</span>
          {alts && <span className="alts">{alts}</span>}
        </span>
        <span className="metrics">
          <span className="metric" title="phone edit cost — lower sounds closer">{result.cost.toFixed(2)}</span>
          <span className="metric muted" title="ranking score — higher is better">{result.score.toFixed(2)}</span>
        </span>
        <span className={copied ? 'copied on' : 'copied'}>copied</span>
      </button>
    </li>
  );
}

export function Results({ report, busy }: { report: WireReport; busy: boolean }) {
  const { results, input, stats } = report;

  return (
    <section className={busy ? 'results stale' : 'results'}>
      <header className="results-head">
        <span className="sounds-like">
          sounds like <span className="ipa">/{input.ipa}/</span>
          <span className="muted"> · {plural(input.phones, 'phone')} · {plural(input.syllables, 'syllable')}</span>
        </span>
        <span className="muted timing">
          {results.length} of {stats.paths} paths · {stats.totalMs.toFixed(0)} ms
          {stats.hitSlotCap ? ' · hit the memory cap' : ''}
        </span>
      </header>

      {input.oov.length > 0 && (
        <p className="warn">
          Not in the pronunciation dictionary, so {input.oov.length === 1 ? 'it was' : 'they were'} left out
          of the sound: <strong>{input.oov.join(', ')}</strong>
        </p>
      )}

      {results.length === 0 ? (
        <p className="empty">
          Nothing came back. Raise <em>looseness</em>, relax the match toggles, or raise{' '}
          <em>paths searched</em>.
        </p>
      ) : (
        <ol className="result-list">
          <li className="legend" aria-hidden="true">
            <span className="metrics"><span className="metric">cost</span><span className="metric">score</span></span>
          </li>
          {results.map((r, i) => <Row key={r.text} result={r} rank={i + 1} />)}
        </ol>
      )}
    </section>
  );
}
