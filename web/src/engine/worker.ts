/**
 * The engine runs here, off the main thread: loading the 13 MB lexicon parses a
 * few dozen typed-array views and a query settles in tens of milliseconds, but
 * neither should be able to stutter typing.
 */
/// <reference lib="webworker" />
import { PunEngine, isVowel, toIpa } from '@punmaker/core';
import type { PunOptions, WireReport, WireResult, WorkerRequest, WorkerResponse } from './protocol';

let engine: PunEngine | null = null;

const post = (msg: WorkerResponse) => (self as unknown as Worker).postMessage(msg);

async function fetchLexicon(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`lexicon fetch failed: ${res.status} ${res.statusText}`);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());

  // content-length is only a progress hint: a host that gzips the artifact
  // reports the compressed size while the reader yields decoded bytes, so the
  // chunks decide the final length, never the header.
  const total = Number(res.headers.get('content-length') ?? 0);
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0, lastPct = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const pct = total > 0 ? Math.min(100, Math.floor((received / total) * 100)) : -1;
    if (pct !== lastPct) { lastPct = pct; post({ type: 'progress', loaded: received, total }); }
  }
  if (chunks.length === 1) return chunks[0];

  const bytes = new Uint8Array(received);
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  return bytes;
}

async function init(url: string): Promise<void> {
  const t0 = performance.now();
  const bytes = await fetchLexicon(url);
  const t1 = performance.now();
  engine = PunEngine.load(bytes);
  const t2 = performance.now();
  post({
    type: 'ready',
    info: {
      bytes: bytes.byteLength,
      words: engine.lexicon.numWords,
      entries: engine.lexicon.numEntries,
      bigrams: engine.lexicon.header.bigrams,
      fetchMs: t1 - t0,
      loadMs: t2 - t1,
    },
  });
}

function run(text: string, opts: PunOptions): WireReport {
  if (!engine) throw new Error('engine is not loaded yet');
  const t0 = performance.now();
  const report = engine.pun(text, opts);
  const totalMs = performance.now() - t0;

  const results: WireResult[] = report.results.map((r) => ({
    text: r.text,
    words: r.words,
    alternatives: r.alternatives,
    cost: r.cost,
    score: r.score,
    ipa: r.ipa,
    arpabet: r.arpabet,
  }));

  let syllables = 0;
  for (const p of report.input.phones) if (isVowel(p)) syllables++;

  return {
    results,
    input: {
      tokens: report.input.tokens,
      oov: report.input.oov,
      ipa: toIpa(report.input.phones, report.input.stress),
      phones: report.input.phones.length,
      syllables,
    },
    stats: {
      decodeMs: report.stats.decodeMs,
      rankMs: report.stats.rankMs,
      totalMs,
      paths: report.stats.paths,
      settled: report.stats.settled,
      layersTruncated: report.stats.layersTruncated,
      hitSlotCap: report.stats.hitSlotCap,
    },
  };
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') { await init(msg.url); return; }
    post({ type: 'result', id: msg.id, report: run(msg.text, msg.opts) });
  } catch (err) {
    post({
      type: 'failed',
      id: msg.type === 'query' ? msg.id : null,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
