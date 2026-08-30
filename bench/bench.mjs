#!/usr/bin/env node
/**
 * Decoder benchmark. The number that matters is p95 for a phrase-length target
 * against the full lexicon: it decides whether the engine can live in the
 * browser or needs a server.
 *
 *   node bench/bench.mjs [--reps 15] [--cost 0.42] [--k 25]
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { PunEngine, toArpa } from '../packages/core/dist/index.js';
import { PHRASES } from './phrases.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const arg = (name, def) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > -1 ? Number(process.argv[i + 1]) : def;
};
const REPS = arg('reps', 15);
const MAX_COST_PER_PHONE = arg('cost', 0.42);
const K = arg('k', 25);

const path = resolve(HERE, '../packages/core/lexicon.bin');
const raw = readFileSync(path);
const bytes = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);

const memBefore = process.memoryUsage().heapUsed;
const tLoad = performance.now();
const eng = PunEngine.load(bytes);
const loadMs = performance.now() - tLoad;
const memAfter = process.memoryUsage().heapUsed;

console.log(`artifact      ${(raw.length / 1e6).toFixed(2)} MB on disk`);
console.log(`load          ${loadMs.toFixed(1)} ms, +${((memAfter - memBefore) / 1e6).toFixed(1)} MB heap`);
console.log(`lexicon       ${eng.lexicon.numWords} words / ${eng.lexicon.numEntries} prons / ${eng.lexicon.numNodes} trie nodes`);
console.log(`settings      maxCostPerPhone=${MAX_COST_PER_PHONE} k=${K} reps=${REPS}\n`);

const pct = (xs, p) => xs.slice().sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(xs.length * p))];

const rows = [];
const allTimes = [];
for (const phrase of PHRASES) {
  const ph = eng.toPhones(phrase);
  if (ph.oov.length) { console.log(`skip "${phrase}" — oov: ${ph.oov}`); continue; }
  const opts = { k: K, limit: K, maxCostPerPhone: MAX_COST_PER_PHONE };
  eng.pun(phrase, opts); // warm
  const times = [];
  let stats = null, nres = 0;
  for (let r = 0; r < REPS; r++) {
    const t = performance.now();
    const out = eng.pun(phrase, opts);
    times.push(performance.now() - t);
    stats = out.stats; nres = out.results.length;
  }
  allTimes.push(...times);
  rows.push({
    phrase, m: ph.phones.length, med: pct(times, 0.5), p95: pct(times, 0.95),
    settled: stats.settled, slots: stats.slots, results: nres,
    trunc: stats.layersTruncated,
  });
}

console.log('  m  median   p95    settled    slots  res  trunc  phrase');
for (const r of rows) {
  console.log(
    `${String(r.m).padStart(3)} ${r.med.toFixed(1).padStart(7)} ${r.p95.toFixed(1).padStart(6)} ` +
    `${String(r.settled).padStart(9)} ${String(r.slots).padStart(8)} ${String(r.results).padStart(4)} ` +
    `${String(r.trunc).padStart(6)}  ${r.phrase}`,
  );
}
console.log(`\noverall  median ${pct(allTimes, 0.5).toFixed(1)} ms   p95 ${pct(allTimes, 0.95).toFixed(1)} ms   max ${Math.max(...allTimes).toFixed(1)} ms`);
const upTo12 = rows.filter((r) => r.m <= 12).flatMap((r) => [r.med, r.p95]);
if (upTo12.length) console.log(`<=12 phones: p95 ${pct(rows.filter(r => r.m <= 12).map(r => r.p95), 0.95).toFixed(1)} ms  (trip-wire: 150 ms)`);
