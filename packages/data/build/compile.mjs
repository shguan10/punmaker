#!/usr/bin/env node
/**
 * Compile the raw dictionaries into the single binary lexicon artifact that
 * @punmaker/core loads. Run after ./fetch.sh.
 *
 *   node build/compile.mjs [--out ../core/lexicon.bin]
 *
 * Layout of the artifact (little-endian):
 *   'PMLX' | u32 headerLen | header JSON (padded to 8) | sections (8-aligned)
 * The header names every section, its byte offset, length and element type, so
 * the reader is a loop and the format can grow without a version bump.
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const RAW = resolve(HERE, '../raw');
const argOut = process.argv.indexOf('--out');
const OUT = argOut > -1 ? resolve(process.argv[argOut + 1]) : resolve(HERE, '../../core/lexicon.bin');

const PHONES = [
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
  'B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R',
  'S', 'SH', 'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH',
];
const PHONE_ID = new Map(PHONES.map((p, i) => [p, i]));
const NP = PHONES.length;

// ------------------------------------------------------------------ cmudict

function parseCmudict(text) {
  /** word -> [{phones:Uint8Array, stress:Uint8Array}] */
  const byWord = new Map();
  let skipped = 0;
  for (const line of text.split('\n')) {
    if (!line || line.startsWith(';;;')) continue;
    const hash = line.indexOf('#');
    const body = (hash === -1 ? line : line.slice(0, hash)).trim();
    if (!body) continue;
    const parts = body.split(/\s+/);
    let word = parts[0];
    const variant = word.match(/^(.*)\((\d+)\)$/);
    if (variant) word = variant[1];
    // Keep letters, apostrophes, periods and internal hyphens; drop the
    // punctuation entries (!exclamation-point) and anything with a digit.
    if (!/^[a-z][a-z'.-]*$/.test(word)) { skipped++; continue; }
    const phones = new Uint8Array(parts.length - 1);
    const stress = new Uint8Array(parts.length - 1);
    let ok = true, n = 0;
    for (let i = 1; i < parts.length; i++) {
      const tok = parts[i];
      const m = tok.match(/^([A-Z]+)([0-2])?$/);
      if (!m) { ok = false; break; }
      const id = PHONE_ID.get(m[1]);
      if (id === undefined) { ok = false; break; }
      phones[n] = id;
      // 0 -> unstressed(3) so "no mark at all" stays distinguishable from
      // "explicitly unstressed"; consonants carry no mark.
      stress[n] = m[2] === undefined ? 0 : m[2] === '0' ? 3 : m[2] === '1' ? 1 : 2;
      n++;
    }
    if (!ok || n === 0) { skipped++; continue; }
    let list = byWord.get(word);
    if (!list) byWord.set(word, (list = []));
    const key = phones.join(',');
    if (!list.some((e) => e.phones.join(',') === key && e.stress.join(',') === stress.join(','))) {
      list.push({ phones: phones.subarray(0, n), stress: stress.subarray(0, n) });
    }
  }
  return { byWord, skipped };
}

// ----------------------------------------------------------------- bigrams

/**
 * Phrase knowledge lives in a bigram language model, not in the trie. The
 * decoder emits word *sequences*, so "ice cream" does not need to be a lexicon
 * entry — it needs to be a sequence the ranker knows is natural. That keeps the
 * trie single-word (and the search fast) while still preferring real phrases.
 */
function parseBigrams(path, wordIndex, minCount) {
  const rows = [];
  if (!existsSync(path)) return rows;
  for (const line of readFileSync(path, 'utf8').split('\n')) {
    if (!line) continue;
    const tab = line.indexOf('\t');
    if (tab === -1) continue;
    const count = Number(line.slice(tab + 1));
    if (!Number.isFinite(count) || count < minCount) continue;
    const sp = line.indexOf(' ');
    if (sp === -1 || sp > tab) continue;
    const a = wordIndex.get(line.slice(0, sp).toLowerCase());
    const b = wordIndex.get(line.slice(sp + 1, tab).toLowerCase());
    if (a === undefined || b === undefined) continue;
    rows.push([a, b, count]);
  }
  rows.sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
  return rows;
}

// ---------------------------------------------------------------- frequency

function parseCounts(path) {
  const map = new Map();
  if (!existsSync(path)) return map;
  for (const line of readFileSync(path, 'utf8').split('\n')) {
    if (!line) continue;
    const tab = line.indexOf('\t');
    if (tab === -1) continue;
    const w = line.slice(0, tab).toLowerCase();
    const c = Number(line.slice(tab + 1));
    if (!Number.isFinite(c)) continue;
    map.set(w, (map.get(w) ?? 0) + c);
  }
  return map;
}

// --------------------------------------------------------------------- trie

class TrieBuilder {
  constructor() {
    this.cap = 1 << 16;
    this.child = new Int32Array(this.cap * NP).fill(-1);
    this.depth = [0];
    this.n = 1; // node 0 is the root
    this.terms = [null]; // per node: array of entry ids
  }
  #grow() {
    const cap = this.cap * 2;
    const child = new Int32Array(cap * NP).fill(-1);
    child.set(this.child);
    this.child = child;
    this.cap = cap;
  }
  insert(phones, entryId) {
    let v = 0;
    for (let i = 0; i < phones.length; i++) {
      const slot = v * NP + phones[i];
      let next = this.child[slot];
      if (next === -1) {
        if (this.n === this.cap) { this.#grow(); }
        next = this.n++;
        this.child[v * NP + phones[i]] = next;
        this.depth.push(this.depth[v] + 1);
        this.terms.push(null);
      }
      v = next;
    }
    if (this.terms[v] === null) this.terms[v] = [];
    this.terms[v].push(entryId);
    return v;
  }
  flatten() {
    const n = this.n;
    const childOff = new Int32Array(n + 1);
    const termOff = new Int32Array(n + 1);
    let edges = 0, terms = 0;
    for (let v = 0; v < n; v++) {
      childOff[v] = edges;
      for (let p = 0; p < NP; p++) if (this.child[v * NP + p] !== -1) edges++;
      termOff[v] = terms;
      terms += this.terms[v] === null ? 0 : this.terms[v].length;
    }
    childOff[n] = edges;
    termOff[n] = terms;
    const childPhone = new Uint8Array(edges);
    const childNode = new Int32Array(edges);
    const termEntry = new Int32Array(terms);
    let e = 0, t = 0;
    for (let v = 0; v < n; v++) {
      for (let p = 0; p < NP; p++) {
        const c = this.child[v * NP + p];
        if (c !== -1) { childPhone[e] = p; childNode[e] = c; e++; }
      }
      const tl = this.terms[v];
      if (tl) for (const id of tl) termEntry[t++] = id;
    }
    const nodeDepth = new Uint8Array(n);
    for (let v = 0; v < n; v++) nodeDepth[v] = Math.min(255, this.depth[v]);
    return { nodes: n, childOff, childPhone, childNode, termOff, termEntry, nodeDepth };
  }
}

// ----------------------------------------------------------------- assemble

function align8(x) { return (x + 7) & ~7; }

function serialize(sections, meta) {
  const header = { version: 1, phones: PHONES, ...meta, sections: {} };
  // Two passes: the header's own length depends on the offsets it records, so
  // lay the sections out against a padded placeholder length first.
  let headerLen = 0, buf = null;
  for (let pass = 0; pass < 3; pass++) {
    let off = align8(8 + headerLen);
    for (const [name, arr] of sections) {
      const type = arr instanceof Uint8Array ? 'u8'
        : arr instanceof Int32Array ? 'i32'
        : arr instanceof Float32Array ? 'f32' : null;
      if (!type) throw new Error(`unsupported array for section ${name}`);
      header.sections[name] = { off, len: arr.length, type };
      off = align8(off + arr.byteLength);
    }
    const json = Buffer.from(JSON.stringify(header), 'utf8');
    if (json.length === headerLen) { buf = Buffer.alloc(off); break; }
    headerLen = json.length;
  }
  if (!buf) throw new Error('header layout did not converge');
  buf.write('PMLX', 0, 'ascii');
  buf.writeUInt32LE(headerLen, 4);
  Buffer.from(JSON.stringify(header), 'utf8').copy(buf, 8);
  for (const [name, arr] of sections) {
    const { off } = header.sections[name];
    Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).copy(buf, off);
  }
  return buf;
}

// --------------------------------------------------------------------- main

const t0 = Date.now();
const { byWord, skipped } = parseCmudict(readFileSync(join(RAW, 'cmudict.dict'), 'utf8'));
const counts = parseCounts(join(RAW, 'count_1w.txt'));
console.log(`cmudict: ${byWord.size} words (${skipped} lines skipped), counts: ${counts.size}`);

const words = [...byWord.keys()].sort();          // sorted: the reader binary-searches
const trie = new TrieBuilder();

const entryWord = [];
const entryNode = [];
const phoneChunks = [];
const stressChunks = [];
const entryPhoneOff = [0];
const wordEntryOff = new Int32Array(words.length + 1);
const wordEntry = [];
let phoneTotal = 0;

for (let w = 0; w < words.length; w++) {
  wordEntryOff[w] = wordEntry.length;
  for (const pron of byWord.get(words[w])) {
    const id = entryWord.length;
    entryWord.push(w);
    entryNode.push(trie.insert(pron.phones, id));
    phoneChunks.push(pron.phones);
    stressChunks.push(pron.stress);
    phoneTotal += pron.phones.length;
    entryPhoneOff.push(phoneTotal);
    wordEntry.push(id);
  }
}
wordEntryOff[words.length] = wordEntry.length;

const entryPhones = new Uint8Array(phoneTotal);
const entryStress = new Uint8Array(phoneTotal);
{
  let o = 0;
  for (let i = 0; i < phoneChunks.length; i++) {
    entryPhones.set(phoneChunks[i], o);
    entryStress.set(stressChunks[i], o);
    o += phoneChunks[i].length;
  }
}

const flat = trie.flatten();

const textParts = [];
const wordTextOff = new Int32Array(words.length + 1);
{
  let o = 0;
  for (let w = 0; w < words.length; w++) {
    wordTextOff[w] = o;
    const b = Buffer.from(words[w], 'utf8');
    textParts.push(b);
    o += b.length;
  }
  wordTextOff[words.length] = o;
}
const wordText = new Uint8Array(Buffer.concat(textParts));

const wordLogFreq = new Float32Array(words.length);
let known = 0;
for (let w = 0; w < words.length; w++) {
  const c = counts.get(words[w]);
  if (c) { wordLogFreq[w] = Math.log10(c); known++; }
  else wordLogFreq[w] = -1; // sentinel: not in the frequency list at all
}

const wordIndex = new Map(words.map((w, i) => [w, i]));
const bigrams = parseBigrams(join(RAW, 'count_2w.txt'), wordIndex, 1000);
const bigramOff = new Int32Array(words.length + 1);
const bigramWord = new Int32Array(bigrams.length);
const bigramLogCount = new Float32Array(bigrams.length);
{
  let r = 0;
  for (let w = 0; w < words.length; w++) {
    bigramOff[w] = r;
    while (r < bigrams.length && bigrams[r][0] === w) {
      bigramWord[r] = bigrams[r][1];
      bigramLogCount[r] = Math.log10(bigrams[r][2]);
      r++;
    }
  }
  bigramOff[words.length] = bigrams.length;
}
console.log(`bigrams: ${bigrams.length} kept`);

const buf = serialize(
  [
    ['childOff', flat.childOff], ['childPhone', flat.childPhone], ['childNode', flat.childNode],
    ['termOff', flat.termOff], ['termEntry', flat.termEntry], ['nodeDepth', flat.nodeDepth],
    ['entryWord', Int32Array.from(entryWord)], ['entryNode', Int32Array.from(entryNode)],
    ['entryPhoneOff', Int32Array.from(entryPhoneOff)],
    ['entryPhones', entryPhones], ['entryStress', entryStress],
    ['wordTextOff', wordTextOff], ['wordText', wordText], ['wordLogFreq', wordLogFreq],
    ['wordEntryOff', wordEntryOff], ['wordEntry', Int32Array.from(wordEntry)],
    ['bigramOff', bigramOff], ['bigramWord', bigramWord], ['bigramLogCount', bigramLogCount],
  ],
  {
    counts: {
      words: words.length, entries: entryWord.length, nodes: flat.nodes,
      edges: flat.childPhone.length, terms: flat.termEntry.length, phoneTokens: phoneTotal,
    },
    freqKnown: known,
    bigrams: bigrams.length,
  },
);

writeFileSync(OUT, buf);
console.log(
  `nodes=${flat.nodes} edges=${flat.childPhone.length} entries=${entryWord.length} ` +
  `terms=${flat.termEntry.length} freqKnown=${known}`,
);
console.log(`wrote ${OUT} — ${(buf.length / 1e6).toFixed(2)} MB in ${Date.now() - t0} ms`);
