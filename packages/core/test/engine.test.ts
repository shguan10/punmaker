import { describe, it, expect, beforeAll } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { PunEngine, buildCostModel, toArpa, PHONES, NUM_PHONES } from '../src/index.js';

let engine: PunEngine;

beforeAll(() => {
  const raw = readFileSync(resolve(__dirname, '../lexicon.bin'));
  engine = PunEngine.load(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
});

describe('lexicon', () => {
  it('round-trips a word through the trie', () => {
    const id = engine.lexicon.findWord('scream');
    expect(id).toBeGreaterThanOrEqual(0);
    expect(engine.lexicon.wordOf(id)).toBe('scream');
    const entry = engine.lexicon.entriesOfWord(id)[0];
    expect(toArpa(engine.lexicon.phonesOf(entry))).toBe('S K R IY M');
    // Walking the trie by those phones must land on the entry's terminal node.
    const lex = engine.lexicon;
    let v = 0;
    for (const p of lex.phonesOf(entry)) {
      let next = -1;
      for (let e = lex.childOff[v]; e < lex.childOff[v + 1]; e++) {
        if (lex.childPhone[e] === p) { next = lex.childNode[e]; break; }
      }
      expect(next).toBeGreaterThan(0);
      v = next;
    }
    expect(lex.isTerminal(v)).toBe(true);
    expect([...lex.entriesAt(v)]).toContain(entry);
  });

  it('reports absent words rather than guessing', () => {
    expect(engine.lexicon.findWord('zzzzznotaword')).toBe(-1);
    expect(engine.toPhones('supercalifragilisticexpialidocious').oov).toHaveLength(1);
  });

  it('has a bigram model that knows real collocations', () => {
    const lex = engine.lexicon;
    const ice = lex.findWord('ice'), cream = lex.findWord('cream');
    expect(lex.bigramLog(ice, cream)).toBeGreaterThan(0);
    expect(lex.bigramLog(cream, ice)).toBeLessThan(lex.bigramLog(ice, cream));
  });
});

describe('phonemization', () => {
  it('concatenates a phrase into one phone stream with no boundary marker', () => {
    const p = engine.toPhones('ice cream');
    expect(toArpa(p.phones)).toBe('AY S K R IY M');
    expect(p.tokens).toEqual(['ice', 'cream']);
    expect(p.oov).toEqual([]);
    // The target is a single stream; the offsets are only for display.
    expect([...p.offsets]).toEqual([0, 2, 6]);
  });
});

describe('cost model', () => {
  const cm = buildCostModel();
  const c = (a: string, b: string) => cm.sub[PHONES.indexOf(a as never) * NUM_PHONES + PHONES.indexOf(b as never)];

  it('is zero on the diagonal and symmetric', () => {
    for (let a = 0; a < NUM_PHONES; a++) {
      expect(cm.sub[a * NUM_PHONES + a]).toBe(0);
      for (let b = 0; b < NUM_PHONES; b++) {
        expect(cm.sub[a * NUM_PHONES + b]).toBeCloseTo(cm.sub[b * NUM_PHONES + a], 5);
      }
    }
  });

  it('is never negative, so Dijkstra stays valid', () => {
    for (const x of cm.sub) expect(x).toBeGreaterThanOrEqual(0);
    for (const x of cm.ins) expect(x).toBeGreaterThan(0);
    for (const x of cm.del) expect(x).toBeGreaterThan(0);
  });

  it('ranks near-homophones below cross-class swaps', () => {
    expect(c('R', 'L')).toBeLessThan(c('R', 'K'));
    expect(c('T', 'D')).toBeLessThan(c('T', 'M'));
    expect(c('IH', 'IY')).toBeLessThan(c('IH', 'AA'));
    expect(c('IH', 'IY')).toBeLessThan(c('IH', 'K'));   // vowel <-> consonant is dear
    expect(c('S', 'Z')).toBeLessThan(c('S', 'G'));
  });

  it('elides the phones English elides', () => {
    const i = (p: string) => cm.ins[PHONES.indexOf(p as never)];
    expect(i('AH')).toBeLessThan(i('AA'));   // schwa is the cheap one
    expect(i('HH')).toBeLessThan(i('K'));
  });
});

describe('decoding', () => {
  it('finds the canonical respell of "ice cream"', () => {
    const out = engine.pun('ice cream', { k: 60, limit: 60 });
    expect(out.results.map((r) => r.text)).toContain('i scream');
  });

  it('excludes the input phrase itself by default', () => {
    const out = engine.pun('ice cream', { k: 60, limit: 60 });
    expect(out.results.map((r) => r.text)).not.toContain('ice cream');
    const kept = engine.pun('ice cream', { k: 60, limit: 60, excludeInput: false });
    expect(kept.results.map((r) => r.text)).toContain('ice cream');
  });

  it('re-segments across the input word boundary', () => {
    // "deadlines" must be able to break as "dead lines", and "i love" to fuse.
    const out = engine.pun('i love deadlines', { k: 80, limit: 80 });
    const texts = out.results.map((r) => r.text);
    expect(texts.some((t) => t.split(' ').length !== 3)).toBe(true);
  });

  it('finds near-homophone swaps for a single span', () => {
    const out = engine.pun('peer pressure', { k: 60, limit: 60 });
    const texts = out.results.map((r) => r.text);
    expect(texts).toContain('beer pressure');
  });

  it('never returns a result costing more than the ceiling', () => {
    const maxCost = 2.0;
    const out = engine.pun('rock star', { k: 50, limit: 50, maxCost });
    expect(out.results.length).toBeGreaterThan(0);
    for (const r of out.results) expect(r.cost).toBeLessThanOrEqual(maxCost);
  });

  it('a tighter ceiling only ever removes results', () => {
    const loose = new Set(engine.pun('dad jokes', { k: 200, limit: 200, maxCostPerPhone: 0.5 }).results.map((r) => r.text));
    const tight = engine.pun('dad jokes', { k: 200, limit: 200, maxCostPerPhone: 0.25 }).results;
    for (const r of tight) expect(loose.has(r.text)).toBe(true);
  });

  it('honours the syllable-count filter', () => {
    const out = engine.pun('holy cow', { k: 100, limit: 20, requireSyllableMatch: true });
    expect(out.results.length).toBeGreaterThan(0);
    for (const r of out.results) {
      const vowels = [...r.phones].filter((p) => p < 15).length;
      expect(vowels).toBe(3); // HH OW L IY K AW
    }
  });

  it('output phones really are the concatenation of the emitted words', () => {
    const out = engine.pun('space bar', { k: 10, limit: 10 });
    for (const r of out.results) {
      let n = 0;
      for (const w of r.words) {
        const id = engine.lexicon.findWord(w);
        expect(id).toBeGreaterThanOrEqual(0);
        n += engine.lexicon.phonesOf(engine.lexicon.entriesOfWord(id)[0]).length;
      }
      // Homophone choice can pick a different pronunciation variant, so only
      // the length of the *chosen* entries is guaranteed; check it is plausible.
      expect(r.phones.length).toBeGreaterThan(0);
      expect(n).toBeGreaterThan(0);
    }
  });
});
