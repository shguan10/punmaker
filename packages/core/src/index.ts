/**
 * @punmaker/core — the pun engine.
 *
 * Pure TypeScript, zero dependencies, no Node built-ins: the same build runs in
 * Node and in the browser. The host supplies the compiled lexicon as bytes; the
 * core does no I/O of its own.
 */
export { PHONES, IPA, NUM_PHONES, VOWEL_END, isVowel, toIpa, toArpa } from './phones.js';
export { buildCostModel, type CostModel, type CostOptions } from './cost.js';
export { Lexicon, type LexiconHeader } from './lexicon.js';
export { Decoder, type DecodeOptions, type DecodePath, type DecodeStats } from './decode.js';
export { DEFAULT_WEIGHTS, stressContour, contourAgreement, lmScore, LM_FLOOR, type RankWeights } from './rank.js';

import { buildCostModel, type CostModel, type CostOptions } from './cost.js';
import { Lexicon } from './lexicon.js';
import { Decoder, type DecodeOptions, type DecodeStats } from './decode.js';
import { DEFAULT_WEIGHTS, contourAgreement, stressContour, lmScore, LM_FLOOR, type RankWeights } from './rank.js';
import { toIpa, toArpa, VOWEL_END } from './phones.js';

export interface Phonemization {
  phones: Uint8Array;
  stress: Uint8Array;
  /** The input tokens, in order. */
  tokens: string[];
  /** Tokens with no pronunciation in the lexicon — the phonemization is partial. */
  oov: string[];
  /** Where each token's phones start in `phones`. Length = tokens.length + 1. */
  offsets: Int32Array;
}

export interface PunResult {
  /** The output phrase. */
  text: string;
  words: string[];
  /** Weighted phone edit cost from the decoder — lower is closer-sounding. */
  cost: number;
  /** Ranking score; higher is better. Not comparable across inputs. */
  score: number;
  phones: Uint8Array;
  stress: Uint8Array;
  ipa: string;
  arpabet: string;
  /** Homophone spellings of each output word, when the phones are ambiguous. */
  alternatives: string[][];
}

export interface PunOptions extends DecodeOptions {
  /** Drop the input phrase itself, which is always the cheapest path. Default true. */
  excludeInput?: boolean;
  /** Drop results that reuse *any* word from the input. */
  forbidInputWords?: boolean;
  /** Drop results containing a word rarer than this log10 unigram count. */
  minLogFreq?: number;
  /** Require the output's stress contour to match the input's exactly. */
  requireStressMatch?: boolean;
  /** Require the same number of syllables as the input. */
  requireSyllableMatch?: boolean;
  /** Ranking weights; merged over the defaults. */
  weights?: Partial<RankWeights>;
  /** How many ranked results to return. */
  limit?: number;
}

export interface PunReport {
  results: PunResult[];
  input: Phonemization;
  stats: DecodeStats & { decodeMs: number; rankMs: number; paths: number };
}

export class PunEngine {
  readonly lexicon: Lexicon;
  readonly costModel: CostModel;
  private readonly decoder: Decoder;

  private constructor(lexicon: Lexicon, costModel: CostModel) {
    this.lexicon = lexicon;
    this.costModel = costModel;
    this.decoder = new Decoder(lexicon, costModel);
  }

  /** `bytes` is the artifact built by @punmaker/data. Nothing is copied. */
  static load(bytes: ArrayBuffer | ArrayBufferView, cost: CostOptions = {}): PunEngine {
    return new PunEngine(new Lexicon(bytes), buildCostModel(cost));
  }

  /**
   * Text to one concatenated phone stream. Word boundaries in the *input* are
   * not represented: the whole phrase is a single target, and where boundaries
   * fall in the output is what the search decides.
   */
  toPhones(text: string): Phonemization {
    const tokens = text.toLowerCase().match(/[a-z][a-z'.-]*/g) ?? [];
    const phones: number[] = [];
    const stress: number[] = [];
    const oov: string[] = [];
    const offsets = new Int32Array(tokens.length + 1);
    for (let t = 0; t < tokens.length; t++) {
      offsets[t] = phones.length;
      const id = this.lexicon.findWord(tokens[t]);
      if (id < 0) { oov.push(tokens[t]); continue; }
      const entries = this.lexicon.entriesOfWord(id);
      const e = entries[0]; // cmudict's canonical variant comes first
      const p = this.lexicon.phonesOf(e), s = this.lexicon.stressOf(e);
      for (let i = 0; i < p.length; i++) { phones.push(p[i]); stress.push(s[i]); }
    }
    offsets[tokens.length] = phones.length;
    return { phones: Uint8Array.from(phones), stress: Uint8Array.from(stress), tokens, oov, offsets };
  }

  /** The whole pipeline: phonemize, decode, expand homophones, rank. */
  pun(text: string, opts: PunOptions = {}): PunReport {
    const input = this.toPhones(text);
    if (input.oov.length > 0 && input.phones.length === 0) {
      throw new Error(`no pronunciation for: ${input.oov.join(', ')}`);
    }
    const t0 = now();
    const paths = this.decoder.decode(input.phones, input.stress, opts);
    const t1 = now();
    const results = this.rankPaths(paths, input, opts);
    const t2 = now();
    return {
      results,
      input,
      stats: {
        ...this.decoder.stats,
        decodeMs: t1 - t0,
        rankMs: t2 - t1,
        paths: paths.length,
      },
    };
  }

  private rankPaths(
    paths: Array<{ cost: number; nodes: Int32Array }>,
    input: Phonemization,
    opts: PunOptions,
  ): PunResult[] {
    const lex = this.lexicon;
    const w: RankWeights = { ...DEFAULT_WEIGHTS, ...opts.weights };
    const limit = opts.limit ?? opts.k ?? 25;
    const inputWords = new Set(input.tokens);
    const identity = input.tokens.join(' ');
    const excludeInput = opts.excludeInput ?? true;
    const targetContour = stressContour(input.phones, input.stress);
    const targetSyllables = targetContour.length;
    const m = Math.max(1, input.phones.length);

    const seen = new Set<string>();
    const out: PunResult[] = [];

    for (const path of paths) {
      const words: string[] = [];
      const wordIds: number[] = [];
      const alternatives: string[][] = [];
      const phones: number[] = [];
      const stress: number[] = [];
      let logFreqSum = 0;
      let reject = false;

      for (const node of path.nodes) {
        const entries = lex.entriesAt(node);
        // Homophones: show the most frequent spelling, keep the rest as alternates.
        let bestEntry = entries[0], bestFreq = -Infinity;
        const spellings: string[] = [];
        for (let i = 0; i < entries.length; i++) {
          const f = lex.logFreq(lex.entryWord[entries[i]]);
          if (f > bestFreq) { bestFreq = f; bestEntry = entries[i]; }
          spellings.push(lex.wordOf(lex.entryWord[entries[i]]));
        }
        const word = lex.wordOf(lex.entryWord[bestEntry]);
        const freq = bestFreq < 0 ? w.unknownLogFreq : bestFreq;
        if (opts.minLogFreq !== undefined && freq < opts.minLogFreq) { reject = true; break; }
        if (opts.forbidInputWords && inputWords.has(word)) { reject = true; break; }
        logFreqSum += freq;
        words.push(word);
        wordIds.push(lex.entryWord[bestEntry]);
        alternatives.push(spellings.length > 1 ? spellings : []);
        const p = lex.phonesOf(bestEntry), s = lex.stressOf(bestEntry);
        for (let i = 0; i < p.length; i++) { phones.push(p[i]); stress.push(s[i]); }
      }
      if (reject || words.length === 0) continue;

      const key = words.join(' ');
      if (excludeInput && key === identity) continue;
      if (seen.has(key)) continue;
      seen.add(key);

      const contour = stressContour(phones, stress);
      const agreement = contourAgreement(targetContour, contour);
      if (opts.requireStressMatch && agreement < 1) continue;
      if (opts.requireSyllableMatch && contour.length !== targetSyllables) continue;

      // Phrase knowledge is a language model over the emitted sequence, not a
      // set of multi-word lexicon entries: the decoder already emits sequences.
      let lm = 0;
      if (wordIds.length > 1) {
        let sum = 0;
        for (let i = 1; i < wordIds.length; i++) {
          const a = wordIds[i - 1], b = wordIds[i];
          const joint = lex.bigramLog(a, b);
          const prior = Math.max(lex.logFreq(a), w.unknownLogFreq);
          sum += joint < 0 ? LM_FLOOR : Math.max(LM_FLOOR, joint - prior);
        }
        lm = lmScore(sum / (wordIds.length - 1));
      } else {
        lm = lmScore(LM_FLOOR / 2); // a single word makes no collocation claim
      }

      const syllableAgreement = 1 - Math.min(1, Math.abs(contour.length - targetSyllables) / Math.max(1, targetSyllables));
      const score =
        -w.phonetic * (path.cost / m) +
        w.frequency * (logFreqSum / words.length) +
        -w.wordCount * (words.length - 1) +
        w.stress * agreement +
        w.syllables * syllableAgreement +
        w.bigram * lm;

      out.push({
        text: key,
        words,
        cost: path.cost,
        score,
        phones: Uint8Array.from(phones),
        stress: Uint8Array.from(stress),
        ipa: toIpa(phones, stress),
        arpabet: toArpa(phones),
        alternatives,
      });
    }

    out.sort((a, b) => b.score - a.score);
    return out.slice(0, limit);
  }
}

const now: () => number =
  typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? () => performance.now()
    : () => Date.now();

export { VOWEL_END as _VOWEL_END };
