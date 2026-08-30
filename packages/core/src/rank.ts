/**
 * Ranking is deliberately separate from search cost: the search decides what is
 * *reachable*, the ranker decides what is *good*. Anything that would distort
 * the shortest-path structure (frequency, word count, stress contour) belongs
 * here, where it can be re-weighted without re-running the decode.
 */
import { VOWEL_END, STRESS_PRIMARY, STRESS_SECONDARY } from './phones.js';

export interface RankWeights {
  /** Weight on the phonetic edit cost, per target phone. */
  phonetic: number;
  /** Weight on mean log10 word frequency — how natural the output reads. */
  frequency: number;
  /** Penalty per emitted word beyond the first: puns like long words. */
  wordCount: number;
  /** Weight on stress-contour agreement — this is what makes a pun scan. */
  stress: number;
  /** Weight on syllable-count agreement. */
  syllables: number;
  /** Weight on the bigram language model — does the word sequence collocate? */
  bigram: number;
  /** log10 count assumed for a word absent from the frequency list. */
  unknownLogFreq: number;
}

export const DEFAULT_WEIGHTS: RankWeights = {
  phonetic: 1.0,
  frequency: 0.22,
  wordCount: 0.30,
  stress: 0.80,
  syllables: 0.25,
  bigram: 0.55,
  unknownLogFreq: 2.0,
};

/** Worst log10 P(b|a) the LM term will charge; also the value for an unseen pair. */
export const LM_FLOOR = -7;

/** Maps a mean log10 conditional probability into [0, 1] for scoring. */
export function lmScore(meanLogProb: number): number {
  return Math.min(1, Math.max(0, (meanLogProb - LM_FLOOR) / -LM_FLOOR));
}

/** The 0/1 stress pattern over vowels only: 1 where the vowel carries stress. */
export function stressContour(phones: ArrayLike<number>, stress: ArrayLike<number>): number[] {
  const out: number[] = [];
  for (let i = 0; i < phones.length; i++) {
    if (phones[i] < VOWEL_END) {
      out.push(stress[i] === STRESS_PRIMARY || stress[i] === STRESS_SECONDARY ? 1 : 0);
    }
  }
  return out;
}

/** 1 when the contours agree, 0 when they share nothing, including on length. */
export function contourAgreement(a: number[], b: number[]): number {
  if (a.length === 0 && b.length === 0) return 1;
  const n = Math.min(a.length, b.length);
  const long = Math.max(a.length, b.length);
  let same = 0;
  for (let i = 0; i < n; i++) if (a[i] === b[i]) same++;
  return same / long;
}
