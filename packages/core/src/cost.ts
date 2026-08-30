/**
 * The phone cost model: a 39x39 substitution matrix plus insertion and
 * deletion vectors, derived from articulatory features.
 *
 * This is the tuning surface of the whole engine, so it is *data*: everything
 * here produces plain Float32Arrays that the decoder reads and that a caller
 * can replace wholesale (see `CostModel`) without touching the search.
 */
import { NUM_PHONES, PHONES, PHONE_ID, VOWEL_END, type PhoneName } from './phones.js';

export interface CostModel {
  /** sub[a * NUM_PHONES + b] — cost of realising target phone `a` as `b`. */
  sub: Float32Array;
  /** ins[p] — cost of the candidate emitting `p` with nothing in the target. */
  ins: Float32Array;
  /** del[p] — cost of the target's `p` being dropped by the candidate. */
  del: Float32Array;
  /** Cheapest non-zero step; the A* heuristic and the band both need it. */
  minSub: number;
  minDel: number;
  /** Cost charged at every word boundary, keeping the output from shattering. */
  wordPenalty: number;
}

// ---------------------------------------------------------------- features

const PLACE = ['bilabial', 'labiodental', 'dental', 'alveolar', 'postalveolar', 'palatal', 'velar', 'glottal'] as const;
const MANNER = ['stop', 'affricate', 'fricative', 'nasal', 'liquid', 'glide'] as const;
type Place = (typeof PLACE)[number];
type Manner = (typeof MANNER)[number];

interface Cons { place: Place; manner: Manner; voiced: boolean }
interface Vowel {
  /** 0 low .. 3 high */ height: number;
  /** 0 front, 1 central, 2 back */ back: number;
  round: boolean;
  tense: boolean;
  /** '' | 'i' | 'u' — the offglide of a diphthong. */ glide: '' | 'i' | 'u';
  rhotic?: boolean;
}

const VOWELS: Record<string, Vowel> = {
  AA: { height: 0, back: 2, round: false, tense: true, glide: '' },
  AE: { height: 0, back: 0, round: false, tense: false, glide: '' },
  AH: { height: 1, back: 1, round: false, tense: false, glide: '' },
  AO: { height: 1, back: 2, round: true, tense: true, glide: '' },
  AW: { height: 0, back: 1, round: false, tense: true, glide: 'u' },
  AY: { height: 0, back: 1, round: false, tense: true, glide: 'i' },
  EH: { height: 1, back: 0, round: false, tense: false, glide: '' },
  ER: { height: 1, back: 1, round: false, tense: true, glide: '', rhotic: true },
  EY: { height: 2, back: 0, round: false, tense: true, glide: 'i' },
  IH: { height: 2, back: 0, round: false, tense: false, glide: '' },
  IY: { height: 3, back: 0, round: false, tense: true, glide: '' },
  OW: { height: 2, back: 2, round: true, tense: true, glide: 'u' },
  OY: { height: 1, back: 2, round: true, tense: true, glide: 'i' },
  UH: { height: 2, back: 2, round: true, tense: false, glide: '' },
  UW: { height: 3, back: 2, round: true, tense: true, glide: '' },
};

const CONS: Record<string, Cons> = {
  B: { place: 'bilabial', manner: 'stop', voiced: true },
  P: { place: 'bilabial', manner: 'stop', voiced: false },
  D: { place: 'alveolar', manner: 'stop', voiced: true },
  T: { place: 'alveolar', manner: 'stop', voiced: false },
  G: { place: 'velar', manner: 'stop', voiced: true },
  K: { place: 'velar', manner: 'stop', voiced: false },
  CH: { place: 'postalveolar', manner: 'affricate', voiced: false },
  JH: { place: 'postalveolar', manner: 'affricate', voiced: true },
  F: { place: 'labiodental', manner: 'fricative', voiced: false },
  V: { place: 'labiodental', manner: 'fricative', voiced: true },
  TH: { place: 'dental', manner: 'fricative', voiced: false },
  DH: { place: 'dental', manner: 'fricative', voiced: true },
  S: { place: 'alveolar', manner: 'fricative', voiced: false },
  Z: { place: 'alveolar', manner: 'fricative', voiced: true },
  SH: { place: 'postalveolar', manner: 'fricative', voiced: false },
  ZH: { place: 'postalveolar', manner: 'fricative', voiced: true },
  HH: { place: 'glottal', manner: 'fricative', voiced: false },
  M: { place: 'bilabial', manner: 'nasal', voiced: true },
  N: { place: 'alveolar', manner: 'nasal', voiced: true },
  NG: { place: 'velar', manner: 'nasal', voiced: true },
  L: { place: 'alveolar', manner: 'liquid', voiced: true },
  R: { place: 'postalveolar', manner: 'liquid', voiced: true },
  W: { place: 'bilabial', manner: 'glide', voiced: true },
  Y: { place: 'palatal', manner: 'glide', voiced: true },
};

/** Perceptual distance between manners, 0..1. Symmetric; diagonal is 0. */
const MANNER_DIST: Record<Manner, Partial<Record<Manner, number>>> = {
  stop: { affricate: 0.30, fricative: 0.50, nasal: 0.55, liquid: 0.85, glide: 0.85 },
  affricate: { fricative: 0.25, nasal: 0.70, liquid: 0.85, glide: 0.85 },
  fricative: { nasal: 0.65, liquid: 0.70, glide: 0.60 },
  nasal: { liquid: 0.55, glide: 0.70 },
  liquid: { glide: 0.35 },
  glide: {},
};

function mannerDist(a: Manner, b: Manner): number {
  if (a === b) return 0;
  return MANNER_DIST[a][b] ?? MANNER_DIST[b][a] ?? 1;
}

/**
 * Pairs where the feature geometry understates how readily English ears accept
 * the swap. Hand-set, symmetric, and applied as a *ceiling* on the derived cost.
 */
const SPECIAL: Array<[PhoneName, PhoneName, number]> = [
  ['R', 'L', 0.45],   // the canonical near-merge
  ['T', 'D', 0.28],   // both surface as a flap intervocalically
  ['S', 'Z', 0.32],
  ['F', 'V', 0.32],
  ['TH', 'DH', 0.30],
  ['CH', 'JH', 0.32],
  ['SH', 'ZH', 0.32],
  ['P', 'B', 0.34],
  ['K', 'G', 0.34],
  ['M', 'N', 0.42],
  ['N', 'NG', 0.38],
  ['F', 'TH', 0.42],
  ['V', 'DH', 0.42],
  ['S', 'TH', 0.45],
  ['Z', 'DH', 0.45],
  ['CH', 'SH', 0.38],
  ['JH', 'ZH', 0.38],
  ['JH', 'Y', 0.50],
  ['D', 'JH', 0.50],
  ['T', 'CH', 0.50],
  ['V', 'W', 0.50],
  ['N', 'M', 0.42],
  ['HH', 'F', 0.60],
  // glide/liquid <-> the vowel they are a hair away from
  ['W', 'UW', 0.50],
  ['Y', 'IY', 0.50],
  ['R', 'ER', 0.30],
  ['L', 'UH', 0.85],
  ['W', 'UH', 0.65],
];

/** Insertion/deletion is cheap for the phones English elides in fast speech. */
const INDEL_OVERRIDE: Partial<Record<PhoneName, number>> = {
  AH: 0.35, // schwa
  IH: 0.55,
  ER: 0.60,
  HH: 0.40,
  R: 0.60,
  L: 0.65,
  T: 0.58,
  D: 0.60,
  N: 0.62,
  W: 0.55,
  Y: 0.55,
  Z: 0.62,
  S: 0.68,
};

export interface CostOptions {
  /** Multiplies every substitution. Raise to insist on closer phone matches. */
  subScale?: number;
  /** Multiplies every insertion and deletion. */
  indelScale?: number;
  /** Charged per emitted word; higher favours fewer, longer words. */
  wordPenalty?: number;
  /** Flat cost of swapping a vowel for a consonant or vice versa. */
  crossClass?: number;
}

export function buildCostModel(opts: CostOptions = {}): CostModel {
  const subScale = opts.subScale ?? 1;
  const indelScale = opts.indelScale ?? 1;
  const crossClass = opts.crossClass ?? 1.7;

  const sub = new Float32Array(NUM_PHONES * NUM_PHONES);
  const ins = new Float32Array(NUM_PHONES);
  const del = new Float32Array(NUM_PHONES);

  for (let a = 0; a < NUM_PHONES; a++) {
    for (let b = 0; b < NUM_PHONES; b++) {
      sub[a * NUM_PHONES + b] = a === b ? 0 : rawSub(PHONES[a], PHONES[b], crossClass);
    }
  }

  // Special pairs act as a ceiling, and symmetrically.
  for (const [x, y, c] of SPECIAL) {
    const a = PHONE_ID[x], b = PHONE_ID[y];
    const i = a * NUM_PHONES + b, j = b * NUM_PHONES + a;
    if (c < sub[i]) sub[i] = c;
    if (c < sub[j]) sub[j] = c;
  }

  for (let p = 0; p < NUM_PHONES; p++) {
    const name = PHONES[p];
    const base = INDEL_OVERRIDE[name] ?? (p < VOWEL_END ? 0.80 : 0.88);
    ins[p] = base;
    del[p] = base;
  }

  if (subScale !== 1) for (let i = 0; i < sub.length; i++) sub[i] *= subScale;
  if (indelScale !== 1) {
    for (let p = 0; p < NUM_PHONES; p++) { ins[p] *= indelScale; del[p] *= indelScale; }
  }

  let minSub = Infinity, minDel = Infinity;
  for (let a = 0; a < NUM_PHONES; a++) {
    for (let b = 0; b < NUM_PHONES; b++) {
      const c = sub[a * NUM_PHONES + b];
      if (a !== b && c < minSub) minSub = c;
    }
    if (del[a] < minDel) minDel = del[a];
  }

  return { sub, ins, del, minSub, minDel, wordPenalty: opts.wordPenalty ?? 0.55 };
}

function rawSub(x: PhoneName, y: PhoneName, crossClass: number): number {
  const vx = VOWELS[x], vy = VOWELS[y];
  const cx = CONS[x], cy = CONS[y];

  if (vx && vy) {
    let c = 0.20;
    c += 0.35 * Math.abs(vx.height - vy.height) / 3;
    c += 0.30 * Math.abs(vx.back - vy.back) / 2;
    c += 0.15 * (vx.round === vy.round ? 0 : 1);
    c += 0.10 * (vx.tense === vy.tense ? 0 : 1);
    c += 0.30 * (vx.glide === vy.glide ? 0 : 1);
    c += 0.45 * (!!vx.rhotic === !!vy.rhotic ? 0 : 1);
    return c;
  }
  if (cx && cy) {
    let c = 0.25;
    c += 0.55 * mannerDist(cx.manner, cy.manner);
    c += 0.45 * Math.abs(PLACE.indexOf(cx.place) - PLACE.indexOf(cy.place)) / 7;
    c += 0.25 * (cx.voiced === cy.voiced ? 0 : 1);
    return c;
  }
  return crossClass;
}
