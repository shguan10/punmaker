/**
 * The internal phone alphabet: ARPAbet as used by CMUdict, 39 phones.
 *
 * All matching happens over these ids. IPA is a *rendering* of this alphabet,
 * never an input to the hot path — ipa-dict's en_US is itself CMUdict passed
 * through a converter, and its digraph diphthongs (aʊ eɪ oʊ ɔɪ) would be
 * silently split in two by a char-by-char reader.
 */

/** Phone ids are indices into this array. Vowels first, then consonants. */
export const PHONES = [
  // 15 vowels (ids 0..14)
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
  // 24 consonants (ids 15..38)
  'B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R',
  'S', 'SH', 'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH',
] as const;

export type PhoneName = (typeof PHONES)[number];

export const NUM_PHONES = PHONES.length; // 39
/** Ids < VOWEL_END are vowels. Relied on by the cost matrix and the ranker. */
export const VOWEL_END = 15;

export const PHONE_ID: Readonly<Record<string, number>> = Object.freeze(
  Object.fromEntries(PHONES.map((p, i) => [p, i])),
);

export function isVowel(p: number): boolean {
  return p < VOWEL_END;
}

/** Stress marks live in a parallel array, so they can be weighted or ignored. */
export const STRESS_NONE = 0;
export const STRESS_PRIMARY = 1;
export const STRESS_SECONDARY = 2;
export const STRESS_UNSTRESSED = 3;

/** For display only. Two-symbol values are single phones, not sequences. */
export const IPA: Readonly<Record<PhoneName, string>> = Object.freeze({
  AA: 'ɑ', AE: 'æ', AH: 'ʌ', AO: 'ɔ', AW: 'aʊ', AY: 'aɪ', EH: 'ɛ', ER: 'ɝ',
  EY: 'eɪ', IH: 'ɪ', IY: 'i', OW: 'oʊ', OY: 'ɔɪ', UH: 'ʊ', UW: 'u',
  B: 'b', CH: 'tʃ', D: 'd', DH: 'ð', F: 'f', G: 'ɡ', HH: 'h', JH: 'dʒ',
  K: 'k', L: 'l', M: 'm', N: 'n', NG: 'ŋ', P: 'p', R: 'ɹ', S: 's', SH: 'ʃ',
  T: 't', TH: 'θ', V: 'v', W: 'w', Y: 'j', Z: 'z', ZH: 'ʒ',
});

/** Render a phone id sequence as IPA, for UI only. */
export function toIpa(phones: ArrayLike<number>, stress?: ArrayLike<number>): string {
  let out = '';
  for (let i = 0; i < phones.length; i++) {
    const s = stress ? stress[i] : STRESS_NONE;
    if (s === STRESS_PRIMARY) out += 'ˈ';
    else if (s === STRESS_SECONDARY) out += 'ˌ';
    out += IPA[PHONES[phones[i]]];
  }
  return out;
}

/** Render a phone id sequence as ARPAbet, for debugging and tests. */
export function toArpa(phones: ArrayLike<number>): string {
  const parts: string[] = [];
  for (let i = 0; i < phones.length; i++) parts.push(PHONES[phones[i]]);
  return parts.join(' ');
}
