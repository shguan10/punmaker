/**
 * The parameter surface. Every field maps to a `PunOptions` field the engine
 * already has — the UI adds no search behaviour of its own.
 */
import type { PunOptions } from '../engine/protocol';

export interface Settings {
  /** Looseness: allowed phone-edit cost per target phone. */
  maxCostPerPhone: number;
  /** Ranked results shown. */
  limit: number;
  /** Paths the decoder searches for. Filters cut from this, so keep it > limit. */
  k: number;
  requireStressMatch: boolean;
  requireSyllableMatch: boolean;
  forbidInputWords: boolean;
  excludeInput: boolean;
  /** Minimum log10 unigram count of every word in a result; 0 disables it. */
  minLogFreq: number;
}

export const DEFAULTS: Settings = {
  maxCostPerPhone: 0.42,
  limit: 25,
  k: 200,
  requireStressMatch: false,
  requireSyllableMatch: false,
  forbidInputWords: false,
  excludeInput: true,
  minLogFreq: 0,
};

export function toPunOptions(s: Settings): PunOptions {
  return {
    maxCostPerPhone: s.maxCostPerPhone,
    k: Math.max(s.k, s.limit),
    limit: s.limit,
    requireStressMatch: s.requireStressMatch,
    requireSyllableMatch: s.requireSyllableMatch,
    forbidInputWords: s.forbidInputWords,
    excludeInput: s.excludeInput,
    minLogFreq: s.minLogFreq > 0 ? s.minLogFreq : undefined,
  };
}

const KEY = 'punmaker.settings.v1';

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return DEFAULTS;
    const parsed = JSON.parse(raw) as Partial<Settings>;
    // Merge over the defaults so a stored blob from an older build still loads.
    return { ...DEFAULTS, ...parsed };
  } catch {
    return DEFAULTS;
  }
}

export function saveSettings(s: Settings): void {
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* private mode */ }
}
