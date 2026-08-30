/**
 * The message contract between the page and the engine worker.
 *
 * Nothing here carries a typed array: the engine's `Uint8Array` phone strings
 * are rendered to IPA/ARPAbet inside the worker, so what crosses the boundary
 * is what the UI actually draws. Keeps the structured clone small and the
 * component tree free of phone ids.
 */
import type { PunOptions } from '@punmaker/core';

export type { PunOptions };

export interface WireResult {
  text: string;
  words: string[];
  /** Per word, the homophone spellings sharing its pronunciation (or []). */
  alternatives: string[][];
  cost: number;
  score: number;
  ipa: string;
  arpabet: string;
}

export interface WireInput {
  tokens: string[];
  /** Tokens with no CMUdict pronunciation. They are skipped, not guessed. */
  oov: string[];
  ipa: string;
  phones: number;
  syllables: number;
}

export interface WireStats {
  decodeMs: number;
  rankMs: number;
  totalMs: number;
  paths: number;
  settled: number;
  layersTruncated: number;
  hitSlotCap: boolean;
}

export interface WireReport {
  results: WireResult[];
  input: WireInput;
  stats: WireStats;
}

export interface ReadyInfo {
  bytes: number;
  words: number;
  entries: number;
  bigrams: number;
  fetchMs: number;
  loadMs: number;
}

export type WorkerRequest =
  | { type: 'init'; url: string }
  | { type: 'query'; id: number; text: string; opts: PunOptions };

export type WorkerResponse =
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'ready'; info: ReadyInfo }
  | { type: 'result'; id: number; report: WireReport }
  | { type: 'failed'; id: number | null; message: string };
