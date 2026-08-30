/**
 * Reader for the compiled lexicon artifact produced by @punmaker/data.
 *
 * Everything is a typed-array view over the one ArrayBuffer the caller hands
 * in: no per-word objects, no strings, no I/O. The core never fetches or reads
 * a file itself — that is the host's job, which is what lets it run unchanged
 * in Node and in the browser.
 */
import { PHONES } from './phones.js';

export interface LexiconHeader {
  version: number;
  phones: string[];
  counts: {
    words: number; entries: number; nodes: number;
    edges: number; terms: number; phoneTokens: number;
  };
  freqKnown: number;
  bigrams: number;
  sections: Record<string, { off: number; len: number; type: 'u8' | 'i32' | 'f32' }>;
}

const MAGIC = 0x584c4d50; // 'PMLX' little-endian

export class Lexicon {
  readonly header: LexiconHeader;

  /** Trie, CSR-encoded. Node 0 is the root; every node has exactly one parent. */
  readonly childOff: Int32Array;
  readonly childPhone: Uint8Array;
  readonly childNode: Int32Array;
  /** Entries (= pronunciations) that end at a node. */
  readonly termOff: Int32Array;
  readonly termEntry: Int32Array;
  readonly nodeDepth: Uint8Array;

  readonly entryWord: Int32Array;
  readonly entryNode: Int32Array;
  readonly entryPhoneOff: Int32Array;
  readonly entryPhones: Uint8Array;
  readonly entryStress: Uint8Array;

  readonly wordTextOff: Int32Array;
  readonly wordText: Uint8Array;
  readonly wordLogFreq: Float32Array;
  readonly wordEntryOff: Int32Array;
  readonly wordEntry: Int32Array;

  /** Bigram LM, CSR by first word, second words ascending. log10 counts. */
  readonly bigramOff: Int32Array;
  readonly bigramWord: Int32Array;
  readonly bigramCount: Float32Array;

  readonly numNodes: number;
  readonly numWords: number;
  readonly numEntries: number;
  /** Largest node depth in the trie — the longest pronunciation in the lexicon. */
  readonly maxDepth: number;

  private readonly decoder = new TextDecoder();

  constructor(buffer: ArrayBuffer | ArrayBufferView) {
    const bytes = buffer instanceof ArrayBuffer
      ? new Uint8Array(buffer)
      : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (dv.getUint32(0, true) !== MAGIC) throw new Error('not a punmaker lexicon (bad magic)');
    const headerLen = dv.getUint32(4, true);
    this.header = JSON.parse(this.decoder.decode(bytes.subarray(8, 8 + headerLen)));
    if (this.header.version !== 1) throw new Error(`unsupported lexicon version ${this.header.version}`);
    if (this.header.phones.length !== PHONES.length || this.header.phones.some((p, i) => p !== PHONES[i])) {
      throw new Error('lexicon phone alphabet does not match this build of @punmaker/core');
    }

    const base = bytes.byteOffset;
    const u8 = (n: string) => {
      const s = this.header.sections[n];
      return new Uint8Array(bytes.buffer, base + s.off, s.len);
    };
    const i32 = (n: string) => {
      const s = this.header.sections[n];
      return new Int32Array(bytes.buffer, base + s.off, s.len);
    };
    const f32 = (n: string) => {
      const s = this.header.sections[n];
      return new Float32Array(bytes.buffer, base + s.off, s.len);
    };

    this.childOff = i32('childOff');
    this.childPhone = u8('childPhone');
    this.childNode = i32('childNode');
    this.termOff = i32('termOff');
    this.termEntry = i32('termEntry');
    this.nodeDepth = u8('nodeDepth');
    this.entryWord = i32('entryWord');
    this.entryNode = i32('entryNode');
    this.entryPhoneOff = i32('entryPhoneOff');
    this.entryPhones = u8('entryPhones');
    this.entryStress = u8('entryStress');
    this.wordTextOff = i32('wordTextOff');
    this.wordText = u8('wordText');
    this.wordLogFreq = f32('wordLogFreq');
    this.wordEntryOff = i32('wordEntryOff');
    this.wordEntry = i32('wordEntry');
    this.bigramOff = i32('bigramOff');
    this.bigramWord = i32('bigramWord');
    this.bigramCount = f32('bigramLogCount');

    this.numNodes = this.header.counts.nodes;
    this.numWords = this.header.counts.words;
    this.numEntries = this.header.counts.entries;
    let maxDepth = 0;
    for (let v = 0; v < this.numNodes; v++) if (this.nodeDepth[v] > maxDepth) maxDepth = this.nodeDepth[v];
    this.maxDepth = maxDepth;
  }

  /** Is this node the end of at least one pronunciation? */
  isTerminal(node: number): boolean {
    return this.termOff[node + 1] > this.termOff[node];
  }

  wordOf(id: number): string {
    return this.decoder.decode(this.wordText.subarray(this.wordTextOff[id], this.wordTextOff[id + 1]));
  }

  /** log10 of the word's unigram count, or -1 when it is not in the list. */
  logFreq(id: number): number {
    return this.wordLogFreq[id];
  }

  phonesOf(entry: number): Uint8Array {
    return this.entryPhones.subarray(this.entryPhoneOff[entry], this.entryPhoneOff[entry + 1]);
  }

  stressOf(entry: number): Uint8Array {
    return this.entryStress.subarray(this.entryPhoneOff[entry], this.entryPhoneOff[entry + 1]);
  }

  /** Entry ids ending at `node` — homophones, so a set of alternative spellings. */
  entriesAt(node: number): Int32Array {
    return this.termEntry.subarray(this.termOff[node], this.termOff[node + 1]);
  }

  /** log10 count of the bigram `a b`, or -1 when the pair is not in the model. */
  bigramLog(a: number, b: number): number {
    let lo = this.bigramOff[a], hi = this.bigramOff[a + 1] - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const w = this.bigramWord[mid];
      if (w === b) return this.bigramCount[mid];
      if (w < b) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  }

  /** Binary search of the (sorted) word table. -1 when absent. */
  findWord(text: string): number {
    const needle = new TextEncoder().encode(text);
    let lo = 0, hi = this.numWords - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const c = this.compareAt(mid, needle);
      if (c === 0) return mid;
      if (c < 0) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  }

  /** Pronunciations of a word, best-known variant first (cmudict's own order). */
  entriesOfWord(id: number): Int32Array {
    return this.wordEntry.subarray(this.wordEntryOff[id], this.wordEntryOff[id + 1]);
  }

  private compareAt(id: number, needle: Uint8Array): number {
    const a = this.wordTextOff[id], b = this.wordTextOff[id + 1];
    const n = Math.min(b - a, needle.length);
    for (let i = 0; i < n; i++) {
      const d = this.wordText[a + i] - needle[i];
      if (d !== 0) return d < 0 ? -1 : 1;
    }
    const d = (b - a) - needle.length;
    return d === 0 ? 0 : d < 0 ? -1 : 1;
  }
}
