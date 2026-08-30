/**
 * Approximate lexicon decoding: find the k cheapest sequences of lexicon
 * entries whose concatenated phones are within a weighted edit distance of a
 * target phone string.
 *
 * Whole-phrase respell ("ice cream" -> "I scream") is this with no constraints;
 * a single-span swap is this restricted to a span of the target. The target is
 * one concatenated phone stream either way — where the word boundaries fall in
 * the *output* is exactly what the search decides.
 *
 * Search space is (i, v): `i` phones of the target consumed, sitting at trie
 * node `v` partway through a candidate word. Edges:
 *
 *   substitute  (i,v) -> (i+1, child(v,p))   sub[T[i]][p]
 *   delete      (i,v) -> (i+1, v)            del[T[i]]      target phone dropped
 *   insert      (i,v) -> (i,   child(v,p))   ins[p]         candidate's extra phone
 *   boundary    (i,v) -> (i,   root)         wordPenalty    v terminal; emits a word
 *
 * Insert and boundary edges do not advance `i`, so the graph is not layered and
 * a row-by-row DP would be wrong. But no edge ever *decreases* `i`, so layer i
 * can be settled completely before layer i+1 is touched: within a layer this is
 * a Dijkstra over the two epsilon edges, and the two advancing edges seed the
 * next layer. That keeps the per-query working set at two rows of the trie
 * instead of (m+1) of them.
 *
 * k-best is list-Viterbi: a state holds up to `slotsPerState` alternatives
 * ranked by cost, each its own node in the search. Seeding a layer can arrive
 * out of cost order, so seeds replace a full list's worst slot; once a layer is
 * being processed only epsilon edges add to it, and those do arrive in order.
 */
import type { CostModel } from './cost.js';
import type { Lexicon } from './lexicon.js';
import { NUM_PHONES, STRESS_UNSTRESSED, VOWEL_END } from './phones.js';

export interface DecodeOptions {
  /** Absolute cost ceiling. Defaults to `maxCostPerPhone * target.length`. */
  maxCost?: number;
  /** The looseness dial, in cost per target phone. */
  maxCostPerPhone?: number;
  /** How many paths to return. */
  k?: number;
  /** Alternatives kept per (i, v) state — the k-best width. */
  slotsPerState?: number;
  /** Hard cap on states settled per layer. */
  beamWidth?: number;
  /** Per-layer relative window: drop anything worse than best + this. */
  beamDelta?: number;
  /** Cap on emitted words; also bounds the boundary-edge cycle. */
  maxWords?: number;
  /** Substitution/deletion multiplier at unstressed target vowels. */
  unstressedVowelDiscount?: number;
  /** Total slot budget — the memory ceiling for one query. */
  maxSlots?: number;
  /** Ukkonen band: how far the candidate's length may drift from the target's. */
  maxDrift?: number;
}

export interface DecodePath {
  cost: number;
  /** Terminal trie nodes in output order; each is a set of homophones. */
  nodes: Int32Array;
  /** Target phones consumed when each word closed — for alignment display. */
  splits: Int32Array;
}

export interface DecodeStats {
  settled: number;
  slots: number;
  layersTruncated: number;
  hitSlotCap: boolean;
}

const ROOT = 0;

export class Decoder {
  private readonly lex: Lexicon;
  private readonly cost: CostModel;

  // Slot storage. One slot is a (state, rank) pair: a distinct path prefix.
  private cap = 1 << 16;
  private sNode = new Int32Array(this.cap);
  private sLayer = new Int32Array(this.cap);
  private sCost = new Float32Array(this.cap);
  private sPrev = new Int32Array(this.cap);
  private sWord = new Int32Array(this.cap);   // terminal node emitted on the incoming edge, or -1
  private sNWords = new Int32Array(this.cap);
  private sNext = new Int32Array(this.cap);   // next slot of the same state, by ascending cost
  private sDead = new Uint8Array(this.cap);
  private n = 0;

  // Per-layer state lists. Two rows, swapped each layer; the stamp is the layer
  // number, so nothing has to be cleared between queries or layers.
  private headA: Int32Array;
  private stampA: Int32Array;
  private headB: Int32Array;
  private stampB: Int32Array;
  private stampEpoch = 0;

  // Two binary heaps of slots: the current layer and the one being seeded.
  private heapA = new Int32Array(1 << 14);
  private heapAC = new Float32Array(1 << 14);
  private heapAN = 0;
  private heapB = new Int32Array(1 << 14);
  private heapBC = new Float32Array(1 << 14);
  private heapBN = 0;

  private posMul = new Float32Array(64);

  stats: DecodeStats = { settled: 0, slots: 0, layersTruncated: 0, hitSlotCap: false };

  constructor(lex: Lexicon, cost: CostModel) {
    this.lex = lex;
    this.cost = cost;
    this.headA = new Int32Array(lex.numNodes);
    this.stampA = new Int32Array(lex.numNodes).fill(-1);
    this.headB = new Int32Array(lex.numNodes);
    this.stampB = new Int32Array(lex.numNodes).fill(-1);
  }

  decode(target: ArrayLike<number>, stress: ArrayLike<number> | undefined, opts: DecodeOptions = {}): DecodePath[] {
    const lex = this.lex, cm = this.cost;
    const m = target.length;
    const k = opts.k ?? 25;
    const K = opts.slotsPerState ?? 4;
    const beamWidth = opts.beamWidth ?? 3000;
    const maxWords = opts.maxWords ?? Math.max(2, Math.ceil(m / 2) + 2);
    const maxSlots = opts.maxSlots ?? 1 << 21;
    const maxCost = opts.maxCost ?? (opts.maxCostPerPhone ?? 0.42) * m;
    const beamDelta = opts.beamDelta ?? maxCost;
    const discount = opts.unstressedVowelDiscount ?? 0.45;
    const maxDrift = opts.maxDrift ?? 255;
    // The accepting state is a single (m, root); its list has to hold every
    // path we might return, not just the k-best width used everywhere else.
    const Kgoal = Math.max(K, k * 2);
    const minStep = Math.min(cm.minSub, cm.minDel);

    this.n = 0;
    this.stats = { settled: 0, slots: 0, layersTruncated: 0, hitSlotCap: false };
    // Layer stamps must not collide with a previous query's; give each query
    // its own epoch band of m+1 layer numbers.
    const epoch = this.stampEpoch;
    this.stampEpoch += m + 2;

    if (this.posMul.length < m) this.posMul = new Float32Array(Math.max(m, this.posMul.length * 2));
    for (let i = 0; i < m; i++) {
      const p = target[i];
      const unstressed = p < VOWEL_END && stress !== undefined && stress[i] === STRESS_UNSTRESSED;
      this.posMul[i] = unstressed ? discount : 1;
    }

    const { childOff, childPhone, childNode, termOff, nodeDepth } = lex;
    const sub = cm.sub, ins = cm.ins, del = cm.del, wordPenalty = cm.wordPenalty;

    let curHead = this.headA, curStamp = this.stampA;
    let nxtHead = this.headB, nxtStamp = this.stampB;

    const start = this.alloc(ROOT, 0, 0, -1, -1, 0);
    this.listInsert(curHead, curStamp, epoch, ROOT, start, K);
    this.heapAN = 0; this.heapBN = 0;
    this.pushA(start, 0);

    const goals: number[] = [];

    for (let i = 0; i <= m; i++) {
      const layerStamp = epoch + i;
      let settledThisLayer = 0;
      let layerBest = Infinity;

      while (this.heapAN > 0) {
        const s = this.popA();
        if (s < 0) break;
        if (this.sDead[s]) continue;
        const c = this.sCost[s];
        if (c > maxCost) break;                       // heap is cost-ordered: nothing cheaper follows
        if (c < layerBest) layerBest = c;
        if (c > layerBest + beamDelta) break;
        if (++settledThisLayer > beamWidth) { this.stats.layersTruncated++; break; }
        this.stats.settled++;

        const v = this.sNode[s];
        const nw = this.sNWords[s];

        // --- boundary: close a word here and start the next one at the root.
        if (v !== ROOT && termOff[v + 1] > termOff[v] && nw < maxWords) {
          const c2 = c + wordPenalty;
          if (c2 + (m - i) * minStep <= maxCost) {
            const t = this.relax(curHead, curStamp, layerStamp, ROOT, i, c2, s, v, nw + 1, i === m ? Kgoal : K, maxSlots);
            if (t >= 0) this.pushA(t, c2);
          }
        }

        // --- insert: the candidate word has a phone the target does not.
        for (let e = childOff[v], end = childOff[v + 1]; e < end; e++) {
          const c2 = c + ins[childPhone[e]];
          if (c2 + (m - i) * minStep > maxCost) continue;
          const w = childNode[e];
          if (i - nodeDepth[w] > maxDrift || nodeDepth[w] - i > maxDrift) continue;
          const t = this.relax(curHead, curStamp, layerStamp, w, i, c2, s, -1, nw, K, maxSlots);
          if (t >= 0) this.pushA(t, c2);
        }

        if (i === m) continue;

        const mul = this.posMul[i];
        const tp = target[i];
        const nextStamp = layerStamp + 1;
        const rest = (m - i - 1) * minStep;

        // --- delete: the target phone is dropped by the candidate.
        {
          const c2 = c + del[tp] * mul;
          if (c2 + rest <= maxCost) {
            const t = this.relax(
              nxtHead, nxtStamp, nextStamp, v, i + 1, c2, s, -1, nw,
              i + 1 === m && v === ROOT ? Kgoal : K, maxSlots,
            );
            if (t >= 0) this.pushB(t, c2);
          }
        }

        // --- substitute (cost 0 when the phones are equal).
        const row = tp * NUM_PHONES;
        for (let e = childOff[v], end = childOff[v + 1]; e < end; e++) {
          const c2 = c + sub[row + childPhone[e]] * mul;
          if (c2 + rest > maxCost) continue;
          const t = this.relax(nxtHead, nxtStamp, nextStamp, childNode[e], i + 1, c2, s, -1, nw, K, maxSlots);
          if (t >= 0) this.pushB(t, c2);
        }
      }

      // Collect accepting slots: all input consumed, sitting on a word boundary.
      if (i === m) {
        if (curStamp[ROOT] === layerStamp) {
          for (let s = curHead[ROOT]; s !== -1; s = this.sNext[s]) {
            if (!this.sDead[s] && this.sNWords[s] > 0 && this.sCost[s] <= maxCost) goals.push(s);
          }
        }
        break;
      }

      // Swap rows and heaps: the layer we just seeded becomes the current one.
      const th = curHead; curHead = nxtHead; nxtHead = th;
      const ts = curStamp; curStamp = nxtStamp; nxtStamp = ts;
      const hh = this.heapA; this.heapA = this.heapB; this.heapB = hh;
      const hc = this.heapAC; this.heapAC = this.heapBC; this.heapBC = hc;
      this.heapAN = this.heapBN; this.heapBN = 0;
    }

    this.headA = curHead; this.stampA = curStamp;
    this.headB = nxtHead; this.stampB = nxtStamp;
    this.stats.slots = this.n;

    goals.sort((a, b) => this.sCost[a] - this.sCost[b]);
    const out: DecodePath[] = [];
    for (let g = 0; g < goals.length && out.length < k; g++) out.push(this.backtrack(goals[g]));
    return out;
  }

  // ------------------------------------------------------------------ slots

  private alloc(node: number, layer: number, cost: number, prev: number, word: number, nWords: number): number {
    if (this.n === this.cap) this.grow();
    const s = this.n++;
    this.sNode[s] = node;
    this.sLayer[s] = layer;
    this.sCost[s] = cost;
    this.sPrev[s] = prev;
    this.sWord[s] = word;
    this.sNWords[s] = nWords;
    this.sNext[s] = -1;
    this.sDead[s] = 0;
    return s;
  }

  private grow(): void {
    const cap = this.cap * 2;
    const gi = (a: Int32Array) => { const b = new Int32Array(cap); b.set(a); return b; };
    this.sNode = gi(this.sNode);
    this.sLayer = gi(this.sLayer);
    this.sPrev = gi(this.sPrev);
    this.sWord = gi(this.sWord);
    this.sNWords = gi(this.sNWords);
    this.sNext = gi(this.sNext);
    const c = new Float32Array(cap); c.set(this.sCost); this.sCost = c;
    const d = new Uint8Array(cap); d.set(this.sDead); this.sDead = d;
    this.cap = cap;
  }

  /** Head of a state's slot list, or -1 when the state is untouched this layer. */
  private listHead(head: Int32Array, stamp: Int32Array, layerStamp: number, v: number): number {
    return stamp[v] === layerStamp ? head[v] : -1;
  }

  private listInsert(head: Int32Array, stamp: Int32Array, layerStamp: number, v: number, s: number, K: number): void {
    if (stamp[v] !== layerStamp) { stamp[v] = layerStamp; head[v] = s; this.sNext[s] = -1; return; }
    const c = this.sCost[s];
    let prev = -1, cur = head[v], count = 0;
    while (cur !== -1 && this.sCost[cur] <= c) { prev = cur; cur = this.sNext[cur]; count++; }
    if (count >= K) { this.sDead[s] = 1; return; }        // worse than K alternatives already
    this.sNext[s] = cur;
    if (prev === -1) head[v] = s; else this.sNext[prev] = s;
    // Trim the tail back to K.
    let n = count + 1, node = s;
    while (node !== -1 && n < K) { node = this.sNext[node]; n++; }
    if (node !== -1) {
      for (let d = this.sNext[node]; d !== -1; d = this.sNext[d]) this.sDead[d] = 1;
      this.sNext[node] = -1;
    }
  }

  /**
   * Create a slot for (layer, v) at `cost` unless K cheaper alternatives already
   * exist. Returns the new slot, or -1 when it was not worth keeping.
   */
  private relax(
    head: Int32Array, stamp: Int32Array, layerStamp: number, v: number, layer: number,
    cost: number, prev: number, word: number, nWords: number, K: number, maxSlots: number,
  ): number {
    const h = this.listHead(head, stamp, layerStamp, v);
    if (h !== -1) {
      let count = 0;
      for (let cur = h; cur !== -1 && this.sCost[cur] <= cost; cur = this.sNext[cur]) count++;
      if (count >= K) return -1;
    }
    if (this.n >= maxSlots) { this.stats.hitSlotCap = true; return -1; }
    const s = this.alloc(v, layer, cost, prev, word, nWords);
    this.listInsert(head, stamp, layerStamp, v, s, K);
    return this.sDead[s] ? -1 : s;
  }

  // ------------------------------------------------------------------ heaps

  private pushA(s: number, c: number): void {
    if (this.heapAN === this.heapA.length) {
      const a = new Int32Array(this.heapAN * 2); a.set(this.heapA); this.heapA = a;
      const b = new Float32Array(this.heapAN * 2); b.set(this.heapAC); this.heapAC = b;
    }
    const heap = this.heapA, hc = this.heapAC;
    let i = this.heapAN++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hc[p] <= c) break;
      heap[i] = heap[p]; hc[i] = hc[p]; i = p;
    }
    heap[i] = s; hc[i] = c;
  }

  private popA(): number {
    const n = this.heapAN;
    if (n === 0) return -1;
    const heap = this.heapA, hc = this.heapAC;
    const top = heap[0];
    const last = heap[n - 1], lastC = hc[n - 1];
    this.heapAN = n - 1;
    if (this.heapAN > 0) {
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        if (l >= this.heapAN) break;
        const r = l + 1;
        const c = r < this.heapAN && hc[r] < hc[l] ? r : l;
        if (hc[c] >= lastC) break;
        heap[i] = heap[c]; hc[i] = hc[c]; i = c;
      }
      heap[i] = last; hc[i] = lastC;
    }
    return top;
  }

  private pushB(s: number, c: number): void {
    if (this.heapBN === this.heapB.length) {
      const a = new Int32Array(this.heapBN * 2); a.set(this.heapB); this.heapB = a;
      const b = new Float32Array(this.heapBN * 2); b.set(this.heapBC); this.heapBC = b;
    }
    const heap = this.heapB, hc = this.heapBC;
    let i = this.heapBN++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hc[p] <= c) break;
      heap[i] = heap[p]; hc[i] = hc[p]; i = p;
    }
    heap[i] = s; hc[i] = c;
  }

  // ------------------------------------------------------------- extraction

  private backtrack(goal: number): DecodePath {
    let n = 0;
    for (let s = goal; s !== -1; s = this.sPrev[s]) if (this.sWord[s] !== -1) n++;
    const nodes = new Int32Array(n);
    const splits = new Int32Array(n);
    let j = n - 1;
    for (let s = goal; s !== -1; s = this.sPrev[s]) {
      if (this.sWord[s] !== -1) { nodes[j] = this.sWord[s]; splits[j] = this.sLayer[s]; j--; }
    }
    return { cost: this.sCost[goal], nodes, splits };
  }
}
