# The algorithm

## The primitive

Everything the engine does is one operation, **approximate lexicon decoding**:

> given a target phone string `T[0..m)`, find the k cheapest sequences of lexicon entries
> whose concatenated phones are within a weighted edit distance of `T`.

Whole-phrase respell ("ice cream" → "I scream") is that with no constraints. A single-span
swap ("peer pressure" ← "pier pressure") is the same search restricted to a span of the
target and usually to a single emitted word. There is no second algorithm.

The input is phonemized into **one concatenated stream**. `toPhones("ice cream")` returns
`AY S K R IY M` with no boundary marker — the boundaries in the input are discarded, and
where boundaries fall in the *output* is exactly what the search decides.

## The search

The lexicon is a **trie over phone strings**, flattened into CSR arrays
(`childOff`, `childPhone`, `childNode`, `termOff`, `termEntry`, `nodeDepth`). 135,149
pronunciations compress to 252,159 nodes.

A search state is `(i, v)`: `i` phones of the target consumed, sitting at trie node `v`
partway through a candidate word. Four edges, all of non-negative cost:

| edge | | cost |
|---|---|---|
| substitute | `(i,v) → (i+1, child(v,p))` | `sub[T[i]][p]`, zero when the phones are equal |
| delete | `(i,v) → (i+1, v)` | `del[T[i]]` — the candidate drops a target phone |
| insert | `(i,v) → (i, child(v,p))` | `ins[p]` — the candidate has a phone the target lacks |
| boundary | `(i,v) → (i, root)` at terminal `v` | `wordPenalty`, and emits a word |

Accept at `(m, root)` with at least one word emitted: the whole target consumed, ending on
a word boundary. Reaching `(m, root)` by deletion is legal too — that is a pun that drops
the target's trailing sounds.

**Insert and boundary edges do not advance `i`, so the graph is not layered and a
row-by-row DP would be wrong.** All costs are ≥ 0, so this is a shortest-path problem, not
a DP. But no edge ever *decreases* `i` either, which gives the useful structure the
implementation is built on: **layer `i` can be settled completely before layer `i+1` is
touched.** Within a layer it is a Dijkstra over the two epsilon edges; the two advancing
edges seed the next layer. The working set is two rows of the trie rather than `m+1` of
them, which is what keeps memory flat as phrases get longer.

### k-best

List-Viterbi. Each state `(i, v)` holds up to `slotsPerState` alternatives ranked by cost,
and each alternative is its own node in the search. Ordering matters for correctness of
the cheap version:

- *Seeding* a layer arrives out of cost order (a cheap source with a dear edge can arrive
  before a dear source with a free edge), so seeds are inserted into the sorted list and
  displace the worst slot. This is safe because no slot in a layer is settled until that
  layer starts.
- *Within* a layer only epsilon edges add slots, and Dijkstra pops in non-decreasing cost
  order, so those arrive already sorted and can simply be appended.

The accepting state is a single `(m, root)`, so its list is widened to `2k` — otherwise
the answer set would be capped at `slotsPerState`.

### Pruning

Three dials, in the order they bind:

1. **Cost ceiling** — `maxCost`, defaulting to `maxCostPerPhone × m`. This is the user's
   looseness slider. Pruning uses `g + h > maxCost` with the admissible
   `h(i) = (m − i) × minStep`.
2. **Beam** — at most `beamWidth` states settled per layer, plus a relative window
   `beamDelta` around the layer's best.
3. **Band** — `maxDrift`, an Ukkonen-style bound on `|i − depth(v)|`. Rarely binds, since
   schwa insertion and deletion are deliberately cheap.

Measured (2026-08-30): raising `beamWidth` from 1,000 to 30,000 changed *no* result on
the test phrases while costing 7× the time. The beam is not where quality lives.

## The cost model

A 39×39 `Float32Array` plus insertion and deletion vectors, derived from articulatory
features in `packages/core/src/cost.ts`:

- consonants by place × manner × voicing, with a hand-set manner-distance matrix;
- vowels by height × backness × rounding × tenseness × offglide × rhoticity;
- vowel ↔ consonant is a flat, dear constant (1.7 by default);
- a table of hand-set special pairs (`R`/`L`, `T`/`D`, `S`/`Z`, `W`/`UW`, `R`/`ER`, …)
  applied as a *ceiling* on the derived cost, because feature geometry understates how
  readily English ears accept those swaps;
- insertion and deletion are cheap for the phones English elides — schwa above all.

Stress lives in a **parallel** array, never in the trie key, so it can be weighted or
ignored independently. The search uses one stress effect: substitution and deletion at an
**unstressed target vowel** are discounted (0.45×), because unstressed syllables are
perceptually mush. Everything else about stress is left to the ranker.

The whole model is data. `buildCostModel()` returns plain typed arrays; a caller can
replace them wholesale, and a future version can fit them to data instead of guessing.

## Ranking

Search cost decides what is *reachable*; the ranker decides what is *good*. They are
separate so that either can be re-weighted without re-running the other.

The score sums, with configurable weights:

- **phonetic** — the decoder's edit cost per target phone (negative weight);
- **frequency** — mean log10 unigram count of the emitted words;
- **word count** — a penalty per word beyond the first, because puns like fewer, longer
  words;
- **stress** — agreement between the input's and the output's 0/1 stress contour over
  vowels. This is what makes a pun *scan*;
- **syllables** — agreement in syllable count;
- **bigram** — mean log10 `P(word[i] | word[i-1])` from a 272k-entry bigram model.

That last term is where phrase knowledge lives. **Multi-word entries are deliberately not
in the trie.** The decoder already emits word *sequences*, so "ice cream" does not need to
be a lexicon entry — it needs to be a sequence the ranker knows is a real collocation.
Keeping the trie single-word keeps the search fast and still prefers real phrases, and it
generalises to sequences no phrase list would contain.

## Deliberate non-goals, for now

- **No grapheme-to-phoneme model.** An input word outside CMUdict is reported in
  `oov` rather than guessed at. 126k words covers ordinary input; letter-to-sound for the
  rest is a separate, self-contained addition.
- **No q-gram prefilter or BK-tree.** The plan called for one before single-span matching.
  Measurement says the banded trie search is already fast enough, so it does not exist.
- **No Rust/wasm port.** Same reason — see [performance.md](performance.md).
