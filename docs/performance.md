# Performance, and why there is no server

Measured 2026-08-30 in the `perceptionlabs` sandbox VM (Linux, Node v22.22.1 and
Chrome 151 headless — both V8). Reproduce with `npm run bench` and
`node bench/browser-bench.mjs`.

## The decision

The plan's open question was whether the engine needs a server at all, and the plan set a
trip-wire: **p95 > 150 ms for a ≤12-phone input against the full lexicon** would mean
porting `core/decode` to Rust and shipping wasm.

Measured p95 for ≤12-phone inputs, full 126k-word lexicon, default looseness:

| | Node 22 | Chrome 151 |
|---|---|---|
| p95, ≤12 phones | **47.7 ms** | **44.0 ms** |
| median, all phrases | 16.8 ms | 15.4 ms |
| worst case measured (22 phones) | 124 ms | 144 ms |
| artifact load (parse + index) | 14.5 ms | 7.8 ms |
| heap after 18 phrases × 15 reps | — | 49 MB |

Three conclusions follow, and all three are now settled:

1. **The engine runs in the browser.** No server package, no `POST /pun`, no deployment
   shell. The app is fully client-side.
2. **No Rust port.** The trip-wire is not close to being hit; a port before this
   measurement would have been speculation, and after it, it would be waste. `core` is
   still written so the port stays mechanical (flat typed arrays, no objects in the inner
   loop) if a future feature changes the picture.
3. **No q-gram prefilter or BK-tree.** The plan reserved one for approximate single-span
   matching. The banded trie search does not need it.

## The artifact

| | |
|---|---|
| on disk | 13.10 MB |
| gzipped (what the browser fetches) | **4.97 MB** |
| words / pronunciations / trie nodes | 126,037 / 135,149 / 252,159 |
| bigrams | 272,139 |
| load cost | 7.8 ms in Chrome, +0.2 MB JS heap |

Load is that cheap because the reader takes **typed-array views over the one ArrayBuffer**
— no per-word objects, no string table materialised, no parse. The word table is searched
by binary search over the raw UTF-8 blob.

A one-time 5 MB download, cacheable, is a real cost on a phone but not a prohibitive one.
If it ever needs to shrink: `childNode`, `termOff` and the other `i32` sections all hold
values under 2^19 and would pack into 20 bits, and the bigram section (2.7 MB raw) could
be cut by raising its count threshold.

## Latency by input length

Node, `maxCostPerPhone=0.42`, `k=25`, 15 reps each:

```
  m  median   p95   phrase
  3     0.4    0.5  moon
  6     5.5    6.3  ice cream
  7    11.9   12.3  dad jokes
  8    20.2   42.6  peer pressure
  9    30.8   33.7  a piece of cake
 11    40.8   47.7  i love deadlines
 13    58.4   64.3  the whole nine yards
 15    67.6   79.6  never gonna give you up
 19    95.1  101.8  the quick brown fox jumps
 22   105.4  124.2  four score and seven years ago
```

Growth is roughly linear in `m` once the beam starts binding, which is the point of the
beam: past ~13 phones the cost is `beamWidth × layers` and therefore **predictable and
tunable**, not exponential.

## What the dials actually cost

`maxCostPerPhone` (the looseness slider), p95 for ≤12-phone inputs:

| 0.30 | 0.42 (default) | 0.55 |
|---|---|---|
| 12.2 ms | 47.7 ms | 56.8 ms |

At 0.55 the beam, not the ceiling, is what bounds the work — which is why loosening
further stops costing much and stops yielding much.

`beamWidth`, on "the whole nine yards" and "i love deadlines":

| 1,000 | 3,000 (default) | 10,000 | 30,000 |
|---|---|---|---|
| 48.5 / 14.5 ms | 47.2 / 34.9 ms | 137.3 / 93.1 ms | 337.7 / 218.8 ms |

**The top results were byte-identical at all four widths.** Beam width buys time, not
quality; if latency ever needs to come down, this is the first dial to turn.

## Method

`bench/bench.mjs` and `bench/browser/index.html` run the same 18 phrases through the same
code path — phonemize, decode, expand homophones, rank — after one warm-up call, and
report per-phrase median and p95 over 15 repetitions. The browser harness serves the repo
over localhost and drives real headless Chrome, so the fetch time in its output is not a
network measurement; only the load and decode numbers are meaningful there.
