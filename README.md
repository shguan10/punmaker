# punmaker

Give it an English word or phrase; it returns words and phrases that *sound like* it,
ranked, so you can build a pun.

```
ice cream      ->  i scream · i stream · eyes cream · high scream · i scheme
peer pressure  ->  beer pressure · pill pressure · pair pressure · peer pleasure
```

The input phrase is phonemized into **one concatenated phone stream** — where the word
boundaries fell on the way in is thrown away. Re-segmenting that stream into a different
sequence of real words *is* the algorithm. See [docs/algorithm.md](docs/algorithm.md).

The 2020 Python prototype (IPA + random partition + tf-idf fuzzy match) is preserved
unchanged in [`legacy/`](legacy/) — same motivation, different algorithm.

## Layout

| Package | |
|---|---|
| `packages/core` | The engine. Pure TypeScript, **zero dependencies, no Node built-ins**, so one build runs in Node and in the browser. Takes the compiled lexicon as bytes and does no I/O itself. This is the thing other projects include. |
| `packages/data` | Build scripts that download the raw dictionaries and compile them into the binary lexicon artifact. Separate package so `core` has no build-time network dependency. |
| `web` | The app: React + Vite over `core`, running the engine in a Web Worker. No backend — it fetches the lexicon once and every query is local. |
| `bench` | The Node and real-Chrome benchmarks behind [docs/performance.md](docs/performance.md). |

There is deliberately **no server package**: the artifact is 13 MB (4.9 MB gzipped) and a
typical query settles in well under 50 ms in the browser, so the engine ships to the
client. The numbers are in [docs/performance.md](docs/performance.md).

## Build

```bash
npm install
npm run data          # fetch ~35 MB of dictionaries, compile packages/core/lexicon.bin
npm run build         # tsc -> packages/core/dist
npm test
npm run dev           # the app on http://localhost:5173
npm run build:web     # core, then a static bundle in web/dist
npm run bench         # node bench/bench.mjs
node bench/browser-bench.mjs   # the same benchmark in headless Chrome
```

`npm run data` needs network access to `raw.githubusercontent.com`, `norvig.com` and
`kaikki.org`. The compiled `lexicon.bin` is not checked in; build it once.

## The app

`web/` is the whole user interface, and it is a static bundle: `web/dist` is HTML, ~200 kB
of JS and the 13 MB `lexicon.bin`, servable from anywhere. The engine loads in a Web
Worker, so neither the one-off lexicon parse nor a query can stutter typing.

The point of the UI is the parameter surface — looseness, minimum word frequency, stress
and syllable matching, forbidding the input's own words, result count and search depth are
all `PunOptions` fields, exposed as dials rather than baked in.

A word CMUdict has no pronunciation for is **skipped**, and the app says which word it
dropped. Nothing guesses a pronunciation from spelling: a wrong guess would silently poison
the target phone stream, and every result derived from it, with no way for the reader to
tell. Grapheme-to-phoneme is deliberately not in this build.

## Use

```ts
import { PunEngine } from '@punmaker/core';

const bytes = await (await fetch('/lexicon.bin')).arrayBuffer();
const engine = PunEngine.load(bytes);

const { results } = engine.pun('ice cream', {
  maxCostPerPhone: 0.42,   // the looseness dial
  k: 40,                   // paths to search for
  limit: 20,               // ranked results to return
  requireStressMatch: false,
  forbidInputWords: false,
});

for (const r of results) console.log(r.text, r.ipa, r.cost, r.score);
```

Lower-level pieces are exported too, because they are what another project is likely to
actually want: `Lexicon`, `Decoder`, `buildCostModel`, `toPhones`, `toIpa`, `toArpa`.

## Data

| Source | | |
|---|---|---|
| [CMUdict](https://github.com/cmusphinx/cmudict) | 126,037 words / 135,149 pronunciations | phones, the source of truth |
| [norvig.com `count_1w`](https://norvig.com/ngrams/) | 333,333 unigram counts | how natural a word is |
| [norvig.com `count_2w`](https://norvig.com/ngrams/) | 272,139 bigrams kept | how natural a word *sequence* is |
| [ipa-dict en_US](https://github.com/open-dict-data/ipa-dict) | reference only | see the note in `packages/core/src/phones.ts` |

All matching is over ARPAbet phone ids. IPA is a rendering of that alphabet and is never
parsed on the hot path.
