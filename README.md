# Patent Claim Hybrid Search Engine

A search engine over vehicle patent applications (2024-present) that supports
free-text queries, "find patents like this one", and hybrid metadata filtering
(classification code, title, abstract keywords) -- plus a system design for
scaling to 10M patents and a two-phase (recall + re-rank) search enhancement.

## Problem statement I chose to solve

Patent examiners rarely want "any patent about X" -- they want patents that
match specific technical language **and** sit in a specific classification
code, or that match a particular title, or that are similar to a patent
they already have in hand. So I built a search engine with three input
modes and one scoring core:

1. **Free-text query** -> ranked patents, each with the single best-matching
   *claim* surfaced (not just the whole document -- claims are the legally
   operative text, per the task overview).
2. **Patent ID (doc_number)** -> "more like this" -- other patents ranked by
   semantic similarity, with no query text needed.
3. **Metadata-only hybrid filters** -- classification code prefix (e.g.
   `B60B` for wheels), title substring, exact title match, abstract keyword(s)
   -- usable alone or combined with #1.

All three go through the same underlying engine (`search_engine.py`),
which blends a lexical (BM25) score and a semantic (see note below) score.

## How the code addresses it

- **`data_loader.py`** -- loads all `patents_ipa*.json` files, normalizes
  them into `Patent` objects, and documents the missing-field handling
  policy in its module docstring (short version: exclude only if
  `doc_number` or both `title`+`abstract` are missing; default everything
  else to empty; keep the last-seen record on duplicate `doc_number`). In
  the provided sample **no fields were actually missing**, so this logic
  is exercised defensively rather than being load-bearing on this dataset.

- **`search_engine.py`** -- the core engine:
  - `BM25` implemented from scratch (no internet access in this environment
    to `pip install rank_bm25`; it's ~30 lines anyway).
  - A semantic layer built with TF-IDF + Truncated SVD (LSA), used **in
    place of** a pretrained transformer embedding model, because this
    sandbox has no network access to download one. It's a legitimate
    stand-in for the same architecture (build dense doc vectors once,
    compare via cosine similarity at query time) -- swapping in real
    sentence embeddings later is a small, isolated change (see the
    `_build_indices` and `_embed_query` methods).
  - `hybrid_search()` implements **filter-first, score-second**: metadata
    constraints (classification prefix via a precomputed prefix->index-set
    dict, title/abstract substring match) narrow the candidate set *before*
    the expensive BM25/cosine scoring runs, rather than scoring the whole
    corpus and throwing away non-matches afterward.
  - `similar_to_patent()` implements the patent-ID-as-input mode.

- **`rerank.py`** -- Part 3 enhancement, **two-phase search**: phase 1 is
  the existing hybrid search doing cheap recall (default top 100), phase 2
  re-scores those candidates with a cross-encoder-*style* joint
  query-document feature scorer (claim-level n-gram phrase overlap +
  token coverage + classification agreement) since a real pretrained
  cross-encoder isn't downloadable here either. See the module docstring
  for exactly where a real cross-encoder would slot in.

- **`demo.py`** -- runs 8 scenarios end-to-end (free text, hybrid filters,
  metadata-only, exact title, similar-to-patent, lexical vs. semantic vs.
  hybrid comparison, two-phase re-ranking, and the efficiency timing
  comparison requested in the task) and also works as a CLI for ad hoc
  queries.

- **`PART2_DESIGN.md`** -- the scale-out (10M patent) system design:
  components, pipelines, cost breakdown, error handling, and known
  challenges (filtered-ANN recall degradation, embedding model drift,
  non-English patents).

- **`poc_ingestion.py`** -- a 30-minute proof-of-concept of ONE slice of
  that design: a SQLite + FTS5 ingestion pipeline with idempotent inserts,
  a `status` column per document (`indexed`/`failed`), a dead-letter path
  for malformed records, and a text-based "dashboard" -- standing in for
  the Postgres + tsvector/OpenSearch + monitoring pieces of the full
  design at toy scale.

## Why the semantic layer is LSA, not a transformer embedding model

This sandbox environment has **no internet/network access**, so packages
like `sentence-transformers` can't be installed and pretrained embedding
models can't be downloaded. I used TF-IDF + Truncated SVD (classic LSA)
because it's the same *architecture* (offline-built dense vectors, cosine
similarity at query time) using only `scikit-learn`, which was already
available. It's meaningfully weaker than a modern sentence embedding model
at capturing paraphrase-level similarity, but it does capture
co-occurrence-based topical similarity beyond exact keyword match (see
Demo 6 in `demo.py`, where semantic mode surfaces "Aerodynamic Wheel
Covers" for a query about "wind resistance on a wheel" despite no shared
vocabulary with "aerodynamic"). If given API/network access, the one
change needed is inside `PatentSearchEngine._build_indices` /
`_embed_query` -- everything downstream (filtering, hybrid blending,
re-ranking) is agnostic to how the vectors were produced.

## Timing: hybrid (filter-first) vs. naive (score-then-filter)

Measured with `benchmark_hybrid_vs_naive()` in `search_engine.py` (also
run automatically as Demo 8 in `demo.py`):

| Corpus size (N) | filter-first | naive score-then-filter | speedup |
|---|---|---|---|
| 230 (given dataset) | 7.98 ms | 4.75 ms | **0.60x** (naive wins) |
| 2,300 (10x synthetic) | 11.99 ms | 14.86 ms | 1.24x |
| 9,200 (40x synthetic) | 27.83 ms | 45.53 ms | 1.64x |

**Commentary:** At the actual size of the provided dataset, naive
score-then-filter is *faster* -- there just aren't enough documents for
the classification-index lookup + set-intersection overhead to pay for
itself versus just scoring all 230 documents directly. The crossover
happens quickly, though: by 10x the data the filter-first approach is
already ahead, and the gap widens as N grows, because BM25/cosine scoring
cost grows linearly (or worse) with corpus size while the metadata
filter's cost is closer to O(|matches|) thanks to the precomputed
classification index. At real production scale (10M documents, see
`PART2_DESIGN.md`), scoring the full corpus per query is infeasible
regardless of the constant-factor overhead, so filter-first becomes a
correctness requirement, not just an optimization. Other efficiency
levers I'd reach for beyond what's implemented: precomputed classification
partitions (separate small indexes per top-level CPC class rather than
one flat prefix dict), caching frequent-filter candidate sets, and moving
the substring-match filters (title/abstract keyword) to a real inverted
index or database `LIKE`/trigram index instead of the linear scan used
here (fine at 230 docs, not at 10M).

## How to run

Requires Python 3.10+ and `scikit-learn`, `numpy` (both already used from
the sandbox environment; `pip install scikit-learn numpy` if running
elsewhere). No other dependencies.

```bash
# Part 1: run all demo scenarios (search modes, hybrid filters, timing)
python3 demo.py

# Part 1: ad hoc query via CLI
python3 demo.py --query "tire pressure sensor" --classification B60C --top-k 5

# Part 1: "more like this" from a patent ID
python3 demo.py --similar-to 20240083196

# Part 1: same query through the two-phase re-ranker (Part 3 enhancement)
python3 demo.py --query "sensor that detects tire pressure and alerts the driver" --two-phase

# Part 1 internals directly (also runs its own mini-demo + benchmark)
python3 search_engine.py

# Part 3: two-phase search module directly
python3 rerank.py

# Part 2: proof-of-concept ingestion pipeline (writes poc_patents.db)
python3 poc_ingestion.py
```

By default all scripts point at `/home/claude/data/data-2/patent_data_small`
(where this environment's copy of the provided data lives). Pass
`--data-dir /path/to/patent_data_small` to `demo.py` to point elsewhere, or
edit `DATA_DIR` at the top of `search_engine.py` / `poc_ingestion.py`.

## Files

```
data_loader.py       Part 1 - load & normalize patent JSON files
search_engine.py      Part 1 - BM25 + LSA hybrid search engine, filter-first design
demo.py               Part 1 - CLI / demo of all search modes + timing benchmark
rerank.py             Part 3 - two-phase search (recall + cross-encoder-style rerank)
PART2_DESIGN.md        Part 2 - scale-to-10M-patents system design
poc_ingestion.py       Part 2 - 30-min SQLite/FTS5 ingestion pipeline PoC
```
