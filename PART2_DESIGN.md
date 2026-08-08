# Part 2: Patent Search at Scale (10M+ documents)

*Target audience: an intern who needs to start implementing. Goal is a
simple, defensible design plus honest acknowledgment of where it breaks.*

## 1. Problem restated

Part 1's engine holds everything in memory: a Python list of documents,
a BM25 index built from token counts, and a dense LSA/embedding matrix,
all rebuilt from scratch on process start. That's fine for 230 patents.
It falls over well before 10M documents:

- The embedding matrix alone: 10M docs x 768 dims x 4 bytes ≈ **30 GB**,
  before touching BM25 postings or raw text. Doesn't fit on one machine
  comfortably, and rebuilding it from scratch takes hours.
- New patents are filed weekly (per the naming convention of the data
  we were given: `patents_ipa{DATE}.json`) - the system needs incremental
  ingestion, not a nightly full rebuild.
- Query latency needs to stay in the ~100-300ms range for an interactive
  tool; a linear scan over 10M vectors per query is too slow without an
  index structure (ANN).

## 2. System components

```
                          ┌─────────────────────┐
   USPTO/EPO weekly       │   Ingestion Workers   │
   bulk XML/JSON  ───────>│  (parse, normalize,   │
   dumps                  │   validate fields)    │
                          └──────────┬───────────┘
                                     │  normalized records (Parquet/JSON)
                                     v
                          ┌─────────────────────┐
                          │   Object Storage      │  <- durable raw + normalized
                          │   (S3 / GCS)          │     archive, source of truth
                          └──────────┬───────────┘
                                     │
                     ┌───────────────┼────────────────┐
                     v                                 v
        ┌─────────────────────┐          ┌─────────────────────────┐
        │  Embedding Workers    │          │  Metadata DB (Postgres)  │
        │  (batch GPU jobs,     │          │  doc_number, title,      │
        │   sentence-transformer│          │  classification, dates,  │
        │   or hosted embedding │          │  claim/abstract text     │
        │   API)                │          │  (also full-text indexed)│
        └──────────┬───────────┘          └────────────┬─────────────┘
                   │ vectors                             │ rows
                   v                                     v
        ┌─────────────────────┐          ┌─────────────────────────┐
        │  Vector DB / ANN      │          │  Postgres full-text /    │
        │  index (e.g. pgvector,│          │  BM25 index (or          │
        │  Qdrant, Milvus,      │          │  OpenSearch/Elasticsearch)│
        │  FAISS behind a       │          │                          │
        │  microservice)        │          │                          │
        └──────────┬───────────┘          └────────────┬─────────────┘
                     └───────────────┬──────────────────┘
                                     v
                          ┌─────────────────────┐
                          │   Search API service  │  <- stateless, horizontally
                          │  (filter -> ANN recall │     scalable behind a load
                          │   -> optional rerank)  │     balancer
                          └──────────┬───────────┘
                                     v
                              client / examiner UI
```

**Component roles, kept intentionally boring/standard:**

- **Ingestion workers**: pull new weekly filings, parse XML/JSON, run the
  same field-validation logic as `data_loader.py` (exclude/repair missing
  fields, dedupe by `doc_number`), write normalized records to object
  storage AND enqueue them for embedding + DB insert. Idempotent (keyed
  by `doc_number` + source file hash) so re-running a batch is safe.
- **Object storage**: append-only archive of raw + normalized documents.
  Cheap, durable, replayable -- if the metadata DB or vector index is
  ever corrupted or needs a schema change, we can rebuild from here
  instead of re-scraping the patent office.
- **Metadata DB (Postgres)**: the classification-code / title / abstract
  hybrid filters from Part 1 become real SQL: `WHERE classification LIKE
  'B60B%'`, a GIN trigram index for substring title search, and
  Postgres full-text search (`tsvector`) as the BM25-equivalent lexical
  layer. This is the direct scale-up of the `classification_index` dict
  and substring scans in `search_engine.py`.
- **Embedding workers**: batch GPU (or hosted embeddings API) jobs that
  turn new normalized text into vectors. Batched, not per-document
  request/response, to amortize model load and GPU cost.
- **Vector DB**: an ANN index (pgvector if we want to stay in Postgres for
  simplicity, or a dedicated store like Qdrant/Milvus at higher scale)
  replacing the in-memory `cosine_similarity` brute-force scan. ANN gives
  sub-linear query time in exchange for approximate (not exact) top-k.
- **Search API**: stateless service implementing the same filter-first
  hybrid logic as `hybrid_search()` -- apply metadata filters in Postgres
  to get a candidate ID set, restrict the ANN query to that set (most
  vector DBs support pre-filtering), then optionally call the Part 3
  re-ranker on the top ~100 for precision.

## 3. Why filter-first still matters at scale (and gets harder)

Part 1 showed filter-then-score outperforming naive score-then-filter
once the corpus is a few thousand documents (measured: ~0.6x at N=230,
~1.6x at N=9,200, and the gap widens with N). At 10M documents this isn't
optional, it's the difference between a query that touches 10M vectors
vs. one that touches the ~10K-100K matching a classification code. The
complication at scale: most vector DBs implement ANN indexes (HNSW, IVF)
that don't naturally support arbitrary pre-filtering without degrading
recall -- this is an active, unsolved-in-general problem
("filtered ANN search"). Practical mitigation: maintain classification-
code-partitioned indexes (e.g. a separate HNSW index per top-level CPC
class like B60) so common filters route to a much smaller index instead
of a filtered query on one giant index.

## 4. Error handling & observability

- **Ingestion**: dead-letter queue for records that fail parsing/
  validation (missing doc_number, unparsable XML) instead of silently
  dropping them, mirroring the `excluded` counter in `data_loader.py`
  but persisted and alertable.
- **Embedding jobs**: retries with backoff for transient API/GPU
  failures; a `status` column per document (`pending` / `embedded` /
  `failed`) so a status dashboard can show ingestion lag and failure
  rate at a glance (the local PoC below implements exactly this table).
- **Consistency**: metadata DB row is written before the embedding job is
  enqueued, so a document is always at least keyword-searchable even if
  embedding is delayed or fails -- graceful degradation instead of an
  all-or-nothing pipeline.
- **Monitoring**: track ingestion throughput (docs/hour), embedding
  queue depth, search API p50/p95 latency, and index freshness lag
  (time between filing date and searchable date).

## 5. Rough cost breakdown (order-of-magnitude, us-east-1 pricing, 10M docs)

| Component | Approach | Rough monthly cost |
|---|---|---|
| Object storage | S3, ~50GB raw+normalized text | ~$1-2 |
| Metadata DB | Postgres (managed, e.g. db.r6g.xlarge) | ~$300-500 |
| Embedding compute | One-time backfill: ~10M docs, batch on a few A10/A100 GPU-hours; ongoing: only new weekly filings (~30-50K/week) | ~$500-2,000/mo ongoing (one-time backfill separately, likely $2-5K) |
| Vector index | pgvector on the same Postgres, or a small Qdrant cluster if separated | ~$0 (bundled) to ~$500/mo (dedicated) |
| Search API service | 2-4 small containers behind a load balancer, autoscaled | ~$150-400 |
| **Total steady-state** | | **~$1,000-3,500/month**, plus a one-time backfill cost for the initial 10M-document embedding pass |

This is a rough order of magnitude for planning purposes, not a
committed budget -- actual cost depends heavily on query volume, chosen
embedding model, and whether a managed vector DB or self-hosted is used.

## 6. Known challenges / things we're punting on

- **Filtered ANN recall degradation** (section 3) -- needs its own
  design spike once query patterns are better understood.
- **Schema/model drift**: if the embedding model changes, all 10M
  vectors need re-embedding. Object storage archive (section 2) makes
  this possible but it's an expensive, slow re-index, not a quick config
  change.
- **Duplicate/continuation filings**: `data_loader.py`'s "last file wins"
  dedup rule is a reasonable default for 230 docs but should really be
  "supersedes" logic keyed off actual continuation/correction metadata
  the patent office provides, which we're not parsing yet.
- **Non-English patents** (mentioned as an optional Part 3 enhancement)
  aren't addressed by this design at all yet -- would need a translation
  step in the ingestion pipeline.

## 7. Proof-of-concept scope

Given 30 minutes, the PoC (`poc_ingestion.py`) implements ONE slice of
this design end-to-end at toy scale: a SQLite-backed ingestion pipeline
with per-document status tracking (`pending`/`indexed`/`failed`), an
FTS5 full-text index standing in for the Postgres tsvector lexical
layer, and a tiny status-summary report standing in for the monitoring
dashboard described in section 4. It intentionally does NOT implement
embeddings, ANN, or the queue/worker separation -- those are described
above but out of scope for a 30-minute local PoC.
