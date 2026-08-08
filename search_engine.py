"""
search_engine.py
-----------------
A hybrid patent search engine over the fields provided in the dataset
(title, abstract, claims, detailed description, classification code).

Two scoring backbones are implemented:

  1. Lexical (BM25) -- fast, exact-term matching. Good for examiners who
     know specific technical vocabulary.
  2. Semantic (LSA / Latent Semantic Analysis over TF-IDF) -- captures
     topical similarity even when exact words differ (e.g. "wheel brake"
     vs "braking assembly for a vehicle wheel").

  NOTE on the semantic backbone: in a production system (see PART2_DESIGN.md)
  this would be a transformer sentence-embedding model (e.g. a
  sentence-transformers model or an embeddings API). This sandbox has no
  network access, so pretrained embedding models can't be downloaded.
  TF-IDF + Truncated SVD (LSA) is used instead as a drop-in stand-in that
  demonstrates the identical architecture (build dense vectors once,
  compare with cosine similarity) without requiring external downloads.
  Swapping in real embeddings is a ~5 line change (see `embed_corpus`).

Hybrid search = metadata filtering (classification prefix, title
substring, abstract keyword) + relevance scoring (lexical, semantic, or
both combined). The key efficiency idea, and the whole reason "hybrid"
needs care at scale, is described in `hybrid_search`'s docstring and
demonstrated by `benchmark_hybrid_vs_naive` at the bottom of this file.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import Patent

_TOKEN_RE = re.compile(r"[a-zA-Z]{2,}")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


# --------------------------------------------------------------------------
# BM25 (implemented from scratch -- no internet access to pip install
# rank_bm25 in this sandbox, and it's ~30 lines anyway).
# --------------------------------------------------------------------------
class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(corpus_tokens)
        self.doc_len = [len(d) for d in corpus_tokens]
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        self.doc_freqs: list[Counter] = [Counter(d) for d in corpus_tokens]
        df = Counter()
        for d in corpus_tokens:
            df.update(set(d))
        self.idf = {
            term: math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], idx: int) -> float:
        freqs = self.doc_freqs[idx]
        dl = self.doc_len[idx]
        score = 0.0
        for term in query_tokens:
            if term not in freqs:
                continue
            idf = self.idf.get(term, 0.0)
            f = freqs[term]
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def score_all(self, query_tokens: list[str], candidate_indices=None) -> dict[int, float]:
        """Score only `candidate_indices` if given -- this is the key lever
        for making hybrid search cheap at scale (see hybrid_search)."""
        indices = candidate_indices if candidate_indices is not None else range(self.N)
        return {i: self.score(query_tokens, i) for i in indices}


@dataclass
class SearchResult:
    doc_number: str
    title: str
    classification: str
    score: float
    matched_claim: str | None = None  # best-matching claim snippet, if applicable


class PatentSearchEngine:
    def __init__(self, patents: list[Patent]):
        self.patents = patents
        self.by_doc_number = {p.doc_number: p for p in patents}
        self._build_indices()

    # ---------------------------------------------------------------- build
    def _build_indices(self):
        t0 = time.time()

        # --- text used for scoring ---
        self.full_texts = [p.full_text for p in self.patents]
        self.tokens = [tokenize(t) for t in self.full_texts]

        # --- lexical index ---
        self.bm25 = BM25(self.tokens)

        # --- semantic index (TF-IDF -> LSA dense vectors) ---
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_df=0.85, min_df=2, ngram_range=(1, 2), max_features=20000
        )
        tfidf_matrix = self.vectorizer.fit_transform(self.full_texts)
        n_components = min(100, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
        n_components = max(n_components, 2)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.doc_vectors = self.svd.fit_transform(tfidf_matrix)

        # --- metadata indices for O(1) hybrid filtering ---
        # classification prefix index: e.g. "B60B" -> {list of positions}
        self.classification_index: dict[str, set[int]] = defaultdict(set)
        for i, p in enumerate(self.patents):
            cls = p.classification
            # index every prefix length so "B60B" and "B60" both work
            for length in range(2, len(cls) + 1):
                self.classification_index[cls[:length]].add(i)

        self.doc_number_to_idx = {p.doc_number: i for i, p in enumerate(self.patents)}

        self._build_ms = (time.time() - t0) * 1000

    # ------------------------------------------------------------ semantic
    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.vectorizer.transform([query])
        return self.svd.transform(vec)

    def semantic_scores(self, query: str, candidate_indices=None) -> dict[int, float]:
        q_vec = self._embed_query(query)
        indices = list(candidate_indices) if candidate_indices is not None else list(range(len(self.patents)))
        if not indices:
            return {}
        sub_matrix = self.doc_vectors[indices]
        sims = cosine_similarity(q_vec, sub_matrix)[0]
        return {idx: float(sim) for idx, sim in zip(indices, sims)}

    # -------------------------------------------------------------- filter
    def _filter_candidates(
        self,
        classification_prefix: str | None,
        title_contains: str | None,
        abstract_keywords: list[str] | None,
        exact_title: str | None,
    ) -> set[int] | None:
        """Returns a set of candidate indices satisfying ALL given metadata
        constraints, or None if no constraints were given (meaning: whole
        corpus). Uses precomputed indices so this is fast even at scale --
        it never touches document text at query time for the classification
        filter, and only does a linear substring scan for title/abstract
        filters (which in production would instead be a database `LIKE`/
        full-text index -- see PART2_DESIGN.md).
        """
        candidates: set[int] | None = None

        def intersect(new_set: set[int]):
            nonlocal candidates
            candidates = new_set if candidates is None else candidates & new_set

        if classification_prefix:
            intersect(set(self.classification_index.get(classification_prefix.upper(), set())))

        if exact_title:
            match = {
                i for i, p in enumerate(self.patents)
                if p.title.strip().lower() == exact_title.strip().lower()
            }
            intersect(match)

        if title_contains:
            needle = title_contains.lower()
            match = {i for i, p in enumerate(self.patents) if needle in p.title.lower()}
            intersect(match)

        if abstract_keywords:
            needles = [kw.lower() for kw in abstract_keywords]
            match = {
                i for i, p in enumerate(self.patents)
                if all(kw in p.abstract.lower() for kw in needles)
            }
            intersect(match)

        return candidates

    # --------------------------------------------------------------- search
    def hybrid_search(
        self,
        query: str = "",
        classification_prefix: str | None = None,
        title_contains: str | None = None,
        abstract_keywords: list[str] | None = None,
        exact_title: str | None = None,
        mode: str = "hybrid",  # "lexical" | "semantic" | "hybrid"
        top_k: int = 10,
        lexical_weight: float = 0.5,
    ) -> list[SearchResult]:
        """
        The efficiency idea: FILTER FIRST, SCORE SECOND.

        A naive hybrid search scores every document in the corpus against
        the query, then throws away results that don't match the metadata
        filters. That means classification/title/abstract filtering does
        nothing to reduce the expensive part (BM25 + cosine similarity
        over the full corpus) -- you pay full scoring cost even if the
        filter would have eliminated 99.9% of documents.

        Here, metadata filters are applied FIRST using precomputed indices
        (a dict from classification prefix -> set of row indices is O(1)
        to look up and O(|match|) to intersect), producing a candidate set
        that is often orders of magnitude smaller than the full corpus.
        BM25 and cosine similarity are then computed ONLY over that
        candidate set. See `benchmark_hybrid_vs_naive` for a measured
        comparison on this dataset.
        """
        candidates = self._filter_candidates(
            classification_prefix, title_contains, abstract_keywords, exact_title
        )
        candidate_indices = list(candidates) if candidates is not None else None

        if candidate_indices is not None and len(candidate_indices) == 0:
            return []

        query_tokens = tokenize(query) if query else []

        scores: dict[int, float] = {}
        if not query:
            # metadata-only search: rank by filter recency / doc_number desc
            idx_pool = candidate_indices if candidate_indices is not None else range(len(self.patents))
            scores = {i: 0.0 for i in idx_pool}
        elif mode == "lexical":
            scores = self.bm25.score_all(query_tokens, candidate_indices)
        elif mode == "semantic":
            scores = self.semantic_scores(query, candidate_indices)
        else:  # hybrid
            lex = self.bm25.score_all(query_tokens, candidate_indices)
            sem = self.semantic_scores(query, candidate_indices)
            lex_vals = np.array(list(lex.values())) if lex else np.array([0.0])
            sem_vals = np.array(list(sem.values())) if sem else np.array([0.0])
            lex_max = lex_vals.max() if lex_vals.size and lex_vals.max() > 0 else 1.0
            sem_max = sem_vals.max() if sem_vals.size and sem_vals.max() > 0 else 1.0
            for i in lex:
                scores[i] = lexical_weight * (lex[i] / lex_max) + (1 - lexical_weight) * (sem.get(i, 0.0) / sem_max)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        results = []
        for idx, score in ranked:
            p = self.patents[idx]
            results.append(
                SearchResult(
                    doc_number=p.doc_number,
                    title=p.title,
                    classification=p.classification,
                    score=round(score, 4),
                    matched_claim=self._best_matching_claim(p, query) if query else None,
                )
            )
        return results

    def _best_matching_claim(self, p: Patent, query: str) -> str | None:
        """Within a matched patent, surface the single claim whose lexical
        overlap with the query is highest -- useful because examiners
        usually want THE claim, not the whole patent."""
        if not p.claims or not query:
            return None
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return None
        best, best_score = None, -1
        for claim in p.claims:
            overlap = len(q_tokens & set(tokenize(claim)))
            if overlap > best_score:
                best, best_score = claim, overlap
        return best if best_score > 0 else (p.claims[0] if p.claims else None)

    # ------------------------------------------------------------- lookup
    def get_patent(self, doc_number: str) -> Patent | None:
        return self.by_doc_number.get(doc_number)

    def similar_to_patent(self, doc_number: str, top_k: int = 10) -> list[SearchResult]:
        """'More like this' search: input is a patent ID rather than free
        text, output is other patents ranked by semantic similarity to it."""
        idx = self.doc_number_to_idx.get(doc_number)
        if idx is None:
            raise KeyError(f"Unknown doc_number: {doc_number}")
        q_vec = self.doc_vectors[idx].reshape(1, -1)
        sims = cosine_similarity(q_vec, self.doc_vectors)[0]
        ranked = sorted(
            ((i, s) for i, s in enumerate(sims) if i != idx), key=lambda kv: kv[1], reverse=True
        )[:top_k]
        return [
            SearchResult(
                doc_number=self.patents[i].doc_number,
                title=self.patents[i].title,
                classification=self.patents[i].classification,
                score=round(float(s), 4),
            )
            for i, s in ranked
        ]


# --------------------------------------------------------------------------
# Benchmark: hybrid (filter-then-score) vs naive (score-then-filter)
# --------------------------------------------------------------------------
def benchmark_hybrid_vs_naive(engine: PatentSearchEngine, query: str, classification_prefix: str, repeats: int = 20):
    # Efficient: filter first (as implemented in hybrid_search)
    t0 = time.time()
    for _ in range(repeats):
        engine.hybrid_search(query=query, classification_prefix=classification_prefix, mode="hybrid", top_k=10)
    efficient_ms = (time.time() - t0) * 1000 / repeats

    # Naive: score everything, THEN filter
    def naive_search():
        query_tokens = tokenize(query)
        lex = engine.bm25.score_all(query_tokens, None)  # score all N docs
        sem = engine.semantic_scores(query, None)  # score all N docs
        lex_vals = np.array(list(lex.values()))
        sem_vals = np.array(list(sem.values()))
        lex_max = lex_vals.max() if lex_vals.max() > 0 else 1.0
        sem_max = sem_vals.max() if sem_vals.max() > 0 else 1.0
        combined = {i: 0.5 * (lex[i] / lex_max) + 0.5 * (sem.get(i, 0) / sem_max) for i in lex}
        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        allowed = engine.classification_index.get(classification_prefix.upper(), set())
        return [r for r in ranked if r[0] in allowed][:10]

    t0 = time.time()
    for _ in range(repeats):
        naive_search()
    naive_ms = (time.time() - t0) * 1000 / repeats

    return {"efficient_ms": efficient_ms, "naive_ms": naive_ms, "speedup": naive_ms / efficient_ms if efficient_ms else float("inf")}


if __name__ == "__main__":
    from data_loader import load_patents

    patents = load_patents("/home/claude/data/data-2/patent_data_small")
    engine = PatentSearchEngine(patents)
    print(f"Index built in {engine._build_ms:.1f} ms for {len(patents)} patents\n")

    print("=== Free-text hybrid search: 'brake disc for vehicle wheel', classification B60B ===")
    for r in engine.hybrid_search(query="brake disc for vehicle wheel", classification_prefix="B60B", top_k=5):
        print(f"  [{r.score:.3f}] {r.doc_number} ({r.classification}) - {r.title}")

    print("\n=== Similar-to-patent search ===")
    seed = patents[0].doc_number
    print(f"Seed patent: {seed} - {patents[0].title}")
    for r in engine.similar_to_patent(seed, top_k=5):
        print(f"  [{r.score:.3f}] {r.doc_number} ({r.classification}) - {r.title}")

    print("\n=== Benchmark: filter-first hybrid vs naive score-then-filter ===")
    bench = benchmark_hybrid_vs_naive(engine, "tire pressure sensor", "B60C")
    print(bench)
