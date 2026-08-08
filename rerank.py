"""
rerank.py
---------
Part 3 enhancement: TWO-PHASE SEARCH.

Phase 1 (recall): the existing hybrid_search (BM25 + LSA cosine similarity)
retrieves a broad candidate set cheaply -- e.g. top 100 patents. This phase
is optimized for speed and recall, not precision.

Phase 2 (precision / re-ranking): the top ~100 candidates are re-scored
with a more expensive, more accurate model that looks at finer-grained
signals a first-pass retriever ignores. In industry this is typically a
cross-encoder (a transformer that jointly encodes query+document and
predicts relevance directly, rather than comparing separately-computed
vectors). This sandbox has no network access to download a cross-encoder
model, so this module implements a CROSS-ENCODER-STYLE FEATURE RE-RANKER:
a hand-built scorer that inspects query and each candidate document
*jointly* (the defining trait of a cross-encoder, vs. bi-encoders which
score independently), using signals a bi-encoder/BM25 can't easily capture:

  - exact phrase overlap (n-gram overlap up to 4-grams) between query and
    the SPECIFIC claim text (not just the whole document) -- this
    approximates what a cross-encoder learns implicitly: precise phrase
    alignment matters more than bag-of-words overlap.
  - proportion of query tokens that appear within a single claim (claim-
    level, not document-level, density -- patent claims are the legally
    operative text, so a query matching one claim tightly is a stronger
    signal than being scattered across the abstract).
  - classification-code exact/prefix match boost (metadata agreement is
    a strong relevance signal for patent examiners specifically).
  - title term coverage.

Where this sits in a real pipeline: swap `CrossEncoderStyleReranker.score`
for a call to a real cross-encoder (e.g.
`sentence-transformers/ms-marco-MiniLM` fine-tuned on patent pairs, per
PART3 eval/training note in the README) -- the two-phase orchestration
below (`two_phase_search`) doesn't need to change at all.
"""
from __future__ import annotations

from dataclasses import dataclass

from search_engine import PatentSearchEngine, SearchResult, tokenize


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)} if len(tokens) >= n else set()


@dataclass
class RerankedResult(SearchResult):
    phase1_score: float = 0.0
    rerank_score: float = 0.0
    best_claim: str | None = None


class CrossEncoderStyleReranker:
    """A joint query-document feature scorer standing in for a real
    cross-encoder (see module docstring for why, and the swap point)."""

    def __init__(self, ngram_max: int = 4):
        self.ngram_max = ngram_max

    def _phrase_overlap_score(self, q_tokens: list[str], d_tokens: list[str]) -> float:
        if not q_tokens or not d_tokens:
            return 0.0
        total = 0.0
        for n in range(1, self.ngram_max + 1):
            q_grams = _ngrams(q_tokens, n)
            if not q_grams:
                continue
            d_grams = _ngrams(d_tokens, n)
            overlap = len(q_grams & d_grams) / len(q_grams)
            total += overlap * n  # weight longer phrase matches more heavily
        return total / sum(range(1, self.ngram_max + 1))

    def score(self, query: str, patent, classification_prefix: str | None = None) -> tuple[float, str | None]:
        """Returns (rerank_score, best_matching_claim_text)."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return 0.0, (patent.claims[0] if patent.claims else None)

        best_claim, best_claim_score = None, -1.0
        for claim in patent.claims or [""]:
            c_tokens = tokenize(claim)
            phrase_score = self._phrase_overlap_score(q_tokens, c_tokens)
            coverage = len(set(q_tokens) & set(c_tokens)) / len(set(q_tokens))
            claim_score = 0.6 * phrase_score + 0.4 * coverage
            if claim_score > best_claim_score:
                best_claim, best_claim_score = claim, claim_score

        title_tokens = tokenize(patent.title)
        title_coverage = (
            len(set(q_tokens) & set(title_tokens)) / len(set(q_tokens)) if q_tokens else 0.0
        )

        classification_boost = 0.0
        if classification_prefix and patent.classification.upper().startswith(classification_prefix.upper()):
            classification_boost = 0.1

        final_score = (
            0.65 * max(best_claim_score, 0.0)
            + 0.25 * title_coverage
            + classification_boost
        )
        return final_score, best_claim


def two_phase_search(
    engine: PatentSearchEngine,
    query: str,
    classification_prefix: str | None = None,
    phase1_k: int = 100,
    final_k: int = 10,
) -> list[RerankedResult]:
    """Phase 1: cheap recall over the whole (filtered) corpus.
    Phase 2: expensive, precise re-ranking of just the phase-1 candidates.

    This is exactly the pattern described in the task: reduce to ~100
    candidates with fast search, then re-rank down to a smaller final set
    with a more sophisticated (here: cross-encoder-style) scorer.
    """
    phase1 = engine.hybrid_search(
        query=query,
        classification_prefix=classification_prefix,
        mode="hybrid",
        top_k=phase1_k,
    )
    if not phase1:
        return []

    reranker = CrossEncoderStyleReranker()
    reranked = []
    for r in phase1:
        patent = engine.get_patent(r.doc_number)
        rerank_score, best_claim = reranker.score(query, patent, classification_prefix)
        reranked.append(
            RerankedResult(
                doc_number=r.doc_number,
                title=r.title,
                classification=r.classification,
                score=rerank_score,
                phase1_score=r.score,
                rerank_score=rerank_score,
                best_claim=best_claim,
            )
        )

    reranked.sort(key=lambda r: r.rerank_score, reverse=True)
    return reranked[:final_k]


if __name__ == "__main__":
    from data_loader import load_patents

    patents = load_patents("/home/claude/data/data-2/patent_data_small")
    engine = PatentSearchEngine(patents)

    query = "sensor that detects tire pressure and alerts the driver"
    print(f"Query: {query!r}\n")

    print("=== Phase 1 only (hybrid recall, top 5 of top 100 candidates) ===")
    phase1 = engine.hybrid_search(query=query, mode="hybrid", top_k=5)
    for r in phase1:
        print(f"  [{r.score:.3f}] {r.doc_number} - {r.title}")

    print("\n=== After Phase 2 re-ranking (cross-encoder-style, claim-level) ===")
    final = two_phase_search(engine, query, phase1_k=100, final_k=5)
    for r in final:
        print(f"  [phase1={r.phase1_score:.3f} -> rerank={r.rerank_score:.3f}] {r.doc_number} - {r.title}")
        if r.best_claim:
            print(f"      best claim: {r.best_claim[:160]}...")
