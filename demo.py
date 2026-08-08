"""
demo.py
-------
Command-line demo of the Part 1 search engine, covering every input/output
mode described in the task:
  - natural language query -> ranked patents + best-matching claim
  - hybrid constraints: classification code prefix, title/abstract keywords,
    exact title
  - a specific patent ID as input -> "more like this" output
  - timing comparison: hybrid (filter-first) vs naive (score-then-filter)

Usage:
    python3 demo.py                      # runs the built-in demo scenarios
    python3 demo.py --query "tire pressure sensor" --classification B60C
    python3 demo.py --similar-to 20240083196
    python3 demo.py --interactive        # simple REPL
"""
import argparse
import time

from data_loader import load_patents
from search_engine import PatentSearchEngine, benchmark_hybrid_vs_naive
from rerank import two_phase_search

DATA_DIR = "/home/claude/data/data-2/patent_data_small"


def print_results(results, show_claim=True):
    if not results:
        print("  (no results)")
        return
    for r in results:
        print(f"  [{r.score:.3f}] {r.doc_number} ({r.classification}) - {r.title}")
        if show_claim and getattr(r, "matched_claim", None):
            snippet = r.matched_claim[:150].replace("\n", " ")
            print(f"      matched claim: {snippet}...")


def run_builtin_demo(engine: PatentSearchEngine):
    print("\n" + "=" * 70)
    print("DEMO 1: Free-text query, no filters")
    print("=" * 70)
    print_results(engine.hybrid_search(query="wheel hub bearing assembly", top_k=5))

    print("\n" + "=" * 70)
    print("DEMO 2: Hybrid search - free text + classification constraint")
    print("=" * 70)
    print("Query: 'tire pressure monitoring' AND classification starts with B60C")
    print_results(
        engine.hybrid_search(query="tire pressure monitoring", classification_prefix="B60C", top_k=5)
    )

    print("\n" + "=" * 70)
    print("DEMO 3: Metadata-only search (title keyword + abstract keyword, no free text)")
    print("=" * 70)
    print("title contains 'CASTER', abstract mentions 'wheel'")
    print_results(
        engine.hybrid_search(title_contains="CASTER", abstract_keywords=["wheel"], top_k=5),
        show_claim=False,
    )

    print("\n" + "=" * 70)
    print("DEMO 4: Exact title lookup")
    print("=" * 70)
    sample_title = engine.patents[5].title
    print(f"Exact title: {sample_title!r}")
    print_results(engine.hybrid_search(exact_title=sample_title, top_k=3), show_claim=False)

    print("\n" + "=" * 70)
    print("DEMO 5: Input = patent ID -> 'more like this' output")
    print("=" * 70)
    seed = engine.patents[0]
    print(f"Seed patent: {seed.doc_number} - {seed.title}")
    print_results(engine.similar_to_patent(seed.doc_number, top_k=5), show_claim=False)

    print("\n" + "=" * 70)
    print("DEMO 6: Lexical-only vs semantic-only vs hybrid, same query")
    print("=" * 70)
    q = "cover that reduces wind resistance on a wheel"
    for mode in ["lexical", "semantic", "hybrid"]:
        print(f"\n-- mode={mode} --")
        print_results(engine.hybrid_search(query=q, mode=mode, top_k=3), show_claim=False)

    print("\n" + "=" * 70)
    print("DEMO 7: Two-phase search (Part 3 enhancement) - claim-level re-ranking")
    print("=" * 70)
    q = "sensor that detects tire pressure and alerts the driver"
    print(f"Query: {q!r}")
    for r in two_phase_search(engine, q, phase1_k=100, final_k=5):
        print(f"  [phase1={r.phase1_score:.3f} -> rerank={r.rerank_score:.3f}] {r.doc_number} - {r.title}")

    print("\n" + "=" * 70)
    print("DEMO 8: Timing - hybrid (filter-first) vs naive (score-then-filter)")
    print("=" * 70)
    bench = benchmark_hybrid_vs_naive(engine, "tire pressure sensor", "B60C", repeats=20)
    print(f"  filter-first (hybrid_search): {bench['efficient_ms']:.2f} ms/query")
    print(f"  naive score-then-filter:      {bench['naive_ms']:.2f} ms/query")
    print(f"  speedup:                       {bench['speedup']:.2f}x")
    print("  NOTE: at this small corpus size (230 docs) the two are close / naive")
    print("  can even win, because index-intersection overhead isn't yet amortized.")
    print("  The crossover happens quickly with scale -- see PART2_DESIGN.md and")
    print("  README.md for measurements at 2,300 and 9,200 synthetic documents.")


def main():
    parser = argparse.ArgumentParser(description="Patent hybrid search demo")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--classification", type=str, default=None)
    parser.add_argument("--title-contains", type=str, default=None)
    parser.add_argument("--exact-title", type=str, default=None)
    parser.add_argument("--similar-to", type=str, default=None, help="doc_number")
    parser.add_argument("--two-phase", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--data-dir", type=str, default=DATA_DIR)
    args = parser.parse_args()

    t0 = time.time()
    patents = load_patents(args.data_dir)
    engine = PatentSearchEngine(patents)
    print(f"Loaded {len(patents)} patents, index built in {(time.time()-t0)*1000:.0f}ms\n")

    if args.similar_to:
        print(f"Patents similar to {args.similar_to}:")
        print_results(engine.similar_to_patent(args.similar_to, top_k=args.top_k), show_claim=False)
        return

    if any([args.query, args.classification, args.title_contains, args.exact_title]):
        if args.two_phase and args.query:
            results = two_phase_search(engine, args.query, classification_prefix=args.classification, final_k=args.top_k)
            for r in results:
                print(f"  [phase1={r.phase1_score:.3f} -> rerank={r.rerank_score:.3f}] {r.doc_number} - {r.title}")
        else:
            results = engine.hybrid_search(
                query=args.query or "",
                classification_prefix=args.classification,
                title_contains=args.title_contains,
                exact_title=args.exact_title,
                top_k=args.top_k,
            )
            print_results(results)
        return

    run_builtin_demo(engine)


if __name__ == "__main__":
    main()
