"""
poc_ingestion.py
-----------------
30-minute PoC for ONE slice of the Part 2 scale design: an ingestion
pipeline with per-document status tracking, backed by SQLite (standing in
for Postgres) with FTS5 (standing in for tsvector/OpenSearch).

This is deliberately fast-and-sloppy per the task instructions for this
section ("we expect fast-and-sloppy code that may not be well documented
and may not be fully reproducible on another machine"). It demonstrates:

  1. Idempotent ingestion keyed by doc_number (re-running is safe).
  2. A `status` column (pending -> indexed / failed) per document, so a
     dashboard could show ingestion lag/failure rate (see the print at
     the bottom -- a real system would expose this via an HTTP endpoint).
  3. A dead-letter style handling of bad records (logged, not silently
     dropped) instead of the in-memory `excluded` counter used in
     data_loader.py.
  4. FTS5 full-text search over the ingested corpus as the lexical
     layer's scale-up path (~Postgres tsvector / OpenSearch equivalent).

Run: python3 poc_ingestion.py
"""
import glob
import json
import os
import sqlite3
import time

DB_PATH = "poc_patents.db"
DATA_DIR = "/home/claude/data/data-2/patent_data_small"


def init_db(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS patents (
            doc_number TEXT PRIMARY KEY,
            title TEXT,
            abstract TEXT,
            classification TEXT,
            source_file TEXT,
            status TEXT DEFAULT 'pending',      -- pending | indexed | failed
            error TEXT,
            ingested_at REAL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS patents_fts USING fts5(
            doc_number UNINDEXED, title, abstract, claims
        );
        """
    )
    conn.commit()


def ingest_file(conn, filepath: str):
    """Idempotent per-file ingestion: upsert metadata row, then index
    into FTS. Records missing doc_number are dead-lettered (status=failed)
    instead of silently skipped."""
    with open(filepath) as f:
        try:
            records = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  [DEAD-LETTER] unparsable file {filepath}: {e}")
            return 0, 1

    ok, failed = 0, 0
    for rec in records:
        doc_number = rec.get("doc_number")
        if not doc_number:
            failed += 1
            conn.execute(
                "INSERT INTO patents (doc_number, status, error, source_file, ingested_at) "
                "VALUES (?, 'failed', ?, ?, ?)",
                (f"UNKNOWN-{failed}-{os.path.basename(filepath)}", "missing doc_number", filepath, time.time()),
            )
            continue

        title = rec.get("title", "") or ""
        abstract = rec.get("abstract", "") or ""
        classification = rec.get("classification", "") or ""
        claims_text = " ".join(rec.get("claims", []) or [])

        conn.execute(
            """
            INSERT INTO patents (doc_number, title, abstract, classification, source_file, status, ingested_at)
            VALUES (?, ?, ?, ?, ?, 'indexed', ?)
            ON CONFLICT(doc_number) DO UPDATE SET
                title=excluded.title, abstract=excluded.abstract,
                classification=excluded.classification, source_file=excluded.source_file,
                status='indexed', ingested_at=excluded.ingested_at
            """,
            (doc_number, title, abstract, classification, filepath, time.time()),
        )
        # keep FTS in sync (delete+insert since it's a contentless FTS table)
        conn.execute("DELETE FROM patents_fts WHERE doc_number = ?", (doc_number,))
        conn.execute(
            "INSERT INTO patents_fts (doc_number, title, abstract, claims) VALUES (?, ?, ?, ?)",
            (doc_number, title, abstract, claims_text),
        )
        ok += 1

    conn.commit()
    return ok, failed


def status_dashboard(conn):
    """Stand-in for the monitoring dashboard described in PART2_DESIGN.md
    section 4 -- in production this would be a Grafana panel fed by
    Postgres, here it's a print statement."""
    cur = conn.execute("SELECT status, COUNT(*) FROM patents GROUP BY status")
    rows = dict(cur.fetchall())
    total = sum(rows.values())
    print("\n=== Ingestion status dashboard ===")
    print(f"  total records:  {total}")
    for status, count in rows.items():
        pct = 100 * count / total if total else 0
        print(f"  {status:10s}: {count:5d}  ({pct:.1f}%)")


def search_fts(conn, query: str, classification_prefix: str | None = None, top_k=5):
    """Lexical search via FTS5 -- the scale-up path for BM25 from Part 1,
    filtered first via the indexed `classification` column exactly per
    the filter-first design principle in search_engine.py."""
    sql = """
        SELECT p.doc_number, p.title, p.classification, bm25(patents_fts) AS rank
        FROM patents_fts
        JOIN patents p ON p.doc_number = patents_fts.doc_number
        WHERE patents_fts MATCH ?
    """
    params = [query]
    if classification_prefix:
        sql += " AND p.classification LIKE ?"
        params.append(classification_prefix + "%")
    sql += " ORDER BY rank LIMIT ?"
    params.append(top_k)
    return conn.execute(sql, params).fetchall()


if __name__ == "__main__":
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)  # fresh run each time for the demo

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    files = sorted(glob.glob(os.path.join(DATA_DIR, "patents_ipa*.json")))
    print(f"Ingesting {len(files)} weekly filing files...")
    t0 = time.time()
    total_ok, total_failed = 0, 0
    for fp in files:
        ok, failed = ingest_file(conn, fp)
        total_ok += ok
        total_failed += failed
    print(f"Done in {(time.time() - t0)*1000:.0f}ms: {total_ok} indexed, {total_failed} dead-lettered")

    status_dashboard(conn)

    # re-running is idempotent -- ingest the same file again, count doesn't grow
    print("\nRe-ingesting first file to demonstrate idempotency...")
    ingest_file(conn, files[0])
    status_dashboard(conn)

    print("\n=== FTS5 hybrid search demo: 'brake disc', classification B60B ===")
    for row in search_fts(conn, "brake disc", classification_prefix="B60B"):
        print(f"  {row[0]} ({row[2]}) - {row[1]}")

    conn.close()
    print(f"\nSQLite DB written to: {os.path.abspath(DB_PATH)}")
