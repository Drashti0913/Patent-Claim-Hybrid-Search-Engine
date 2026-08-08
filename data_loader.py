"""
data_loader.py
---------------
Loads patent application JSON files, normalizes them into a flat list of
patent records, and handles missing/malformed fields.

Design decision on missing fields (per task instructions, "document which
choice you make"):
  - A patent is EXCLUDED if it is missing `doc_number` (our primary key) or
    has neither `title` nor `abstract` (nothing meaningful to index/search).
  - All other missing fields (claims, detailed_description, classification,
    bibtex) are handled gracefully: they are defaulted to an empty
    string/list so downstream code never has to special-case None. This
    means a patent with, say, no claims text is still searchable by its
    title/abstract/description, it just won't surface in claims-only
    scoring.
  - Duplicate doc_numbers (a patent appearing in more than one weekly file,
    which happens with continuations/corrections) keep the LAST occurrence
    seen, on the assumption that later weekly files are more likely to be
    a superseding/corrected filing. This is logged so it's auditable.

In the small sample provided, no fields were actually missing -- this
module is written defensively for the "10 million patent" production
scenario described in Part 2, where messy/missing fields are a given.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Patent:
    doc_number: str
    title: str
    abstract: str
    claims: list[str] = field(default_factory=list)
    detailed_description: list[str] = field(default_factory=list)
    classification: str = ""
    bibtex: str = ""
    filename: str = ""
    source_file: str = ""  # which weekly json file this came from

    @property
    def claims_text(self) -> str:
        return " ".join(self.claims)

    @property
    def description_text(self) -> str:
        return " ".join(p for p in self.detailed_description if p)

    @property
    def full_text(self) -> str:
        """Concatenation used for lexical/semantic indexing."""
        return " ".join(
            [self.title, self.abstract, self.claims_text, self.description_text]
        )

    def to_dict(self) -> dict:
        return {
            "doc_number": self.doc_number,
            "title": self.title,
            "abstract": self.abstract,
            "classification": self.classification,
            "num_claims": len(self.claims),
        }


def _clean_str(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def _clean_list(v) -> list[str]:
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return []


def load_patents(data_dir: str, verbose: bool = True) -> list[Patent]:
    """Load every patents_ipa*.json file in `data_dir` into Patent objects.

    Returns a de-duplicated list (by doc_number), keeping the last-seen
    occurrence. Files are processed in sorted (chronological-ish) filename
    order so "last seen" == "most recent filing week".
    """
    files = sorted(glob.glob(os.path.join(data_dir, "patents_ipa*.json")))
    if not files:
        raise FileNotFoundError(f"No patents_ipa*.json files found under {data_dir}")

    by_doc_number: dict[str, Patent] = {}
    excluded = 0
    duplicates = 0

    for fp in files:
        with open(fp, "r", encoding="utf-8") as fh:
            try:
                records = json.load(fh)
            except json.JSONDecodeError as e:
                if verbose:
                    print(f"[warn] skipping unparsable file {fp}: {e}")
                continue

        for rec in records:
            doc_number = _clean_str(rec.get("doc_number"))
            title = _clean_str(rec.get("title"))
            abstract = _clean_str(rec.get("abstract"))

            if not doc_number or (not title and not abstract):
                excluded += 1
                continue

            if doc_number in by_doc_number:
                duplicates += 1

            by_doc_number[doc_number] = Patent(
                doc_number=doc_number,
                title=title,
                abstract=abstract,
                claims=_clean_list(rec.get("claims")),
                detailed_description=_clean_list(rec.get("detailed_description")),
                classification=_clean_str(rec.get("classification")),
                bibtex=_clean_str(rec.get("bibtex")),
                filename=_clean_str(rec.get("filename")),
                source_file=os.path.basename(fp),
            )

    patents = list(by_doc_number.values())
    if verbose:
        print(
            f"[data_loader] loaded {len(patents)} patents from {len(files)} files "
            f"(excluded {excluded} incomplete records, {duplicates} duplicate doc_numbers overwritten)"
        )
    return patents


if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data-2/patent_data_small"
    patents = load_patents(data_dir)
    print(f"Loaded {len(patents)} patents. Example record:")
    print(json.dumps(patents[0].to_dict(), indent=2))
