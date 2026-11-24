"""Lexical overlap between a bug report and the files that were fixed.

The hypothesis is that semantic retrieval helps most when the report and the
code use different words. To test it, each issue gets an overlap score: the
fraction of the report's distinct terms (code-aware tokenizer, stopwords
removed, the same terms BM25 sees) that also occur in a gold file, counting
the file's path. With several gold files the highest value is used, since
finding any one of them is what MRR rewards.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from .tokenizer import tokenize


def term_overlap(report: str, source: str, path: str = "") -> float:
    """Share of the report's distinct terms that appear in ``source`` (or its path)."""
    report_terms = set(tokenize(report))
    if not report_terms:
        return 0.0
    code_terms = set(tokenize(source)) | set(tokenize(path))
    return len(report_terms & code_terms) / len(report_terms)


def gold_overlap(report: str, gold: Sequence[str], files: Mapping[str, str]) -> float:
    """Highest ``term_overlap`` between the report and any gold file in ``files``."""
    return max((term_overlap(report, files[g], g) for g in gold if g in files), default=0.0)


def overlap_bucket(value: float, edges: Sequence[float]) -> str:
    """Label for ``value`` given ascending bucket edges, e.g. ``(0.4, 0.6)`` -> low/mid/high."""
    names = ["low", "mid", "high"] if len(edges) == 2 else [f"q{i + 1}" for i in range(len(edges) + 1)]
    for name, edge in zip(names, edges):
        if value < edge:
            return name
    return names[len(edges)]
