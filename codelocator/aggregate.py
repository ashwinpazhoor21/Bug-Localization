"""Turn chunk scores into a ranked list of files."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .types import Chunk, SearchResult


def rank_files(chunks: Sequence[Chunk], scores: np.ndarray, k: int | None = None,
               method: str = "max", min_score: float | None = None) -> list[SearchResult]:
    """Rank files by their chunk scores.

    ``method="max"``: file score = best chunk score (as in SweRank).
    ``method="sum3"``: file score = sum of the file's three best chunk scores.

    Files whose best chunk scores ``<= min_score`` are dropped (use ``0.0`` for
    BM25, where zero means no shared term). Ties break by path for determinism.
    ``k=None`` returns every file.
    """
    per_file: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(chunks):
        per_file[c.file].append(i)

    results: list[SearchResult] = []
    for file, idx in per_file.items():
        file_scores = scores[idx]
        best = int(np.argmax(file_scores))
        top = float(file_scores[best])
        if min_score is not None and top <= min_score:
            continue
        if method == "max":
            score = top
        elif method == "sum3":
            score = float(np.sort(file_scores)[-3:].sum())
        else:
            raise ValueError(f"unknown aggregation: {method}")
        c = chunks[idx[best]]
        results.append(SearchResult(file, score, c.symbol, (c.start_line, c.end_line)))

    results.sort(key=lambda r: (-r.score, r.file))
    return results if k is None else results[:k]
