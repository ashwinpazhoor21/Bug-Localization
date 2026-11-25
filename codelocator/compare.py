"""Compare the rankings of several methods for one bug report.

This is the project's research question made visible: the same report,
ranked by keyword, semantic and hybrid search, side by side. The web app
uses these tables in its compare view and in benchmark mode.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .types import SearchResult

Rankings = Mapping[str, Sequence[SearchResult]]  # method -> full ranking, best first


def side_by_side(rankings: Rankings, k: int) -> list[dict]:
    """One row per rank 1..k: ``{"rank": i, <method>: file or "", ...}``."""
    return [
        {"rank": i + 1, **{m: (r[i].file if i < len(r) else "") for m, r in rankings.items()}}
        for i in range(k)
    ]


def rank_of(ranking: Sequence[SearchResult], file: str) -> float:
    """1-based rank of ``file`` (``math.inf`` if the method did not rank it)."""
    for i, r in enumerate(ranking, 1):
        if r.file == file:
            return float(i)
    return math.inf


def file_ranks(rankings: Rankings, k: int, extra: Sequence[str] = ()) -> list[dict]:
    """Where each file ranks under every method.

    Rows cover every file in some method's top ``k`` plus ``extra`` (for
    example the gold files in benchmark mode), sorted by their best rank.
    Ranks are ints, or None when the method did not rank the file at all.
    """
    files = list(dict.fromkeys([*extra, *(r.file for rs in rankings.values() for r in rs[:k])]))
    rows = []
    for f in files:
        ranks = {m: rank_of(rs, f) for m, rs in rankings.items()}
        rows.append({"file": f, **{m: (None if math.isinf(x) else int(x)) for m, x in ranks.items()},
                     "_best": min(ranks.values(), default=math.inf)})
    rows.sort(key=lambda row: (row["_best"], row["file"]))
    for row in rows:
        del row["_best"]
    return rows
