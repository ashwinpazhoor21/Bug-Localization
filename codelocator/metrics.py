"""File-level localization metrics.

Acc@k follows SweRank: an issue counts as solved at k only if *all* of its
gold files are in the top k. MRR uses the rank of the first gold file. A gold
file that is missing from the ranking has rank infinity.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

KS = (1, 3, 5, 10)


def gold_ranks(ranked: Sequence[str], gold: Iterable[str]) -> list[float]:
    """1-based rank of each gold file in ``ranked`` (``math.inf`` if absent)."""
    pos = {f: i + 1 for i, f in enumerate(ranked)}
    return [float(pos.get(g, math.inf)) for g in gold]


def instance_metrics(ranked: Sequence[str], gold: Sequence[str], ks: Sequence[int] = KS) -> dict:
    ranks = sorted(gold_ranks(ranked, gold))
    if not ranks:
        raise ValueError("instance has no gold files")
    out = {f"acc@{k}": float(ranks[-1] <= k) for k in ks}
    out["rr"] = 0.0 if math.isinf(ranks[0]) else 1.0 / ranks[0]
    # Average precision: precision at each gold file's rank, averaged over all gold files.
    out["ap"] = sum((i + 1) / r for i, r in enumerate(ranks) if not math.isinf(r)) / len(ranks)
    out["first_rank"] = ranks[0]
    return out


def aggregate(rows: Sequence[dict], ks: Sequence[int] = KS) -> dict:
    """Mean of per-instance metrics; keys acc@k, mrr, map, n."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {f"acc@{k}": sum(r[f"acc@{k}"] for r in rows) / n for k in ks}
    out["mrr"] = sum(r["rr"] for r in rows) / n
    out["map"] = sum(r["ap"] for r in rows) / n
    out["n"] = n
    return out
