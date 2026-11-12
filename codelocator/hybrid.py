"""Hybrid retrieval: reciprocal rank fusion of several file rankings.

BM25 scores are unbounded term-weight sums and dense scores are cosine
similarities, so adding or averaging them would need per-query calibration.
Reciprocal rank fusion (Cormack et al., 2009) uses only ranks: a file's fused
score is ``sum_i w_i / (k + rank_i)`` over the rankings it appears in, with
``k = 60`` as in the original paper. A file near the top of either list rises;
a file that both lists rank well rises most.

``HybridRetriever`` wraps any retrievers that follow the ``Retriever``
interface. The snapshot is read and chunked once (by the caller) and the same
chunk list is handed to every component, so a dense component gets its
vectors from the embedding cache and BM25 builds its index as usual.
"""

from __future__ import annotations

from typing import Sequence

from .types import Chunk, Retriever, SearchResult

RRF_K = 60


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K,
        weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Fuse ranked lists of file names; returns ``(file, score)`` best first.

    Ranks are 1-based. Ties break by file name so results are deterministic.
    """
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("need one weight per ranking")
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, f in enumerate(ranking, 1):
            scores[f] = scores.get(f, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    def __init__(self, retrievers: Sequence[Retriever], name: str, k: int = RRF_K,
                 weights: Sequence[float] | None = None, depth: int | None = None):
        """``depth`` limits how many files of each component ranking are fused (None: all)."""
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError("need one weight per retriever")
        self.retrievers = list(retrievers)
        self.name, self.k, self.weights, self.depth = name, k, weights, depth

    @property
    def stats(self):
        """Embedding cache stats of the first dense component, if any (see evaluate.py)."""
        return next((r.stats for r in self.retrievers if hasattr(r, "stats")), None)

    def index(self, chunks: Sequence[Chunk]) -> None:
        for r in self.retrievers:
            r.index(chunks)

    def component_results(self, query: str) -> list[list[SearchResult]]:
        return [r.search(query, k=self.depth) for r in self.retrievers]

    def search(self, query: str, k: int | None = 10) -> list[SearchResult]:
        parts = self.component_results(query)
        fused = rrf([[x.file for x in p] for p in parts], self.k, self.weights)
        # Report the symbol from the component that ranks the file highest.
        best: dict[str, tuple[int, SearchResult]] = {}
        for p in parts:
            for rank, x in enumerate(p):
                if x.best_symbol and (x.file not in best or rank < best[x.file][0]):
                    best[x.file] = (rank, x)
        results = []
        for f, s in fused:
            src = best.get(f, (0, SearchResult(f, 0.0)))[1]
            results.append(SearchResult(f, s, src.best_symbol, src.best_lines))
        return results if k is None else results[:k]
