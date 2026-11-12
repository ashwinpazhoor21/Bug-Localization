"""BM25 keyword retriever over code chunks."""

from __future__ import annotations

from typing import Sequence

import bm25s
import numpy as np

from .aggregate import rank_files
from .tokenizer import tokenize
from .types import Chunk, SearchResult


def chunk_terms(chunk: Chunk) -> list[str]:
    """Indexed terms for a chunk: file path and symbol name, then the code itself."""
    return tokenize(chunk.file) + tokenize(chunk.symbol) + tokenize(chunk.text)


class BM25Retriever:
    def __init__(self, k1: float = 1.2, b: float = 0.75, aggregation: str = "max"):
        self.name = "bm25" if aggregation == "max" else f"bm25-{aggregation}"
        self.k1, self.b, self.aggregation = k1, b, aggregation
        self.chunks: list[Chunk] = []
        self._bm25: bm25s.BM25 | None = None

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [chunk_terms(c) or ["<empty>"] for c in self.chunks]
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        self._bm25.index(corpus, show_progress=False)

    def chunk_scores(self, query: str) -> np.ndarray:
        assert self._bm25 is not None, "call index() first"
        terms = tokenize(query)
        if not terms:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self._bm25.get_scores(terms), dtype=np.float32)

    def search(self, query: str, k: int | None = 10) -> list[SearchResult]:
        return rank_files(self.chunks, self.chunk_scores(query), k,
                          method=self.aggregation, min_score=0.0)
