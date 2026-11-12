"""Embedding (dense) retriever over code chunks.

Every chunk and the bug report are embedded with the same model, vectors are
L2-normalized, and a chunk's score is the cosine similarity with the report
(one matrix-vector product in NumPy). Files are then ranked by their best
chunk, exactly as for BM25 (``aggregate.rank_files``).

**What gets embedded.** The file path on its own line, then the chunk text.
The path tells the model where the code lives (``django/db/models/query.py``),
which a function body often does not say. See ``doc_text``.

**Truncation rule.** Head truncation: the model tokenizer keeps the first
``max_tokens`` tokens of each document and drops the rest. A chunk starts at
its decorators and signature, followed by its docstring, so those are always
kept and only the tail of long bodies is lost. Before tokenizing, text is cut
to ``max_tokens * CHARS_PER_TOKEN`` characters, which is far more than fits,
so the cap only saves tokenizer time on 50K-character data tables. With the
settings below about 0.6% of chunks are truncated for CodeRankEmbed (1024
tokens) and about 11% for MiniLM (256 tokens, the length it was trained on).

``sentence_transformers`` (and torch) are imported only when a real model is
first used, so the rest of the package and the tests run without them.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .aggregate import rank_files
from .cache import CACHE_DIR, EmbeddingCache, namespace, text_key
from .types import Chunk, SearchResult

CHARS_PER_TOKEN = 10  # generous: code with deep indentation runs ~4-6 characters per token
DOC_FORMAT = "path+code/v1"  # bump when doc_text changes so old cache entries are not reused


@dataclass(frozen=True)
class ModelConfig:
    """Everything model-specific: name, context length, prefixes, batch size."""

    model_name: str
    max_tokens: int
    batch_size: int = 32
    query_prefix: str = ""
    doc_prefix: str = ""
    trust_remote_code: bool = False

    def cache_settings(self) -> dict[str, object]:
        """Settings that change document vectors (the query prefix does not)."""
        return {"max_tokens": self.max_tokens, "doc_prefix": self.doc_prefix, "format": DOC_FORMAT}


def doc_text(chunk: Chunk, config: ModelConfig) -> str:
    """The text embedded for one chunk: optional prefix, file path, then the code."""
    text = f"{config.doc_prefix}{chunk.file}\n{chunk.text}"
    return text[: config.max_tokens * CHARS_PER_TOKEN]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class Encoder(Protocol):
    """Turns texts into vectors (one row per text). Normalization is done by the caller."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def default_device() -> str:
    """``CODELOCATOR_DEVICE`` if set, else Apple MPS, CUDA or CPU, whichever is available."""
    if os.environ.get("CODELOCATOR_DEVICE"):
        return os.environ["CODELOCATOR_DEVICE"]
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEncoder:
    """A sentence-transformers model, loaded on first use."""

    def __init__(self, config: ModelConfig, device: str | None = None):
        self.config = config
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self.device = self.device or default_device()
            self._model = SentenceTransformer(self.config.model_name, device=self.device,
                                              trust_remote_code=self.config.trust_remote_code)
            self._model.max_seq_length = self.config.max_tokens
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.config.batch_size,
                                 convert_to_numpy=True, show_progress_bar=False)


@dataclass
class IndexStats:
    """How many chunk vectors the last ``index()`` call computed versus reused."""

    embedded: int = 0
    cached: int = 0
    seconds_embedding: float = 0.0


class DenseRetriever:
    def __init__(self, config: ModelConfig, name: str, encoder: Encoder | None = None,
                 cache: EmbeddingCache | None = None, use_cache: bool = True,
                 aggregation: str = "max"):
        self.config, self.name, self.aggregation = config, name, aggregation
        self.encoder = encoder or SentenceTransformerEncoder(config)
        self._cache = cache
        self._use_cache = use_cache
        self.chunks: list[Chunk] = []
        self._emb = np.zeros((0, 0), dtype=np.float32)
        self.stats = IndexStats()

    @property
    def cache(self) -> EmbeddingCache | None:
        if self._cache is None and self._use_cache:
            ns = namespace(self.config.model_name, **self.config.cache_settings())
            self._cache = EmbeddingCache(CACHE_DIR / ns)
        return self._cache

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        return l2_normalize(self.encoder.encode(texts))

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        texts = [doc_text(c, self.config) for c in self.chunks]
        keys = [text_key(t) for t in texts]
        cache = self.cache
        if cache is not None and len(cache):
            vecs, missing = cache.get(keys)
        else:
            vecs, missing = None, list(range(len(keys)))

        # Identical texts inside one snapshot are embedded once.
        todo: dict[str, int] = {}
        for i in missing:
            todo.setdefault(keys[i], i)
        t0 = time.perf_counter()
        new = self._embed([texts[i] for i in todo.values()]) if todo else None
        elapsed = time.perf_counter() - t0

        if new is not None:
            if vecs is None:
                vecs = np.zeros((len(keys), new.shape[1]), dtype=np.float32)
            row = {k: j for j, k in enumerate(todo)}
            vecs[missing] = new[[row[keys[i]] for i in missing]]
            if cache is not None:
                cache.put(list(todo), new)
        self._emb = l2_normalize(vecs) if vecs is not None else np.zeros((0, 0), np.float32)
        self.stats = IndexStats(embedded=len(todo), cached=len(keys) - len(missing),
                                seconds_embedding=round(elapsed, 3))

    def chunk_scores(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        q = self._embed([self.config.query_prefix + query])[0]
        return self._emb @ q

    def search(self, query: str, k: int | None = 10) -> list[SearchResult]:
        return rank_files(self.chunks, self.chunk_scores(query), k, method=self.aggregation)
