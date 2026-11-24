"""Registry of retrieval methods by name.

The evaluation runner, CLI and web app all build retrievers through
``get_method(name)``, so a new method only needs to be added here.
"""

from __future__ import annotations

from typing import Callable

from .types import Retriever


def _bm25() -> Retriever:
    from .bm25 import BM25Retriever
    return BM25Retriever()


def _bm25_sum3() -> Retriever:
    from .bm25 import BM25Retriever
    return BM25Retriever(aggregation="sum3")


def _dense_minilm() -> Retriever:
    from .dense import MINILM, DenseRetriever
    return DenseRetriever(MINILM, "dense-minilm")


def _dense_coderank(aggregation: str = "max") -> Retriever:
    from .dense import CODERANK, DenseRetriever
    name = "dense-coderank" if aggregation == "max" else f"dense-coderank-{aggregation}"
    return DenseRetriever(CODERANK, name, aggregation=aggregation)


def _hybrid(dense: str = "coderank", hints: bool = False, name: str = "hybrid",
            depth: int | None = None) -> Retriever:
    """BM25 fused with one dense model (and optionally report hints) by reciprocal rank fusion.

    ``depth`` cuts each component ranking before fusion (None: every file).
    """
    from . import dense as d
    from .bm25 import BM25Retriever
    from .hybrid import HybridRetriever
    from .query import HintRetriever

    config = d.CODERANK if dense == "coderank" else d.MINILM
    parts: list[Retriever] = [BM25Retriever(), d.DenseRetriever(config, f"dense-{dense}")]
    if hints:
        parts.append(HintRetriever())
    return HybridRetriever(parts, name, depth=depth)


def _hints() -> Retriever:
    from .query import HintRetriever
    return HintRetriever()


METHODS: dict[str, Callable[[], Retriever]] = {
    "bm25": _bm25,
    "bm25-sum3": _bm25_sum3,
    "dense-minilm": _dense_minilm,
    "dense-coderank": _dense_coderank,
    "dense-coderank-sum3": lambda: _dense_coderank("sum3"),
    "hybrid": _hybrid,
    "hybrid-minilm": lambda: _hybrid("minilm", name="hybrid-minilm"),
    "hybrid-hints": lambda: _hybrid(hints=True, name="hybrid-hints"),
    # Added after the main runs: hint files deep in the BM25 and dense lists
    # still collected two small RRF terms there, which pushed them past the gold file.
    "hybrid-hints-depth50": lambda: _hybrid(hints=True, name="hybrid-hints-depth50", depth=50),
    "hints": _hints,
}


def get_method(name: str) -> Retriever:
    try:
        return METHODS[name]()
    except KeyError:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(sorted(METHODS))}") from None
