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


METHODS: dict[str, Callable[[], Retriever]] = {
    "bm25": _bm25,
    "bm25-sum3": _bm25_sum3,
}


def get_method(name: str) -> Retriever:
    try:
        return METHODS[name]()
    except KeyError:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(sorted(METHODS))}") from None
