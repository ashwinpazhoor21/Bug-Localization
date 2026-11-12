"""Shared data types and the retriever interface used by every method."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Instance:
    """One bug report with its known fix (a SWE-bench row)."""

    instance_id: str
    repo: str  # "owner/name", e.g. "django/django"
    base_commit: str  # repo state before the fix
    problem_statement: str  # issue title + body
    patch: str  # gold fix as a unified diff (tests excluded)
    gold_files: tuple[str, ...]  # files the fix modified, repo-relative


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of code: a function, class header or module remainder."""

    file: str  # repo-relative path
    symbol: str  # e.g. "QuerySet.filter", "<module>"
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    content_hash: str  # hash of `text`, used as the embedding cache key


@dataclass(frozen=True)
class SearchResult:
    """One ranked file returned by a retriever."""

    file: str
    score: float
    best_symbol: str = ""
    best_lines: tuple[int, int] = (0, 0)


class Retriever(Protocol):
    """Every method (BM25, dense, hybrid) implements this interface."""

    name: str

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build the index for one repository snapshot."""
        ...

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        """Return the top-k files for a bug report, best first."""
        ...
