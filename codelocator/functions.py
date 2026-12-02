"""Function-level ranking and ground truth.

File ranking answers "which file?"; this ranks the functions themselves, the
level SweRank also reports. A function is a function or method chunk from
``chunker.py``, named ``file::symbol`` (``django/db/models/query.py::QuerySet.filter``).
Class headers and module-level code are not functions and are left out of
both the ranking and the ground truth.

Ground truth: the functions whose lines the fix changes. A removed or edited
line belongs to the function that contains it; an added line belongs to a
function only if the lines on both sides of it are inside that function, so
a new function added between two others does not make either of them gold.

Ranking: each retriever already scores every chunk, so a function's score is
its chunk's score. The hybrid fuses the components' function rankings with
the same reciprocal rank fusion it uses for files. Retrievers without chunk
scores (the report hints) are skipped at this level.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .hybrid import HybridRetriever, rrf
from .types import Chunk, Retriever, SearchResult

_DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")
_DEF_OR_CLASS = re.compile(r"^\s*(async\s+def|def|class)\s", re.MULTILINE)


@dataclass
class FileChange:
    """Old-file line numbers a patch touches in one file."""

    removed: set[int] = field(default_factory=set)  # lines deleted or edited
    inserted_after: set[int] = field(default_factory=set)  # new lines go after this old line


def changed_lines(patch: str, suffix: str = ".py") -> dict[str, FileChange]:
    """Per existing file, the old-file lines a unified diff removes or inserts after."""
    changes: dict[str, FileChange] = {}
    path: str | None = None
    current: FileChange | None = None
    old = 0
    in_hunk = False
    for line in patch.splitlines():
        m = _DIFF_HEADER.match(line)
        if m:
            path = m.group(1)
            current = changes.setdefault(path, FileChange()) if path.endswith(suffix) else None
            in_hunk = False
            continue
        if current is None:
            continue
        if not in_hunk and (line.startswith("new file mode") or line == "--- /dev/null"):
            changes.pop(path, None)  # created by the fix: not in the pre-fix snapshot
            current = None
            continue
        h = _HUNK.match(line)
        if h:
            old, in_hunk = int(h.group(1)), True
            continue
        if not in_hunk or line.startswith("\\"):
            continue
        if line.startswith("-"):
            current.removed.add(old)
            old += 1
        elif line.startswith("+"):
            current.inserted_after.add(old - 1)
        elif line.startswith(" ") or line == "":
            old += 1
        else:  # "diff", "index", "---", "+++" of the next file are handled above
            in_hunk = False
    return {p: c for p, c in changes.items() if c.removed or c.inserted_after}


def is_function(chunk: Chunk) -> bool:
    """True for function and method chunks (not class headers or module code)."""
    if chunk.symbol.startswith("<"):
        return False
    m = _DEF_OR_CLASS.search(chunk.text)  # the first def/class line, after any decorators
    return m is not None and m.group(1) != "class"


def function_key(file: str, symbol: str) -> str:
    return f"{file}::{symbol}"


def gold_functions(patch: str, chunks: Iterable[Chunk]) -> list[str]:
    """Keys of the functions a fix changes, in file and line order."""
    changes = changed_lines(patch)
    gold: list[str] = []
    for c in chunks:
        ch = changes.get(c.file)
        if ch is None or not is_function(c):
            continue
        inside = range(c.start_line, c.end_line + 1)
        hit = any(n in inside for n in ch.removed) or any(
            n in inside and n + 1 in inside for n in ch.inserted_after)
        key = function_key(c.file, c.symbol)
        if hit and key not in gold:
            gold.append(key)
    return gold


def rank_functions(chunks: Sequence[Chunk], scores: np.ndarray, k: int | None = None,
                   min_score: float | None = None) -> list[SearchResult]:
    """One result per function, best first; a repeated name keeps its best chunk.

    Chunks scoring ``<= min_score`` are dropped (``0.0`` for BM25: no shared term).
    Ties break by key so results are deterministic.
    """
    best: dict[str, tuple[float, Chunk]] = {}
    for c, s in zip(chunks, scores):
        s = float(s)
        if (min_score is not None and s <= min_score) or not is_function(c):
            continue
        key = function_key(c.file, c.symbol)
        if key not in best or s > best[key][0]:
            best[key] = (s, c)
    ranked = sorted(best.items(), key=lambda x: (-x[1][0], x[0]))
    results = [SearchResult(c.file, s, c.symbol, (c.start_line, c.end_line)) for _, (s, c) in ranked]
    return results if k is None else results[:k]


def search_functions(retriever: Retriever, query: str, k: int | None = 10) -> list[SearchResult]:
    """Top-``k`` functions for a bug report from an indexed retriever."""
    if isinstance(retriever, HybridRetriever):
        parts = [p for p in retriever.retrievers if hasattr(p, "chunk_scores")]
        if not parts:
            raise ValueError(f"{retriever.name} has no component that scores functions")
        weights = None
        if retriever.weights is not None:
            weights = [w for p, w in zip(retriever.retrievers, retriever.weights) if p in parts]
        lists = [search_functions(p, query, k=retriever.depth) for p in parts]
        fused = rrf([[function_key(r.file, r.best_symbol) for r in lst] for lst in lists],
                    retriever.k, weights)
        info = {function_key(r.file, r.best_symbol): r for lst in lists for r in lst}
        results = [SearchResult(info[key].file, s, info[key].best_symbol, info[key].best_lines)
                   for key, s in fused]
        return results if k is None else results[:k]
    if not hasattr(retriever, "chunk_scores"):
        raise ValueError(f"{retriever.name} does not score functions")
    min_score = 0.0 if retriever.name.startswith("bm25") else None
    return rank_functions(retriever.chunks, retriever.chunk_scores(query), k, min_score)
