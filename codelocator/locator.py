"""Search a local repository: the engine behind the CLI, the web app and the Python API.

    from codelocator import Locator
    loc = Locator("~/code/django")       # loads the saved index, or builds one
    for r in loc.search("timezone-aware datetime raises TypeError", k=5):
        print(r.file, r.best_symbol, r.score)

Retrievers come from the method registry (``methods.get_method``), so any
method added there works here without changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from .cache import use_cache_dir
from .files import INDEX_DIR_NAME
from .index import MANIFEST, Progress, RepoIndex, UpdateStats
from .methods import METHODS, get_method
from .types import Chunk, Retriever, SearchResult

# Short names from the product docs, used only if the full name is registered.
ALIASES = {"dense": "dense-coderank", "keyword": "bm25", "semantic": "dense-coderank"}


# The methods shown to users side by side; the rest of the registry are research variants.
MAIN_METHODS = ("hybrid", "dense-coderank", "bm25")


def default_method() -> str:
    """``$CODELOCATOR_METHOD`` if set (e.g. ``bm25`` on a machine without a GPU), else hybrid."""
    env = os.environ.get("CODELOCATOR_METHOD")
    if env:
        return resolve_method(env)
    return "hybrid" if "hybrid" in METHODS else "bm25"


def main_methods() -> list[str]:
    """``MAIN_METHODS`` that are registered, default first."""
    names = [m for m in MAIN_METHODS if m in METHODS]
    first = default_method()
    return [first] + [m for m in names if m != first]


def uses_embeddings(method: str) -> bool:
    return method.startswith(("dense", "hybrid"))


def resolve_method(name: str | None) -> str:
    """Registry name for ``name`` (None means the default method)."""
    if name is None:
        return default_method()
    if name in METHODS:
        return name
    if ALIASES.get(name) in METHODS:
        return ALIASES[name]
    raise ValueError(f"unknown method {name!r}; choose from {', '.join(sorted(METHODS))}")


def find_root(start: str | Path = ".") -> Path:
    """The nearest folder at or above ``start`` that has an index, else ``start``."""
    start = Path(start).expanduser().resolve()
    for folder in (start, *start.parents):
        if (folder / INDEX_DIR_NAME / MANIFEST).is_file():
            return folder
    return start


class Locator:
    """Ranked files for a bug report, over the saved index of one repository."""

    def __init__(self, path: str | Path = ".", method: str | None = None,
                 include_tests: bool = False, progress: Progress | None = None):
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"not a folder: {self.root}")
        self.method = resolve_method(method)
        self.include_tests = include_tests
        self.built_stats: UpdateStats | None = None  # set when no saved index existed
        if RepoIndex.exists(self.root):
            self.index = RepoIndex.load(self.root)
            if not self.index.files:  # saved by an incompatible version
                self.built_stats = self.update(progress=progress)
        else:
            self.index, self.built_stats = RepoIndex.open(
                self.root, include_tests=include_tests, progress=progress)
        self._retrievers: dict[tuple[str, bool], Retriever] = {}

    # ------------------------------------------------------------------ #
    @property
    def chunks(self) -> list[Chunk]:
        return self.index.chunks_for(self.include_tests)

    @property
    def missing_tests(self) -> bool:
        """True if tests were asked for but the index was built without them."""
        return self.include_tests and not self.index.include_tests

    def stale_files(self) -> list[str]:
        return self.index.stale_files()

    def update(self, include_tests: bool | None = None,
               progress: Progress | None = None) -> UpdateStats:
        """Bring the saved index up to date (only changed files are re-chunked)."""
        stats = self.index.update(include_tests=include_tests, progress=progress)
        self.index.save()
        self._retrievers = {}
        return stats

    # ------------------------------------------------------------------ #
    def retriever(self, method: str | None = None) -> Retriever:
        """The retriever for ``method``, indexed over this repo (built once, then reused)."""
        name = resolve_method(method) if method else self.method
        key = (name, self.include_tests)
        if key not in self._retrievers:
            # Vectors live next to the index, so each repo carries its own cache.
            with use_cache_dir(self.root / INDEX_DIR_NAME / "embeddings"):
                r = get_method(name)
                r.index(self.chunks)
            self._retrievers[key] = r
        return self._retrievers[key]

    def search(self, text: str, k: int | None = 10, method: str | None = None) -> list[SearchResult]:
        """Top-``k`` files for a bug report, best first (``k=None``: every file)."""
        if not self.chunks:
            return []
        return self.retriever(method).search(text, k=k)

    def search_functions(self, text: str, k: int | None = 10,
                         method: str | None = None) -> list[SearchResult]:
        """Top-``k`` functions for a bug report: one result per function or method.

        Raises ``ValueError`` for methods that can't score functions (``hints``).
        """
        if not self.chunks:
            return []
        from .functions import search_functions
        return search_functions(self.retriever(method), text, k=k)

    def best_chunk(self, result: SearchResult) -> Chunk | None:
        """The chunk a result's score came from (its "best match")."""
        for c in self.index.file_chunks(result.file):
            if c.symbol == result.best_symbol and (c.start_line, c.end_line) == tuple(result.best_lines):
                return c
        return None
