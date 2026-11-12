"""Split Python source files into retrievable chunks.

Each function or method becomes one chunk. A class contributes its own
"header" chunk made of the lines its methods do not cover (signature,
docstring, class attributes); a module likewise contributes one ``<module>``
chunk for imports, constants and other top-level code. Nested functions stay
inside their enclosing function. Files that fail to parse become a single
``<file>`` chunk, so nothing is silently dropped.
"""

from __future__ import annotations

import ast
import hashlib
import warnings
from typing import Iterable, Mapping

from .types import Chunk

_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_TEST_DIRS = {"tests", "testing"}
_VENDOR_DIRS = {"_vendor", "vendor", "vendored", "extern", "externals", "third_party"}


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def is_skipped_path(path: str, exclude_tests: bool = True) -> bool:
    """True for vendored code and (by default) test files, which are not indexed.

    ``test`` as a directory name is kept on purpose: ``django/test/`` is library code.
    """
    parts = path.split("/")
    dirs, name = parts[:-1], parts[-1]
    if any(d in _VENDOR_DIRS for d in dirs):
        return True
    if exclude_tests and (
        any(d in _TEST_DIRS for d in dirs)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    ):
        return True
    return False


def _start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno] + [d.lineno for d in decorators])


def _make_chunk(path: str, symbol: str, lines: list[str], line_nos: list[int]) -> Chunk | None:
    text = "\n".join(lines[n - 1] for n in line_nos).strip("\n")
    if not text.strip():
        return None
    return Chunk(path, symbol, line_nos[0], line_nos[-1], text, content_hash(text))


def _container_chunks(path: str, lines: list[str], body: Iterable[ast.stmt],
                      span: range, prefix: str, own_symbol: str) -> list[Chunk]:
    """Chunks for a module or class body: one per child def/class plus the remainder."""
    chunks: list[Chunk] = []
    claimed: set[int] = set()
    for node in body:
        if isinstance(node, _FUNCS):
            start, end = _start_line(node), node.end_lineno or node.lineno
            name = f"{prefix}{node.name}"
            c = _make_chunk(path, name, lines, list(range(start, end + 1)))
            if c:
                chunks.append(c)
            claimed.update(range(start, end + 1))
        elif isinstance(node, ast.ClassDef):
            start, end = _start_line(node), node.end_lineno or node.lineno
            name = f"{prefix}{node.name}"
            chunks.extend(_container_chunks(
                path, lines, node.body, range(start, end + 1), name + ".", name))
            claimed.update(range(start, end + 1))
    rest = [n for n in span if n not in claimed]
    if rest:
        c = _make_chunk(path, own_symbol, lines, rest)
        if c:
            chunks.insert(0, c)
    return chunks


def chunk_file(path: str, source: str) -> list[Chunk]:
    """Split one file's source into chunks (see module docstring)."""
    if not source.strip():
        return []
    lines = source.splitlines()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SyntaxWarning for odd escapes in old code
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        c = _make_chunk(path, "<file>", lines, list(range(1, len(lines) + 1)))
        return [c] if c else []
    return _container_chunks(path, lines, tree.body, range(1, len(lines) + 1), "", "<module>")


def chunk_repo(files: Mapping[str, str], exclude_tests: bool = True) -> list[Chunk]:
    """Chunk every file of a snapshot ({path: source}), skipping tests and vendored code."""
    chunks: list[Chunk] = []
    for path in sorted(files):
        if not is_skipped_path(path, exclude_tests):
            chunks.extend(chunk_file(path, files[path]))
    return chunks
