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


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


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


def chunk_repo(files: Mapping[str, str]) -> list[Chunk]:
    """Chunk every file of a snapshot ({path: source})."""
    chunks: list[Chunk] = []
    for path in sorted(files):
        chunks.extend(chunk_file(path, files[path]))
    return chunks
