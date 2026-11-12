"""Explain a result: which query terms its best chunk shares, and where they are.

The terms come from the same tokenizer as BM25, so "matched" means the same
thing to the user as it does to the ranking. When a whole compound identifier
from the report matches (``parse_http_date``), it is shown instead of its
parts, which keeps the list short.
"""

from __future__ import annotations

import ast
import re
import warnings
from typing import Callable, Iterable, Iterator

from .bm25 import chunk_terms
from .tokenizer import tokenize
from .types import Chunk

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def matched_terms(query: str, chunk: Chunk) -> list[str]:
    """Query terms found in ``chunk``, in the order they first appear in the query."""
    terms = set(chunk_terms(chunk))
    out: list[str] = []
    for ident in _IDENT.findall(query):
        toks = tokenize(ident)
        if not toks:
            continue
        # tokenize() puts the full compound form last when an identifier has several parts.
        full = toks[-1] if len(toks) > 1 and ident.strip("_").lower() == toks[-1] else None
        picked = [full] if full in terms else [t for t in toks if t in terms and t != full]
        out.extend(t for t in picked if t not in out)
    return out


def _pieces(text: str, terms: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """Split ``text`` into (piece, is_match); a match is an identifier containing a term."""
    terms = set(terms)
    pos = 0
    for m in _IDENT.finditer(text):
        word = m.group()
        if terms & set(tokenize(word)):
            if m.start() > pos:
                yield text[pos:m.start()], False
            yield word, True
            pos = m.end()
    if pos < len(text):
        yield text[pos:], False


def highlight(text: str, terms: Iterable[str], mark: Callable[[str], str]) -> str:
    """``text`` with every matching identifier passed through ``mark``."""
    return "".join(mark(p) if hit else p for p, hit in _pieces(text, terms))


def highlight_html(text: str, terms: Iterable[str]) -> str:
    """HTML-escaped ``text`` with matching identifiers in ``<mark>`` tags."""
    import html

    return "".join(f"<mark>{html.escape(p)}</mark>" if hit else html.escape(p)
                   for p, hit in _pieces(text, terms))


# --------------------------------------------------------------------------- #
# Line numbers
# --------------------------------------------------------------------------- #
def _container_rest(source: str, symbol: str) -> list[list[int]]:
    """Candidate line lists for a class-header or ``<module>`` chunk.

    Mirrors the chunker: a container's own lines are its span minus the lines
    of the functions and classes directly inside it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return []
    n_lines = len(source.splitlines())

    def rest(body: list[ast.stmt], span: range) -> list[int]:
        claimed: set[int] = set()
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                claimed.update(range(start, (node.end_lineno or node.lineno) + 1))
        return [n for n in span if n not in claimed]

    if symbol == "<module>":
        return [rest(tree.body, range(1, n_lines + 1))]
    containers: list[tuple[list[ast.stmt], range]] = [(tree.body, range(1, n_lines + 1))]
    for name in symbol.split("."):
        containers = [
            (node.body, range(min([node.lineno] + [d.lineno for d in node.decorator_list]),
                              (node.end_lineno or node.lineno) + 1))
            for body, _ in containers for node in body
            if isinstance(node, ast.ClassDef) and node.name == name
        ]
    return [rest(body, span) for body, span in containers]


def chunk_line_numbers(chunk: Chunk, source: str) -> list[int] | None:
    """1-based line number of each line of ``chunk.text`` in ``source``.

    Function chunks are contiguous, but class headers and ``<module>`` chunks
    skip the methods inside them. Returns None if ``source`` no longer
    contains the chunk (the file changed after indexing).
    """
    lines = source.splitlines()

    def check(nums: list[int]) -> list[int] | None:
        nums = [n for n in nums if chunk.start_line <= n <= chunk.end_line and n <= len(lines)]
        while nums and lines[nums[0] - 1] == "":
            nums.pop(0)
        while nums and lines[nums[-1] - 1] == "":
            nums.pop()
        return nums if nums and "\n".join(lines[n - 1] for n in nums) == chunk.text else None

    found = check(list(range(chunk.start_line, chunk.end_line + 1)))
    if found or chunk.symbol == "<file>":
        return found
    # Only containers are non-contiguous; parsing is the slow path, so it comes second.
    for nums in _container_rest(source, chunk.symbol):
        if found := check(nums):
            return found
    return None
