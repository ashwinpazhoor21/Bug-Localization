"""Pull location hints out of a bug report and turn them into a file ranking.

Bug reports often say where to look: a traceback lists the files and
functions that ran, a sentence mentions ``django/db/models/query.py`` or
``sklearn.utils.validation``, and backticks or code blocks name the classes
and functions involved. ``extract_hints`` finds these with regular
expressions, ``HintRetriever`` resolves them against the files and symbols of
one snapshot, and ``HybridRetriever`` (``hybrid.py``) fuses the resulting
ranking with BM25 and dense rankings. That fusion is the boost: a file named
by the report gets one extra reciprocal-rank term on top of its BM25 and
dense terms.

Hints resolve to repository files by path suffix, so absolute paths from a
user's machine (``/usr/lib/python3.8/site-packages/django/db/models/query.py``)
still match ``django/db/models/query.py``.

The same resolution gives two per-issue tags used in the analysis:
``has_traceback`` and ``names_gold_file`` (the report names a gold file by
path or module, so localization is mostly lookup).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .types import Chunk, SearchResult

# File "/path/to/x.py", line 12, in func
_FRAME = re.compile(r'File "([^"\n]+\.py)", line (\d+)(?:, in ([\w<>.]+))?')
# IPython / pytest style: path/to/x.py in func(...)   or   path/to/x.py:12: in func
_IPY_FRAME = re.compile(r"([\w./\\~-]+\.py)(?::\d+:?)? in ([\w<>]+)")
_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|^\s*File \"[^\"]+\", line \d+", re.M)
_PATH = re.compile(r"(?<![\w.])((?:[\w.~-]+[/\\])*[\w-]+\.py)\b")
_MODULE = re.compile(r"(?<![\w./])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)")
_BACKTICK = re.compile(r"(?<!`)`([^`\n]{1,200})`(?!`)")
_CODE_BLOCK = re.compile(r"```.*?(?:```|\Z)", re.S)
_IDENT = re.compile(r"[A-Za-z_]\w*")

# Hint weights: an explicit path beats an identifier that several files define.
W_PATH = 1.0
W_FRAME = 1.0
W_LAST_FRAME = 0.5  # extra for the deepest repository frame of a traceback
W_MODULE = 0.5
W_IDENT = 1.0  # split across the files that define the identifier
W_CODE_IDENT = 0.5  # identifiers seen only inside code blocks
MAX_DEFINING_FILES = 5  # identifiers defined in more files than this are ignored


@dataclass
class Hints:
    """What a report mentions, before matching against any repository."""

    paths: list[str] = field(default_factory=list)  # in order of appearance
    frames: list[tuple[str, str]] = field(default_factory=list)  # (path, function), outermost first
    modules: list[str] = field(default_factory=list)  # dotted names, e.g. "django.db.models"
    identifiers: list[str] = field(default_factory=list)  # from backticks
    code_identifiers: list[str] = field(default_factory=list)  # from code blocks only
    has_traceback: bool = False


def _norm_path(p: str) -> str:
    p = p.replace("\\", "/").strip()
    while p.startswith(("./", "/", "~/")):
        p = p[1:] if p.startswith("/") else p[2:]
    return p


def _dedupe(xs: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(xs))


def extract_hints(report: str) -> Hints:
    """Find file paths, traceback frames, module names and code identifiers in a report."""
    frames = sorted([(m.start(), _norm_path(m.group(1)), m.group(3) or "") for m in _FRAME.finditer(report)]
                    + [(m.start(), _norm_path(m.group(1)), m.group(2)) for m in _IPY_FRAME.finditer(report)])
    # Paths mentioned outside traceback frames (frames are scored separately).
    prose = _IPY_FRAME.sub(" ", _FRAME.sub(" ", report))
    paths = _dedupe(_norm_path(m.group(1)) for m in _PATH.finditer(prose))
    modules = _dedupe(m.group(1).rstrip(".") for m in _MODULE.finditer(report)
                      if not m.group(1).endswith(".py"))

    blocks = _CODE_BLOCK.findall(report)
    ticked = [t for m in _BACKTICK.finditer(_CODE_BLOCK.sub(" ", report)) for t in _IDENT.findall(m.group(1))]
    in_code = [t for b in blocks for t in _IDENT.findall(b)]
    identifiers = _dedupe(t for t in ticked if len(t) > 2)
    seen = set(identifiers)
    code_identifiers = _dedupe(t for t in in_code if len(t) > 2 and t not in seen)

    return Hints(paths=paths, frames=[(p, fn) for _, p, fn in frames], modules=modules, identifiers=identifiers,
                 code_identifiers=code_identifiers,
                 has_traceback=bool(_TRACEBACK.search(report)))


class PathResolver:
    """Match mentioned paths and module names to the files of one snapshot."""

    def __init__(self, files: Iterable[str]):
        self.files = set(files)
        self._by_suffix: dict[str, list[str]] = defaultdict(list)
        for f in self.files:
            parts = f.split("/")
            for i in range(len(parts)):
                self._by_suffix["/".join(parts[i:])].append(f)

    def path(self, mention: str, allow_ambiguous_basename: bool = False) -> list[str]:
        """Files the mentioned path refers to: the longest suffix of the mention that exists.

        A bare file name (``query.py``) only counts if exactly one file has it,
        unless ``allow_ambiguous_basename`` is set.
        """
        parts = _norm_path(mention).split("/")
        for i in range(len(parts)):
            hits = self._by_suffix.get("/".join(parts[i:]))
            if hits:
                if i == len(parts) - 1 and len(hits) > 1 and not allow_ambiguous_basename:
                    return []
                return hits
        return []

    def module(self, dotted: str) -> list[str]:
        """File for the longest prefix of a dotted name that is a module or package.

        ``django.db.models.query.QuerySet`` resolves to
        ``django/db/models/query.py``, and ``_pytest.python`` to
        ``src/_pytest/python.py``. At least two parts must match and the
        match must be unique, so ``self.assertEqual`` or ``np.array`` match
        nothing and ``sympy.Symbol`` does not point at ``sympy/__init__.py``.
        """
        parts = dotted.split(".")
        for n in range(len(parts), 1, -1):
            base = "/".join(parts[:n])
            for cand in (base + ".py", base + "/__init__.py"):
                hits = self._by_suffix.get(cand, [])
                if len(hits) == 1:
                    return hits
        return []


def named_files(hints: Hints, resolver: PathResolver) -> set[str]:
    """Files the report names explicitly: by path, traceback frame or module."""
    out: set[str] = set()
    for p in hints.paths + [p for p, _ in hints.frames]:
        out.update(resolver.path(p))
    for m in hints.modules:
        out.update(resolver.module(m))
    return out


def hint_scores(hints: Hints, resolver: PathResolver,
                definitions: dict[str, set[str]] | None = None) -> dict[str, float]:
    """Score files by the hints that point at them (higher = more strongly named)."""
    scores: dict[str, float] = defaultdict(float)
    for p in hints.paths:
        for f in resolver.path(p):
            scores[f] += W_PATH
    repo_frames = [f for p, _ in hints.frames for f in resolver.path(p)[:1]]
    for f in set(repo_frames):
        scores[f] += W_FRAME
    if repo_frames:
        scores[repo_frames[-1]] += W_LAST_FRAME
    for m in hints.modules:
        for f in resolver.module(m):
            scores[f] += W_MODULE
    if definitions:
        for idents, weight in ((hints.identifiers, W_IDENT), (hints.code_identifiers, W_CODE_IDENT)):
            for name in idents:
                where = definitions.get(name, ())
                if 0 < len(where) <= MAX_DEFINING_FILES:
                    for f in where:
                        scores[f] += weight / len(where)
    return dict(scores)


def symbol_definitions(chunks: Sequence[Chunk]) -> dict[str, set[str]]:
    """Map each defined function/class name (last part of the symbol) to its files."""
    defs: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        if c.symbol.startswith("<"):
            continue
        for part in c.symbol.split("."):  # "QuerySet.filter" defines QuerySet and filter
            defs[part].add(c.file)
    return defs


def issue_tags(report: str, files: Iterable[str], gold: Iterable[str]) -> dict[str, bool]:
    """``has_traceback`` and ``names_gold_file`` for one issue."""
    hints = extract_hints(report)
    named = named_files(hints, PathResolver(files))
    return {"has_traceback": hints.has_traceback, "names_gold_file": bool(named & set(gold))}


class HintRetriever:
    """Ranks only the files the report points at; meant to be fused with other retrievers."""

    def __init__(self, use_identifiers: bool = True):
        self.name = "hints"
        self.use_identifiers = use_identifiers
        self.chunks: list[Chunk] = []
        self._resolver = PathResolver([])
        self._defs: dict[str, set[str]] = {}

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._resolver = PathResolver(c.file for c in self.chunks)
        self._defs = symbol_definitions(self.chunks) if self.use_identifiers else {}

    def search(self, query: str, k: int | None = 10) -> list[SearchResult]:
        scores = hint_scores(extract_hints(query), self._resolver, self._defs)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        results = [SearchResult(f, s) for f, s in ranked if s > 0]
        return results if k is None else results[:k]
