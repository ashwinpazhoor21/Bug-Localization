"""Code-aware tokenizer shared by bug reports and source code.

``parseHttpDate``, ``parse_http_date`` and "parse the HTTP date" all yield
``parse``, ``http``, ``date``. Compound identifiers also keep their full
lowercased form (``parse_http_date``) so exact identifier matches score higher.
"""

from __future__ import annotations

import keyword
import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Split camelCase / PascalCase / acronyms: "HTTPResponseCode" -> HTTP, Response, Code
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+[0-9]*|[A-Z]+[0-9]*|[0-9]+")

STOPWORDS = frozenset(
    # Python keywords and ubiquitous names
    {k.lower() for k in keyword.kwlist}
    | {"self", "cls", "args", "kwargs", "none", "true", "false"}
    # Common English words in bug reports
    | set("""a an the and or but if then else of to in on at by for with from as is
    are was were be been being it its this that these those there here we you
    i he she they them our your their my me us do does did doing done have has
    had having can could would should will shall may might must not no so than
    too very just also only any some all each such into out up down over under
    about after before when where which who whom what why how get got use used
    using like one two way""".split())
)


def split_identifier(ident: str) -> list[str]:
    """Split one identifier on underscores and case changes, lowercased."""
    parts: list[str] = []
    for piece in ident.split("_"):
        parts.extend(p.lower() for p in _CAMEL.findall(piece))
    return parts


def tokenize(text: str, min_len: int = 2) -> list[str]:
    """Tokenize code or prose into lowercase terms (duplicates kept for term frequency)."""
    tokens: list[str] = []
    for ident in _IDENT.findall(text):
        parts = split_identifier(ident)
        tokens.extend(parts)
        full = ident.strip("_").lower()
        if len(parts) > 1 and full:
            tokens.append(full)
    return [t for t in tokens if len(t) >= min_len and t not in STOPWORDS and not t.isdigit()]
