"""HTML for code snippets in the web app: line numbers plus highlighted matched terms.

Kept apart from the Streamlit code so it can be tested without Streamlit.
"""

from __future__ import annotations

from typing import Iterable

from .explain import chunk_line_numbers, highlight_html
from .types import Chunk

_PRE = ("font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; "
        "line-height: 1.45; padding: 0.6rem 0.8rem; border-radius: 0.4rem; overflow-x: auto; "
        "background: rgba(127, 127, 127, 0.08); white-space: pre;")
_NUM = ("display: inline-block; min-width: 3.2em; margin-right: 1em; text-align: right; "
        "color: rgba(127, 127, 127, 0.9); user-select: none;")
_MARK = "background: rgba(255, 200, 0, 0.45); color: inherit; padding: 0 1px; border-radius: 2px;"


def snippet_html(chunk: Chunk, source: str | None, terms: Iterable[str], max_lines: int = 60) -> str:
    """A ``<pre>`` block for ``chunk``; line numbers come from ``source`` when it still matches."""
    terms = list(terms)
    lines = chunk.text.split("\n")
    nums = chunk_line_numbers(chunk, source) if source is not None else None
    rows: list[str] = []
    for i, line in enumerate(lines[:max_lines]):
        if nums and i and nums[i] != nums[i - 1] + 1:
            rows.append(f'<span style="{_NUM}">&#8942;</span>')
        num = nums[i] if nums else ""
        code = highlight_html(line, terms).replace("<mark>", f'<mark style="{_MARK}">')
        rows.append(f'<span style="{_NUM}">{num}</span>{code}')
    body = "\n".join(rows)
    html = f'<pre style="{_PRE}">{body}</pre>'
    if len(lines) > max_lines:
        html += f"<p><small>{len(lines) - max_lines} more lines not shown</small></p>"
    if source is not None and nums is None:
        html += "<p><small>The file changed since it was indexed; showing the indexed code.</small></p>"
    return html
