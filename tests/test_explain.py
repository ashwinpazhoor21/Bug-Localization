from pathlib import Path

from codelocator.chunker import chunk_file
from codelocator.explain import chunk_line_numbers, highlight, highlight_html, matched_terms
from codelocator.types import Chunk

SOURCE = '''\
"""Module doc."""
import re

LIMIT = 3


@register
class Parser:
    """Parse HTTP dates."""
    pattern = re.compile("x")

    def parse_http_date(self, value):
        return value

    timeout = 5

    def close(self):
        pass


def helper():
    return LIMIT
'''


def _chunk(symbol: str) -> Chunk:
    return next(c for c in chunk_file("pkg/parser.py", SOURCE) if c.symbol == symbol)


def test_matched_terms_prefers_whole_identifiers():
    c = _chunk("Parser.parse_http_date")
    assert matched_terms("parse_http_date fails on HTTP dates", c) == ["parse_http_date", "http"]


def test_matched_terms_split_words_and_path():
    c = _chunk("Parser.parse_http_date")
    # "parser" only appears in the file path and symbol, which BM25 also indexes.
    assert matched_terms("The parser cannot parse an http value", c) == ["parser", "parse", "http", "value"]
    assert matched_terms("completely unrelated words", c) == []


def test_highlight():
    out = highlight("def parse_http_date(value):", ["http"], lambda w: f"[{w}]")
    assert out == "def [parse_http_date](value):"
    assert highlight_html("a < parse_http_date", {"parse"}) == "a &lt; <mark>parse_http_date</mark>"


def test_line_numbers_for_functions_and_containers():
    lines = SOURCE.splitlines()
    for c in chunk_file("pkg/parser.py", SOURCE):
        nums = chunk_line_numbers(c, SOURCE)
        assert nums is not None, c.symbol
        assert [lines[n - 1] for n in nums] == c.text.split("\n")
    header = chunk_line_numbers(_chunk("Parser"), SOURCE)
    assert header[0] == 7 and 12 not in header and 15 in header  # decorator kept, method skipped


def test_line_numbers_none_when_file_changed():
    c = _chunk("helper")
    assert chunk_line_numbers(c, SOURCE.replace("return LIMIT", "return 4")) is None


def test_line_numbers_on_real_files():
    root = Path(__file__).resolve().parent.parent / "codelocator"
    for path in root.glob("*.py"):
        source = path.read_text()
        for c in chunk_file(path.name, source):
            assert chunk_line_numbers(c, source) is not None, (path.name, c.symbol)
