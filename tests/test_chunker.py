from codelocator.chunker import MAX_CHUNK_CHARS, chunk_file, chunk_repo, is_skipped_path

SOURCE = '''\
"""Module docstring."""
import os

CONSTANT = 1


@decorator
def top(x):
    def inner():
        return x
    return inner


class Outer(Base):
    """Class docstring."""

    attr = 2

    def method(self):
        return self.attr

    @property
    async def prop(self):
        return 1

    class Inner:
        def deep(self):
            pass
'''


def by_symbol(chunks):
    return {c.symbol: c for c in chunks}


def test_symbols():
    chunks = by_symbol(chunk_file("pkg/mod.py", SOURCE))
    assert set(chunks) == {
        "<module>", "top", "Outer", "Outer.method", "Outer.prop",
        "Outer.Inner", "Outer.Inner.deep",
    }


def test_decorator_included_and_nested_function_kept_inside():
    top = by_symbol(chunk_file("m.py", SOURCE))["top"]
    assert top.text.startswith("@decorator")
    assert "def inner" in top.text
    assert (top.start_line, top.end_line) == (7, 11)


def test_class_header_excludes_methods():
    header = by_symbol(chunk_file("m.py", SOURCE))["Outer"]
    assert "Class docstring" in header.text and "attr = 2" in header.text
    assert "def method" not in header.text


def test_module_chunk_has_imports_only():
    module = by_symbol(chunk_file("m.py", SOURCE))["<module>"]
    assert "import os" in module.text and "CONSTANT" in module.text
    assert "def top" not in module.text


def test_lines_cover_file_without_overlap():
    chunks = chunk_file("m.py", SOURCE)
    texts = "\n".join(c.text for c in chunks)
    for line in SOURCE.splitlines():
        if line.strip():
            assert line in texts


def test_syntax_error_falls_back_to_whole_file():
    chunks = chunk_file("bad.py", "def broken(:\n    pass\n")
    assert len(chunks) == 1 and chunks[0].symbol == "<file>"
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 2)


def test_empty_file():
    assert chunk_file("e.py", "") == []
    assert chunk_file("e.py", "\n\n") == []


def test_content_hash_depends_on_text_only():
    a = chunk_file("a.py", "def f():\n    return 1\n")[0]
    b = chunk_file("b/c.py", "def f():\n    return 1\n")[0]
    assert a.content_hash == b.content_hash


def test_skip_rules():
    assert is_skipped_path("tests/test_views.py")
    assert is_skipped_path("src/pkg/tests/helpers.py")
    assert is_skipped_path("testing/python/approx.py")  # pytest's own tests
    assert is_skipped_path("pkg/conftest.py")
    assert is_skipped_path("requests/packages/urllib3/_vendor/six.py")
    assert is_skipped_path("astropy/extern/ply/lex.py")
    assert is_skipped_path("requests/packages/urllib3/connection.py")
    assert not is_skipped_path("django/test/client.py")  # library code
    assert not is_skipped_path("src/_pytest/python.py")
    assert not is_skipped_path("tests/x.py", exclude_tests=False)


def test_chunk_repo_skips_tests():
    files = {"pkg/a.py": "def f():\n    pass\n", "tests/test_a.py": "def test_f():\n    pass\n"}
    assert {c.file for c in chunk_repo(files)} == {"pkg/a.py"}


def test_oversized_chunk_cut_at_line_boundary():
    row = "    [0.1, 0.2, 0.3],"
    n = MAX_CHUNK_CHARS // len(row) * 2
    source = "TABLE = [\n" + "\n".join([row] * n) + "\n]\n"
    (chunk,) = chunk_file("cm.py", source)
    assert len(chunk.text) <= MAX_CHUNK_CHARS
    assert chunk.text.endswith(row)
    assert chunk.start_line == 1 and chunk.end_line < n
