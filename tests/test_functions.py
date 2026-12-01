import numpy as np

from codelocator.bm25 import BM25Retriever
from codelocator.chunker import chunk_file
from codelocator.functions import (
    changed_lines,
    function_key,
    gold_functions,
    is_function,
    rank_functions,
    search_functions,
)
from codelocator.hybrid import HybridRetriever
from codelocator.types import Chunk

SOURCE = '''\
import os

LIMIT = 3


def parse(text):
    words = text.split()
    return words


class Reader:
    """Reads things."""

    mode = "r"

    @property
    def name(self):
        return "reader"

    def read(self, path):
        with open(path) as f:
            return f.read()
'''

PATCH = '''\
diff --git a/pkg/io.py b/pkg/io.py
--- a/pkg/io.py
+++ b/pkg/io.py
@@ -6,3 +6,4 @@ LIMIT = 3
 def parse(text):
-    words = text.split()
+    words = text.lower().split()
+    words = [w for w in words if w]
     return words
@@ -14,6 +15,9 @@ class Reader:
     mode = "r"

+    def close(self):
+        pass
+
     @property
     def name(self):
         return "reader"
diff --git a/pkg/new.py b/pkg/new.py
new file mode 100644
--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1,2 @@
+def fresh():
+    pass
diff --git a/docs/index.rst b/docs/index.rst
--- a/docs/index.rst
+++ b/docs/index.rst
@@ -1 +1 @@
-old
+new
'''


def chunks():
    return chunk_file("pkg/io.py", SOURCE)


def test_changed_lines_tracks_old_line_numbers():
    ch = changed_lines(PATCH)
    assert set(ch) == {"pkg/io.py"}  # new file and non-Python file dropped
    assert ch["pkg/io.py"].removed == {7}
    assert ch["pkg/io.py"].inserted_after == {7, 15}


def test_is_function():
    kinds = {c.symbol: is_function(c) for c in chunks()}
    assert kinds == {"<module>": False, "parse": True, "Reader": False,
                     "Reader.name": True, "Reader.read": True}


def test_gold_functions_edit_inside_and_insert_between():
    # The edit is inside parse; the new method sits between a class attribute and
    # Reader.name, so it makes neither the class header nor Reader.name gold.
    assert gold_functions(PATCH, chunks()) == ["pkg/io.py::parse"]


def test_gold_functions_insert_inside_function():
    patch = '''\
diff --git a/pkg/io.py b/pkg/io.py
--- a/pkg/io.py
+++ b/pkg/io.py
@@ -21,2 +21,3 @@ class Reader:
         with open(path) as f:
+            f.seek(0)
             return f.read()
'''
    assert gold_functions(patch, chunks()) == ["pkg/io.py::Reader.read"]


def _chunk(file, symbol, text="def f():\n    pass"):
    return Chunk(file, symbol, 1, 2, text, symbol)


def test_rank_functions_skips_non_functions_and_keeps_best_duplicate():
    cs = [_chunk("a.py", "f"), _chunk("a.py", "f"), _chunk("a.py", "<module>", "x = 1"),
          _chunk("b.py", "g"), _chunk("b.py", "C", "class C:\n    x = 1")]
    ranked = rank_functions(cs, np.array([0.2, 0.9, 5.0, 0.5, 4.0]))
    assert [(r.file, r.best_symbol, r.score) for r in ranked] == [
        ("a.py", "f", 0.9), ("b.py", "g", 0.5)]
    assert rank_functions(cs, np.array([0.0, 0.0, 1.0, 0.3, 1.0]), min_score=0.0)[0].best_symbol == "g"


def test_search_functions_bm25_and_hybrid():
    cs = chunks()
    bm25 = BM25Retriever()
    bm25.index(cs)
    top = search_functions(bm25, "reading a file from a path fails", k=2)
    assert function_key(top[0].file, top[0].best_symbol) == "pkg/io.py::Reader.read"

    other = BM25Retriever()
    other.index(cs)
    hybrid = HybridRetriever([bm25, other], "hybrid")
    fused = search_functions(hybrid, "reading a file from a path fails", k=None)
    assert fused[0].best_symbol == "Reader.read"
    assert all(is_function(c) for c in cs if c.symbol in {r.best_symbol for r in fused})
