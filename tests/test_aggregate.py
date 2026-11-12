import numpy as np

from codelocator.aggregate import rank_files
from codelocator.types import Chunk


def _chunk(file, symbol="f"):
    return Chunk(file, symbol, 1, 1, "x", "h")


def test_rank_files_max_and_sum3():
    chunks = [_chunk("a.py", "a1"), _chunk("a.py", "a2"), _chunk("b.py", "b1")]
    scores = np.array([1.0, 1.0, 1.5])
    by_max = rank_files(chunks, scores, method="max")
    assert [r.file for r in by_max] == ["b.py", "a.py"]
    assert by_max[0].best_symbol == "b1"
    assert [r.file for r in rank_files(chunks, scores, method="sum3")] == ["a.py", "b.py"]


def test_rank_files_min_score_and_ties():
    chunks = [_chunk("b.py"), _chunk("a.py"), _chunk("c.py")]
    res = rank_files(chunks, np.array([1.0, 1.0, 0.0]), min_score=0.0)
    assert [r.file for r in res] == ["a.py", "b.py"]
