from codelocator.compare import file_ranks, rank_of, side_by_side
from codelocator.types import SearchResult


def _ranking(*files):
    return [SearchResult(f, 10.0 - i) for i, f in enumerate(files)]


RANKINGS = {
    "bm25": _ranking("a.py", "b.py", "c.py"),
    "dense": _ranking("b.py", "d.py"),
}


def test_side_by_side_pads_short_rankings():
    assert side_by_side(RANKINGS, 3) == [
        {"rank": 1, "bm25": "a.py", "dense": "b.py"},
        {"rank": 2, "bm25": "b.py", "dense": "d.py"},
        {"rank": 3, "bm25": "c.py", "dense": ""},
    ]


def test_rank_of():
    assert rank_of(RANKINGS["bm25"], "c.py") == 3
    assert rank_of(RANKINGS["dense"], "c.py") == float("inf")


def test_file_ranks_sorted_by_best_rank_with_extra_files():
    rows = file_ranks(RANKINGS, 2, extra=["z.py"])
    assert rows == [
        {"file": "a.py", "bm25": 1, "dense": None},
        {"file": "b.py", "bm25": 2, "dense": 1},
        {"file": "d.py", "bm25": None, "dense": 2},
        {"file": "z.py", "bm25": None, "dense": None},
    ]
