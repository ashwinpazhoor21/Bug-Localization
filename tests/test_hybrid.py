import pytest

from codelocator.hybrid import HybridRetriever, rrf
from codelocator.types import SearchResult


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert [f for f, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_file_in_one_list_only():
    fused = dict(rrf([["a"], ["b", "a"]], k=1))
    assert fused == {"a": pytest.approx(1 / 2 + 1 / 3), "b": pytest.approx(1 / 2)}


def test_rrf_weights_and_ties():
    assert [f for f, _ in rrf([["a"], ["b"]])] == ["a", "b"]  # tie -> by name
    assert [f for f, _ in rrf([["a"], ["b"]], weights=[1.0, 2.0])] == ["b", "a"]
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 1.0])


class FixedRetriever:
    def __init__(self, files, symbol):
        self.name, self.files, self.symbol, self.indexed = "fixed", files, symbol, None

    def index(self, chunks):
        self.indexed = chunks

    def search(self, query, k=10):
        res = [SearchResult(f, 1.0 / (i + 1), f"{self.symbol}{i}") for i, f in enumerate(self.files)]
        return res if k is None else res[:k]


def test_hybrid_retriever_fuses_components():
    a = FixedRetriever(["x.py", "y.py", "z.py"], "a")
    b = FixedRetriever(["y.py", "z.py"], "b")
    h = HybridRetriever([a, b], "hybrid")
    h.index(["chunk"])
    assert a.indexed == b.indexed == ["chunk"]  # one chunk list shared by every component
    res = h.search("q", k=None)
    assert [r.file for r in res] == ["y.py", "z.py", "x.py"]
    assert res[0].best_symbol == "b0"  # symbol from the component that ranks it best
    assert len(h.search("q", k=2)) == 2


def test_hybrid_depth_limits_component_lists():
    a = FixedRetriever(["x.py", "y.py", "z.py"], "a")
    h = HybridRetriever([a], "h", depth=2)
    assert [r.file for r in h.search("q", k=None)] == ["x.py", "y.py"]
