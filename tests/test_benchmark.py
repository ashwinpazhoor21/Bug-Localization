import math

import pytest
from conftest import git, write

from codelocator import benchmark
from codelocator.chunker import chunk_file
from codelocator.types import Instance, SearchResult

FILES = {
    "pkg/http.py": "def parse_http_date(value):\n    return value\n",
    "pkg/cache.py": "class Cache:\n    def get(self, key):\n        return key\n",
}


def test_subset_ids_without_the_dataset():
    ids = benchmark.subset_ids()
    assert len(ids) == 150 and ids[0].count("__") == 1


def test_rank_snapshot_and_gold_rank():
    chunks = [c for p, s in FILES.items() for c in chunk_file(p, s)]
    ranking = benchmark.rank_snapshot(chunks, "the cache get returns the wrong key", "bm25")
    assert ranking[0].file == "pkg/cache.py"
    assert benchmark.gold_rank(ranking, ["pkg/cache.py"]) == 1
    assert benchmark.gold_rank(ranking, ["pkg/http.py"]) == math.inf
    assert benchmark.gold_rank([SearchResult("a.py", 1), SearchResult("b.py", 0.5)], ["b.py", "c.py"]) == 2


def _bare_clone(tmp_path):
    src = tmp_path / "src"
    write(src, FILES)
    git(src, "init", "-q")
    git(src, "add", ".")
    git(src, "commit", "-qm", "init")
    commit = git(src, "rev-parse", "HEAD").strip()
    root = tmp_path / "repos"
    root.mkdir()
    git(tmp_path, "clone", "-q", "--bare", str(src), str(root / "acme__pkg.git"))
    return root, commit


def test_snapshot_chunks_reads_the_bare_clone(tmp_path):
    root, commit = _bare_clone(tmp_path)
    inst = Instance("acme__pkg-1", "acme/pkg", commit, "cache bug", "", ("pkg/cache.py",))
    chunks = benchmark.snapshot_chunks(inst, root)
    assert {c.file for c in chunks} == set(FILES)


def test_snapshot_chunks_never_clones(tmp_path):
    inst = Instance("acme__missing-1", "acme/missing", "0" * 40, "", "", ("a.py",))
    with pytest.raises(FileNotFoundError, match="verify_data"):
        benchmark.snapshot_chunks(inst, tmp_path)
    assert list(tmp_path.iterdir()) == []
