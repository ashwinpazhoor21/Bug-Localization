import pytest
from conftest import write

from codelocator import Locator
from codelocator.index import RepoIndex
from codelocator.locator import default_method, find_root, resolve_method
from codelocator.methods import METHODS


def test_builds_index_when_missing_then_loads_it(git_repo):
    loc = Locator(git_repo)
    assert loc.built_stats is not None and len(loc.built_stats.added) == 3
    assert RepoIndex.exists(git_repo)
    again = Locator(git_repo)
    assert again.built_stats is None
    assert again.chunks == loc.chunks


def test_search_ranks_the_matching_file(plain_repo):
    res = Locator(plain_repo).search("Parsing an HTTP date header gives the wrong value", k=5)
    assert res[0].file == "pkg/http.py"
    assert res[0].best_symbol == "parse_http_date"


def test_best_chunk(plain_repo):
    loc = Locator(plain_repo)
    r = loc.search("http date")[0]
    c = loc.best_chunk(r)
    assert c is not None and c.symbol == r.best_symbol and "def parse_http_date" in c.text


def test_tests_are_searched_only_when_asked(plain_repo):
    Locator(plain_repo, include_tests=False)
    assert Locator(plain_repo, include_tests=True).missing_tests
    loc = Locator(plain_repo)
    loc.update(include_tests=True)
    assert all(r.file != "tests/test_http.py" for r in Locator(plain_repo).search("http date"))
    files = [r.file for r in Locator(plain_repo, include_tests=True).search("http date")]
    assert "tests/test_http.py" in files


def test_update_picks_up_edits(plain_repo):
    loc = Locator(plain_repo)
    assert loc.search("evict entries") == []
    write(plain_repo, {"pkg/cache.py": "def evict_entries():\n    pass\n"})
    assert loc.stale_files() == ["pkg/cache.py"]
    stats = loc.update()
    assert stats.changed == ["pkg/cache.py"]
    assert loc.search("evict entries")[0].file == "pkg/cache.py"


def test_every_registered_method_resolves():
    for name in METHODS:
        assert resolve_method(name) == name
    assert resolve_method(None) == default_method()
    assert default_method() == ("hybrid" if "hybrid" in METHODS else "bm25")
    with pytest.raises(ValueError):
        resolve_method("no-such-method")


def test_find_root_walks_up_to_the_index(plain_repo):
    Locator(plain_repo)
    assert find_root(plain_repo / "pkg") == plain_repo.resolve()
    assert find_root(plain_repo.parent) == plain_repo.parent.resolve()


def test_empty_folder(tmp_path):
    assert Locator(tmp_path).search("anything") == []
