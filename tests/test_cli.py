import io
import json

import pytest
from conftest import git

from codelocator.cli import main
from codelocator.index import RepoIndex


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_index_then_update(capsys, git_repo):
    code, out, _ = run(capsys, "index", str(git_repo))
    assert code == 0 and "Built index" in out and "3 files" in out
    (git_repo / "pkg" / "cache.py").write_text("def evict():\n    pass\n")
    code, out, _ = run(capsys, "index", str(git_repo))
    assert "Updated index" in out and "0 added, 1 changed, 0 removed, 2 unchanged" in out


def test_index_skips_embeddings_for_bm25(capsys, plain_repo):
    _, out, err = run(capsys, "index", str(plain_repo))
    assert "Preparing" not in err and "done in" not in out


def test_index_prepares_embeddings_for_dense_methods(capsys, plain_repo, monkeypatch):
    from types import SimpleNamespace

    from codelocator.bm25 import BM25Retriever

    built = []

    def fake_get_method(name):
        built.append(name)
        r = BM25Retriever()
        r.stats = SimpleNamespace(embedded=4, cached=1)
        return r

    monkeypatch.setattr("codelocator.locator.get_method", fake_get_method)
    code, out, err = run(capsys, "index", str(plain_repo), "--method", "hybrid")
    assert code == 0 and built == ["hybrid"]
    assert "Preparing hybrid search" in err and "4 embedded, 1 reused" in out


def test_index_remembers_include_tests(capsys, plain_repo):
    run(capsys, "index", str(plain_repo), "--include-tests")
    run(capsys, "index", str(plain_repo))
    assert RepoIndex.load(plain_repo).include_tests
    run(capsys, "index", str(plain_repo), "--no-include-tests")
    assert not RepoIndex.load(plain_repo).include_tests


def test_commands_reject_missing_folder(capsys, tmp_path):
    code, _, err = run(capsys, "index", str(tmp_path / "nope"))
    assert code == 2 and "not a folder" in err
    code, _, err = run(capsys, "search", "--repo", str(tmp_path / "nope"), "bug")
    assert code == 2 and "not a folder" in err


def test_search_builds_index_and_prints_table(capsys, plain_repo):
    code, out, err = run(capsys, "search", "--repo", str(plain_repo), "HTTP date header is parsed wrong")
    assert code == 0 and "building one" in err
    lines = out.splitlines()
    assert "bm25" in lines[0] or "hybrid" in lines[0]
    assert lines[2].split()[:3] == ["#", "Score", "File"]
    assert lines[3].split()[0] == "1" and "pkg/http.py" in lines[3] and "parse_http_date" in lines[3]
    assert 'Why #1: matched "http", "date", "header"' in out


def test_search_uses_nearest_index_above_cwd(capsys, plain_repo, monkeypatch):
    run(capsys, "index", str(plain_repo))
    monkeypatch.chdir(plain_repo / "pkg")
    code, out, err = run(capsys, "search", "cache get key")
    assert code == 0 and err == "" and "pkg/cache.py" in out


def test_search_json_shape(capsys, plain_repo):
    code, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--json", "-k", "1", "http date")
    data = json.loads(out)
    assert set(data) >= {"repo", "method", "query", "n_chunks", "results"}
    assert data["query"] == "http date" and data["repo"] == str(plain_repo.resolve())
    (r,) = data["results"]
    assert set(r) >= {"rank", "file", "score", "symbol", "start_line", "end_line", "matched_terms"}
    assert r["matched_terms"] == ["http", "date"]
    assert (r["rank"], r["file"], r["symbol"]) == (1, "pkg/http.py", "parse_http_date")


def test_search_no_match(capsys, plain_repo):
    code, out, _ = run(capsys, "search", "--repo", str(plain_repo), "zebra giraffe")
    assert code == 0 and "No file shares any words" in out


def test_unknown_method_is_rejected(capsys, plain_repo):
    with pytest.raises(SystemExit):
        main(["search", "--repo", str(plain_repo), "--method", "nope", "x"])
    assert "unknown method" in capsys.readouterr().err


TRACEBACK = """\
Traceback (most recent call last):
  File "app.py", line 3, in <module>
    cache.get("user")
  File "pkg/cache.py", line 4, in get
    return key
KeyError: 'user'
"""


def test_search_reads_stdin(capsys, plain_repo, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(TRACEBACK))
    code, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--json", "-")
    data = json.loads(out)
    assert data["query"] == TRACEBACK
    assert data["results"][0]["file"] == "pkg/cache.py"


def test_search_empty_stdin(capsys, plain_repo, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("  \n"))
    code, _, err = run(capsys, "search", "--repo", str(plain_repo), "-")
    assert code == 2 and "empty bug report" in err


def test_search_warns_on_stale_index(capsys, plain_repo):
    run(capsys, "index", str(plain_repo))
    code, _, err = run(capsys, "search", "--repo", str(plain_repo), "http date")
    assert err == ""
    (plain_repo / "pkg" / "http.py").write_text("def parse_http_date(v):\n    return None\n")
    code, out, err = run(capsys, "search", "--repo", str(plain_repo), "http date")
    assert code == 0 and "1 file(s) changed" in err and "codelocator index" in err
    assert "pkg/http.py" in out  # the stale index still answers
    _, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--json", "http date")
    assert json.loads(out)["stale_files"] == ["pkg/http.py"]


def test_search_warns_when_tests_were_not_indexed(capsys, plain_repo):
    run(capsys, "index", str(plain_repo))
    _, _, err = run(capsys, "search", "--repo", str(plain_repo), "--include-tests", "http date")
    assert "--include-tests" in err


def test_show_prints_numbered_code(capsys, plain_repo):
    run(capsys, "search", "--repo", str(plain_repo), "http date parse")
    code, out, err = run(capsys, "show", "1", "--repo", str(plain_repo))
    assert code == 0 and err == ""
    lines = out.splitlines()
    assert lines[0] == "pkg/http.py  ·  parse_http_date  ·  lines 1-3"
    assert lines[1].startswith("Matched: ")
    assert lines[3] == "1  def parse_http_date(value):"
    assert lines[5] == "3      return value"


def test_show_marks_skipped_lines_in_class_header(capsys, plain_repo):
    (plain_repo / "pkg" / "cache.py").write_text(
        "class Cache:\n    size = 10\n\n    def get(self, key):\n        return key\n\n    limit = 5\n")
    _, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--json", "cache size limit")
    assert json.loads(out)["results"][0]["symbol"] == "Cache"
    _, out, _ = run(capsys, "show", "1", "--repo", str(plain_repo))
    assert out.splitlines()[3:] == ["1  class Cache:", "2      size = 10", "3", ".", "6", "7      limit = 5"]


def test_show_after_file_changed(capsys, plain_repo):
    run(capsys, "search", "--repo", str(plain_repo), "http date parse")
    (plain_repo / "pkg" / "http.py").write_text("x = 1\n")
    code, out, err = run(capsys, "show", "1", "--repo", str(plain_repo))
    assert code == 0 and "changed since it was indexed" in err
    assert "def parse_http_date(value):" in out


def test_show_errors(capsys, plain_repo):
    code, _, err = run(capsys, "show", "1", "--repo", str(plain_repo))
    assert code == 2 and "codelocator search" in err
    run(capsys, "search", "--repo", str(plain_repo), "-k", "1", "http date")
    code, _, err = run(capsys, "show", "5", "--repo", str(plain_repo))
    assert code == 2 and "1 result(s)" in err


def test_last_search_does_not_dirty_git(capsys, git_repo):
    run(capsys, "search", "--repo", str(git_repo), "http date")
    assert (git_repo / ".codelocator" / "last_search.json").is_file()
    assert git(git_repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_search_functions_lists_functions_only(capsys, plain_repo):
    (plain_repo / "pkg" / "cache.py").write_text(
        "class Cache:\n    size = 10\n\n    def get(self, key):\n        return key\n\n    limit = 5\n")
    code, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--functions", "--json", "cache size get")
    data = json.loads(out)
    assert code == 0 and data["level"] == "function"
    symbols = [r["symbol"] for r in data["results"]]
    assert symbols[0] == "Cache.get" and "Cache" not in symbols
    code, out, _ = run(capsys, "search", "--repo", str(plain_repo), "--functions", "cache size get")
    assert "functions" in out.splitlines()[0] and "Function" in out.splitlines()[2]
    code, out, _ = run(capsys, "show", "1", "--repo", str(plain_repo))
    assert code == 0 and out.startswith("pkg/cache.py  ·  Cache.get  ·  lines 4-5")


def test_search_functions_rejects_hints(capsys, plain_repo):
    code, _, err = run(capsys, "search", "--repo", str(plain_repo), "--functions",
                       "--method", "hints", "http date")
    assert code == 2 and "does not score functions" in err
