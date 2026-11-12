import json
import os

import pytest
from conftest import git, write

from codelocator.index import CHUNKS, MANIFEST, RepoIndex


@pytest.fixture(params=["plain", "git"])
def repo(request, plain_repo, git_repo):
    return plain_repo if request.param == "plain" else git_repo


def test_build_save_and_load(repo):
    idx, stats = RepoIndex.open(repo)
    assert sorted(stats.added) == ["pkg/__init__.py", "pkg/cache.py", "pkg/http.py"]
    assert (repo / ".codelocator" / MANIFEST).is_file()
    assert (repo / ".codelocator" / CHUNKS).is_file()

    loaded = RepoIndex.load(repo)
    assert loaded.chunks == idx.chunks
    assert loaded.files == idx.files
    assert {c.symbol for c in loaded.file_chunks("pkg/cache.py")} == {"Cache", "Cache.get"}


def test_manifest_records_hashes_and_settings(repo):
    RepoIndex.open(repo)
    manifest = json.loads((repo / ".codelocator" / MANIFEST).read_text())
    assert manifest["format"] == 1
    assert manifest["settings"] == {"include_tests": False}
    assert set(manifest["files"]["pkg/http.py"]) == {"hash", "size", "mtime_ns"}
    assert manifest["n_chunks"] == len(RepoIndex.load(repo).chunks)


def test_reopen_without_changes_processes_nothing(repo):
    RepoIndex.open(repo)
    _, stats = RepoIndex.open(repo)
    assert stats.processed == [] and stats.removed == [] and stats.unchanged == 3


def test_only_changed_files_are_rechunked(repo, monkeypatch):
    RepoIndex.open(repo)
    (repo / "pkg" / "cache.py").write_text("def evict(key):\n    return key\n")
    write(repo, {"pkg/new.py": "def fresh():\n    pass\n"})
    (repo / "pkg" / "http.py").unlink()

    chunked = []
    import codelocator.index as index_mod
    real = index_mod.chunk_file
    monkeypatch.setattr(index_mod, "chunk_file", lambda p, s: chunked.append(p) or real(p, s))

    idx, stats = RepoIndex.open(repo)
    assert stats.changed == ["pkg/cache.py"]
    assert stats.added == ["pkg/new.py"]
    assert stats.removed == ["pkg/http.py"]
    assert sorted(chunked) == ["pkg/cache.py", "pkg/new.py"]
    assert {c.symbol for c in idx.file_chunks("pkg/cache.py")} == {"evict"}
    assert idx.file_chunks("pkg/http.py") == []
    assert RepoIndex.load(repo).chunks == idx.chunks


def test_touch_without_edit_is_not_a_change(repo):
    RepoIndex.open(repo)
    path = repo / "pkg" / "http.py"
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    idx = RepoIndex.load(repo)
    assert idx.stale_files() == []
    _, stats = RepoIndex.open(repo)
    assert stats.processed == []


def test_stale_files(repo):
    RepoIndex.open(repo)
    assert RepoIndex.load(repo).stale_files() == []
    (repo / "pkg" / "http.py").write_text("def parse(value):\n    return value\n")
    (repo / "pkg" / "cache.py").unlink()
    assert RepoIndex.load(repo).stale_files() == ["pkg/cache.py", "pkg/http.py"]


def test_include_tests_is_a_saved_setting(repo):
    idx, stats = RepoIndex.open(repo, include_tests=True)
    assert "tests/test_http.py" in stats.added
    assert any(c.file == "tests/test_http.py" for c in idx.chunks)
    assert all(c.file != "tests/test_http.py" for c in idx.chunks_for(include_tests=False))

    idx, stats = RepoIndex.open(repo)  # setting is kept when not given
    assert idx.include_tests and stats.processed == []

    idx, stats = RepoIndex.open(repo, include_tests=False)
    assert stats.removed == ["tests/test_http.py"]


def test_incompatible_index_is_rebuilt(repo):
    RepoIndex.open(repo)
    path = repo / ".codelocator" / MANIFEST
    manifest = json.loads(path.read_text())
    manifest["format"] = 0
    path.write_text(json.dumps(manifest))
    _, stats = RepoIndex.open(repo)
    assert len(stats.added) == 3


def test_progress_callback(repo):
    seen = []
    RepoIndex.open(repo, progress=lambda done, total, path: seen.append((done, total, path)))
    assert [s[:2] for s in seen] == [(1, 3), (2, 3), (3, 3)]


def test_git_status_untouched_except_index_folder(git_repo):
    RepoIndex.open(git_repo)
    status = git(git_repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    assert all(line.endswith(tuple(f".codelocator/{n}" for n in (MANIFEST, CHUNKS)))
               for line in status)
