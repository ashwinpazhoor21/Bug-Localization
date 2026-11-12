from conftest import git, write

from codelocator.files import add_git_exclude, find_source_files, is_git_repo, load_excludes


def test_plain_folder_skips_tests_hidden_dirs_and_venvs(plain_repo):
    write(plain_repo, {
        ".hidden/x.py": "x = 1\n",
        "venv/pyvenv.cfg": "home = /usr\n",
        "venv/lib/site.py": "x = 1\n",
        "pkg/__pycache__/junk.py": "x = 1\n",
    })
    assert not is_git_repo(plain_repo)
    assert find_source_files(plain_repo) == ["pkg/__init__.py", "pkg/cache.py", "pkg/http.py"]


def test_include_tests(plain_repo):
    assert "tests/test_http.py" in find_source_files(plain_repo, include_tests=True)


def test_git_repo_respects_gitignore_and_sees_untracked(git_repo):
    write(git_repo, {
        ".gitignore": "build/\n",
        "build/lib/pkg/http.py": "x = 1\n",
        "pkg/new.py": "def brand_new():\n    pass\n",  # untracked, not ignored
    })
    (git_repo / "pkg" / "cache.py").unlink()  # deleted but not committed
    assert is_git_repo(git_repo)
    assert find_source_files(git_repo) == ["pkg/__init__.py", "pkg/http.py", "pkg/new.py"]


def test_git_subdirectory_paths_are_relative_to_it(git_repo):
    assert find_source_files(git_repo / "pkg") == ["__init__.py", "cache.py", "http.py"]


def test_exclude_patterns_from_config(plain_repo):
    write(plain_repo, {".codelocator.toml": 'exclude = ["pkg/cache*"]\n'})
    patterns = load_excludes(plain_repo)
    assert patterns == ["pkg/cache*"]
    assert "pkg/cache.py" not in find_source_files(plain_repo, exclude=patterns)


def test_index_folder_is_never_listed(plain_repo):
    write(plain_repo, {".codelocator/x.py": "x = 1\n"})
    git(plain_repo, "init", "-q")
    assert all(not p.startswith(".codelocator/") for p in find_source_files(plain_repo))


def test_add_git_exclude_once(git_repo):
    exclude = git_repo / ".git" / "info" / "exclude"
    exclude.write_text("# local ignores\n*.log")  # no trailing newline
    assert add_git_exclude(git_repo)
    assert not add_git_exclude(git_repo)
    assert exclude.read_text() == "# local ignores\n*.log\n.codelocator/\n"


def test_add_git_exclude_from_subdirectory_and_worktree(git_repo, tmp_path):
    assert add_git_exclude(git_repo / "pkg")
    assert ".codelocator/" in (git_repo / ".git" / "info" / "exclude").read_text()
    wt = tmp_path / "wt"
    git(git_repo, "worktree", "add", "-q", str(wt))
    assert not add_git_exclude(wt)  # worktrees share the main repo's info/exclude
    write(wt, {".codelocator/manifest.json": "{}"})
    assert git(wt, "status", "--porcelain") == ""


def test_add_git_exclude_outside_git(plain_repo):
    assert not add_git_exclude(plain_repo)
    assert not (plain_repo / ".git").exists()
