import subprocess
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def keyword_methods_only(monkeypatch):
    """Keep tests off the embedding models: BM25 is the default and the only "main" methods."""
    from codelocator import locator

    monkeypatch.setenv("CODELOCATOR_METHOD", "bm25")
    monkeypatch.setattr(locator, "MAIN_METHODS", ("bm25", "bm25-sum3"))


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout


def write(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


SMALL_REPO = {
    "pkg/__init__.py": "",
    "pkg/http.py": "def parse_http_date(value):\n    \"\"\"Parse an HTTP date header.\"\"\"\n    return value\n",
    "pkg/cache.py": "class Cache:\n    size = 10\n\n    def get(self, key):\n        return key\n",
    "tests/test_http.py": "def test_parse_http_date():\n    assert True\n",
    "README.md": "not python\n",
}


@pytest.fixture
def plain_repo(tmp_path: Path) -> Path:
    """A folder with Python files and no git."""
    root = tmp_path / "plain"
    write(root, SMALL_REPO)
    return root


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """The same files in a git repo with one commit."""
    root = tmp_path / "gitrepo"
    write(root, SMALL_REPO)
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    return root
