"""Find and read the Python files of a working tree on disk.

The evaluation reads snapshots from git objects (``data.snapshot``), but a
user's repo has uncommitted edits that matter, so the tool reads files from
disk. When the folder is inside a git repo, ``git ls-files`` lists tracked and
untracked files minus anything ignored by ``.gitignore``; otherwise the folder
is walked, skipping hidden directories and virtual environments. Either way,
tests and vendored code are left out by ``chunker.is_skipped_path``.
"""

from __future__ import annotations

import fnmatch
import os
import subprocess
from pathlib import Path
from typing import Iterable

from .chunker import is_skipped_path

INDEX_DIR_NAME = ".codelocator"
CONFIG_NAME = ".codelocator.toml"
# Never descended into when walking a folder that is not a git repo.
_WALK_SKIP_DIRS = {"__pycache__", "node_modules", "site-packages"}


def _git(root: Path, *args: str) -> bytes | None:
    """Run git in ``root``; None if git is missing or the command fails."""
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def is_git_repo(root: Path) -> bool:
    return _git(root, "rev-parse", "--is-inside-work-tree") == b"true\n"


def _git_files(root: Path) -> list[str]:
    out = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    paths = {p.decode("utf-8", errors="replace") for p in (out or b"").split(b"\0") if p}
    # --cached also lists files deleted from the working tree but not yet committed.
    return sorted(p for p in paths if (root / p).is_file())


def _walk_files(root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        # A folder with pyvenv.cfg is a virtualenv: thousands of third-party files.
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d not in _WALK_SKIP_DIRS
            and not (here / d / "pyvenv.cfg").exists()
        )
        rel = here.relative_to(root).as_posix()
        for name in filenames:
            found.append(name if rel == "." else f"{rel}/{name}")
    return sorted(found)


def load_excludes(root: Path) -> list[str]:
    """Glob patterns from ``exclude = [...]`` in ``.codelocator.toml``, if present."""
    path = root / CONFIG_NAME
    if not path.is_file():
        return []
    import tomllib

    with path.open("rb") as f:
        patterns = tomllib.load(f).get("exclude", [])
    return [str(p) for p in patterns]


def _excluded(path: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def find_source_files(root: str | Path, include_tests: bool = False,
                      exclude: Iterable[str] = (), suffix: str = ".py") -> list[str]:
    """Repo-relative paths (POSIX style, sorted) of the files that should be indexed."""
    root = Path(root)
    paths = _git_files(root) if is_git_repo(root) else _walk_files(root)
    patterns = list(exclude)
    return [
        p for p in paths
        if p.endswith(suffix)
        and not p.startswith(INDEX_DIR_NAME + "/")
        and not is_skipped_path(p, exclude_tests=not include_tests)
        and not _excluded(p, patterns)
    ]


def read_text(root: Path, path: str) -> str:
    return (root / path).read_bytes().decode("utf-8", errors="replace")

