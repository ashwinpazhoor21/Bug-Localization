"""Load SWE-bench bug reports and read repository snapshots.

Repositories are kept as bare clones under ``data/repos``. Files are read
straight from git objects at the instance's ``base_commit``, so no working-tree
checkout is needed and many commits of the same repo can be read side by side.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Iterable

from .types import Instance

DATASET = "SWE-bench/SWE-bench_Lite"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPO_DIR = DATA_DIR / "repos"

_DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")


# --------------------------------------------------------------------------- #
# Ground truth from patches
# --------------------------------------------------------------------------- #
def gold_files(patch: str, suffix: str = ".py") -> tuple[str, ...]:
    """Return the existing files a unified diff modifies, in order of appearance.

    Files created by the patch are skipped (they cannot be retrieved from the
    pre-fix snapshot). Only paths ending in ``suffix`` are kept; pass ``""`` to
    keep every file.
    """
    files: list[str] = []
    current: str | None = None
    is_new = False

    def flush() -> None:
        if current and not is_new and current.endswith(suffix) and current not in files:
            files.append(current)

    for line in patch.splitlines():
        m = _DIFF_HEADER.match(line)
        if m:
            flush()
            current, is_new = m.group(1), False
        elif current is not None and line.startswith("new file mode"):
            is_new = True
    flush()
    return tuple(files)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_instances(dataset: str = DATASET, split: str = "test") -> list[Instance]:
    """Load SWE-bench rows as ``Instance`` objects (gold files derived from the patch)."""
    from datasets import load_dataset  # imported lazily: slow import

    rows = load_dataset(dataset, split=split)
    return [
        Instance(
            instance_id=r["instance_id"],
            repo=r["repo"],
            base_commit=r["base_commit"],
            problem_statement=r["problem_statement"],
            patch=r["patch"],
            gold_files=gold_files(r["patch"]),
        )
        for r in rows
    ]


def load_subset(path: str | Path = Path(__file__).resolve().parent.parent / "subset.json",
                dataset: str | None = None) -> list[Instance]:
    """Load the frozen evaluation subset, in the order stored in ``subset.json``."""
    meta = json.loads(Path(path).read_text())
    by_id = {i.instance_id: i for i in load_instances(dataset or meta["dataset"], meta["split"])}
    return [by_id[iid] for iid in meta["instance_ids"]]


# --------------------------------------------------------------------------- #
# Repositories
# --------------------------------------------------------------------------- #
def _git(repo_path: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        input=input, check=True, capture_output=True,
    ).stdout


def repo_path(repo: str, root: Path = REPO_DIR) -> Path:
    """Local bare-clone location for ``owner/name``."""
    return root / (repo.replace("/", "__") + ".git")


def ensure_clone(repo: str, root: Path = REPO_DIR) -> Path:
    """Bare-clone ``owner/name`` from GitHub once; return its path."""
    path = repo_path(repo, root)
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--bare", "--quiet", f"https://github.com/{repo}.git", str(path)],
            check=True,
        )
    return path


def ensure_commit(path: Path, commit: str) -> None:
    """Make sure ``commit`` is present locally, fetching it directly if needed."""
    try:
        _git(path, "cat-file", "-e", f"{commit}^{{commit}}")
    except subprocess.CalledProcessError:
        _git(path, "fetch", "--quiet", "origin", commit)


def list_files(path: Path, commit: str, suffix: str = ".py") -> dict[str, str]:
    """Map repo-relative file path -> git blob id for every ``suffix`` file at ``commit``."""
    out = _git(path, "ls-tree", "-r", "-z", commit)
    files: dict[str, str] = {}
    for entry in out.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        _mode, kind, blob = meta.split()
        fname = name.decode("utf-8", errors="replace")
        if kind == b"blob" and fname.endswith(suffix):
            files[fname] = blob.decode()
    return files


def read_blobs(path: Path, blob_ids: Iterable[str]) -> dict[str, str]:
    """Read many blobs in one ``git cat-file --batch`` call; returns blob id -> text."""
    ids = list(dict.fromkeys(blob_ids))
    if not ids:
        return {}
    out = _git(path, "cat-file", "--batch", input=("\n".join(ids) + "\n").encode())
    texts: dict[str, str] = {}
    pos = 0
    for _ in ids:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].split()
        pos = nl + 1
        if len(header) < 3 or header[1] == b"missing":
            continue
        size = int(header[2])
        texts[header[0].decode()] = out[pos:pos + size].decode("utf-8", errors="replace")
        pos += size + 1  # trailing newline after each object
    return texts


def snapshot(instance: Instance, root: Path = REPO_DIR, suffix: str = ".py") -> dict[str, str]:
    """Return {path: source text} for every ``suffix`` file at the instance's base commit."""
    path = ensure_clone(instance.repo, root)
    ensure_commit(path, instance.base_commit)
    files = list_files(path, instance.base_commit, suffix)
    texts = read_blobs(path, files.values())
    return {f: texts[b] for f, b in files.items() if b in texts}
