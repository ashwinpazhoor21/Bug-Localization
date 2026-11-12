"""Build, save and incrementally update the index of a local repository.

The index lives in ``<repo>/.codelocator/``:

    manifest.json   format version, settings, and per file: content hash, size, mtime
    chunks.jsonl    one chunk per line (file, symbol, line range, content hash, text)

Only chunks are stored, not a BM25 matrix: re-tokenizing and building BM25
takes about a second for django, and storing chunks keeps the index usable by
every method in the registry. Each chunk keeps its content hash, so a method
that needs per-chunk vectors (dense embeddings) can store them next to these
files keyed by hash (for example ``embeddings/<model>.npz``) and reuse them
for every chunk that did not change.

``update()`` re-chunks only files whose content changed. Like git, it first
compares size and mtime with the manifest and hashes the file only when they
differ, so an update with no edits reads almost nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import __version__
from .chunker import MAX_CHUNK_CHARS, chunk_file, is_skipped_path
from .files import INDEX_DIR_NAME, add_git_exclude, find_source_files, is_git_repo, load_excludes
from .types import Chunk

FORMAT = 1
MANIFEST = "manifest.json"
CHUNKS = "chunks.jsonl"

Progress = Callable[[int, int, str], None]  # (done, total, current path)


def file_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def is_test_path(path: str) -> bool:
    """True for files that are skipped only because they are tests."""
    return is_skipped_path(path, exclude_tests=True) and not is_skipped_path(path, exclude_tests=False)


def _chunker_settings() -> dict:
    # Stored in the manifest; if they change, every file is re-chunked.
    return {"max_chunk_chars": MAX_CHUNK_CHARS}


def _write_atomic(path: Path, text: str) -> None:
    # Write then rename, so an interrupted index never leaves a half-written file.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class UpdateStats:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    seconds: float = 0.0

    @property
    def processed(self) -> list[str]:
        """Files that were (re-)chunked."""
        return self.added + self.changed

    def summary(self) -> str:
        return (f"{len(self.added)} added, {len(self.changed)} changed, "
                f"{len(self.removed)} removed, {self.unchanged} unchanged")


class RepoIndex:
    """The saved index of one repository folder."""

    def __init__(self, root: str | Path, include_tests: bool = False):
        self.root = Path(root).expanduser().resolve()
        self.dir = self.root / INDEX_DIR_NAME
        self.include_tests = include_tests
        self.files: dict[str, dict] = {}  # path -> {"hash", "size", "mtime_ns"}
        self._chunks: dict[str, list[Chunk]] = {}  # path -> chunks, in file order
        self.updated_at: str | None = None

    # ------------------------------------------------------------------ #
    # Loading and saving
    # ------------------------------------------------------------------ #
    @staticmethod
    def exists(root: str | Path) -> bool:
        return (Path(root).expanduser() / INDEX_DIR_NAME / MANIFEST).is_file()

    @classmethod
    def load(cls, root: str | Path) -> RepoIndex:
        """Load a saved index; raises FileNotFoundError if there is none."""
        idx = cls(root)
        manifest = json.loads((idx.dir / MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT or manifest.get("chunker") != _chunker_settings():
            # Saved by an incompatible version: keep the settings, rebuild the content.
            idx.include_tests = bool(manifest.get("settings", {}).get("include_tests", False))
            return idx
        idx.include_tests = bool(manifest["settings"]["include_tests"])
        idx.files = manifest["files"]
        idx.updated_at = manifest.get("updated_at")
        with (idx.dir / CHUNKS).open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                c = Chunk(d["file"], d["symbol"], d["start_line"], d["end_line"],
                          d["text"], d["content_hash"])
                idx._chunks.setdefault(c.file, []).append(c)
        return idx

    @classmethod
    def open(cls, root: str | Path, include_tests: bool | None = None,
             progress: Progress | None = None) -> tuple[RepoIndex, UpdateStats]:
        """Load the saved index if there is one, bring it up to date, and save it."""
        idx = cls.load(root) if cls.exists(root) else cls(root)
        stats = idx.update(include_tests=include_tests, progress=progress)
        idx.save()
        return idx, stats

    def save(self) -> None:
        if not self.dir.exists():
            self.dir.mkdir()
            add_git_exclude(self.root)
        self.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        lines = [
            json.dumps({"file": c.file, "symbol": c.symbol, "start_line": c.start_line,
                        "end_line": c.end_line, "content_hash": c.content_hash, "text": c.text})
            for c in self.chunks
        ]
        _write_atomic(self.dir / CHUNKS, "".join(line + "\n" for line in lines))
        manifest = {
            "format": FORMAT,
            "codelocator": __version__,
            "chunker": _chunker_settings(),
            "settings": {"include_tests": self.include_tests},
            "git": is_git_repo(self.root),
            "updated_at": self.updated_at,
            "n_files": len(self.files),
            "n_chunks": len(lines),
            "files": self.files,
        }
        _write_atomic(self.dir / MANIFEST, json.dumps(manifest, indent=1) + "\n")

    # ------------------------------------------------------------------ #
    # Contents
    # ------------------------------------------------------------------ #
    @property
    def chunks(self) -> list[Chunk]:
        return [c for path in sorted(self._chunks) for c in self._chunks[path]]

    def chunks_for(self, include_tests: bool = False) -> list[Chunk]:
        """Chunks to search; test files are dropped unless asked for."""
        return [c for c in self.chunks if include_tests or not is_test_path(c.file)]

    def file_chunks(self, path: str) -> list[Chunk]:
        return list(self._chunks.get(path, []))

    # ------------------------------------------------------------------ #
    # Keeping up to date
    # ------------------------------------------------------------------ #
    def current_files(self) -> list[str]:
        return find_source_files(self.root, include_tests=self.include_tests,
                                 exclude=load_excludes(self.root))

    def _check(self, path: str) -> tuple[bool, dict, bytes | None]:
        """(changed?, new manifest entry, file bytes if they were read)."""
        st = (self.root / path).stat()
        old = self.files.get(path)
        entry = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if old and old["size"] == st.st_size and old["mtime_ns"] == st.st_mtime_ns:
            return False, old, None
        data = (self.root / path).read_bytes()
        entry["hash"] = file_hash(data)
        return (old is None or old["hash"] != entry["hash"]), entry, data

    def stale_files(self) -> list[str]:
        """Files added, changed or removed since the last update (empty if fresh)."""
        current = self.current_files()
        stale = sorted(set(self.files) - set(current))
        for path in current:
            if self._check(path)[0]:
                stale.append(path)
        return sorted(stale)

    def update(self, include_tests: bool | None = None,
               progress: Progress | None = None) -> UpdateStats:
        """Re-chunk added and changed files, drop removed ones. Does not save."""
        t0 = time.perf_counter()
        if include_tests is not None:
            self.include_tests = include_tests
        stats = UpdateStats()
        current = self.current_files()

        for path in sorted(set(self.files) - set(current)):
            stats.removed.append(path)
            self.files.pop(path)
            self._chunks.pop(path, None)

        todo: list[tuple[str, dict, bytes | None]] = []
        for path in current:
            changed, entry, data = self._check(path)
            if changed:
                todo.append((path, entry, data))
                (stats.changed if path in self.files else stats.added).append(path)
            else:
                stats.unchanged += 1
                self.files[path] = entry  # refreshes mtime after a touch with no edit

        for n, (path, entry, data) in enumerate(todo, 1):
            if progress:
                progress(n, len(todo), path)
            source = (data or (self.root / path).read_bytes()).decode("utf-8", errors="replace")
            self._chunks[path] = chunk_file(path, source)
            self.files[path] = entry
        stats.seconds = time.perf_counter() - t0
        return stats
