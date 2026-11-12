"""On-disk embedding cache shared by every snapshot of every repository.

The 150 evaluation issues touch 1.64M chunks, but only about 147K of them are
distinct: consecutive commits of a repo share almost all of their functions.
Embedding is by far the slowest step, so each distinct chunk text is embedded
once per model and reused for every snapshot that contains it.

Layout: one directory per *namespace* (model name plus every setting that
changes the vectors, such as the truncation length), holding append-only
segment files. Each ``index()`` call that embeds something new writes one
segment with the new keys and vectors. Segments are written to a temporary
file and renamed, so an interrupted run never leaves a half-written segment,
and two processes using different namespaces never touch the same files.

Keys are hashes of the exact text given to the model (see
``dense.doc_text``), so a chunk is a cache hit only if its path, symbol and
code are all unchanged. Vectors are stored as float16, which halves the size
on disk; cosine scores change by well under 0.001.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import os
import re
import uuid
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .data import DATA_DIR

CACHE_DIR = DATA_DIR / "cache" / "embeddings"
_dir_stack: list[Path] = []


def cache_dir() -> Path:
    """Where new caches are opened: the innermost ``use_cache_dir`` folder, else ``CACHE_DIR``."""
    return _dir_stack[-1] if _dir_stack else CACHE_DIR


@contextmanager
def use_cache_dir(path: str | Path) -> Iterator[Path]:
    """Open caches under ``path`` inside this block.

    The evaluation shares one cache in ``data/``; a user's repo keeps its own
    under ``.codelocator/embeddings`` so the tool works from an installed package.
    """
    _dir_stack.append(Path(path))
    try:
        yield _dir_stack[-1]
    finally:
        _dir_stack.pop()


def text_key(text: str) -> str:
    """Cache key for one input text."""
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def namespace(model_name: str, **settings: object) -> str:
    """Directory name for a model and the settings that affect its vectors.

    ``namespace("nomic-ai/CodeRankEmbed", max_tokens=1024)`` gives
    ``nomic-ai__CodeRankEmbed-<8 hex>``; changing any setting gives a new
    directory, so stale vectors are never mixed with new ones.
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.replace("/", "__"))
    desc = model_name + "".join(f"|{k}={settings[k]!r}" for k in sorted(settings))
    return f"{slug}-{hashlib.sha1(desc.encode()).hexdigest()[:8]}"


class EmbeddingCache:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self._row: dict[str, int] = {}
        self._blocks: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None  # concatenation of _blocks, built lazily
        self.dim: int | None = None
        if self.dir.exists():
            for seg in sorted(self.dir.glob("seg-*.npz")):
                with np.load(seg) as z:
                    self._add(z["keys"].astype(str).tolist(), z["vectors"])

    def __len__(self) -> int:
        return len(self._row)

    def __contains__(self, key: str) -> bool:
        return key in self._row

    def _add(self, keys: list[str], vectors: np.ndarray) -> None:
        if self.dim is None:
            self.dim = int(vectors.shape[1])
        elif vectors.shape[1] != self.dim:
            raise ValueError(f"vector size {vectors.shape[1]} does not match cache size {self.dim}")
        base = len(self._row)
        fresh = [i for i, k in enumerate(keys) if k not in self._row]
        for n, i in enumerate(fresh):
            self._row[keys[i]] = base + n
        if fresh:
            self._blocks.append(np.asarray(vectors[fresh], dtype=np.float16))
            self._matrix = None

    def get(self, keys: Sequence[str]) -> tuple[np.ndarray, list[int]]:
        """Look up many keys at once.

        Returns ``(vectors, missing)``: a float32 array with one row per key
        (rows for missing keys are zero) and the positions of the missing keys.
        """
        missing = [i for i, k in enumerate(keys) if k not in self._row]
        out = np.zeros((len(keys), self.dim or 0), dtype=np.float32)
        if self._row and len(missing) < len(keys):
            if self._matrix is None:
                self._matrix = np.concatenate(self._blocks) if len(self._blocks) > 1 else self._blocks[0]
                self._blocks = [self._matrix]
            hit = np.array([i for i, k in enumerate(keys) if k in self._row])
            rows = np.array([self._row[keys[i]] for i in hit])
            out[hit] = self._matrix[rows]
        return out, missing

    def put(self, keys: Sequence[str], vectors: np.ndarray) -> None:
        """Store new vectors in memory and write them to disk as one segment."""
        keys = list(keys)
        if len(keys) != len(vectors):
            raise ValueError("keys and vectors differ in length")
        fresh = [i for i, k in enumerate(keys) if k not in self._row]
        if not fresh:
            return
        vectors = np.asarray(vectors)
        new_keys = [keys[i] for i in fresh]
        self._add(new_keys, vectors[fresh])
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"seg-{len(list(self.dir.glob('seg-*.npz'))):06d}-{uuid.uuid4().hex[:8]}"
        tmp = self.dir / f".{name}.tmp.npz"
        np.savez(tmp, keys=np.array(new_keys).astype("S"),
                 vectors=np.asarray(vectors[fresh], dtype=np.float16))
        os.replace(tmp, self.dir / f"{name}.npz")
