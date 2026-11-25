"""Benchmark mode: replay one issue from the evaluation subset with every method.

The snapshot is read from the bare clones in ``data/repos`` at the issue's
base commit (``data.snapshot``), exactly as in the evaluation, so the ranks
shown match ``results/runs``. Nothing is fetched from the network: an issue
whose repo was never cloned is reported instead.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from .chunker import chunk_repo
from .compare import rank_of
from .data import REPO_DIR, load_subset, repo_path, snapshot
from .methods import get_method
from .types import Chunk, Instance, SearchResult

SUBSET = Path(__file__).resolve().parent.parent / "subset.json"


def subset_ids(path: Path = SUBSET) -> list[str]:
    """Instance ids of the frozen subset, without loading the dataset."""
    return list(json.loads(path.read_text())["instance_ids"])


def load_instances() -> dict[str, Instance]:
    """The subset's issues by id (reads SWE-bench Lite through ``datasets``)."""
    return {i.instance_id: i for i in load_subset(SUBSET)}


def snapshot_chunks(inst: Instance, root: Path = REPO_DIR) -> list[Chunk]:
    """Chunks of the issue's repo at its base commit, as the evaluation builds them."""
    if not repo_path(inst.repo, root).exists():
        raise FileNotFoundError(
            f"no clone of {inst.repo} in {root}; run scripts/verify_data.py to clone the repos")
    return chunk_repo(snapshot(inst, root))


def rank_snapshot(chunks: list[Chunk], query: str, method: str) -> list[SearchResult]:
    """Every file of the snapshot ranked by ``method`` (a fresh retriever, as in the evaluation)."""
    r = get_method(method)
    r.index(chunks)
    return r.search(query, k=None)


def gold_rank(ranking: list[SearchResult], gold: Iterable[str]) -> float:
    """Rank of the best-placed gold file (``math.inf`` if none was ranked)."""
    return min((rank_of(ranking, g) for g in gold), default=math.inf)
