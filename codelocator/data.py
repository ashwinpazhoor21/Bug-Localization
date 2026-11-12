"""Load SWE-bench bug reports and derive their ground-truth files."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .types import Instance

DATASET = "SWE-bench/SWE-bench_Lite"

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
