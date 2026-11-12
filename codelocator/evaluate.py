"""Run a retrieval method over the evaluation subset and save per-issue results.

    python -m codelocator.evaluate --method bm25
    python -m codelocator.evaluate --method bm25 --limit 10 --fresh

Each run appends one JSON line per issue to ``results/runs/<method>.jsonl``.
Issues already in the file are skipped, so an interrupted run resumes where it
stopped. ``scripts/report.py`` turns these files into tables.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Sequence

from .chunker import chunk_repo
from .data import load_subset, snapshot
from .metrics import KS, aggregate, instance_metrics
from .types import Instance, Retriever

RUNS_DIR = Path(__file__).resolve().parent.parent / "results" / "runs"
SAVE_TOP = 50  # ranked files stored per issue


def _bm25() -> Retriever:
    from .bm25 import BM25Retriever
    return BM25Retriever()


def _bm25_sum3() -> Retriever:
    from .bm25 import BM25Retriever
    return BM25Retriever(aggregation="sum3")


METHODS: dict[str, Callable[[], Retriever]] = {
    "bm25": _bm25,
    "bm25-sum3": _bm25_sum3,
}


def evaluate_instance(retriever: Retriever, inst: Instance) -> dict:
    t0 = time.perf_counter()
    files = snapshot(inst)
    chunks = chunk_repo(files)
    t1 = time.perf_counter()
    retriever.index(chunks)
    t2 = time.perf_counter()
    results = retriever.search(inst.problem_statement, k=None)
    t3 = time.perf_counter()

    ranked = [r.file for r in results]
    m = instance_metrics(ranked, inst.gold_files)
    return {
        "instance_id": inst.instance_id,
        "repo": inst.repo,
        "method": retriever.name,
        "gold": list(inst.gold_files),
        **m,
        "top": [[r.file, round(r.score, 5), r.best_symbol] for r in results[:SAVE_TOP]],
        "n_files": len({c.file for c in chunks}),
        "n_chunks": len(chunks),
        "load_s": round(t1 - t0, 3),
        "index_s": round(t2 - t1, 3),
        "query_s": round(t3 - t2, 4),
    }


def run_experiment(method: str, instances: Sequence[Instance], out: Path | None = None,
                   fresh: bool = False, verbose: bool = True) -> list[dict]:
    out = out or RUNS_DIR / f"{method}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if fresh and out.exists():
        out.unlink()
    done = set()
    rows: list[dict] = []
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done.add(row["instance_id"])
            rows.append(row)

    retriever = METHODS[method]()
    todo = [i for i in instances if i.instance_id not in done]
    with out.open("a") as f:
        for n, inst in enumerate(todo, 1):
            row = evaluate_instance(retriever, inst)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if verbose:
                rank = row["first_rank"]
                print(f"[{n}/{len(todo)}] {inst.instance_id:40s} gold rank "
                      f"{'-' if rank == float('inf') else int(rank):>4}  "
                      f"({row['n_chunks']} chunks, index {row['index_s']:.1f}s)")
    ids = {i.instance_id for i in instances}
    return [r for r in rows if r["instance_id"] in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(METHODS), default="bm25")
    ap.add_argument("--limit", type=int, default=0, help="only the first N subset issues")
    ap.add_argument("--fresh", action="store_true", help="discard previous results for this method")
    args = ap.parse_args()

    instances = load_subset()
    if args.limit:
        instances = instances[: args.limit]
    rows = run_experiment(args.method, instances, fresh=args.fresh)
    summary = aggregate(rows)
    print("\n" + "  ".join(f"{k}={summary[k]:.3f}" for k in [*(f"acc@{k}" for k in KS), "mrr", "map"])
          + f"  n={summary['n']}")


if __name__ == "__main__":
    main()
