"""Run every method on the subset, then rebuild all tags, tables and examples.

    python scripts/run_all.py              # runs only what is missing, then writes results/*.md
    python scripts/run_all.py --tables     # skip retrieval, only rebuild tables, examples and functions.md
    python scripts/run_all.py --retag      # also recompute results/issues.jsonl

Runs are resumable (see codelocator/evaluate.py), so once results/runs/ is
complete this only regenerates the Markdown files, in a few seconds. From
nothing, every run takes about 1 hour 45 minutes on a laptop, an hour of it
CodeRankEmbed embedding; with a warm embedding cache (data/cache/) about 45
minutes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codelocator.data import load_subset  # noqa: E402
from codelocator.evaluate import run_experiment  # noqa: E402
from codelocator.metrics import aggregate  # noqa: E402

METHODS = ["bm25", "dense-minilm", "dense-coderank", "hybrid", "hybrid-minilm", "hybrid-hints",
           "hints", "hybrid-hints-depth50", "bm25-sum3", "dense-coderank-sum3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true", help="only rebuild tables and examples")
    ap.add_argument("--retag", action="store_true", help="recompute issue tags even if they exist")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    args = ap.parse_args()

    if not args.tables:
        instances = load_subset()
        for m in args.methods:
            t0 = time.perf_counter()
            rows = run_experiment(m, instances, verbose=False)
            s = aggregate(rows)
            print(f"{m:22s} n={s['n']}  Acc@1={100 * s['acc@1']:.1f}  MRR={100 * s['mrr']:.1f}  "
                  f"({time.perf_counter() - t0:.0f}s)")

    scripts = ["analysis.py", "examples.py"]
    if args.retag or not (ROOT / "results" / "issues.jsonl").exists():
        scripts.insert(0, "tag_issues.py")  # reads every snapshot, about 4 minutes
    for script in scripts:
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True,
                       stdout=subprocess.DEVNULL)
    # Function level: resumable like the file-level runs; --tables only rebuilds the table.
    subprocess.run([sys.executable, str(ROOT / "scripts" / "function_eval.py"),
                    *(["--tables"] if args.tables else [])], check=True, stdout=subprocess.DEVNULL)
    print("wrote results/tables.md, results/examples.md and results/functions.md")


if __name__ == "__main__":
    main()
