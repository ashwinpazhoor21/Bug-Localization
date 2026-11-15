"""Phase 1 done-check: clone repos, read each snapshot, confirm gold files exist.

    python scripts/verify_data.py           # full subset
    python scripts/verify_data.py --limit 5 # quick look
"""

from __future__ import annotations

import argparse
import sys

from codelocator.data import ensure_clone, ensure_commit, list_files, load_subset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    instances = load_subset()
    if args.limit:
        instances = instances[: args.limit]

    missing = 0
    for inst in instances:
        path = ensure_clone(inst.repo)
        ensure_commit(path, inst.base_commit)
        files = list_files(path, inst.base_commit)
        absent = [g for g in inst.gold_files if g not in files]
        missing += bool(absent)
        title = inst.problem_statement.strip().splitlines()[0][:70]
        status = "MISSING " + ", ".join(absent) if absent else "ok"
        print(f"{inst.instance_id:40s} {len(files):5d} .py  {status}")
        print(f"    {title}")
        print(f"    gold: {', '.join(inst.gold_files)}")

    print(f"\n{len(instances)} instances checked, {missing} with missing gold files")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
