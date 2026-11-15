"""Choose the frozen evaluation subset and write it to subset.json.

Sampling is stratified by repository (same fraction from every repo) with a
fixed seed, so the subset is reproducible. Run once; every experiment then
reads subset.json.

    python scripts/make_subset.py --n 150
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from codelocator.data import DATASET, load_instances

OUT = Path(__file__).resolve().parent.parent / "subset.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="target subset size")
    ap.add_argument("--seed", type=int, default=410)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    instances = load_instances(args.dataset, args.split)
    usable = [i for i in instances if i.gold_files]  # fix touches >= 1 existing .py file
    by_repo: dict[str, list[str]] = defaultdict(list)
    for inst in usable:
        by_repo[inst.repo].append(inst.instance_id)

    rng = random.Random(args.seed)
    frac = min(1.0, args.n / len(usable))
    chosen: list[str] = []
    counts: dict[str, int] = {}
    for repo in sorted(by_repo):
        ids = sorted(by_repo[repo])
        rng.shuffle(ids)
        take = max(1, round(len(ids) * frac))
        chosen.extend(sorted(ids[:take]))
        counts[repo] = take

    OUT.write_text(json.dumps({
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "total_instances": len(instances),
        "usable_instances": len(usable),
        "per_repo": counts,
        "instance_ids": chosen,
    }, indent=2) + "\n")
    print(f"{len(instances)} instances, {len(usable)} usable, {len(chosen)} chosen -> {OUT.name}")
    for repo, c in counts.items():
        print(f"  {repo:30s} {c:4d} / {len(by_repo[repo])}")


if __name__ == "__main__":
    main()
