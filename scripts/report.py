"""Print comparison tables from saved runs in results/runs/*.jsonl.

    python scripts/report.py              # overall table, one row per method
    python scripts/report.py --by-repo    # plus one table per method broken down by repo
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from codelocator.metrics import KS, aggregate

RUNS = Path(__file__).resolve().parent.parent / "results" / "runs"
COLS = [*(f"acc@{k}" for k in KS), "mrr", "map"]


def load_runs() -> dict[str, list[dict]]:
    return {p.stem: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            for p in sorted(RUNS.glob("*.jsonl"))}


def table(rows_by_name: dict[str, list[dict]], label: str) -> str:
    head = f"| {label} | n | " + " | ".join(c.replace("acc", "Acc").upper() if c in ("mrr", "map")
                                             else c.replace("acc", "Acc") for c in COLS) + " |"
    lines = [head, "|" + "---|" * (len(COLS) + 2)]
    for name, rows in rows_by_name.items():
        s = aggregate(rows)
        if s["n"]:
            lines.append(f"| {name} | {s['n']} | " + " | ".join(f"{100 * s[c]:.1f}" for c in COLS) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-repo", action="store_true")
    args = ap.parse_args()

    runs = load_runs()
    if not runs:
        print(f"no runs in {RUNS}")
        return
    # Compare methods only on issues every method has finished.
    common = set.intersection(*({r["instance_id"] for r in rows} for rows in runs.values()))
    runs_common = {m: [r for r in rows if r["instance_id"] in common] for m, rows in runs.items()}
    print(f"All numbers in %. Issues evaluated by every method: {len(common)}\n")
    print(table(runs_common, "Method"))

    if args.by_repo:
        for method, rows in runs_common.items():
            by_repo: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                by_repo[r["repo"]].append(r)
            print(f"\n**{method}** by repository\n")
            print(table(dict(sorted(by_repo.items())), "Repository"))


if __name__ == "__main__":
    main()
