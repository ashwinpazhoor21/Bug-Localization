"""Tag every subset issue for the breakdown tables; writes results/issues.jsonl.

    python scripts/tag_issues.py

One row per issue: ``has_traceback``, ``names_gold_file`` (the report names a
gold file by path, traceback frame or module), ``overlap`` (share of the
report's terms found in the gold file, see codelocator/overlap.py) and the
number of indexed files. Only the issue text, the gold files and the snapshot
are needed, so the tags do not depend on any retrieval run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codelocator.chunker import is_skipped_path  # noqa: E402
from codelocator.data import load_subset, snapshot  # noqa: E402
from codelocator.overlap import gold_overlap  # noqa: E402
from codelocator.query import extract_hints, issue_tags  # noqa: E402

OUT = ROOT / "results" / "issues.jsonl"


def main() -> None:
    rows = []
    for inst in load_subset():
        files = {p: s for p, s in snapshot(inst).items() if not is_skipped_path(p)}
        hints = extract_hints(inst.problem_statement)
        rows.append({
            "instance_id": inst.instance_id,
            "repo": inst.repo,
            "gold": list(inst.gold_files),
            **issue_tags(inst.problem_statement, files, inst.gold_files),
            "overlap": round(gold_overlap(inst.problem_statement, inst.gold_files, files), 4),
            "n_frames": len(hints.frames),
            "n_files": len(files),
            "report_chars": len(inst.problem_statement),
        })
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} issues -> {OUT.relative_to(ROOT)}: "
          f"{sum(r['has_traceback'] for r in rows)} with a traceback, "
          f"{sum(r['names_gold_file'] for r in rows)} name a gold file")


if __name__ == "__main__":
    main()
