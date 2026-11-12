"""Breakdown tables for the final results, written to results/tables.md.

    python scripts/analysis.py            # writes results/tables.md and prints it

Reads the saved runs (results/runs/*.jsonl) and the per-issue tags
(results/issues.jsonl, from scripts/tag_issues.py); nothing is re-run.

Tables: overall; paired differences with bootstrap confidence intervals;
by traceback presence; by report/gold-file word overlap; with the issues
whose report names the gold file removed; per repository; timing; and the
ablations (file aggregation, fusion weights).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codelocator.hybrid import RRF_K, rrf  # noqa: E402
from codelocator.metrics import KS, aggregate, instance_metrics  # noqa: E402

RUNS = ROOT / "results" / "runs"
TAGS = ROOT / "results" / "issues.jsonl"
OUT = ROOT / "results" / "tables.md"

MAIN = ["bm25", "dense-minilm", "dense-coderank", "hybrid", "hybrid-hints"]
EXTRA = ["hybrid-minilm", "hybrid-hints-depth50", "hints", "bm25-sum3", "dense-coderank-sum3"]  # overall tables only
COLS = [*(f"acc@{k}" for k in KS), "mrr", "map"]
COL_NAMES = {**{f"acc@{k}": f"Acc@{k}" for k in KS}, "mrr": "MRR", "map": "MAP"}
SEED = 410


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_runs() -> dict[str, dict[str, dict]]:
    """method -> instance_id -> row."""
    return {p.stem: {r["instance_id"]: r for r in load_jsonl(p)} for p in sorted(RUNS.glob("*.jsonl"))}


def md_table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def metric_rows(runs: dict[str, dict[str, dict]], methods: Sequence[str], ids: Sequence[str],
                cols: Sequence[str] = COLS) -> list[list[object]]:
    out = []
    for m in methods:
        s = aggregate([runs[m][i] for i in ids])
        out.append([m, s["n"], *(pct(s[c]) for c in cols)])
    return out


def split_table(runs, methods, groups: dict[str, list[str]], cols=("acc@1", "acc@5", "mrr")) -> str:
    """One row per method; for each group, the given metrics."""
    header = ["Method"] + [f"{COL_NAMES[c]} {g} (n={len(ids)})" for g, ids in groups.items() for c in cols]
    rows = []
    for m in methods:
        row: list[object] = [m]
        for ids in groups.values():
            s = aggregate([runs[m][i] for i in ids])
            row += [pct(s[c]) if s["n"] else "-" for c in cols]
        rows.append(row)
    return md_table(header, rows)


def bootstrap_diff(a: Sequence[float], b: Sequence[float], n: int = 10_000,
                   seed: int = SEED) -> tuple[float, float, float]:
    """Mean of a - b with a 95% paired bootstrap interval."""
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def diff_table(runs, pairs: Sequence[tuple[str, str]], ids: Sequence[str]) -> str:
    rows = []
    for a, b in pairs:
        cells: list[object] = [f"{a} vs {b}"]
        for c, key in (("acc@1", "acc@1"), ("acc@5", "acc@5"), ("mrr", "rr")):
            mean, lo, hi = bootstrap_diff([runs[a][i][key] for i in ids], [runs[b][i][key] for i in ids])
            cells.append(f"{100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        better = sum(runs[a][i]["first_rank"] < runs[b][i]["first_rank"] for i in ids)
        worse = sum(runs[a][i]["first_rank"] > runs[b][i]["first_rank"] for i in ids)
        cells.append(f"{better} / {worse}")
        rows.append(cells)
    return md_table(["Comparison", "ΔAcc@1", "ΔAcc@5", "ΔMRR", "gold ranked higher / lower"], rows)


def overlap_groups(tags: dict[str, dict], ids: Sequence[str]) -> tuple[dict[str, list[str]], list[float]]:
    """Split issues into thirds by report/gold-file overlap."""
    vals = sorted(tags[i]["overlap"] for i in ids)
    edges = [vals[len(vals) // 3], vals[2 * len(vals) // 3]]
    groups: dict[str, list[str]] = {"low": [], "mid": [], "high": []}
    for i in ids:
        v = tags[i]["overlap"]
        groups["low" if v < edges[0] else "mid" if v < edges[1] else "high"].append(i)
    return groups, edges


def gain_by_group(runs, groups: dict[str, list[str]], a: str, b: str) -> list[object]:
    cells: list[object] = [f"{a} − {b}"]
    for ids in groups.values():
        for key in ("acc@1", "rr"):
            mean, lo, hi = bootstrap_diff([runs[a][i][key] for i in ids], [runs[b][i][key] for i in ids])
            cells.append(f"{100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    return cells


def fuse_saved(runs, methods: Sequence[str], weights: Sequence[float], ids: Sequence[str],
               k: int = RRF_K, ties_to: int | None = None) -> dict:
    """Re-fuse saved top-50 lists (approximates a live run; exact for files ranked in the top 50).

    ``ties_to=i`` breaks equal fused scores by the rank in ``methods[i]``
    instead of by file name (what ``rrf`` does).
    """
    rows = []
    for i in ids:
        lists = [[t[0] for t in runs[m][i]["top"]] for m in methods]
        fused = rrf(lists, k, weights)
        if ties_to is not None:
            pos = {f: r for r, f in enumerate(lists[ties_to])}
            fused.sort(key=lambda x: (-round(x[1], 12), pos.get(x[0], math.inf), x[0]))
        rows.append(instance_metrics([f for f, _ in fused], runs[methods[0]][i]["gold"]))
    return aggregate(rows)


def count_top_ties(rows: Sequence[dict]) -> tuple[int, int, int]:
    """Issues whose two best fused scores are equal; how many involve and are won by the gold file."""
    ties = [r for r in rows if len(r["top"]) > 1 and abs(r["top"][0][1] - r["top"][1][1]) < 1e-9]
    with_gold = [r for r in ties if r["gold"][0] in (r["top"][0][0], r["top"][1][0])]
    return len(ties), len(with_gold), sum(r["top"][0][0] == r["gold"][0] for r in with_gold)


def timing_table(runs, methods, ids) -> str:
    rows = []
    for m in methods:
        rs = [runs[m][i] for i in ids]
        idx = sorted(r["index_s"] for r in rs)
        emb = sum(r.get("embedded", 0) for r in rs)
        rows.append([m, f"{sum(r['load_s'] for r in rs) / len(rs):.2f}", f"{sum(idx) / len(idx):.2f}",
                     f"{idx[len(idx) // 2]:.2f}", f"{sum(idx) / 60:.1f}",
                     f"{1000 * sum(r['query_s'] for r in rs) / len(rs):.0f}", emb or "-"])
    return md_table(["Method", "read+chunk s (mean)", "index s (mean)", "index s (median)",
                     "index total min", "query ms (mean)", "chunks embedded"], rows)


def build(runs: dict[str, dict[str, dict]], tags: dict[str, dict]) -> str:
    methods = [m for m in MAIN if m in runs]
    ids = sorted(set.intersection(*(set(runs[m]) for m in methods)) & set(tags))
    id_set = set(ids)
    out: list[str] = ["# Results tables", "",
                      f"Generated by `scripts/analysis.py` from `results/runs/` and `results/issues.jsonl`. "
                      f"All numbers in %. {len(ids)} issues unless stated otherwise.", ""]

    overall = methods + [m for m in EXTRA if m in runs and id_set <= runs[m].keys()]
    out += ["## Overall", "",
            "`hints` ranks only the files the report points at (path, traceback frame, module or a "
            "named function or class); every other file counts as not found. `hybrid-hints-depth50` "
            "and the two `-sum3` rows were added after the main runs (see the ablations).", "",
            md_table(["Method", "n", *(COL_NAMES[c] for c in COLS)], metric_rows(runs, overall, ids)), ""]

    pairs = [(a, b) for a, b in [("dense-coderank", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense-coderank"),
                                 ("hybrid-hints", "hybrid"), ("hybrid-hints", "bm25"),
                                 ("hybrid-hints-depth50", "hybrid")]
             if a in runs and b in runs]
    out += ["## Paired differences", "",
            "Mean per-issue difference, with a 95% paired bootstrap interval (10,000 resamples). "
            "The last column counts issues where the first method ranks the gold file higher / lower.", "",
            diff_table(runs, pairs, ids), ""]

    tb = {"with traceback": [i for i in ids if tags[i]["has_traceback"]],
          "without": [i for i in ids if not tags[i]["has_traceback"]]}
    out += ["## By traceback presence", "", split_table(runs, methods, tb), ""]

    groups, edges = overlap_groups(tags, ids)
    out += ["## By report/gold-file word overlap", "",
            f"Overlap = share of the report's distinct terms that also appear in the gold file. "
            f"Thirds: low < {edges[0]:.2f} <= mid < {edges[1]:.2f} <= high.", "",
            split_table(runs, methods, groups), "",
            "Gain over BM25 per overlap third (Acc@1 and MRR, with 95% bootstrap intervals):", "",
            md_table(["Comparison", *(f"{c} {g}" for g in groups for c in ("ΔAcc@1", "ΔMRR"))],
                     [gain_by_group(runs, groups, a, "bm25") for a in methods if a != "bm25"]), ""]

    hard = [i for i in ids if not tags[i]["names_gold_file"]]
    out += ["## Reports that name the gold file removed", "",
            f"{len(ids) - len(hard)} of {len(ids)} reports name a gold file by path or module; "
            f"the table below uses the other {len(hard)}.", "",
            md_table(["Method", "n", *(COL_NAMES[c] for c in COLS)], metric_rows(runs, overall, hard)), ""]

    by_repo: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        by_repo[runs[methods[0]][i]["repo"]].append(i)
    for metric in ("acc@1", "mrr"):
        rows = []
        for repo, rids in sorted(by_repo.items(), key=lambda x: (-len(x[1]), x[0])):
            rows.append([repo, len(rids), *(pct(aggregate([runs[m][i] for i in rids])[metric]) for m in methods)])
        out += [f"## Per repository ({COL_NAMES[metric]})", "", md_table(["Repository", "n", *methods], rows), ""]

    out += ["## Timing", "",
            "Seconds per issue on one laptop (Apple M-series, MPS). Dense index times are from the first, "
            "uncached run, so they include embedding every chunk not seen in an earlier snapshot; "
            "hybrid runs read all vectors from the cache.", "", timing_table(runs, methods, ids), ""]

    abl = [m for m in ("bm25", "bm25-sum3", "dense-coderank", "dense-coderank-sum3")
           if m in runs and id_set <= runs[m].keys()]
    if len(abl) > 2:
        out += ["## Ablation: file aggregation", "",
                "File score = best chunk (max, the default) or sum of the three best chunks (sum3).", "",
                md_table(["Method", "n", *(COL_NAMES[c] for c in COLS)], metric_rows(runs, abl, ids)), ""]

    parts = ["bm25", "dense-coderank"]
    if all(m in runs for m in parts):
        rows = []
        for w in [(1, 0), (1, 0.5), (1, 1), (0.5, 1), (0, 1)]:
            s = fuse_saved(runs, parts, w, ids)
            rows.append([" / ".join(f"{x:g}" for x in w), *(pct(s[c]) for c in COLS)])
            if w == (1, 1):
                for t, label in ((0, "BM25"), (1, "CodeRankEmbed")):
                    s = fuse_saved(runs, parts, w, ids, ties_to=t)
                    rows.append([f"1 / 1, ties to {label}", *(pct(s[c]) for c in COLS)])
        check = ""
        if "hybrid" in runs:
            a, b = aggregate([runs["hybrid"][i] for i in ids]), fuse_saved(runs, parts, (1, 1), ids)
            same = all(abs(a[f"acc@{k}"] - b[f"acc@{k}"]) < 1e-9 for k in KS)
            check = f" At 1 / 1 the live `hybrid` run {'gives the same' if same else 'gives different'} Acc@1–10."
        out += ["## Ablation: fusion weights (BM25 / CodeRankEmbed)", "",
                "Re-fused offline from the saved top-50 list of each run (weight 0 keeps one ranking). "
                "A file outside both top-50 lists is missing, which can only lower MRR and MAP slightly." + check
                + " The main runs use 1 / 1, fixed before any run; picking the best row here would be tuning "
                "on the test issues.", "",
                md_table(["Weights", *(COL_NAMES[c] for c in COLS)], rows), ""]
        if "hybrid" in runs:
            n, g, won = count_top_ties([runs["hybrid"][i] for i in ids])
            out += [f"With equal weights, a file ranked 1st by one list and 2nd by the other ties with the "
                    f"reverse. In the live `hybrid` run the two best files tie on {n} issues; the gold file "
                    f"is one of the pair in {g} of them and wins the tie (by file name) in {won}. The "
                    f"\"ties to\" rows break such ties by one component's rank instead.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = load_runs()
    tags = {r["instance_id"]: r for r in load_jsonl(TAGS)}
    text = build(runs, tags)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
