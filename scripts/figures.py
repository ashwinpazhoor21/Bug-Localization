"""Figures for the report, drawn from the saved runs; writes report/figures/*.png.

    pip install -e ".[figures]"
    python scripts/figures.py

Like scripts/analysis.py, this only reads results/runs/*.jsonl and
results/issues.jsonl; nothing is re-run.

    acc_at_k.png          Acc@k for k = 1, 3, 5, 10, one line per main method
    gain_by_overlap.png   MRR gain over BM25 by report/gold-file word overlap,
                          with 95% paired bootstrap intervals
    easy_removed.png      Acc@1 and Acc@5 on all issues vs. without the reports
                          that name the gold file
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis import TAGS, bootstrap_diff, load_jsonl, load_runs, overlap_groups  # noqa: E402
from codelocator.metrics import KS, aggregate  # noqa: E402

OUT = ROOT / "report" / "figures"

# Each method keeps one color in every figure.
METHODS = {
    "hybrid": ("Hybrid (BM25 + CodeRankEmbed)", "#2a78d6"),
    "dense-coderank": ("CodeRankEmbed", "#eb6834"),
    "bm25": ("BM25", "#1baf7a"),
    "dense-minilm": ("MiniLM", "#eda100"),
    "hybrid-hints": ("Hybrid + hints", "#e87ba4"),
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def label(m: str) -> str:
    return METHODS[m][0]


def color(m: str) -> str:
    return METHODS[m][1]


def acc_at_k(runs) -> plt.Figure:
    ids = sorted(set.intersection(*(set(runs[m]) for m in METHODS)))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in METHODS:
        s = aggregate([runs[m][i] for i in ids])
        ys = [100 * s[f"acc@{k}"] for k in KS]
        ax.plot(range(len(KS)), ys, color=color(m), linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label(m), clip_on=False)
    ax.set_xticks(range(len(KS)), [f"Acc@{k}" for k in KS])
    ax.set_xlim(-0.15, len(KS) - 0.85)
    ax.set_ylim(30, 95)
    ax.set_ylabel("% of issues with the gold file in the top k")
    ax.set_title(f"Gold file found in the top k ({len(ids)} SWE-bench Lite issues)")
    ax.legend(loc="lower right", handlelength=2.5)
    fig.tight_layout()
    return fig


def gain_by_overlap(runs, tags) -> plt.Figure:
    ids = sorted(set(runs["bm25"]) & set(tags))
    groups, edges = overlap_groups(tags, ids)
    names = {"low": f"Low overlap\n(< {edges[0]:.2f})", "mid": f"Mid\n({edges[0]:.2f}–{edges[1]:.2f})",
             "high": f"High overlap\n(≥ {edges[1]:.2f})"}
    compare = ["hybrid", "dense-coderank"]
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for j, m in enumerate(compare):
        for g, (name, gids) in enumerate(groups.items()):
            mean, lo, hi = bootstrap_diff([runs[m][i]["rr"] for i in gids], [runs["bm25"][i]["rr"] for i in gids])
            x = g + (j - 0.5) * (width + 0.04)
            ax.bar(x, 100 * mean, width, color=color(m), label=label(m) if g == 0 else None)
            ax.errorbar(x, 100 * mean, yerr=[[100 * (mean - lo)], [100 * (hi - mean)]],
                        color=INK_2, linewidth=1.2, capsize=4)
            ax.annotate(f"{100 * mean:+.1f}", (x, 100 * hi), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xticks(range(len(groups)), [names[k] for k in groups])
    ax.set_ylabel("MRR gain over BM25 (points, 95% interval)")
    n = len(next(iter(groups.values())))
    ax.set_ylim(-8, 27)
    ax.set_title(f"MRR gain over BM25 by report/gold-file word overlap ({n} issues per third)", fontsize=10.5)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def easy_removed(runs, tags) -> plt.Figure:
    main = ["hybrid", "dense-coderank", "bm25", "dense-minilm", "hybrid-hints"]
    all_ids = sorted(set(runs["bm25"]) & set(tags))
    hard = [i for i in all_ids if not tags[i]["names_gold_file"]]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True)
    for ax, key in zip(axes, ("acc@1", "acc@5")):
        for y, m in enumerate(reversed(main)):
            a = 100 * aggregate([runs[m][i] for i in all_ids])[key]
            b = 100 * aggregate([runs[m][i] for i in hard])[key]
            ax.plot([b, a], [y, y], color=GRID, linewidth=3, solid_capstyle="round", zorder=1)
            ax.scatter([a], [y], s=70, color=SURFACE, edgecolor=color(m), linewidth=2, zorder=2)
            ax.scatter([b], [y], s=70, color=color(m), edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.annotate(f"{b:.1f}", (b, y), xytext=(0, -14), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
        ax.set_title(key.replace("acc", "Acc"))
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(main) - 0.4)
    axes[0].set_yticks(range(len(main)), [label(m) for m in reversed(main)])
    axes[0].set_xlim(25, 60)
    axes[1].set_xlim(60, 90)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=SURFACE,
                   markeredgecolor=INK_2, markeredgewidth=2, label=f"All {len(all_ids)} issues"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=INK_2,
                   label=f"The {len(hard)} reports that don't name the gold file"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Removing the easy cases", x=0.02, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def main() -> None:
    runs = load_runs()
    tags = {r["instance_id"]: r for r in load_jsonl(TAGS)}
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "acc_at_k.png": acc_at_k(runs),
        "gain_by_overlap.png": gain_by_overlap(runs, tags),
        "easy_removed.png": easy_removed(runs, tags),
    }
    for name, fig in figures.items():
        fig.savefig(OUT / name, dpi=200, metadata={"Software": None})
        plt.close(fig)
        print(f"wrote {(OUT / name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
