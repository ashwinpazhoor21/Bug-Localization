# Findings

150 SWE-bench Lite issues, one gold file each, file-level ranking. Every number
below comes from `results/tables.md` (regenerate with `python scripts/run_all.py`).
Intervals are 95% paired bootstrap intervals; with 150 issues a difference of a
few points is usually inside them.

## The hypothesis

> Fusing keyword and semantic rankings beats either alone, with the largest
> gain over BM25 on reports that share few words with the code.

**Hybrid beats BM25: yes, clearly.** BM25 + CodeRankEmbed with reciprocal rank
fusion reaches Acc@1 50.7 against 43.3 (+7.3, interval +1.3 to +14.0), Acc@5
82.0 against 71.3 and MRR 65.0 against 56.2. It ranks the gold file higher than
BM25 on 68 issues and lower on 15.

**Hybrid beats dense alone: not convincingly.** Against CodeRankEmbed alone the
hybrid is 0.7 points lower at Acc@1 (50.7 vs 51.3) and 3.3, 3.3 and 2.7 points
higher at Acc@3, Acc@5 and Acc@10; MRR is 65.0 vs 64.0. None of these
differences is outside its interval (Acc@5: -2.0 to +8.7). Part of the Acc@1
result is tie-breaking: with equal weights, a file ranked 1st by BM25 and 2nd
by the dense model ties exactly with the reverse, and 15 issues have such a
tie at the top. Ties are broken by file name, and the gold file wins only 4
of the 14 ties it is part of. Breaking them by either component's rank instead
gives Acc@1 52.0 or 52.7. With a weaker embedding model the picture is
different: BM25 + MiniLM (Acc@1 48.0) beats both of its parts (43.3 and 35.3).

**The gain is largest on low-overlap reports: no.** Splitting the issues into
thirds by how many of the report's terms appear in the gold file, the hybrid's
gain over BM25 is +6.0 / +4.0 / +12.0 Acc@1 and +9.7 / +6.5 / +10.1 MRR for the
low / mid / high thirds. The dense model alone shows the same pattern (+8.0 /
+4.0 / +11.4 MRR). Low-overlap reports are hard for every method (the best main method
reaches Acc@1 40.0 in that third), and semantic search does not close the gap. The thirds
have 50 issues each and the intervals overlap, so the data does not show the
gain growing as overlap falls; if anything it is larger on high-overlap reports.

So the hypothesis holds only in its weak form: fusion is a large, reliable
improvement over BM25, but most of that improvement already comes from the
code embedding model, and it is not concentrated on reports with little word
overlap.

## Other results

- **Easy cases.** 43 of the 150 reports name a gold file by path, traceback frame or module. Without them BM25, the dense models and the plain hybrids lose 4 to 9 points of Acc@1 (the hint-based methods lose 13 to 14), and the order of the main methods stays the same: CodeRankEmbed 44.9, hybrid 42.1, BM25 38.3 at Acc@1; hybrid 78.5, CodeRankEmbed 74.8, BM25 68.2 at Acc@5.
- **Report hints hurt as first implemented.** Adding the hint ranking as a third RRF input lowers Acc@1 to 49.3 (Acc@5 rises to 84.0). The hinted files were often a package `__init__.py` or an exceptions module named by an import or a dotted exception name, and a hinted file ranked far down both other lists still collected two small RRF terms, enough to pass the gold file. Cutting the BM25 and dense lists at 50 files before fusing (`hybrid-hints-depth50`, added after seeing these results) gives Acc@1 52.0, Acc@5 85.3, MRR 66.4. On the 107 reports that do not name the gold file, hints lower Acc@1 under either setting (35.5 and 39.3 vs 42.1 for plain hybrid).
- **Tracebacks.** BM25 does worse on the 25 reports with a traceback (Acc@1 36.0 vs 44.8 without): the frames add many terms that match the calling files. CodeRankEmbed does best there (72.0), and fusing with BM25 pulls it down (60.0).
- **Aggregation ablation.** Scoring a file by the sum of its three best chunks instead of its best chunk helps both retrievers: BM25 Acc@1 48.7 vs 43.3, CodeRankEmbed 53.3 vs 51.3 (Acc@5 84.0 vs 78.7). The max rule was chosen to match the SweRank setup; sum3 was not tried inside the hybrid.
- **Fusion weights.** Re-fusing the saved lists with unequal weights gives higher Acc@1 than 1 / 1 in both directions (52.7 with BM25 weighted 1 and dense 0.5, 55.3 with 0.5 and 1), consistent with the tie effect above. These weights are picked on the test issues, so they are optimistic.
- **Repositories.** django (57 issues) and sympy (38) dominate the overall numbers. On django the hybrid has the best MRR (71.6 vs 67.7 for CodeRankEmbed); on sympy CodeRankEmbed alone is better (66.7 vs 62.2). pytest and pylint are hard for every method.
- **Comparison with published numbers.** BM25 (Acc@1 43.3, Acc@5 71.3) is above the SweRank paper's BM25 on all of Lite (38.7, 61.7). CodeRankEmbed matches the published Acc@1 (51.3 vs 52.6) and is 6 points lower at Acc@5 (78.7 vs 84.7). The subsets differ.
- **Cost.** On one Apple-silicon laptop, BM25 indexes a snapshot in about 1 s. Embedding all 147K distinct chunks takes about 6 minutes with MiniLM and about 55 minutes with CodeRankEmbed; after that every run reads vectors from the cache, and a hybrid run over all 150 issues takes about 7 minutes (a CodeRankEmbed search, including encoding the report, takes about 0.1 s).

## Function level

`results/functions.md`, added after the file-level results (nothing tuned).
140 issues have at least one changed function. Finding the function is much
harder than finding the file: the hybrid puts every gold function first on
29.3% of issues (50.7% for the file). CodeRankEmbed's lead over BM25 is gone
at this level (MRR 36.7 vs 35.7), and the hybrid is best on every metric. It
beats CodeRankEmbed alone on MRR by +5.3 (interval +1.0 to +9.8), the only
gain over the dense model in this project whose interval excludes zero.
CodeRankEmbed is close to its published function-level numbers (Acc@5 47.9
vs 51.8); BM25 is far above SweRank's (45.7 vs 31.8).

## Limitations

- 150 issues with one gold file each; most differences between the stronger methods are within noise.
- The embedding models may have seen these repositories during training.
- The tags are heuristics. `names_gold_file` uses the same path and module matching as the hints, and the overlap score counts terms over the whole gold file, so long files get high overlap more easily.
- `hybrid-hints-depth50`, the sum3 variants and the weight sweep were all evaluated on the same issues that motivated them.
