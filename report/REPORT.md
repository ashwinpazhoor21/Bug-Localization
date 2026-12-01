# CodeLocator: Keyword, Semantic and Hybrid Retrieval for Bug Localization

Ashwin Pazhoor (`pazhoor2`) · CS 410 Text Information Systems, Fall 2026 ·
University of Illinois Urbana-Champaign

Code: https://github.com/ashwinpazhoor21/Bug-Localization

## Abstract

Given a bug report, which file in the repository needs the fix? I treat this
as a retrieval problem and compare three ways of ranking a repository's
Python files against the report: BM25 over function-sized chunks with a
tokenizer that splits code identifiers, dense retrieval with two pretrained
embedding models (a general one, all-MiniLM-L6-v2, and a code search model,
CodeRankEmbed), and a hybrid that fuses BM25 and dense rankings with
reciprocal rank fusion, optionally with location hints pulled from the report.
On 150 issues from SWE-bench Lite, the hybrid puts the fixed file first for
50.7% of issues and in the top 5 for 82.0%, against 43.3% and 71.3% for BM25.
That gain over BM25 is clear (Acc@5 +10.7, 95% interval +5.3 to +16.0), but
the hybrid is not reliably better than CodeRankEmbed alone (Acc@1 51.3,
Acc@5 78.7), and its gain over BM25 is not largest on reports that share few
words with the code, which was the second half of my hypothesis. Ranking
functions instead of files changes one part of that picture: there the
hybrid beats CodeRankEmbed alone (MRR 42.0 vs 36.7, interval +1.0 to +9.8). I also
built the system into a command-line tool and a small web app that index
any Python repository incrementally and search it in a few seconds.

## 1. Introduction

A large share of the time spent on a bug goes into finding where it lives.
A report says what went wrong ("`set_visible(False)` has no effect on 3D
axes") in the words of the person who hit it, and the developer has to map
that onto files they may never have opened. Information retrieval has a long
history with this problem: treat the report as the query and the source
files as the documents, and rank (Zhou et al., 2012).

The problem is a hard fit for plain keyword matching. Reports and code use
different vocabularies: code uses `snake_case` and `camelCase` identifiers, and
reports use prose, stack traces, and code snippets that often mention the
*calling* code rather than the buggy code. Pretrained embedding models promise
to close part of that gap, and recent work shows a code search model beating
BM25 on real GitHub issues by a wide margin (Reddy et al., 2025). Keyword
matching still has strengths, though: when a report mentions an exact
identifier or file name, BM25 finds it immediately.

That leads to the question this project asks:

> Does fusing keyword and semantic rankings beat either one alone, and is the
> gain over BM25 largest on reports that share few words with the code?

The contributions are:

1. An evaluation harness over 150 SWE-bench Lite issues that reads each
   repository at the exact pre-fix commit straight from git objects, scores
   every method with the same metrics and saves per-issue results so every
   table can be rebuilt without re-running retrieval.
2. A comparison of BM25, two embedding models, and their fusion, at the file
   and the function level, with paired bootstrap intervals, a split by report/code word overlap to test the
   second half of the hypothesis, and a version of every result with the easy
   cases (reports that name the fixed file) removed.
3. An analysis of where fusion and report hints help and hurt, including a
   tie-breaking effect in reciprocal rank fusion that moves Acc@1 by two
   points.
4. A usable tool: `codelocator index` / `search` / `show` / `ui`, with an
   incremental index and an embedding cache, tested on repositories outside
   the evaluation set.

## 2. Related work

**IR-based bug localization.** BugLocator (Zhou et al., 2012) ranks source
files against a report with a revised vector space model, adds a prior for
larger files, and uses similar past reports. Ye et al. (2014) learn a ranking
over many features: lexical similarity, API documentation, the file's bug-fix
history and its change recency. Both use older Java datasets and need
project history. This project uses only the report and the code at one
commit, which is what a developer has when a new issue arrives.

**Benchmarks.** SWE-bench (Jimenez et al., 2024) pairs real GitHub issues from
12 Python projects with the pull requests that fixed them. It was built to
evaluate patch generation, but the gold patch also gives exact locations, so it
works as a localization benchmark. SWE-bench Lite is a 300-issue subset with
self-contained, mostly single-file fixes.

**Dense code retrieval.** SweRank (Reddy et al., 2025) evaluates code
retrievers for issue localization on SWE-bench Lite at file and function level.
It reports BM25 at 38.7% file Acc@1 and CodeRankEmbed (Suresh et al., 2024), a
137M-parameter code search model, at 52.6%, and trains its own retriever and
reranker on top. I use its metric definition (a hit needs every gold file in
the top k) and its aggregation (a file scores as its best function), so my
BM25 and CodeRankEmbed numbers can be compared to the published ones.

**Rank fusion.** Reciprocal rank fusion (Cormack et al., 2009) combines
rankings by summing 1 / (k + rank) over the lists a document appears in. It
only uses ranks, which makes it a natural fit here: BM25 scores are unbounded
and cosine similarities lie in [−1, 1], so adding raw scores needs per-query
calibration.

## 3. Data

**Issues.** SWE-bench Lite has 300 issues from 12 repositories. For each issue
I use the report text (`problem_statement`), the commit the fix was made
against (`base_commit`) and the fix (`patch`, which excludes test changes).
The gold files are the existing `.py` files the patch modifies; newly created
files and non-Python files are dropped since no ranking could contain them.

**Subset.** To keep the embedding runs feasible on one laptop, all experiments
use a frozen subset of 150 issues, drawn with seed 410 by taking half of each
repository's issues so every project keeps its share:

| Repository | Issues | Repository | Issues |
|---|---|---|---|
| django/django | 57 | astropy/astropy | 3 |
| sympy/sympy | 38 | psf/requests | 3 |
| matplotlib/matplotlib | 12 | pylint-dev/pylint | 3 |
| scikit-learn/scikit-learn | 12 | mwaskom/seaborn | 2 |
| pytest-dev/pytest | 8 | pallets/flask | 2 |
| sphinx-doc/sphinx | 8 | pydata/xarray | 2 |

Every issue in the subset has exactly one gold file, so "Acc@k" simply means
"the fixed file is in the top k". Django is 38% of the subset, which matters
when reading the overall numbers.

**Reading the code.** Each issue is a different commit, so 150 issues means 150
repository snapshots. The repositories are kept as bare git clones (about
1.7 GB for all 12) and files are read straight from git objects at the base
commit, one `git cat-file --batch` call per snapshot. Nothing is checked out,
so many commits of the same repository can be read side by side, and git blob
IDs double as content hashes. A check script confirms that all 150 gold files
exist at their base commits.

**Tags.** To split the results, every issue gets three tags
(`scripts/tag_issues.py`):

- `has_traceback`: the report contains a Python traceback (25 of 150).
- `names_gold_file`: the report names the gold file by path, traceback frame
  or module (43 of 150). These are the "easy" cases.
- `overlap`: the share of the report's distinct terms (after tokenization)
  that also appear in the gold file. It ranges from 0.06 to 0.92, median 0.46.
  The issues are split into thirds at 0.41 and 0.53.

## 4. Method

All methods share the same pipeline: split each file into chunks, score every
chunk against the report, and give each file the score of its best chunk.
Every method is registered by name in `codelocator/methods.py`, and the
evaluation, the CLI and the web app all build retrievers through that
registry, so the numbers in this report come from the same code a user runs.

```
report ──► tokenizer ──► BM25 over chunks ─────────┐
   │                                                ├─► RRF (k = 60) ──► ranked files
   ├─────► embedding model ──► cosine over chunks ──┤
   │                                                │
   └─────► hint extractor ──► hinted files ─────────┘ (hybrid-hints only)
```

**Chunking** (`codelocator/chunker.py`). Each function or method, with its
decorators, is one chunk. A class also gets a header chunk with the lines its
methods don't cover (signature, docstring, class attributes), and a module
gets one chunk for its imports and other top-level code. Nested functions stay
inside their parent. A file that doesn't parse becomes one whole-file chunk
(15 files across all snapshots), and chunks over 50,000 characters are cut at
a line boundary; that cap only touches generated data tables. Test files and
vendored code are not indexed: no gold file in SWE-bench Lite is in either.
Across the 150 snapshots this gives 1.64 million chunks.

**Tokenizer** (`codelocator/tokenizer.py`). Identifiers are split on
`snake_case` and `camelCase` boundaries and the full identifier is kept too, so
`parseHttpDate`, `parse_http_date` and "parse the HTTP date" share terms.
Everything is lowercased, and Python keywords, English stopwords, numbers and
one-letter tokens are dropped. Repeated terms are kept so BM25 can count them.

**BM25** (`codelocator/bm25.py`). Each chunk is indexed as its file path, its
dotted symbol name and its code, so a report that mentions `query.py` or
`QuerySet` matches those directly. I use `bm25s` with k1 = 1.2 and b = 0.75.

**Dense retrieval** (`codelocator/dense.py`). Each chunk is embedded as its
file path on one line followed by its code. Two models:

| | all-MiniLM-L6-v2 | CodeRankEmbed |
|---|---|---|
| Trained for | General sentence similarity | Code search |
| Parameters | 22M | 137M |
| Token cap used | 256 (11% of chunks truncated) | 1024 (0.6% truncated) |
| Query prefix | none | `Represent this query for searching relevant code: ` |

Truncation keeps the start of the chunk, where the signature and docstring
are. Vectors are normalized, so a search is one matrix product.

Consecutive commits of a repository share almost all their functions: the
1.64M chunks contain only 146.8K distinct texts. An on-disk cache
(`codelocator/cache.py`) keys each vector by a hash of the exact text, under
a namespace for the model and its settings, so a function is embedded once
no matter how many snapshots contain it. This cuts the embedding work by a
factor of 11 and made a CodeRankEmbed run over all 150 issues take about 55
minutes from cold and 4 minutes after that.

**Fusion** (`codelocator/hybrid.py`). The hybrid ranks files by reciprocal
rank fusion:

    score(f) = Σᵢ wᵢ / (60 + rankᵢ(f))

summed over the component rankings that contain file f. The default `hybrid`
fuses BM25 and CodeRankEmbed with equal weights; `hybrid-minilm` uses MiniLM
instead. The weights and k = 60 were fixed before any run.

**Report hints** (`codelocator/query.py`). Many reports point at code
explicitly. The hint extractor pulls out traceback frames (standard and
IPython), file paths, dotted module names, and identifiers in backticks or
code blocks, and resolves each to files in the snapshot (suffix match on
paths, modules to files, and the file that defines a named class or
function). Traceback frames are weighted toward the deepest one, which is
usually closest to the bug. The hinted files form a third ranking, which
`hybrid-hints` fuses with weight 1 alongside BM25 and CodeRankEmbed. `hints`
alone ranks only the hinted files.

## 5. Evaluation setup

For each issue the method ranks every indexed file in the snapshot, and I
record the rank of the gold file. The metrics follow SweRank:

- **Acc@k** for k = 1, 3, 5, 10: the share of issues with every gold file in
  the top k. With one gold file per issue this is the hit rate at k.
- **MRR:** mean of 1 / rank of the first gold file (0 if it isn't ranked).
- **MAP:** mean average precision. With one gold file it equals MRR, so the
  report quotes MRR only.

Every run writes one JSON line per issue (`results/runs/<method>.jsonl`) with
its metrics, top 50 files and timings. All tables are rebuilt from those
files by `scripts/analysis.py`; `python scripts/run_all.py --tables`
regenerates `results/tables.md` without re-running retrieval, and a clean
clone of the repository reproduces it byte for byte.

**Comparisons.** Differences between two methods are paired over the same
issues, and I report a 95% interval from a paired bootstrap (10,000
resamples of the 150 issues). With 150 issues, a difference of a few points
is usually inside the interval, so I only call a difference real when its
interval excludes zero.

**Function level.** Section 6.7 also ranks the functions themselves, the
other level SweRank reports. A function is a function or method chunk, named
`file::Class.method`; class headers and module-level code are left out. The
gold functions are those whose lines the fix changes: a removed or edited line
belongs to the function that contains it, and an added line belongs to a
function only if the lines on both sides of it are inside that function, so a
fix that only adds a new method has no gold function. That leaves 140 of the
150 issues (SweRank keeps 274 of 300 by the same rule), 15 of them with more
than one gold function, and Acc@k again needs all of them in the top k. Each
method scores functions by their chunk score, and the hybrid fuses the two
function rankings with the same RRF and k = 60. Nothing was tuned for this
level, but it was added after the file-level results were known.

**Post-hoc variants.** Three kinds of runs were added after seeing the main
results: `hybrid-hints-depth50`, the `sum3` aggregation ablation and the
fusion-weight sweep. They are evaluated on the same issues that motivated
them, so their numbers are optimistic, and they are marked as post-hoc
wherever they appear.

## 6. Results

### 6.1 Overall

| Method | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 43.3 | 65.3 | 71.3 | 80.7 | 56.2 |
| MiniLM | 35.3 | 62.0 | 71.3 | 81.3 | 51.5 |
| CodeRankEmbed | **51.3** | 72.7 | 78.7 | 87.3 | 64.0 |
| Hybrid (BM25 + CodeRankEmbed) | 50.7 | 76.0 | 82.0 | **90.0** | **65.0** |
| Hybrid + hints | 49.3 | **76.7** | **84.0** | 89.3 | 64.5 |
| Hybrid (BM25 + MiniLM) | 48.0 | 70.0 | 78.7 | 88.0 | 61.4 |
| Hints only | 28.7 | 42.0 | 45.3 | 48.0 | 35.5 |

All numbers in %, 150 issues. Hints only ranks just the files the report
points at, so it can't reach above 48%.

![Acc@k for the five main methods](figures/acc_at_k.png)

*Figure 1. Share of issues with the gold file in the top k.*

Both of my baselines land near the published ones. BM25 reaches 43.3 Acc@1
and 71.3 Acc@5, above SweRank's 38.7 and 61.7 for BM25 on Lite;
indexing the path and symbol name with each chunk and splitting identifiers
probably account for some of the difference. CodeRankEmbed matches the
published Acc@1 (51.3 vs 52.6) and is 6 points lower at Acc@5 (78.7 vs 84.7).
The subsets differ (SweRank uses 274 of the 300 issues, I use 150), so these
are sanity checks rather than exact comparisons.

The general-purpose MiniLM model is the weakest at Acc@1, below BM25, and ties
it at Acc@5. The code model is far stronger: domain matters more than having
"semantic" retrieval at all.

### 6.2 Paired differences

| Comparison | ΔAcc@1 | ΔAcc@5 | ΔMRR | Gold ranked higher / lower |
|---|---|---|---|---|
| CodeRankEmbed vs BM25 | +8.0 [−0.7, +16.7] | +7.3 [+0.7, +14.0] | +7.8 [+1.8, +14.0] | 59 / 34 |
| Hybrid vs BM25 | +7.3 [+1.3, +14.0] | +10.7 [+5.3, +16.0] | +8.8 [+4.9, +12.9] | 68 / 15 |
| Hybrid vs CodeRankEmbed | −0.7 [−7.3, +6.7] | +3.3 [−2.0, +8.7] | +1.0 [−3.7, +5.7] | 41 / 32 |
| Hybrid + hints vs Hybrid | −1.3 [−7.3, +4.7] | +2.0 [−2.7, +7.3] | −0.4 [−4.1, +3.2] | 23 / 36 |

Mean per-issue difference in points, with 95% paired bootstrap intervals.

The hybrid's gain over BM25 is the most reliable result in the project: every
interval excludes zero, and the hybrid ranks the gold file higher on 68 issues
and lower on only 15. CodeRankEmbed alone also beats BM25, but less
consistently (59 / 34). Against CodeRankEmbed alone, the hybrid is slightly
ahead below the top spot and slightly behind at Acc@1, and none of those
differences is outside its interval.

### 6.3 Word overlap

The second half of the hypothesis predicts the largest gain over BM25 where
the report and the gold file share the fewest words.

| Method | Acc@1 low | Acc@1 mid | Acc@1 high | MRR low | MRR mid | MRR high |
|---|---|---|---|---|---|---|
| BM25 | 34.0 | 38.0 | 58.0 | 45.6 | 52.3 | 70.7 |
| CodeRankEmbed | 38.0 | 44.0 | 72.0 | 53.6 | 56.3 | 82.1 |
| Hybrid | 40.0 | 42.0 | 70.0 | 55.4 | 58.8 | 80.8 |

50 issues per third (low < 0.41 ≤ mid < 0.53 ≤ high).

![MRR gain over BM25 by overlap third](figures/gain_by_overlap.png)

*Figure 2. MRR gain over BM25 for the hybrid and CodeRankEmbed in each
overlap third, with 95% paired bootstrap intervals.*

It does not hold. The hybrid's MRR gain over BM25 is +9.7 on low-overlap
reports, +6.5 on mid and +10.1 on high; CodeRankEmbed alone shows the same
shape (+8.0 / +4.0 / +11.4). The intervals overlap heavily, so the data can't
say the gain varies with overlap at all, but if anything it is larger on
high-overlap reports. Low-overlap reports are hard for every method: the best of
the main methods reaches 40% Acc@1 there, against 70 to 72% for the hybrid and
CodeRankEmbed on high-overlap reports.

### 6.4 Removing the easy cases

43 of the 150 reports name the gold file outright, by path, traceback frame or
module. These could inflate every method's score, and they are also the cases
where a model that has seen the repository during training has the most to
gain.

![Acc@1 and Acc@5 with and without the reports that name the gold file](figures/easy_removed.png)

*Figure 3. Each method on all 150 issues (open circles) and on the 107 reports
that don't name the gold file (filled circles, labeled).*

| Method (107 issues) | Acc@1 | Acc@5 | MRR |
|---|---|---|---|
| BM25 | 38.3 | 68.2 | 51.4 |
| CodeRankEmbed | **44.9** | 74.8 | 58.4 |
| Hybrid | 42.1 | **78.5** | **58.7** |
| Hybrid + hints | 35.5 | 77.6 | 54.3 |

Without them, BM25, the dense models and the plain hybrids lose 4 to 9 points
of Acc@1, and the order of the main methods stays the same. The two hint-based
methods lose 13 to 14 points: on the hard reports, hints are mostly noise.

### 6.5 Other breakdowns

**Tracebacks.** On the 25 reports with a traceback, BM25 drops to 36.0 Acc@1
(44.8 without): the frames add many identifiers that match the *calling*
files. CodeRankEmbed does best there (72.0), and fusing with BM25 pulls it
down to 60.0.

**Repositories.** Django and sympy are 95 of the 150 issues. On django the
hybrid has the best MRR (71.6 vs 67.7 for CodeRankEmbed); on sympy
CodeRankEmbed alone is better (66.7 vs 62.2). Pytest (8 issues) and pylint (3)
are hard for every method, with Acc@1 at or below 25%.

### 6.6 Ablations (post-hoc)

**File aggregation.** Scoring a file by the sum of its three best chunks
instead of its single best chunk helps both retrievers: BM25 Acc@1 48.7 vs
43.3, CodeRankEmbed 53.3 vs 51.3 and Acc@5 84.0 vs 78.7. I kept the max rule
for the main runs to match SweRank; sum3 was not tried inside the hybrid.

**Fusion weights.** Re-fusing the saved top-50 lists offline:

| BM25 / CodeRankEmbed weights | Acc@1 | Acc@5 | MRR |
|---|---|---|---|
| 1 / 0 (BM25) | 43.3 | 71.3 | 56.2 |
| 1 / 0.5 | 52.7 | 80.7 | 65.1 |
| 1 / 1 (main runs) | 50.7 | 82.0 | 65.0 |
| 1 / 1, ties broken by BM25 rank | 52.0 | 82.0 | 65.6 |
| 1 / 1, ties broken by CodeRankEmbed rank | 52.7 | 82.0 | 65.9 |
| 0.5 / 1 | 55.3 | 80.7 | 67.3 |
| 0 / 1 (CodeRankEmbed) | 51.3 | 78.7 | 64.0 |

Unequal weights in *either* direction beat equal weights at Acc@1, which
points at ties rather than at one retriever deserving more weight (Section
7.2). Picking the best row here would be tuning on the test issues.

**Hint depth.** Cutting the BM25 and CodeRankEmbed lists at 50 files before
fusing with hints (`hybrid-hints-depth50`) gives Acc@1 52.0, Acc@5 85.3 and
MRR 66.4, the best of any run, but it was designed after looking at the
hint failures and it still loses to the plain hybrid on the 107 hard reports
(Acc@1 39.3 vs 42.1).

### 6.7 Function level

| Method (140 issues) | Acc@1 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|
| BM25 | 25.0 | 45.7 | 55.7 | 35.7 |
| MiniLM | 17.9 | 27.9 | 39.3 | 26.4 |
| CodeRankEmbed | 24.3 | 47.9 | 56.4 | 36.7 |
| Hybrid (BM25 + CodeRankEmbed) | **29.3** | **50.7** | **57.9** | **42.0** |
| Hybrid (BM25 + MiniLM) | 20.7 | 41.4 | 56.4 | 32.8 |

| Comparison | ΔAcc@1 | ΔAcc@5 | ΔMRR | First gold function higher / lower |
|---|---|---|---|---|
| Hybrid vs BM25 | +4.3 [−1.4, +10.0] | +5.0 [−0.7, +10.7] | +6.3 [+2.1, +10.5] | 72 / 29 |
| Hybrid vs CodeRankEmbed | +5.0 [−0.7, +11.4] | +2.9 [−2.9, +8.6] | +5.3 [+1.0, +9.8] | 65 / 39 |
| CodeRankEmbed vs BM25 | −0.7 [−7.9, +5.7] | +2.1 [−5.0, +9.3] | +1.0 [−4.5, +6.5] | 63 / 53 |

Finding the function is much harder than finding the file: the best method
puts every gold function first for 29% of issues, against 51% for the file.
The order of the methods also changes. CodeRankEmbed's lead over BM25
disappears (MRR 36.7 vs 35.7), and the hybrid is the best method on every
metric. Its MRR gain over CodeRankEmbed alone (+5.3) is the one gain over
the dense model in this project whose interval excludes zero. CodeRankEmbed
is close to its published function-level numbers (Acc@5 47.9 vs 51.8, Acc@10
56.4 vs 58.8); BM25 is far above SweRank's (45.7 vs 31.8 at Acc@5), probably
because each chunk is indexed with its file path and symbol name.

## 7. Discussion

### 7.1 The hypothesis

The hypothesis holds only in its weak form. Fusion is a large and reliable
improvement over BM25 (+10.7 Acc@5, gold ranked higher on 68 issues and lower
on 15), but most of that improvement already comes from the code embedding
model on its own, and it is not concentrated on reports with little word
overlap. The picture depends on the dense model: with the weaker MiniLM,
fusion beats both of its parts (48.0 Acc@1 against 43.3 and 35.3), so fusion
pays off most when the two rankings are of similar quality.

The function-level results fit that reading. Among functions, BM25 and
CodeRankEmbed are about equally good (MRR 35.7 and 36.7) but disagree often
(each ranks the first gold function higher on more than 50 issues), and that
is where fusion beats both, including CodeRankEmbed by a margin outside its
interval. At the file level, CodeRankEmbed is 8 points ahead and there is
less for BM25 to add.

Why doesn't the low-overlap third favor the dense model? Overlap is measured
against the whole gold file, and a low score usually means the report is
about *behavior* ("the subplot remains visible") while the fix is in a file
whose vocabulary is about *mechanism*. Neither retriever bridges that well. In
matplotlib-23314, BM25 ranks the gold file `mplot3d/axes3d.py` 190th because
the report's words (`set_visible`, `subplot`, `projection`) all match
`pyplot.py` and examples first; CodeRankEmbed ranks it 2nd. The cases like
this are real (CodeRankEmbed finds the gold file in its top 3 while BM25 misses
the top 10 on 10 issues; the reverse happens on 3), but they are spread across
all three overlap thirds.

### 7.2 Where fusion helps and where it costs

Fusion works through agreement. In django-12125 ("makemigrations produces
incorrect path for inner classes"), BM25 ranks the gold file
`migrations/serializer.py` 11th, behind three migration files whose names
match the report, and CodeRankEmbed ranks it 2nd. The serializer is the only
file near the top of both lists, so the hybrid ranks it 1st. The opposite case
is a file that one retriever ranks very high and the other doesn't rank at
all: fusion pulls it down, which is what happens on the traceback reports,
where CodeRankEmbed alone is 12 points better at Acc@1.

Part of the hybrid's small Acc@1 deficit against CodeRankEmbed is an artifact
of RRF. With equal weights, a file ranked 1st by BM25 and 2nd by the dense
model scores exactly the same as the reverse, 1/61 + 1/62. In the hybrid run,
the top two files tie this way on 15 issues; the gold file is in the pair in
14 of them and wins the tie (broken by file name) in only 4. Breaking ties by
either component's rank instead gives 52.0 or 52.7 Acc@1, both above
CodeRankEmbed alone, and any unequal weighting removes the ties too, which
explains why both directions of the weight sweep beat 1 / 1. I left the main
runs as they were, since the tie rule was chosen before the runs and changing
it now would be tuning on the test set, but a real deployment should break
ties by the stronger component.

### 7.3 Why hints hurt Acc@1

Adding the hints as a third ranking raised Acc@5 by 2 points but lowered Acc@1
by 1.3. Looking at the losses, the hinted file was most often a package
`__init__.py` or an exceptions module, resolved from an import line in a code
snippet or a dotted exception name, and the hint ranking puts it near the top.
Under RRF, a file that ranks first in the hint list but far down the BM25 and
dense lists still collects two small terms from them, enough to pass the gold
file. In pytest-7490, both BM25 and the hybrid rank `skipping.py` 1st, but
the report names `xfail`, `request` and `add_marker` in backticks, the hints
resolve them to the files that define them (`outcomes.py`, `fixtures.py`,
`nodes.py`), those become `hybrid-hints`' top three, and the gold file drops
to 12th. When the hint
is right it helps a lot: in pytest-5413 it lifts `_code/code.py` from 12th to
3rd.

Cutting the other lists at depth 50 before fusing (so a hinted file that both
retrievers place below 50 gets nothing from them) fixes much of this, but on
the 107 reports that don't name the gold file, hints lower Acc@1 under either
setting. The hints are useful mainly when the report already names the file,
which is exactly when they are least needed.

## 8. The tool

The same retrievers are packaged as a command-line tool and a web app, so the
project is usable on any Python repository, not just the benchmark:

```bash
cd ~/code/my-python-project
codelocator index                       # chunk, index and embed; later runs only redo changed files
codelocator search "Saving a model with a timezone-aware datetime raises TypeError"
codelocator show 1                      # code of result 1, with line numbers
python manage.py test 2>&1 | codelocator search -    # a stack trace from stdin
codelocator ui                          # Streamlit app at http://localhost:8501
```

The index lives in `<repo>/.codelocator/` (a manifest with per-file content
hashes, the chunks, and the embedding cache) and is added to
`.git/info/exclude`, so `git status` stays clean. Re-indexing after an edit
re-chunks only the changed files and embeds only new or changed functions.
`search` prints the top files with the best-matching function and its lines,
and `--json` adds the terms each result matched. The web app shows the same
results with a side-by-side comparison of hybrid, CodeRankEmbed and BM25, and
a benchmark mode that replays an issue from the subset and shows where the
gold file ranks under each method. `search --functions` ranks
functions and methods instead of files, with the same table and `show`.
There is also a Python API (`Locator(repo).search(text, k)` and
`search_functions`).

Measured on an Apple-silicon laptop, on repositories outside the evaluation
set:

| | flask | django |
|---|---|---|
| First `index` (hybrid) | about 11 s (468 chunks) | about 90 s (12,080 chunks) |
| `index --method bm25` | 0.1 s | 1.1 s |
| Hybrid search | — | about 8 s, mostly loading the model |
| BM25 search | 0.35 s | about 2 s |

On django, the query above puts `DateTimeField.get_prep_value` first. The
test suite has 146 tests and runs in CI on every pull request.

## 9. Limitations

- **Sample size.** 150 issues with one gold file each. Most differences between
  the stronger methods are inside their intervals, and the overlap thirds have
  only 50 issues each.
- **Skewed repositories.** Django is 38% of the subset and sympy 25%, so the
  overall numbers mostly describe those two projects.
- **Possible contamination.** The embedding models may have seen these
  repositories, and even these fixes, during training. Removing the reports
  that name the gold file doesn't change the order of the methods, but it
  can't rule this out.
- **Heuristic tags.** `names_gold_file` uses the same path and module matching
  as the hints, and overlap counts terms over the whole gold file, so long
  files get high overlap more easily.
- **Post-hoc variants.** `hybrid-hints-depth50`, the sum3 runs and the weight
  sweep were evaluated on the issues that motivated them.
- **Scope.** Python only, and only the report text: no
  commit history or past bug reports, which earlier work found useful.

## 10. Conclusion and future work

On real GitHub issues, fusing BM25 with a code embedding model is a large,
reliable improvement over BM25 alone, but a good code embedding model gets
most of the way there by itself, and neither approach handles reports that
describe behavior in different words from the code much better than the
other. The cheapest wins found here were small engineering choices, not new
models: breaking fusion ties by the stronger retriever, summing a file's top
chunks instead of taking only the best one, and keeping the file path in the
indexed text. At the function level, where the two retrievers are evenly
matched, fusion is the best method outright.

Next steps, roughly in order of expected value:

1. **Reranking.** A cross-encoder over the hybrid's top 20 files, where the
   hybrid already has the gold file 90% of the time, and then over the
   functions in those files.
2. **A retriever trained for localization**, such as SweRankEmbed, as an upper
   reference for what training on this task adds.
3. **Other languages**, by chunking with tree-sitter instead of Python's `ast`.
4. **A GitHub bot** that comments the likely files on each new issue.

## References

- Cormack, G. V., Clarke, C. L. A., and Büttcher, S. (2009). Reciprocal rank
  fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., and
  Narasimhan, K. (2024). SWE-bench: Can language models resolve real-world
  GitHub issues? *ICLR*.
- Reddy, R. G., et al. (2025). SweRank: Software issue localization with code
  ranking. arXiv:2505.07849.
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using
  Siamese BERT-networks. *EMNLP*.
- Robertson, S. and Zaragoza, H. (2009). The probabilistic relevance framework:
  BM25 and beyond. *Foundations and Trends in Information Retrieval*.
- Suresh, T., et al. (2024). CoRNStack: High-quality contrastive data for
  better code retrieval and reranking. arXiv:2412.01007.
- Ye, X., Bunescu, R., and Liu, C. (2014). Learning to rank relevant files for
  bug reports using domain knowledge. *FSE*.
- Zhou, J., Zhang, H., and Lo, D. (2012). Where should the bugs be fixed? More
  accurate information retrieval-based bug localization based on bug reports.
  *ICSE*.
