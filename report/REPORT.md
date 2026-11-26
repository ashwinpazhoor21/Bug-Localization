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
words with the code, which was the second half of my hypothesis. I also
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
2. A comparison of BM25, two embedding models, and their fusion, with paired
   bootstrap intervals, a split by report/code word overlap to test the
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

**Post-hoc variants.** Three kinds of runs were added after seeing the main
results: `hybrid-hints-depth50`, the `sum3` aggregation ablation and the
fusion-weight sweep. They are evaluated on the same issues that motivated
them, so their numbers are optimistic, and they are marked as post-hoc
wherever they appear.
