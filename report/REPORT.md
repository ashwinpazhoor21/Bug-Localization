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
