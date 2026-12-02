# Bug-Localization (CodeLocator)

CodeLocator takes a bug report (an issue description or an error message) and
ranks the files of a Python repository by how likely they are to need the fix.
It compares three retrieval approaches on the same data:

- **Keyword search:** BM25 with a code-aware tokenizer (`parseHttpDate`, `parse_http_date` and "parse the HTTP date" all match).
- **Semantic search:** pretrained embedding models (`all-MiniLM-L6-v2`, `nomic-ai/CodeRankEmbed`).
- **Hybrid:** reciprocal rank fusion of the two, plus hints pulled from the report (file paths, stack traces, identifiers).

CS 410 (Text Information Systems), Fall 2026 course project. Ashwin Pazhoor (`pazhoor2`).

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | Setup and data (SWE-bench Lite loader, ground truth, frozen subset) | Done |
| 2 | Chunking and tokenization | Done |
| 3 | BM25 baseline and evaluation harness | Done |
| 4 | Semantic retrieval | Done |
| 5 | Hybrid ranking and bug-report processing | Done |
| 6 | Experiments and analysis | Done |
| 7 | Command-line tool and web app | Done |
| 8 | Report and submission | In progress |

The full plan (requirements, files, hours and dates for each phase, plus design decisions and risks) is in [docs/PLAN.md](docs/PLAN.md).
What each phase actually added (files, commits, tests and results) is in [docs/PHASES.md](docs/PHASES.md).
The written report (draft) is [report/REPORT.md](report/REPORT.md).

## Data

The evaluation uses [SWE-bench Lite](https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite):
300 real GitHub issues from 12 Python projects, each paired with the pull
request that fixed it. The ground truth for an issue is the set of existing
`.py` files the fix modified (taken from the `patch` field, which already
excludes test changes).

All experiments use a frozen subset of 150 issues stored in
[`subset.json`](subset.json). It was drawn with seed 410, taking half of each
repository's issues so every project is represented in proportion:

| Repository | Issues |
|---|---|
| django/django | 57 |
| sympy/sympy | 38 |
| matplotlib/matplotlib | 12 |
| scikit-learn/scikit-learn | 12 |
| pytest-dev/pytest | 8 |
| sphinx-doc/sphinx | 8 |
| astropy/astropy | 3 |
| psf/requests | 3 |
| pylint-dev/pylint | 3 |
| mwaskom/seaborn | 2 |
| pallets/flask | 2 |
| pydata/xarray | 2 |

Repositories are stored as bare git clones under `data/repos/` (about 3 GB,
git-ignored). Source files are read directly from git objects at each issue's
pre-fix commit, so nothing is ever checked out.

## Setup

Requires Python 3.11+ and git.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"             # BM25, evaluation, tests
pip install -e ".[dense,app]"       # embedding models and the web app
pytest
```

## Using it on your own repository

```bash
cd ~/code/my-python-project
codelocator index                      # build the index; later runs only re-process changed files
codelocator search "Saving a model with a timezone-aware datetime raises TypeError"
codelocator show 1                     # code of result 1 from the last search, with line numbers
python manage.py test 2>&1 | codelocator search -   # read a stack trace from stdin
codelocator ui                         # open the web app at http://localhost:8501
```

Options for `search`: `--method NAME` (any method in `codelocator/methods.py`;
default `hybrid`), `-k N` (number of results, default 10), `--functions` (rank
functions and methods instead of files; every method except `hints`), `--json`
(machine-readable output, including matched terms per result),
`--include-tests` (also rank test files; index them with
`codelocator index --include-tests`), `--repo PATH` (default: nearest indexed
folder above the current directory). Set `CODELOCATOR_METHOD=bm25` to make
keyword search the default, for example on a machine without a GPU.

The index lives in `<repo>/.codelocator/`: `manifest.json` with per-file
content hashes, `chunks.jsonl`, and `embeddings/` with one vector per function
for the semantic methods. In a git repo the folder is added to
`.git/info/exclude`, so `git status` stays clean and the project's `.gitignore`
is not edited. Files come from the working tree, so uncommitted edits are
searched; tests, vendored code and anything ignored by git are skipped, and an
optional `.codelocator.toml` with `exclude = ["docs/*"]` skips more. Searching
an index that is out of date still works and prints a warning.

`codelocator index` also embeds new and changed functions for the default
method, so the first search doesn't stall. On an Apple-silicon laptop this
takes about 11 s for flask (468 chunks) and about 90 s for django (about 12,000
chunks) the first time, and a few seconds afterwards. A hybrid search on
django then takes about 8 s end to end, most of it loading the model;
`--method bm25` searches in about 2 s with no model.

The web app (`codelocator ui`, or `streamlit run app.py -- --repo PATH`) has
a compare toggle that shows hybrid, CodeRankEmbed and BM25 side by side, and
a benchmark mode that replays an issue from `subset.json` and shows where the
fixed file ranks under each method (needs the clones in `data/repos`).

![The web app comparing hybrid, CodeRankEmbed and BM25 on django](docs/images/app-compare.png)

A step-by-step demo with real output (CLI, re-indexing, and all three app
modes) is in [docs/DEMO.md](docs/DEMO.md).

From Python:

```python
from codelocator import Locator

loc = Locator("~/code/django")    # loads the saved index, or builds one
for r in loc.search("timezone-aware datetime raises TypeError", k=5):
    print(r.file, r.best_symbol, r.score)
loc.search_functions("timezone-aware datetime raises TypeError", k=5)   # one result per function
```

## Reproducing the experiments

```bash
# Phase 1: (re)build the subset and check the data
python scripts/make_subset.py --n 150    # writes subset.json (already committed)
python scripts/verify_data.py            # clones repos on first run, checks every gold file exists

# Run a method on the subset and print the results table
python -m codelocator.evaluate --method bm25
python scripts/report.py                 # add --by-repo for per-repository tables

# Embedding methods need the dense extra (sentence-transformers, torch)
pip install -e ".[dense]"
python -m codelocator.evaluate --method dense-minilm
python -m codelocator.evaluate --method dense-coderank

# Hybrid methods (vectors come from the cache after the dense runs)
python -m codelocator.evaluate --method hybrid          # BM25 + CodeRankEmbed
python -m codelocator.evaluate --method hybrid-hints    # plus hints from the report
python scripts/tag_issues.py             # per-issue tags -> results/issues.jsonl

# Everything at once: runs whatever is missing, then rebuilds the tables
python scripts/run_all.py                # results/tables.md, results/examples.md
python scripts/run_all.py --tables       # tables and examples only, from saved runs

# Report figures (needs the figures extra: matplotlib)
pip install -e ".[figures]"
python scripts/figures.py                # report/figures/*.png
```

Embeddings are cached under `data/cache/embeddings/`, one directory per model
and truncation setting. Set `CODELOCATOR_DEVICE=cpu` to avoid the GPU (the
default is Apple MPS or CUDA when available).

## How it works

1. **Snapshot.** For each issue, list every `.py` file at the pre-fix commit (`codelocator/data.py`).
2. **Chunk.** Split each file into functions, methods, class headers and a module-level remainder using Python's `ast` module (`codelocator/chunker.py`). Test files and vendored code are not indexed; no gold file in SWE-bench Lite lives in either. Chunks over 50K characters (data tables) are cut at a line boundary.
3. **Tokenize.** Split identifiers on underscores and case changes, keep the full identifier as an extra term, and drop keywords and common English words (`codelocator/tokenizer.py`).
4. **Retrieve.** Score every chunk against the bug report with BM25 (`codelocator/bm25.py`) or by cosine similarity of embeddings (`codelocator/dense.py`), then score each file by its best chunk (`codelocator/aggregate.py`).
   - Dense retrieval embeds the file path plus the chunk code. Long chunks are head-truncated (first 256 tokens for MiniLM, 1024 for CodeRankEmbed), which keeps the signature and docstring. CodeRankEmbed queries get the prefix `Represent this query for searching relevant code: `.
   - Each distinct chunk text is embedded once per model and cached on disk (`codelocator/cache.py`): the 150 snapshots have 1.64M chunks but only about 147K distinct ones.
5. **Fuse.** The hybrid methods combine the BM25 and dense file rankings with reciprocal rank fusion, `sum 1 / (60 + rank)`, which needs no score calibration (`codelocator/hybrid.py`). `hybrid-hints` adds a third ranking made from what the report points at: traceback frames, file paths, dotted module names and functions or classes named in backticks or code blocks (`codelocator/query.py`).
6. **Evaluate.** Compare the ranked files with the files the real fix changed (`codelocator/metrics.py`, `codelocator/evaluate.py`). Per-issue results are saved to `results/runs/<method>.jsonl`.

## Metrics

Reported at the file level, following the SweRank paper so numbers are comparable:

- **Acc@k** (k = 1, 3, 5, 10): fraction of issues where *all* gold files are in the top k.
- **MRR**: mean of 1 / rank of the first gold file.
- **MAP**: mean average precision over the gold files.

## Results

On the 150-issue subset (all numbers in %):

![Acc@k for the five main methods](report/figures/acc_at_k.png)


| Method | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 43.3 | 65.3 | 71.3 | 80.7 | 56.2 |
| Dense, all-MiniLM-L6-v2 | 35.3 | 62.0 | 71.3 | 81.3 | 51.5 |
| Dense, CodeRankEmbed | 51.3 | 72.7 | 78.7 | 87.3 | 64.0 |
| Hybrid, BM25 + MiniLM | 48.0 | 70.0 | 78.7 | 88.0 | 61.4 |
| Hybrid, BM25 + CodeRankEmbed | 50.7 | 76.0 | 82.0 | 90.0 | 65.0 |
| Hybrid + report hints | 49.3 | 76.7 | 84.0 | 89.3 | 64.5 |
| Report hints alone | 28.7 | 42.0 | 45.3 | 48.0 | 35.5 |

Variants added after the main runs (chosen with the test results in view, so optimistic):

| Method | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25, file = sum of 3 best chunks | 48.7 | 70.0 | 76.7 | 84.7 | 61.4 |
| CodeRankEmbed, sum of 3 best chunks | 53.3 | 76.0 | 84.0 | 90.0 | 66.8 |
| Hybrid + hints, lists cut at 50 | 52.0 | 78.0 | 85.3 | 90.7 | 66.4 |

In short ([results/findings.md](results/findings.md)): fusion beats BM25 by 7
to 11 points at every cutoff, but it does not clearly beat CodeRankEmbed on its
own, and its gain over BM25 is not largest on reports that share few words
with the code. Breakdowns by repository, traceback, word overlap and with the
easy cases removed are in [results/tables.md](results/tables.md); worked
examples are in [results/examples.md](results/examples.md).

At the function level ([results/functions.md](results/functions.md);
`python scripts/function_eval.py`), on the 140 issues whose fix changes an
existing function:

| Method | Acc@1 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|
| BM25 | 25.0 | 45.7 | 55.7 | 35.7 |
| Dense, CodeRankEmbed | 24.3 | 47.9 | 56.4 | 36.7 |
| Hybrid, BM25 + CodeRankEmbed | 29.3 | 50.7 | 57.9 | 42.0 |

Here the hybrid is best on every metric, and its MRR gain over CodeRankEmbed
alone (+5.3, interval +1.0 to +9.8) is the only gain over the dense model
whose interval excludes zero.

A full cold run takes about 6 minutes for MiniLM and 55 minutes for
CodeRankEmbed on an Apple-silicon laptop (MPS), almost all of it embedding. A
second run reads every vector from the cache and takes about 4 minutes. Hybrid
runs take about 7 minutes each with a warm cache.

Of the 150 reports, 25 contain a traceback and 43 name a gold file by path or
module (`results/issues.jsonl`).

Published reference points on SWE-bench Lite (SweRank, 2025): BM25 file Acc@1 38.7 and Acc@5 61.7; CodeRankEmbed 52.6 and 84.7.

## Repository layout

```
codelocator/
  types.py       Instance, Chunk, SearchResult, Retriever interface
  data.py        SWE-bench loading, gold files from patches, git snapshot reading
  chunker.py     AST-based chunking and skip rules
  tokenizer.py   code-aware tokenizer
  bm25.py        BM25 retriever
  dense.py       embedding retriever and per-model settings
  cache.py       on-disk embedding cache
  hybrid.py      reciprocal rank fusion of several retrievers
  functions.py   function-level ranking and the functions a fix changes
  query.py       hints from bug reports (paths, tracebacks, identifiers) and issue tags
  overlap.py     word overlap between a report and its gold file
  aggregate.py   chunk scores to ranked files
  metrics.py     Acc@k, MRR, MAP
  evaluate.py    runs a method over the subset
  methods.py     registry of methods by name
  files.py       lists a working tree's files (respects .gitignore)
  index.py       saved, incrementally updated index in .codelocator/
  locator.py     Locator: search a local repo (CLI, app and Python API)
  explain.py     matched terms and highlighting for "why this result"
  cli.py         codelocator index / search / show / ui
  webapp.py      Streamlit app (compare and benchmark views)
  compare.py     side-by-side rankings
  benchmark.py   replays a subset issue in the app
  render.py      code snippets as HTML
app.py           entry point for `streamlit run app.py`
scripts/
  make_subset.py   build subset.json
  verify_data.py   Phase 1 data check
  report.py        results tables from results/runs/
  tag_issues.py    per-issue tags and overlap -> results/issues.jsonl
  run_all.py       run every method, then rebuild tables and examples
  analysis.py      breakdown tables -> results/tables.md
  examples.py      worked examples -> results/examples.md
  figures.py       report figures -> report/figures/
  function_eval.py function-level evaluation -> results/functions.md
results/
  runs/            per-issue results for each method
  issues.jsonl     per-issue tags (traceback, names gold file, overlap)
  tables.md        generated breakdown tables
  examples.md      generated worked examples
  findings.md      answer to the research question
  function-runs/   per-issue function-level results
  functions.md     function-level table
report/
  REPORT.md        the written report
  figures/         generated figures for the report
tests/           unit tests (pytest)
docs/PLAN.md     phase plan
docs/PRODUCT.md  what the tool looks like to a user: CLI, web app, GitHub bot
docs/PHASES.md   what each phase added: files, commits, tests, results
docs/DEMO.md     demo walkthrough with real output
docs/images/     screenshots of the web app
subset.json      frozen evaluation subset
```
