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
| 4 | Semantic retrieval | Not started |
| 5 | Hybrid ranking and bug-report processing | Not started |
| 6 | Experiments and analysis | Not started |
| 7 | Demo app | Not started |
| 8 | Report and submission | Not started |

The full plan (requirements, files, hours and dates for each phase, plus design decisions and risks) is in [docs/PLAN.md](docs/PLAN.md).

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
pip install -e ".[dev]"
pytest
```

## Usage

```bash
# Phase 1: (re)build the subset and check the data
python scripts/make_subset.py --n 150    # writes subset.json (already committed)
python scripts/verify_data.py            # clones repos on first run, checks every gold file exists

# Run a method on the subset and print the results table
python -m codelocator.evaluate --method bm25
python scripts/report.py                 # add --by-repo for per-repository tables
```

## How it works

1. **Snapshot.** For each issue, list every `.py` file at the pre-fix commit (`codelocator/data.py`).
2. **Chunk.** Split each file into functions, methods, class headers and a module-level remainder using Python's `ast` module (`codelocator/chunker.py`). Test files and vendored code are not indexed; no gold file in SWE-bench Lite lives in either. Chunks over 50K characters (data tables) are cut at a line boundary.
3. **Tokenize.** Split identifiers on underscores and case changes, keep the full identifier as an extra term, and drop keywords and common English words (`codelocator/tokenizer.py`).
4. **Retrieve.** Score every chunk against the bug report with BM25 (`codelocator/bm25.py`), then score each file by its best chunk (`codelocator/aggregate.py`). Semantic and hybrid retrieval come in Phases 4–5.
5. **Evaluate.** Compare the ranked files with the files the real fix changed (`codelocator/metrics.py`, `codelocator/evaluate.py`). Per-issue results are saved to `results/runs/<method>.jsonl`.

## Metrics

Reported at the file level, following the SweRank paper so numbers are comparable:

- **Acc@k** (k = 1, 3, 5, 10): fraction of issues where *all* gold files are in the top k.
- **MRR**: mean of 1 / rank of the first gold file.
- **MAP**: mean average precision over the gold files.

## Results so far

On the 150-issue subset (all numbers in %):

| Method | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25 | 43.3 | 65.3 | 71.3 | 80.7 | 56.2 |

Published reference points on SWE-bench Lite (SweRank, 2025): BM25 file Acc@1 38.7 and Acc@5 61.7; CodeRankEmbed 52.6 and 84.7.

## Repository layout

```
codelocator/
  types.py       Instance, Chunk, SearchResult, Retriever interface
  data.py        SWE-bench loading, gold files from patches, git snapshot reading
  chunker.py     AST-based chunking and skip rules
  tokenizer.py   code-aware tokenizer
  bm25.py        BM25 retriever
  aggregate.py   chunk scores to ranked files
  metrics.py     Acc@k, MRR, MAP
  evaluate.py    runs a method over the subset
scripts/
  make_subset.py   build subset.json
  verify_data.py   Phase 1 data check
  report.py        results tables from results/runs/
results/runs/    per-issue results for each method
tests/           unit tests (pytest)
docs/PLAN.md     phase plan
docs/PRODUCT.md  what the tool looks like to a user: CLI, web app, GitHub bot
subset.json      frozen evaluation subset
```
