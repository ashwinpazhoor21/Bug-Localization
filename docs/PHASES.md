# CodeLocator: What Each Phase Adds

CS 410, Fall 2026. Ashwin Pazhoor (`pazhoor2`).

This is the detailed, phase-by-phase breakdown of the project. Each phase
section covers:

- what the phase is for
- every file it adds or changes and the main functions in it
- the commits, in order
- the tests
- how it was checked
- the numbers it produced
- the decisions made along the way
- what was deliberately left for later

Other documents:
- `docs/PLAN.md` covers the schedule, research background and proposal text.
- `docs/PRODUCT.md` describes what the finished tool looks like to a user.
- `README.md` covers setup and usage.

---

## Contents

1. [Overview](#overview)
2. [How the pieces fit together](#how-the-pieces-fit-together)
3. [Phase 1: Setup and data](#phase-1-setup-and-data)
4. [Phase 2: Chunking and tokenization](#phase-2-chunking-and-tokenization)
5. [CI: GitHub Actions](#ci-github-actions)
6. [Phase 3: BM25 baseline and evaluation harness](#phase-3-bm25-baseline-and-evaluation-harness)
7. [Phase 4: Semantic retrieval](#phase-4-semantic-retrieval)
8. [Phase 5: Hybrid ranking and bug-report hints](#phase-5-hybrid-ranking-and-bug-report-hints)
9. [Phase 6: Experiments and analysis](#phase-6-experiments-and-analysis)
10. [Phase 7: The tool (CLI, web app, API)](#phase-7-the-tool-cli-web-app-api)
11. [Phase 8: Report and submission](#phase-8-report-and-submission)
12. [Stretch goals](#stretch-goals)
13. [Appendix A: Every retrieval method](#appendix-a-every-retrieval-method)
14. [Appendix B: Final repository layout](#appendix-b-final-repository-layout)

---

## Overview

| Phase | Delivers | Branch | PR | Opened | Merged | Est. hours | Tests after |
|---|---|---|---|---|---|---|---|
| 1 | Dataset loading, gold files, git snapshots, 150-issue subset | `feature/phase-1-data` | #1 | Nov 12 | Nov 14 | 6 | 4 |
| 2 | AST chunker, skip rules, tokenizer | `feature/phase-2-chunking` | #2, then #4 | Nov 12 | Nov 15 (with #4) | 5 | 21 |
| CI | Run tests on every push and PR | `ci/github-actions` | #3 | Nov 13 | Nov 15 | 0.5 | — |
| 3 | BM25, file ranking, metrics, experiment runner, baseline | `feature/phase-3-bm25` | #4 | Nov 14 | Nov 15 | 6 | 29 |
| 4 | Embedding search (MiniLM, CodeRankEmbed), embedding cache | `feature/phase-4-dense` | #5 | Nov 16 | Nov 24 | 8 | 41 |
| 5 | Rank fusion, bug-report hints, issue tags, overlap measure | `feature/phase-5-hybrid` | #6 | Nov 17 | Nov 24 | 7 | 56 |
| 6 | All runs, breakdown tables, worked examples, findings | `feature/phase-6-analysis` | #7 | Nov 20 | Nov 24 | 6 | 56 |
| 7 | CLI, saved index, Streamlit app, Python API | `feature/phase-7-demo` | #8 | Nov 23 | Nov 24 | 6 planned, ~10 actual | 137 |
| 8 | Final report, README polish, demo video/slides | `feature/phase-8-report`, `feature/report-figures`, `feature/report-draft` | #9, #10, #11 | Nov 23 | #9 and #10 on Nov 25 | 8 | 137 |

Phases 1–7 are complete. Phase 8 has this document, a setup check from a
clean clone, the report figures and a full draft of the report; the demo
and the final pass on the report are next.
Each phase is its own pull request into `main`, merged in order with a
merge commit. #2 was merged into the Phase 1 branch after #1 had already
gone into `main`, so its commits reached `main` through #4.

**Headline numbers** (150 issues, file level, % of issues):

| Method | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25 (Phase 3) | 43.3 | 65.3 | 71.3 | 80.7 | 56.2 |
| MiniLM (Phase 4) | 35.3 | 62.0 | 71.3 | 81.3 | 51.5 |
| CodeRankEmbed (Phase 4) | 51.3 | 72.7 | 78.7 | 87.3 | 64.0 |
| Hybrid: BM25 + CodeRankEmbed (Phase 5) | 50.7 | 76.0 | 82.0 | 90.0 | 65.0 |
| Hybrid + hints (Phase 5) | 49.3 | 76.7 | 84.0 | 89.3 | 64.5 |

---

## How the pieces fit together

```
 SWE-bench Lite issue                     Local repo (Phase 7)
 (Phase 1: data.py)                       (files.py, index.py)
        |                                          |
        v                                          v
 snapshot at base commit  --------->  chunker.py (Phase 2)  <---- tokenizer.py (Phase 2)
 (bare git clone)                     functions / classes / module
                                               |
                 +-----------------------------+-----------------------------+
                 v                             v                             v
          bm25.py (Phase 3)           dense.py + cache.py (Phase 4)   query.py hints (Phase 5)
                 |                             |                             |
                 +--------------> hybrid.py: reciprocal rank fusion <--------+
                                               |
                                   aggregate.py: chunks -> files
                                               |
                 +-----------------------------+-----------------------------+
                 v                                                           v
   evaluate.py + metrics.py (Phase 3)                         locator.py (Phase 7)
   results/runs/*.jsonl                                       cli.py / webapp.py / Python API
                 |
   analysis.py, examples.py, run_all.py (Phase 6)
   results/tables.md, examples.md, findings.md
```

Every retrieval method implements the same two-call `Retriever` interface
(`index(chunks)`, then `search(query, k)`) and is registered by name in
`codelocator/methods.py`. That's why the evaluation, the CLI and the web app
can all use any method without special cases.

---

## Phase 1: Setup and data

**PR #1** · branch `feature/phase-1-data` · planned Nov 12–14 · 6 hours · **Done**

### Goal

Load real bug reports with known fixes, work out which files each fix
changed (the "gold" files), and read the code exactly as it was before the
fix. Do it all without checking anything out.

### Why it matters

Every later number depends on this being right. If a gold file is wrong or
the snapshot is from the wrong commit, every metric is meaningless.

### What gets added

| File | What it contains |
|---|---|
| `pyproject.toml` | Package metadata, Python ≥ 3.11, core dependency `datasets`, dev extra `pytest` |
| `.gitignore` | Keeps `data/` (repo clones, caches), the virtual environment and build files out of git |
| `codelocator/__init__.py` | Package marker and version |
| `codelocator/types.py` | The shared vocabulary: `Instance` (one bug: id, repo, base commit, report text, patch, gold files); `Chunk` (file, symbol, start/end line, text, content hash); `SearchResult` (file, score, best symbol, best lines); the `Retriever` protocol (`name`, `index(chunks)`, `search(query, k)`) |
| `codelocator/data.py` | `load_instances()` loads SWE-bench Lite from Hugging Face. `gold_files(patch)` returns the existing `.py` files a fix modifies, skipping newly created and non-Python files. `load_subset()` and `ensure_clone()` (bare clone into `data/repos`), `ensure_commit()`, `list_files()` (`git ls-tree -r -z`), `read_blobs()` (one `git cat-file --batch` call for all files) and `snapshot(instance)` return `{path: source}` at the base commit |
| `scripts/make_subset.py` | Picks the evaluation subset: half of each repo's issues, seed 410, written to `subset.json` |
| `scripts/verify_data.py` | Clones all 12 repos and checks that every gold file exists at its base commit |
| `subset.json` | The frozen list of 150 instance IDs with per-repo counts |
| `tests/test_data.py` | Diff parsing and reading files from a throwaway git repo |
| `README.md` | Project overview, data, setup |
| `docs/PLAN.md` | The project plan |

### Commits

1. Set up Python package and gitignore
2. Add shared data types and retriever interface
3. Load SWE-bench Lite and parse gold files from fix patches
4. Read repo snapshots straight from bare git clones
5. Freeze a 150-issue evaluation subset
6. Add script to check the subset against the repos
7. Add project plan
8. Write README with project overview, data and setup

### Tests (4)

- `test_gold_files_skips_new_and_non_python`: a patch that creates a file or edits a `.rst` file doesn't produce a gold file
- `test_gold_files_all_suffixes`: with no suffix filter, every modified file is returned
- `test_gold_files_empty_patch`
- `test_list_and_read_from_git`: builds a tiny git repo and reads files at a commit via `ls-tree` and `cat-file`

### How it was checked

- `python scripts/verify_data.py`: all 12 repos cloned (1.7 GB), and **150 of 150** gold files exist at their base commit.
- Every subset issue has exactly one gold file, so "Acc@k" just means "is the gold file in the top k".

### Subset

| Repository | Issues |
|---|---|
| django/django | 57 |
| sympy/sympy | 38 |
| matplotlib/matplotlib | 12 |
| scikit-learn/scikit-learn | 12 |
| pytest-dev/pytest | 8 |
| sphinx-doc/sphinx | 8 |
| astropy, requests, pylint | 3 each |
| seaborn, flask, xarray | 2 each |

### Decisions

- **SWE-bench Lite over Verified.** Published localization results (SweRank) use Lite, so there are numbers to compare against.
- **150 issues, not all 300.** This keeps the embedding runs feasible on a laptop. Taking half of each repo keeps every project represented.
- **Bare clones plus `git cat-file`.** There are no checkouts, so many commits of one repo can be read side by side. Git blob IDs also work as content hashes.

### Left for later

Nothing. The phase finished as planned.

---

## Phase 2: Chunking and tokenization

**PR #2** · branch `feature/phase-2-chunking` · planned Nov 15–17 · 5 hours · **Done**

### Goal

Turn every Python file into function-sized pieces ("chunks") that can be
searched. Also split code identifiers so that `parseHttpDate` and
`parse_http_date` both match a report that says "parse http date".

### Why it matters

Ranking whole files favors long files. Ranking functions and taking each
file's best function score is what SweRank does, so the numbers stay
comparable. Without identifier splitting, BM25 can't connect the prose in
a report to code names.

### What gets added

| File | What it contains |
|---|---|
| `codelocator/chunker.py` | `chunk_file(path, source)`, `chunk_repo(files)`, `is_skipped_path(path)`, `content_hash(text)` |
| `codelocator/tokenizer.py` | `split_identifier(word)`, `tokenize(text)`, `STOPWORDS` |
| `tests/test_chunker.py` | 11 tests |
| `tests/test_tokenizer.py` | 6 tests |
| `README.md`, `docs/PLAN.md` | Status updated with Phase 2 results |

**Chunking rules**
- Each function and method is one chunk, and its decorators are included.
- A class gets a **header chunk** made of the lines its methods don't cover: the signature, docstring and class attributes.
- A module gets one `<module>` chunk for imports, constants and other top-level code.
- Nested functions stay inside their enclosing function. They are not split out.
- Symbols are dotted, for example `Outer.Inner.deep`.
- A file that doesn't parse becomes a single `<file>` chunk, so nothing is dropped.
- Chunks over **50,000 characters** are cut at a line boundary.

**Skip rules**
- Test files are skipped: `tests/`, `testing/`, `test_*.py`, `*_test.py`, `conftest.py`.
- Vendored code is skipped: `_vendor`, `vendor`, `vendored`, `extern`, `externals`, `third_party`, plus the `requests/packages/` prefix.
- `django/test/` is deliberately **kept**, because it's library code, not tests.

**Tokenizer rules**
- Splits snake_case and camelCase, and keeps the full identifier as well. For example, `get_prep_value` gives `get_prep_value`, `prep` and `value`; `get` is dropped as a stopword.
- Lowercases everything.
- Drops Python keywords, common English stopwords, numbers and very short tokens.
- Keeps repeated terms, so BM25 can count term frequency.

### Commits

1. Split Python files into function and class chunks
2. Skip test files and vendored code when chunking
3. Cap chunk size and skip requests' vendored packages
4. Add code-aware tokenizer
5. Update README and plan for phase 2

### Tests (17 new, 21 total)

- **Chunker:** symbols, decorators and nested functions, class header excludes methods, module chunk has imports only, every line covered, syntax-error fallback, empty files, content hash independent of path, skip rules, `chunk_repo` skips tests, oversized chunks cut at a line boundary
- **Tokenizer:** identifier splitting, snake/camel case matching prose, full identifier kept, dotted names, keyword/stopword/number removal, term frequency kept

### How it was checked

All 150 snapshots were chunked:
- **1.64M chunks** in total
- **15** whole-file fallbacks (files that don't parse)
- **every gold file** produces chunks
- about **1.4 s per snapshot**, including reading from git

### Findings and decisions

- **Indexed files per snapshot** after skipping: django about 830 of 2,550, pylint about 840 of 1,900, sympy about 620 of 1,100.
- **Old `requests` vendors urllib3 and chardet under `requests/packages/`.** This was found while checking, and that prefix is now skipped.
- **The 50K cap** exists because a few chunks were huge data tables: matplotlib colormaps, charset frequency tables, and a 1.1 MB generated sympy rule file. The largest chunk in any gold file is about 30K, so real code isn't affected.

### Left for later

Other languages (tree-sitter) are a stretch goal.

---

## CI: GitHub Actions

**PR #3** · branch `ci/github-actions` · **Done**

| File | What it contains |
|---|---|
| `.github/workflows/tests.yml` | On every push and pull request: ubuntu-latest, Python 3.12 with pip caching, `pip install -e ".[dev]"`, `pytest -q` |

- **Commit:** "Run tests on GitHub Actions".
- **Base:** it branches from Phase 1 and targets `main`.
- **Data:** the tests use tiny made-up repos and fake embedding models, so CI never downloads SWE-bench, the repo clones or any model.

---

## Phase 3: BM25 baseline and evaluation harness

**PR #4** · branch `feature/phase-3-bm25` · planned 6 hours · **Done**

### Goal

Add the keyword baseline and the single evaluation path that every later
method goes through: same issues, same metrics, same output files.

### Why it matters

The project's question is "how much better than BM25?", so BM25 has to be
solid and comparable to the published number (about 39% Acc@1). The
evaluation harness written here is reused unchanged by every later phase.

### What gets added

| File | What it contains |
|---|---|
| `codelocator/aggregate.py` | `rank_files(chunks, scores, k, method, min_score)`: turns chunk scores into a ranked file list. `max` uses the best chunk; `sum3` sums the top three chunks (a variant used in Phase 6). Each result keeps the best chunk's symbol and lines |
| `codelocator/bm25.py` | `BM25Retriever` (bm25s 0.3.16). `chunk_terms(chunk)` indexes the file path, symbol name and code text together, so a report that mentions `query.py` or `QuerySet` matches. `chunk_scores(query)` returns a score for every chunk |
| `codelocator/metrics.py` | `gold_ranks`, `instance_metrics`, `aggregate`. Acc@1/3/5/10 (all gold files in the top k, as in SweRank), MRR (first gold file), MAP |
| `codelocator/evaluate.py` | `evaluate_instance`, `run_experiment(method, instances)`, CLI `python -m codelocator.evaluate --method bm25 [--limit N] [--fresh]`. Writes one JSON line per issue to `results/runs/<method>.jsonl` with the metrics, top 50 files, chunk counts and timings. Runs can **resume**: issues already in the file are skipped |
| `codelocator/methods.py` | The method registry: `get_method(name)`. Every caller builds retrievers through it |
| `scripts/report.py` | Prints comparison tables from the saved runs; `--by-repo` adds per-repository tables |
| `results/runs/bm25.jsonl` | The baseline run: 150 lines |
| `docs/PRODUCT.md` | The product overview (what the tool looks like to a user) |
| `tests/test_aggregate.py`, `test_bm25.py`, `test_metrics.py` | 8 tests |
| `pyproject.toml` | Adds `bm25s` and `numpy` |

### Commits

1. Rank files from chunk scores
2. Add BM25 retriever
3. Add file-level metrics: Acc@k, MRR, MAP
4. Add experiment runner
5. Add script to print results tables
6. Add BM25 baseline results on the 150-issue subset
7. Update README and plan with BM25 results
8. Add product overview
9. Move method registry into its own module

### Tests (8 new, 29 total)

- **Aggregation:** `max` versus `sum3`, minimum score and ties
- **BM25:** end to end on a tiny made-up repo
- **Metrics:** gold ranks, single gold at rank 2, "all gold files" rule for Acc@k, missing gold, averaging

### How it was checked

`python -m codelocator.evaluate --method bm25` over all 150 issues, then
`python scripts/report.py`.

| | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| BM25 (this project) | 43.3 | 65.3 | 71.3 | 80.7 | 56.2 |
| BM25 (SweRank paper, 274 issues) | 38.7 | 51.8 | 61.7 | — | — |

- **Speed:** building the index takes about 1 s for a django-sized snapshot, and a search takes under 5 ms.

### Decisions

- **Path and symbol go into the BM25 text.** Reports often name files and classes.
- **Max aggregation by default**, to match SweRank. `sum3` comes back as a Phase 6 ablation.
- **Per-issue JSONL instead of only summary numbers.** Every table in Phase 6 can then be rebuilt from saved files without re-running retrieval.

---

## Phase 4: Semantic retrieval

**PR #5** · branch `feature/phase-4-dense` · planned 8 hours · **Done**

### Goal

Search the same chunks by meaning using embedding models. Use one general
model and one trained on code, and avoid re-embedding a function that
didn't change between commits.

### Why it matters

This is the "semantic" half of the research question. The cache makes it
practical: without it, the 150 snapshots would mean embedding 1.64M chunks.

### What gets added

| File | What it contains |
|---|---|
| `codelocator/cache.py` | `EmbeddingCache` with `get(keys)` and `put(keys, vectors)`. Vectors are keyed by a hash of the exact text, under a **namespace** per model and settings (`namespace(model, **settings)`), so changing the model or truncation can't serve stale vectors. Stored as float16 segments on disk. Later, in Phase 7, `cache_dir()` and `use_cache_dir(path)` are added so each repo keeps its own cache |
| `codelocator/dense.py` | `ModelConfig` (model name, query prefix, max tokens, `trust_remote_code`); `doc_text(chunk)` (the file path line plus the code); `SentenceTransformerEncoder` (lazy loading, Apple MPS when available); `DenseRetriever` (embeds chunks with cache lookups and normalizes vectors; a search is one matrix product for cosine similarity, then file aggregation) |
| `codelocator/methods.py` | Registers `dense-minilm` and `dense-coderank` |
| `codelocator/evaluate.py` | Progress lines are flushed so long runs show live progress |
| `pyproject.toml` | Optional extra `dense` (`sentence-transformers`, `einops`), so BM25-only installs stay light |
| `results/runs/dense-minilm.jsonl`, `dense-coderank.jsonl` | 150 issues each |
| `tests/test_cache.py`, `tests/test_dense.py` | 12 tests |

**The two models**

| | all-MiniLM-L6-v2 | nomic-ai/CodeRankEmbed |
|---|---|---|
| Kind | General text | Trained for code search |
| Size | 22M | 137M |
| Token cap used | 256 (its training length) | 1024 |
| Chunks truncated | about 11% | 0.6% |
| Query prefix | none | `Represent this query for searching relevant code: ` |
| Cold run, 150 issues | about 6 min | about 55 min |

### Commits

1. Add on-disk embedding cache
2. Add dense retriever
3. Add MiniLM and CodeRankEmbed model configs
4. Register dense-minilm and dense-coderank methods
5. Add dense optional dependencies
6. Flush progress lines in the experiment runner
7. Add dense results for both models
8. Update README and plan with dense results

### Tests (12 new, 41 total)

- **Cache:** miss then hit, persists across instances, empty writes, dimension mismatch is an error, namespace changes with model or settings
- **Dense retriever** (with a fake encoder, so no model download): ranks by cosine, second snapshot served from cache, cached and fresh vectors score alike, duplicate texts embedded once, doc text has the path and is capped, L2 normalization, and importing the methods doesn't load torch

### How it was checked

| | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| MiniLM | 35.3 | 62.0 | 71.3 | 81.3 | 51.5 |
| CodeRankEmbed | 51.3 | 72.7 | 78.7 | 87.3 | 64.0 |
| CodeRankEmbed (SweRank paper) | 52.6 | 77.7 | 84.7 | — | — |

- **Cache check:** a second CodeRankEmbed run embeds nothing, gives identical rankings and takes **4 minutes instead of about 55**.

### Findings and decisions

- **The cache cuts work 11 times.** The 1.64M chunks contain only **146.8K distinct** texts, because consecutive commits share almost all their functions.
- **Head truncation** keeps the signature and docstring, which carry the most meaning.
- **The file path line stays in the embedded text.** On django, removing it was slightly worse (Acc@1 52.6 vs 54.4, MRR 63.3 vs 67.7).
- **Compatibility fix:** CodeRankEmbed's model code calls a helper that transformers 5 removed, so `dense.py` puts it back on the loaded model.
- **Compared with the paper:** CodeRankEmbed is close at Acc@1 (51.3 vs 52.6) but 6 points lower at Acc@5. The subsets differ: the paper uses 274 issues and this project uses 150.
- **MiniLM vs BM25:** MiniLM is weaker than BM25 at Acc@1 but equal at Acc@5, and very weak on sympy (26.3 Acc@1).

### Left for later

- SweRankEmbed-Small, which was trained on this exact task, would be an upper reference. It's optional and not run.

---

## Phase 5: Hybrid ranking and bug-report hints

**PR #6** · branch `feature/phase-5-hybrid` · planned 7 hours · **Done**

### Goal

Combine keyword and semantic rankings without having to calibrate their
scores. Use the explicit location clues in bug reports (tracebacks, file
paths, code names), and tag each issue so results can be split into easy and
hard cases.

### Why it matters

This is the system the proposal is about: the hybrid. The tags and the
overlap measure are what Phase 6 needs to test the second half of the
hypothesis, that the gain is largest on reports sharing few words with the
code.

### What gets added

| File | What it contains |
|---|---|
| `codelocator/hybrid.py` | `rrf(rankings, k=60, weights)` is reciprocal rank fusion: each file scores Σ weight / (60 + rank) over the lists it appears in. `HybridRetriever` runs its components (BM25, dense, optionally hints), fuses their file rankings, and can cut each list to a depth before fusing |
| `codelocator/query.py` | `extract_hints(report)` returns `Hints`: traceback frames (standard and IPython), file paths, dotted module names, and identifiers in backticks or code blocks. `PathResolver` maps a mention to real files (suffix match, modules to files). `hint_scores` weights frames toward the deepest one, the most likely culprit. `symbol_definitions` finds where a named class or function is defined. `HintRetriever` is the hints-only ranking. `issue_tags` sets `has_traceback` and `names_gold_file` |
| `codelocator/overlap.py` | `term_overlap(report, source)`, `gold_overlap`, `overlap_bucket`: what share of the report's words appear in the fixed file |
| `codelocator/methods.py` | Registers `hybrid` (BM25 + CodeRankEmbed), `hybrid-minilm`, `hybrid-hints` and `hints` |
| `scripts/tag_issues.py` | Writes `results/issues.jsonl` (tags and overlap for every subset issue) |
| `results/runs/hybrid*.jsonl`, `hints.jsonl` | Runs for the four new methods |
| `tests/test_hybrid.py`, `test_query.py`, `test_overlap.py` | 15 tests |

### Commits

1. Add reciprocal rank fusion and hybrid retriever
2. Register hybrid and hybrid-minilm methods
3. Extract location hints from bug reports
4. Add report/gold-file word overlap measure
5. Register hybrid-hints and hints methods
6. Add issue tagging script and tags for the subset
7. Add hybrid results
8. Add hybrid-hints and hints results
9. Update README and plan with hybrid results

### Tests (15 new, 56 total)

- **Fusion:** RRF rewards agreement, a file in only one list, weights and ties, the retriever fuses its parts, depth limits
- **Hints:** traceback frames, IPython frames, paths and identifiers, resolver suffix and module matching, deepest frame preferred, definitions used, issue tags
- **Overlap:** term overlap, best gold file, buckets

### How it was checked

| | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| hybrid (BM25 + CodeRankEmbed) | 50.7 | 76.0 | 82.0 | 90.0 | 65.0 |
| hybrid-hints | 49.3 | 76.7 | 84.0 | 89.3 | 64.5 |
| hybrid-minilm | 48.0 | 70.0 | 78.7 | 88.0 | 61.4 |
| hints only | 28.7 | 42.0 | 45.3 | 48.0 | 35.5 |

- **Speed:** about 7 minutes per run once the embedding cache is warm.

### Findings and decisions

- **Why RRF:** BM25 scores are unbounded and cosine scores lie between −1 and 1, so adding them needs per-query calibration. RRF only uses ranks.
- **Fusion helps most below the top spot.** Against CodeRankEmbed alone, hybrid is 0.6 lower at Acc@1 but 3.3 higher at Acc@3 and Acc@5. Against BM25 it gains 7–11 points everywhere.
- **BM25 + MiniLM (48.0) beats both of its parts** (43.3 and 35.3), so fusion helps even with a weak model.
- **Hints help some issues and hurt others.**
  - They are added as a third ranking (weight 1, untuned). They raise Acc@5 by 2 points but lower Acc@1 by 1.3.
  - They move the gold file to first place for 9 issues and push it out for 11.
  - In the losses, the hinted file is usually a package `__init__.py` or an exceptions module.
- **Tags:** 25 reports have a traceback, and 43 name a gold file. Word overlap ranges from 0.06 to 0.92, median 0.46.

---

## Phase 6: Experiments and analysis

**PR #7** · branch `feature/phase-6-analysis` · planned 6 hours · **Done**

### Goal

Produce the final numbers for every method from saved results, answer the
hypothesis directly, and back up the limitations with data. Everything
regenerates with one command.

### What gets added

| File | What it contains |
|---|---|
| `scripts/run_all.py` | Runs every method that's missing, then rebuilds tags, tables and examples. `--tables` skips retrieval |
| `scripts/analysis.py` | Writes `results/tables.md`. It includes bootstrap confidence intervals on paired differences (`bootstrap_diff`), offline re-fusion of saved top-50 lists for the weight ablation (`fuse_saved`), and a count of ties at the top |
| `scripts/examples.py` | Writes `results/examples.md`: issues where one method has the gold file in its top 3 and another misses it from the top 10, with report excerpts and both rankings |
| `codelocator/methods.py` | Adds `bm25-sum3`, `dense-coderank-sum3` and `hybrid-hints-depth50` (lists cut at 50 before fusing) |
| `results/runs/*-sum3.jsonl`, `hybrid-hints-depth50.jsonl` | Runs for the variants |
| `results/tables.md` | Generated tables (see the list below) |
| `results/examples.md` | Generated worked examples |
| `results/findings.md` | Written answer to the hypothesis |

**Sections of `results/tables.md`**
1. Overall (every method, with post-hoc variants marked)
2. Paired differences with 95% bootstrap intervals
3. By traceback presence
4. By report/gold-file word overlap (thirds)
5. Reports that name the gold file removed
6. Per repository, Acc@1
7. Per repository, MRR
8. Timing
9. Ablation: file aggregation (max vs sum3)
10. Ablation: fusion weights (BM25 / CodeRankEmbed)

### Commits

1. Add sum3 aggregation variant of the CodeRankEmbed method
2. Add script that runs every method and rebuilds the tables
3. Add breakdown tables script
4. Add worked-examples script
5. Add sum3 aggregation results for BM25 and CodeRankEmbed
6. Include hybrid-minilm and hints in run_all
7. Add hybrid-hints-depth50 method
8. Add hybrid-hints-depth50 results
9. Show post-hoc variants in the overall tables
10. Add generated results tables and worked examples
11. Write up findings on the hypothesis
12. Update README and plan with analysis results

### Tests

No new unit tests; 56 in total. This phase is scripts and results. It was
checked by running `python scripts/run_all.py`, which rebuilds every table in
a few seconds when all runs are saved.

### The answer to the hypothesis

| Claim | Result |
|---|---|
| Hybrid beats BM25 | **Yes.** Acc@1 +7.3 (95% interval +1.3 to +14.0), MRR +8.8 |
| Hybrid beats CodeRankEmbed alone | **Not clearly.** Acc@1 −0.7, Acc@5 +3.3, both within noise |
| The gain over BM25 is largest on low-overlap reports | **Not supported.** MRR gain is +9.7 / +6.5 / +10.1 for the low / mid / high thirds, and the Acc@1 gain is largest on the high third |

### Other findings

- **Ties:** equal-weight RRF creates exact ties (1st + 2nd scores the same as 2nd + 1st). 15 issues tie at the top, and the tie is broken by file name. Breaking ties by a component's rank would give Acc@1 52.0–52.7, but that choice was made after seeing results. *Open decision: leave it as is and discuss it in the report (recommended), or change it.*
- **Why hints hurt Acc@1:** hinted files that are deep in both lists still collect two small RRF terms. Cutting the lists at 50 (`hybrid-hints-depth50`) gives Acc@1 52.0 and Acc@5 85.3.
- **Aggregation ablation:** `sum3` beats `max` for BM25 (48.7 vs 43.3) and for CodeRankEmbed (53.3 vs 51.3; Acc@5 84.0 vs 78.7).
- **Fusion weight ablation:** unequal weights beat 1 / 1 at Acc@1 in both directions.
- **Caveat:** the variants were chosen after seeing results on the same 150 issues, so their numbers are optimistic. The tables mark them as post-hoc.
- **Rerun cost:** a full rerun from scratch takes about 1 h 45 min, about 1 hour of it CodeRankEmbed embedding.

| Post-hoc variant | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR |
|---|---|---|---|---|---|
| bm25-sum3 | 48.7 | 70.0 | 76.7 | 84.7 | 61.4 |
| dense-coderank-sum3 | 53.3 | 76.0 | 84.0 | 90.0 | 66.8 |
| hybrid-hints-depth50 | 52.0 | 78.0 | 85.3 | 90.7 | 66.4 |

---

## Phase 7: The tool (CLI, web app, API)

**PR #8** · branch `feature/phase-7-demo` · planned 6 hours, about 10 actual · **Done**

### Goal

Turn the research code into something a developer can point at **any** local
repository: index it once, describe a bug, get ranked files with the
relevant function and why it matched.

### What gets added

**Core engine**

| File | What it contains |
|---|---|
| `codelocator/files.py` | `find_source_files(root)`. In a git repo it lists tracked and untracked files and respects `.gitignore`; outside git it walks the folder and skips hidden folders and virtual environments. Optional `exclude = [...]` globs come from `.codelocator.toml`. `add_git_exclude()` adds `.codelocator/` to `.git/info/exclude`, which also works from subfolders and worktrees, so the index never appears in `git status` |
| `codelocator/index.py` | `RepoIndex` with `open`, `load`, `save`, `update`, `stale_files`, `chunks_for` and `file_chunks`. The index lives in `<repo>/.codelocator/`: `manifest.json` (version, settings, per-file hash, size and modification time) and `chunks.jsonl`. **Incremental:** like git, it compares size and modification time first and re-hashes and re-chunks only files that changed. Writes are atomic. An index from an incompatible version is rebuilt |
| `codelocator/locator.py` | `Locator`, the engine behind every interface: `search(text, k, method)`, `update()`, `best_chunk(result)`, `stale_files()`. `find_root()` walks up from the current folder to the nearest index. The default method is `hybrid` (override with `CODELOCATOR_METHOD`). Embeddings are cached inside the repo (`.codelocator/embeddings/`) |
| `codelocator/explain.py` | `matched_terms(query, chunk)` uses the same tokenizer as BM25 and prefers whole identifiers. `highlight` and `highlight_html` mark matched terms. `chunk_line_numbers` gives exact line numbers, including the non-contiguous lines of class headers |
| `codelocator/__init__.py` | Exports `Locator` |

**Command line** (`codelocator`, installed through `[project.scripts]`)

| Command | What it does | Options |
|---|---|---|
| `codelocator index [PATH]` | Builds or updates the index. With a dense or hybrid method, also embeds new code ("Preparing hybrid search... done in 11.2s: 467 embedded, 0 reused") | `--include-tests / --no-include-tests`, `--method` |
| `codelocator search "TEXT"` | Ranks files and prints a table: rank, file, score, best function and lines, and why it matched. Builds the index if missing and warns if it's out of date | `--repo`, `--method`, `-k`, `--json`, `--include-tests`; `-` reads the report from stdin |
| `codelocator show N` | Prints the code of result N from the last search, with line numbers | `--repo` |
| `codelocator ui [PATH]` | Opens the web app | `--port`, `--headless` |

**Web app** (Streamlit)

| File | What it contains |
|---|---|
| `codelocator/webapp.py` | **Sidebar:** repo path, Index button with progress, method, number of results, include tests. **Search view:** bug text box, ranked results with highlighted code snippets. **Compare view:** BM25 vs CodeRankEmbed vs hybrid side by side, with each file's rank in every method. **Benchmark mode:** pick any of the 150 evaluation issues and replay it at its exact commit with the gold file marked |
| `codelocator/render.py` | `snippet_html()`: line-numbered code with matched terms highlighted. It's separate from Streamlit so it can be tested |
| `codelocator/compare.py` | `side_by_side`, `rank_of`, `file_ranks`: the data behind the compare view |
| `codelocator/benchmark.py` | `subset_ids`, `snapshot_chunks` (reads the bare clones and never clones), `rank_snapshot`, `gold_rank` |
| `app.py` | `streamlit run app.py -- --repo PATH` entry point |
| `.streamlit/config.toml` | Usage statistics off |
| `pyproject.toml` | Extras: `app` (streamlit) and `dev` (pytest and streamlit) |

### Commits (22)

1. Read source files from a working tree
2. Add saved index with incremental updates
3. Keep the index folder out of git status
4. Add Locator API for searching a local repo
5. Add index and search commands
6. Explain results with matched query terms
7. Read bug reports from stdin
8. Warn when the index is out of date
9. Add show command
10. Tidy the search table
11. Add Streamlit app
12. Add ui command
13. Add compare-methods view
14. Add benchmark mode to the web app
15. Turn off Streamlit usage statistics
16. Reject a missing --repo folder in search
17. Let callers choose where embeddings are cached
18. Keep each repo's embeddings in its index folder
19. Compare only the main methods in the web app
20. Embed new code when indexing for a dense method
21. Hide a load message from CodeRankEmbed's remote code
22. Update README and plan for phase 7

### Tests (81 new, 137 total)

| File | Covers |
|---|---|
| `test_files.py` (9) | Plain folders, include tests, gitignore and untracked files, subfolders, exclude config, index folder never listed, git exclude from subfolders and worktrees, and outside git |
| `test_index.py` (19) | Build, save and load; manifest contents; no-op reopen; only changed files re-chunked; touching a file without editing it isn't a change; stale files; saved settings; incompatible index rebuilt; progress callback; `git status` untouched |
| `test_locator.py` (12) | Builds then loads; ranking; best chunk; tests searched only on request; picks up edits; every registered method resolves; finds the root; empty folder; default and overridden method; main methods; embeddings cached inside the repo |
| `test_cli.py` (19) | `index`, `search`, `show` end to end: tables, JSON output, stdin, stale warnings, missing folders, unknown methods, and `.codelocator` never dirties git |
| `test_explain.py` (6), `test_compare.py` (3), `test_benchmark.py` (4), `test_app.py` (8) | Matched terms and highlighting, side-by-side tables, benchmark replay, and the Streamlit app driven through Streamlit's test harness (index, search, compare and benchmark) |
| `test_cache.py` (+1) | Redirecting the cache folder |

`tests/conftest.py` makes the suite use BM25, so the tests never load a real
embedding model. The full suite runs in about 6 s.

### How it was checked (real repos, not in the evaluation set)

| Step | flask | django |
|---|---|---|
| First `codelocator index` (default hybrid) | 0.1 s chunking + about 11 s embedding (467 chunks) | about 90 s (12,080 chunks, 11,979 embedded) |
| BM25-only index (`--method bm25`) | 0.1 s | 1.1 s (928 files) |
| Hybrid search | — | about 8 s, mostly loading the model |
| BM25-only search | 0.35 s | about 2 s |
| `.codelocator/` size | — | 26 MB |
| `git status` afterwards | clean | clean |

Re-indexing after an edit re-chunks only the changed files, and with a
dense method only new or changed functions are embedded. A dash means it
wasn't measured.

- **Benchmark mode** gives the same gold-file ranks as `results/runs`.
- **Example:** on django, "Saving a model with a timezone-aware datetime raises TypeError" put `DateTimeField.get_prep_value` at #3.

### Left for later

- **Function-level results** (`--functions`): stretch goal
- **GitHub issue bot:** stretch goal (described in `docs/PRODUCT.md`, section 3)
- **The "why" column** shows matched terms only, with no semantic explanation

---

## Phase 8: Report and submission

**PR #9** · branch `feature/phase-8-report` · planned Dec 7–11 · 8 hours · **In progress**

### Goal

Submit what the course requires, and make sure anyone can install the
project and reproduce every table.

### Done so far

- **Setup checked from a clean clone** (Nov 23). Steps: fresh clone of the Phase 7 branch, a new Python 3.12 virtual environment, and the README's two `pip install` lines.
  - `pytest`: 137 passed.
  - `python scripts/run_all.py --tables` (with the existing `data/` linked in) rebuilt `results/tables.md` and `results/examples.md` with no diff.
  - `codelocator index` and `codelocator search` on a fresh flask clone worked as the README describes. Indexing took 0.1 s for 35 files and 468 chunks, and the top results for a `url_for` bug were `App.handle_url_build_error` and `Flask.url_for`.
  - The README setup steps needed no changes.
- **This document** added to the repo.
- **Figures** (#10, Nov 25): `scripts/figures.py` draws `report/figures/acc_at_k.png`, `gain_by_overlap.png` and `easy_removed.png` from the saved runs. Regenerating them gives identical files.
- **Report draft** (#11, Nov 26): `report/REPORT.md`, following the outline below, with every number taken from `results/tables.md`.
- **End-to-end check** (Nov 28):
  - Web app on django (928 files): search, re-index after an edit, compare mode and benchmark mode. Benchmark ranks match `results/runs/`.
  - CLI on a fresh flask clone: every command, `--json`, stdin, `--include-tests`, `.codelocator.toml` excludes, a non-git folder, a file that doesn't parse, an empty folder. Bad input exits with code 2.
  - Python API: same results as the CLI.
  - Re-running retrieval from scratch for 41 issues (BM25, hybrid-hints, MiniLM) gives identical gold ranks and top 10s. Tables, examples and figures regenerate unchanged.
  - Fresh environment with every extra: 137 tests pass, hybrid search and the web app work.
- **Demo walkthrough** (#12): `docs/DEMO.md`, with app screenshots in `docs/images/`.

### Planned work

| Task | Hours | Details |
|---|---|---|
| Confirm requirements | 0.5 | Check the CS 410 site for the final deliverable list, format, page limit and deadline (assumed Dec 11) |
| Clean-clone reproduction check | 1.5 | Fresh clone and virtual environment; `pip install -e ".[dev,dense]"`; `python scripts/verify_data.py`; `python scripts/run_all.py --tables` reproduces `results/tables.md` byte for byte; spot-check one full method run |
| README polish | 0.5 | Final results table, "reproduce the experiments" steps, screenshots of the CLI and web app |
| Final report | 4 | See the outline below |
| Demo video or slides | 1.5 | 3–5 minutes: index django, search a real bug, show compare and benchmark modes |

### Planned files

| File | Contents |
|---|---|
| `report/REPORT.md` (or PDF) | The final report |
| `report/figures/` | Charts generated from `results/` (Acc@k curves per method; gain by overlap bucket) |
| `README.md` | Final polish |
| Demo video link or `report/slides.pdf` | Walkthrough |

### Report outline

1. **Introduction:** the problem (finding where a bug lives), the research question, contributions
2. **Related work:** BugLocator (Zhou et al., 2012), Ye et al. (2014), SWE-bench, SweRank (2025), CodeRankEmbed
3. **Data:** SWE-bench Lite, the 150-issue subset and how it was drawn, gold files, snapshot reading
4. **Method:** chunking, tokenizer, BM25, dense models and the cache, RRF fusion, hints, file aggregation
5. **Evaluation setup:** metrics (Acc@k with the all-gold rule, MRR, MAP), comparison with published numbers
6. **Results:** the overall table, paired differences with intervals, breakdowns (traceback, overlap, gold-named removed, per repo), ablations clearly marked post-hoc
7. **Discussion:** the hypothesis answered (hybrid > BM25, but not clearly > CodeRankEmbed; the gain isn't largest on low-overlap reports), why hints hurt Acc@1, the tie-breaking issue, worked examples from `results/examples.md`
8. **The tool:** CLI, web app, measured speed on flask and django
9. **Limitations:**
   - one gold file per issue
   - django is 38% of the subset
   - embedding models may have seen these repos
   - post-hoc variants were tuned on the test issues
   - Python only
10. **Conclusion and future work:** function-level ranking, reranking, a model trained for localization, other languages

### Done when

The report is submitted, the PR is merged, and a clean clone reproduces the
tables.

---

## Stretch goals

Only if time allows after Phase 8 is drafted.

| Goal | Hours | What it would add |
|---|---|---|
| Function-level evaluation and `--functions` | 4 | **Done (#13, Nov 30).** Rank functions, not just files; compare with SweRank's function Acc@5/10 |
| Cross-encoder reranking of the top 20 files | 3 | A second-stage model rescoring the hybrid's top files |
| Second language via tree-sitter | 6 | Chunk JavaScript or Java the same way |
| GitHub issue bot | 4–6 | A GitHub Action that comments the likely files on each new issue (`docs/PRODUCT.md`, section 3) |

### Done: function level (#13, Nov 30)

- `codelocator/functions.py`: `changed_lines(patch)`, `gold_functions(patch, chunks)` (the functions whose lines the fix changes; an added line counts only if both neighbors are inside the same function), `rank_functions` and `search_functions` (the hybrid fuses function rankings with the same RRF).
- `Locator.search_functions` and `codelocator search --functions`; `show N` works on function results.
- `scripts/function_eval.py` writes `results/function-runs/` and `results/functions.md`; `run_all.py` rebuilds the table.
- 140 of 150 issues have a changed function (SweRank: 274 of 300). Hybrid Acc@1 29.3, Acc@5 50.7, MRR 42.0; it beats CodeRankEmbed alone on MRR by +5.3 (interval +1.0 to +9.8).
- 9 new tests, 146 in total.

---

## Appendix A: Every retrieval method

All registered in `codelocator/methods.py`, selectable with `--method` in the
evaluation runner, the CLI and the web app.

| Name | Added in | What it is | Acc@1 | Acc@5 | MRR |
|---|---|---|---|---|---|
| `bm25` | 3 | BM25 over path + symbol + code tokens, max aggregation | 43.3 | 71.3 | 56.2 |
| `bm25-sum3` | 6 (post-hoc) | BM25, sum of best 3 chunks per file | 48.7 | 76.7 | 61.4 |
| `dense-minilm` | 4 | all-MiniLM-L6-v2 embeddings, 256-token cap | 35.3 | 71.3 | 51.5 |
| `dense-coderank` | 4 | CodeRankEmbed embeddings, 1024-token cap, query prefix | 51.3 | 78.7 | 64.0 |
| `dense-coderank-sum3` | 6 (post-hoc) | CodeRankEmbed, sum of best 3 chunks | 53.3 | 84.0 | 66.8 |
| `hybrid` | 5 | RRF of bm25 + dense-coderank (k = 60, equal weights); **default in the tool** | 50.7 | 82.0 | 65.0 |
| `hybrid-minilm` | 5 | RRF of bm25 + dense-minilm | 48.0 | 78.7 | 61.4 |
| `hybrid-hints` | 5 | RRF of bm25 + dense-coderank + hints | 49.3 | 84.0 | 64.5 |
| `hybrid-hints-depth50` | 6 (post-hoc) | Same, each list cut at 50 before fusing | 52.0 | 85.3 | 66.4 |
| `hints` | 5 | Only the files named in the report (tracebacks, paths, modules, identifiers) | 28.7 | 45.3 | 35.5 |

---

## Appendix B: Final repository layout

After Phase 7; Phase 8 adds `report/`.

```
Bug-Localization/
├── README.md
├── pyproject.toml
├── subset.json                    # Phase 1: the 150 evaluation issues
├── app.py                         # Phase 7: Streamlit entry point
├── .streamlit/config.toml         # Phase 7
├── .github/workflows/tests.yml    # CI
├── docs/
│   ├── PLAN.md                    # schedule, research, proposal
│   ├── PRODUCT.md                 # what the tool looks like to a user
│   └── PHASES.md                  # this document
├── codelocator/
│   ├── types.py      data.py                       # Phase 1
│   ├── chunker.py    tokenizer.py                  # Phase 2
│   ├── bm25.py       aggregate.py  metrics.py      # Phase 3
│   ├── evaluate.py   methods.py                    # Phase 3
│   ├── dense.py      cache.py                      # Phase 4
│   ├── hybrid.py     query.py      overlap.py      # Phase 5
│   ├── files.py      index.py      locator.py      # Phase 7
│   ├── explain.py    render.py     compare.py      # Phase 7
│   ├── benchmark.py  webapp.py     cli.py          # Phase 7
├── scripts/
│   ├── make_subset.py  verify_data.py              # Phase 1
│   ├── report.py                                   # Phase 3
│   ├── tag_issues.py                               # Phase 5
│   ├── run_all.py  analysis.py  examples.py        # Phase 6
├── results/
│   ├── runs/*.jsonl          # one file per method, one line per issue
│   ├── issues.jsonl          # Phase 5 tags and overlap
│   ├── tables.md  examples.md  findings.md          # Phase 6
└── tests/                    # 137 tests, about 6 s
```

Not in git: `data/` (repo clones, embedding caches; about 1.7 GB of clones)
and the `.codelocator/` index folder in any repo you search.
