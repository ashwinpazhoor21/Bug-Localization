# CodeLocator: Project Plan

CS 410 (Text Information Systems), Fall 2026. Ashwin Pazhoor (`pazhoor2`).

This is the reference document for the project: goal, research background,
schedule, phase-by-phase requirements, development workflow and the revised
proposal text. The README covers setup and usage.

## Contents

1. [Goal](#goal)
2. [Schedule](#schedule)
3. [Status](#status)
4. [Research background](#research-findings-that-shape-the-plan)
5. [Design decisions](#design-decisions)
6. [Development workflow](#development-workflow)
7. [Phases 1–8](#phase-1--setup-and-data-6-hours-nov-12--nov-14)
8. [Stretch goals](#stretch-goals-only-if-phase-6-finishes-early)
9. [Risks](#risks)
10. [Revised proposal text](#revised-proposal-text)

## Goal

Given a bug report (issue text or error message), rank the files of a Python
repository so that the files changed by the real fix appear at the top.
Function-level ranking is a stretch goal.

The research question: on real GitHub issues, how much do semantic search and
a hybrid of keyword and semantic search improve over BM25, and on which kinds
of bug reports?

## Schedule

**Total estimate: about 52 hours of work, 8 phases, Nov 12 – Dec 11, 2026**
(roughly 13 hours per week for one person).

| Phase | Name | Hours | Dates |
|---|---|---|---|
| 1 | Setup and data | 6 | Nov 12 – Nov 14 |
| 2 | Chunking and tokenization | 5 | Nov 15 – Nov 17 |
| 3 | BM25 baseline and evaluation harness | 6 | Nov 18 – Nov 20 |
| 4 | Semantic retrieval | 8 | Nov 21 – Nov 25 |
| 5 | Hybrid ranking and bug-report processing | 7 | Nov 27 – Nov 30 |
| 6 | Experiments and analysis | 6 | Dec 1 – Dec 3 |
| 7 | Demo app | 6 | Dec 4 – Dec 6 |
| 8 | Report and submission | 8 | Dec 7 – Dec 11 |

**Deadline basis (confirm on the course site).** UIUC's Fall 2026 calendar has
the last day of instruction on Dec 9 and finals Dec 11–17. An older, undated
CS 410 syllabus puts the project presentation at the end of week 14 and the
final report on the Friday of week 16. Depending on how Thanksgiving week is
counted, that is a presentation due between Nov 29 and Dec 6 and a report due
Dec 11 or Dec 18. The schedule targets the later presentation date and the
earlier report date. If the presentation is due Nov 29, do Phase 7 as a
CLI-only demo right after Phase 4 and present BM25 versus semantic results.

Minimum viable project if time runs short: Phases 1–4, the fusion half of
Phase 5, and Phases 6 and 8 (about 40 hours). The demo can shrink to the CLI.

## Status

| Phase | Status | Notes |
|---|---|---|
| 1 | Done | 150-issue subset frozen; all 12 repos clone; every gold file exists at its base commit |
| 2 | Done | All 150 snapshots chunk without errors (1.64M chunks, 15 files needed the whole-file fallback); every gold file produces chunks |
| 3 | Done | BM25 on 150 issues: Acc@1 43.3, Acc@5 71.3, Acc@10 80.7, MRR 56.2 |
| 4 | Done | CodeRankEmbed: Acc@1 51.3, Acc@5 78.7, MRR 64.0; MiniLM: Acc@1 35.3, Acc@5 71.3, MRR 51.5 |
| 5 | Done | Hybrid (BM25 + CodeRankEmbed): Acc@1 50.7, Acc@5 82.0, MRR 65.0; with report hints: Acc@1 49.3, Acc@5 84.0, MRR 64.5 |
| 6 | Done | Tables, examples and findings regenerate with `python scripts/run_all.py`; hybrid beats BM25 but not CodeRankEmbed alone, and the gain is not largest on low-overlap reports |
| 7 | Done | CLI (index, search, show, ui), incremental index in .codelocator/ with per-repo embeddings, Streamlit app with compare and benchmark modes, Locator API |
| 8 | In progress | Setup checked from a clean clone: tests pass, tables regenerate unchanged, CLI works on a fresh flask clone |

## Research findings that shape the plan

**Dataset.** SWE-bench Lite (`SWE-bench/SWE-bench_Lite` on Hugging Face) has
300 test instances and 23 dev instances from 12 Python repositories. Fields
used here: `instance_id`, `repo`, `base_commit`, `problem_statement`, `patch`.
The patch field already excludes test changes (those are in `test_patch`).
Lite is chosen over Verified (500 instances) because prior localization work
reports on Lite, which gives published numbers to compare against.

**Published reference numbers** (SweRank paper, SWE-bench Lite, 274 of 300
instances kept after dropping fixes that modify no existing function; a hit
requires all gold locations in the top k; file score = max function score):

| Retriever | File Acc@1 | File Acc@3 | File Acc@5 | Function Acc@5 | Function Acc@10 |
|---|---|---|---|---|---|
| BM25 | 38.69 | 51.82 | 61.68 | 31.75 | 36.86 |
| Jina-Code-v2 (161M) | 43.43 | 71.17 | 80.29 | 42.34 | 52.19 |
| Codesage-large-v2 (1.3B) | 47.81 | 69.34 | 78.10 | 33.94 | 44.53 |
| CodeRankEmbed (137M) | 52.55 | 77.74 | 84.67 | 51.82 | 58.76 |
| SweRankEmbed-Small (137M) | 66.42 | 86.50 | 90.88 | 63.14 | 74.45 |

Consequences for this project:
- The BM25 and CodeRankEmbed rows are a sanity check: Phase 3 and Phase 4 numbers should land near them.
- Dense retrieval alone already beats BM25 by a wide margin in the literature, so the open question for this project is whether fusion and report hints add anything on top of a strong dense model, and on which kinds of reports.
- Use the same success definition (all gold files in top k) and the same max-over-functions aggregation so numbers are comparable. Add Acc@3 to the metric list.

**Embedding models.**
- General baseline: `sentence-transformers/all-MiniLM-L6-v2` (small, fast, short context).
- Code model: `nomic-ai/CodeRankEmbed`: 137M parameters, 8192-token context, MIT license. Loads with `SentenceTransformer("nomic-ai/CodeRankEmbed", trust_remote_code=True)`. Queries must be prefixed with `Represent this query for searching relevant code: `; code chunks get no prefix.
- Optional third model: SweRankEmbed-Small, trained specifically on issue localization. Treat it as an upper reference, not as the main system, and check its license and model ID first.
- Larger models (Qwen3-Embedding 4B/8B) rank highest for code in 2026 roundups but are too heavy for a laptop run across 300 commits.

**BM25 library.** `bm25s` (NumPy only, optional numba) is the fast option.
Tested with v0.3.16: `BM25().index()` accepts lists of string tokens from our
own tokenizer, and `get_scores(tokens)` returns a score for every chunk, which
is what file aggregation needs. `rank_bm25` stays as a fallback.

**Compute.** Each instance is a different commit. Start with the frozen
150-instance subset; extend to all of Lite only if the embedding cache
makes the run finish overnight.

**What the data turned out to look like** (checked in Phase 1):
- All 300 Lite fixes modify at least one existing `.py` file, and every issue in the subset has exactly one gold file. Acc@k is therefore "is the one gold file in the top k".
- No gold file in Lite is inside a test directory or vendored code, so leaving those out of the index loses nothing.
- Snapshots have roughly 700–2,700 `.py` files each (astropy about 700–900, django about 2,700).

Sources: SweRank paper (arxiv.org/abs/2505.07849), SWE-bench Lite dataset card
(huggingface.co/datasets/SWE-bench/SWE-bench_Lite), CodeRankEmbed model card
(huggingface.co/nomic-ai/CodeRankEmbed), bm25s README (github.com/xhluca/bm25s),
UIUC 2026–27 academic calendar (senate.illinois.edu/academic_calendars/2026-2027ac.pdf).

## Design decisions

| Decision | Choice | Reason |
|---|---|---|
| Dataset | SWE-bench Lite, 150-issue subset | Published localization baselines exist for Lite; 150 keeps embedding runs feasible on a laptop |
| Subset sampling | Half of each repo's issues, seed 410 | Every project represented in proportion; reproducible |
| Reading code | Bare clones, files read from git objects at `base_commit` | No checkouts; many commits of one repo can be read side by side; git blob ids double as content hashes |
| Unit of retrieval | Functions, methods, class headers, module remainder | Matches how SweRank aggregates (file score = best function score) |
| Indexed files | `.py` only, no tests or vendored code | Gold files are never tests or vendored code; removes noise |
| Metric definition | Acc@k = all gold files in top k; MRR; MAP | Same as SweRank so numbers are comparable |
| Fusion | Reciprocal rank fusion, k = 60 | No score calibration between BM25 and cosine similarity |

## Development workflow

- `main` always passes the tests. Each phase is built on its own branch (`feature/phase-N-...`) with small commits, one change per commit, and merged through a pull request.
- A PR is opened when its phase's "done when" check passes; the PR description records how it was verified.
- The next phase branches from `main` after the previous PR is merged.
- Heavy artifacts (repo clones, embeddings) live in `data/` and are never committed. Per-issue result files (`results/runs/*.jsonl`) are small and are committed so tables can be regenerated.

**PR roadmap**

| PR | Branch | Contents |
|---|---|---|
| 1 | `feature/phase-1-data` | Project setup, SWE-bench loader, gold files, git snapshot reading, frozen subset, verification script, README, this plan |
| 2 | `feature/phase-2-chunking` | AST chunker, skip rules, chunk size cap, code-aware tokenizer, tests |
| 3 | `feature/phase-3-bm25` | BM25 retriever, file aggregation, metrics, experiment runner, report script, baseline results |
| 4 | `feature/phase-4-dense` | Embedding retriever, embedding cache, results for both models |
| 5 | `feature/phase-5-hybrid` | Rank fusion, report hints and boosting, easy/hard tags |
| 6 | `feature/phase-6-analysis` | Final runs, breakdown tables, worked examples |
| 7 | `feature/phase-7-demo` | Index persistence, CLI, Streamlit app |
| 8 | `feature/phase-8-report` | README polish, final report, demo materials |
| — | `ci/github-actions` | Run `pytest` on every PR (any time after PR 1) |

---

## Phase 1 — Setup and data (6 hours, Nov 12 – Nov 14)

**Requirements**
- One-command install in a fresh Python 3.11+ environment.
- Bug reports with known fixes loaded from SWE-bench Lite (300 test instances).
- For each bug: issue text, repo at the pre-fix commit, and the set of files the fix changed.
- A frozen evaluation subset of 150 bugs from SWE-bench Lite, drawn in proportion from every repo.

**Files**
| File | Contents |
|---|---|
| `pyproject.toml` | Package metadata; core dependency `datasets`, dev extra `pytest`; later phases add their own |
| `.gitignore` | Ignores `data/` (clones, indexes, embeddings) and the virtual environment |
| `codelocator/__init__.py` | Package marker |
| `codelocator/types.py` | `Instance`, `Chunk`, `SearchResult` dataclasses; `Retriever` interface (`index`, `search`) |
| `codelocator/data.py` | `load_instances()`, `load_subset()`, `gold_files(patch)`, `ensure_clone()`, `list_files()`, `read_blobs()`, `snapshot(instance)` |
| `scripts/make_subset.py` | Picks the subset and writes `subset.json` |
| `scripts/verify_data.py` | Clones repos and checks every gold file exists at its base commit |
| `subset.json` | Frozen list of instance IDs with per-repo counts |
| `tests/test_data.py` | Diff parsing; reading files from a throwaway git repo |

**Tasks**
| Task | Hours |
|---|---|
| Project scaffold and dependencies | 1 |
| Dataset loader | 1 |
| Parse fix patches into gold file lists (excluding test files) | 1.5 |
| Bare clones and reading files at a commit from git objects | 1.5 |
| Subset selection and sanity check | 1 |

**Done when:** a script prints each subset bug with its gold files, and every gold file exists at the base commit. (Met: 150 of 150.)

---

## Phase 2 — Chunking and tokenization (5 hours, Nov 15 – Nov 17)

**Requirements**
- Every `.py` file is split into function-level and class-level chunks with metadata.
- Identifiers are tokenized so `parseHttpDate` and `parse_http_date` both match "parse", "http", "date".
- Files that fail to parse are indexed as one whole-file chunk, never dropped.

**Files**
| File | Contents |
|---|---|
| `codelocator/chunker.py` | `chunk_file(path, source)`, `chunk_repo(files)`, `is_skipped_path(path)` using `ast`; each chunk has file, symbol, line range, text, content hash |
| `codelocator/tokenizer.py` | `tokenize(text)`: lowercase, split identifiers, keep originals, drop keywords and short tokens |
| `tests/test_chunker.py` | Nested functions, decorators, syntax errors |
| `tests/test_tokenizer.py` | camelCase, snake_case, dotted names |

**Tasks**
| Task | Hours |
|---|---|
| AST chunker | 2 |
| Fallback for unparseable files, skip rules (vendored code, tests) | 0.5 |
| Tokenizer | 1 |
| Unit tests | 1.5 |

**Done when:** a full repo such as `django` chunks without errors and tests pass. (Met: all 150 snapshots, about 1.4 s each including reading from git.)

Findings while checking:
- Indexed files per snapshot after skipping tests and vendored code: django ~830 of ~2,550, pylint ~840 of ~1,900, sympy ~620 of ~1,100.
- Old `requests` vendors `urllib3` and `chardet` under `requests/packages/`; added as an explicit vendored prefix.
- A handful of chunks are huge data tables (matplotlib colormaps, charset frequency tables, a 1.1 MB generated sympy rule). Chunks are capped at 50K characters; the largest chunk in any gold file is about 30K.

---

## Phase 3 — BM25 baseline and evaluation harness (6 hours, Nov 18 – Nov 20)

**Requirements**
- A keyword retriever that returns ranked files for a bug report.
- One evaluation path used by every method: same subset, same metrics, same output format.
- Results saved to disk so tables can be rebuilt without re-running retrieval.

**Files**
| File | Contents |
|---|---|
| `codelocator/bm25.py` | `BM25Retriever`; indexes chunk tokens plus file path and symbol name |
| `codelocator/aggregate.py` | Chunk scores to file scores (max; top-3 sum as a variant) |
| `codelocator/metrics.py` | Acc@1/3/5/10 (all gold files in top k), MRR, MAP |
| `codelocator/evaluate.py` | `run_experiment(retriever, subset)`; writes one JSONL row per bug |
| `scripts/report.py` | Builds comparison tables from JSONL files |
| `tests/test_metrics.py` | Metrics on hand-built rankings |

**Tasks**
| Task | Hours |
|---|---|
| BM25 retriever and file aggregation | 2 |
| Metrics and tests | 1.5 |
| Experiment runner and report script | 1.5 |
| First full baseline run | 1 |

**Done when:** one command prints the BM25 results table for the whole subset, and file Acc@1 is in the neighborhood of the published 39%. (Met: 43.3%. Index build about 1 s for a django-sized snapshot, search under 5 ms.)

---

## Phase 4 — Semantic retrieval (8 hours, Nov 21 – Nov 25)

Embedding runs are mostly unattended and can finish over Thanksgiving (Nov 26).

**Requirements**
- Embedding search over the same chunks with two models: one general (`all-MiniLM-L6-v2`) and one trained on code (`nomic-ai/CodeRankEmbed`, with its required query prefix).
- A function unchanged between commits is embedded only once.
- Chunks longer than the model's limit are handled by a stated truncation rule.

**Files**
| File | Contents |
|---|---|
| `codelocator/dense.py` | `DenseRetriever`: batch embedding, normalization, cosine search with NumPy |
| `codelocator/cache.py` | On-disk embedding cache keyed by `(model, content_hash)` |
| `tests/test_cache.py` | Cache hit and miss behavior |

**Tasks**
| Task | Hours |
|---|---|
| Dense retriever | 2.5 |
| Embedding cache | 2 |
| Truncation rule (signature, docstring, first N tokens) | 1 |
| Per-model config (query prefix, context limit, `trust_remote_code`) | 1 |
| Full runs for both models (mostly unattended) | 1.5 |

**Done when:** both models appear in the comparison table and a second run is served mostly from cache. (Met: CodeRankEmbed Acc@1 51.3, Acc@3 72.7, Acc@5 78.7, MRR 64.0; MiniLM Acc@1 35.3, Acc@5 71.3, MRR 51.5. A second CodeRankEmbed run embeds nothing, gives identical rankings and takes 4 minutes instead of about 55.)

Findings while checking:
- The 150 snapshots have 1.64M chunks but only 146.8K distinct (path, text) pairs, so the cache cuts embedding work by a factor of 11. Cold runs on an Apple M-series laptop (MPS, float32): MiniLM 6 minutes, CodeRankEmbed about 55 minutes (about 45 chunks per second at up to 1024 tokens).
- Truncation: MiniLM keeps its 256-token training length (about 11% of chunks are cut); CodeRankEmbed is capped at 1024 tokens (0.6% cut). Head truncation keeps the signature and docstring.
- CodeRankEmbed's remote model code calls `get_extended_attention_mask`, which transformers 5 removed; `dense.py` puts the old helper back on the loaded model.
- CodeRankEmbed lands close to the published Acc@1 (51.3 vs 52.6) but 6 points under the published Acc@5 (78.7 vs 84.7). The subsets differ (published numbers use 274 Lite issues), the query prefix is applied and truncation touches few chunks. On the 57 django issues, embedding the code without the file path line was slightly worse (Acc@1 52.6 vs 54.4, MRR 63.3 vs 67.7), so the path line stays.
- MiniLM is below BM25 at Acc@1 (35.3 vs 43.3) but equal at Acc@5, and very weak on sympy (Acc@1 26.3).

---

## Phase 5 — Hybrid ranking and bug-report processing (7 hours, Nov 27 – Nov 30)

**Requirements**
- A combined ranking of BM25 and embedding results that needs no score calibration.
- File paths, stack-trace frames and code-formatted identifiers in the report are extracted and used.
- Each bug is tagged so results can be split into easy and hard cases.

**Files**
| File | Contents |
|---|---|
| `codelocator/hybrid.py` | `HybridRetriever`: reciprocal rank fusion (k = 60), optional weights |
| `codelocator/query.py` | `extract_hints(report)`, hint-based boosting, tags `has_traceback` and `names_gold_file` |
| `codelocator/overlap.py` | Word overlap between a report and its gold files |
| `tests/test_hybrid.py` | Fusion on small hand-built rankings |
| `tests/test_query.py` | Traceback and path extraction |

**Tasks**
| Task | Hours |
|---|---|
| Rank fusion and tests | 2 |
| Hint extraction (regexes for paths, tracebacks, identifiers) | 2 |
| Boosting | 1 |
| Tags and overlap measure | 1 |
| Runs: hybrid, hybrid plus hints | 1 |

**Done when:** the table has BM25, dense, hybrid and hybrid-plus-hints rows. (Met: hybrid Acc@1 50.7, Acc@3 76.0, Acc@5 82.0, Acc@10 90.0, MRR 65.0; hybrid-hints Acc@1 49.3, Acc@5 84.0, MRR 64.5. About 7 minutes per run with a warm embedding cache.)

Findings while checking:
- Fusion helps most below the top rank: against CodeRankEmbed alone, hybrid is 0.6 points lower at Acc@1 but 3.3 higher at Acc@3 and Acc@5 and 2.7 higher at Acc@10. Against BM25 it gains 7 to 11 points at every cutoff.
- BM25 + MiniLM (48.0 Acc@1) beats both of its parts (43.3 and 35.3), so fusion helps even with a weak embedding model.
- Hints are added as a third RRF ranking (weight 1, not tuned). They raise Acc@5 by 2 points and lower Acc@1 by 1.3. Hints move the gold file to first place for 9 issues and push it out of first place for 11 others; in the losses the top hint is usually a package `__init__.py` or an exceptions module, named by an import line or a dotted exception name, rather than the file that was fixed. Hints alone rank the gold file first for 28.7% of issues.
- Tags (`scripts/tag_issues.py`, `results/issues.jsonl`): 25 reports contain a traceback, 43 name a gold file by path, frame or module. Report/gold-file word overlap ranges from 0.06 to 0.92, median 0.46.

---

## Phase 6 — Experiments and analysis (6 hours, Dec 1 – Dec 3)

**Requirements**
- Final numbers for every method, generated by scripts from saved results.
- The hypothesis is answered: does hybrid beat BM25, and is the gain largest on low-overlap reports?
- Limitations are backed by numbers.

**Files**
| File | Contents |
|---|---|
| `scripts/run_all.py` | Runs every method on the subset |
| `scripts/analysis.py` | Breakdowns by repo, traceback presence, overlap bucket, easy cases removed |
| `scripts/examples.py` | Pulls cases where one method succeeds and another fails |
| `results/` | Final tables (Markdown or CSV) and timing numbers |

**Tasks**
| Task | Hours |
|---|---|
| Final runs and timing | 1.5 |
| Breakdown tables | 2 |
| Pick and write up 5–10 worked examples | 1.5 |
| One ablation (fusion weights or aggregation variant) | 1 |

**Done when:** all tables and examples regenerate with one command. (Met: `python scripts/run_all.py` runs whatever is missing and rewrites `results/tables.md` and `results/examples.md` in a few seconds when every run is saved. Answer in `results/findings.md`.)

Findings while checking:
- Hypothesis, part 1: hybrid beats BM25 (Acc@1 +7.3, interval +1.3 to +14.0; MRR +8.8) but not CodeRankEmbed alone (Acc@1 -0.7, Acc@5 +3.3, both inside the noise). BM25 + MiniLM does beat both of its parts.
- Hypothesis, part 2: not supported. Hybrid's MRR gain over BM25 is +9.7 / +6.5 / +10.1 for the low / mid / high word-overlap thirds, and its Acc@1 gain is largest on the high third.
- Equal-weight RRF creates exact ties (1st + 2nd vs 2nd + 1st): 15 issues tie at the top and ties are broken by file name. Breaking them by a component's rank would give Acc@1 52.0 to 52.7.
- Hints hurt Acc@1 because hinted files deep in both lists still collect two small RRF terms; cutting the lists at 50 before fusing (`hybrid-hints-depth50`) gives Acc@1 52.0, Acc@5 85.3. Both this and the ablations below were evaluated on the same issues, so they are optimistic.
- Ablation (aggregation): sum of the three best chunks beats max for BM25 (Acc@1 48.7 vs 43.3) and CodeRankEmbed (53.3 vs 51.3, Acc@5 84.0 vs 78.7). Ablation (fusion weights, re-fused offline from saved top-50 lists, exact for the live 1 / 1 run): unequal weights do better than 1 / 1 at Acc@1 in both directions.
- Full rerun cost from nothing: about 1 hour 45 minutes, an hour of it CodeRankEmbed embedding.

---

## Phase 7 — Demo app (6 hours, Dec 4 – Dec 6)

**Requirements**
- A user points the tool at a local repo, enters a bug description and gets ranked results within a few seconds after indexing.
- Works on a repo that is not in the evaluation set.

**Files**
| File | Contents |
|---|---|
| `codelocator/index.py` | Build, save and load an index for an arbitrary local repo |
| `codelocator/cli.py` | `codelocator index <repo>` and `codelocator search <repo> "<bug>"` |
| `app.py` | Streamlit app: repo path, index button, bug text box, method selector, results with code snippets |

**Tasks**
| Task | Hours |
|---|---|
| Index persistence | 1.5 |
| CLI | 1 |
| Streamlit app | 2.5 |
| Trial on a fresh repo, fixes | 1 |

**Done when:** a live run on a fresh repo returns sensible results in under five seconds after indexing. (Met for BM25: on a fresh django checkout, `codelocator index --method bm25` takes 1.1 s for 928 files / 12,080 chunks and a search about 2 s end to end; flask indexes in 0.1 s and searches in 0.35 s. Re-indexing after editing one file re-chunks only that file. With the default hybrid method, indexing also embeds every function the first time (about 11 s for flask, about 90 s for django) and a django search takes about 8 s, mostly loading the model. In benchmark mode the gold-file ranks match `results/runs`.)

Not done: function-level results (`--functions`) and the GitHub issue bot (both stretch). The "why" line shows matched terms only.

---

## Phase 8 — Report and submission (8 hours, Dec 7 – Dec 11)

**Requirements**
- Whatever the course asks for in the final deliverable (confirm the list and deadline).
- Anyone can install the project and reproduce the tables.

**Files**
| File | Contents |
|---|---|
| `README.md` | Install, usage, how to reproduce each table |
| `report/report.md` (or PDF) | Problem, related work, method, results, limitations |
| Demo video or slides | Walkthrough of the app |

**Tasks**
| Task | Hours |
|---|---|
| README and reproduction check from a clean clone | 2 |
| Final report | 4 |
| Demo recording or slides | 2 |

---

## Stretch goals (only if Phase 6 finishes early)

| Goal | Hours |
|---|---|
| Function-level evaluation | 4 |
| Cross-encoder reranking of the top 20 files | 3 |
| Second language via `tree-sitter` | 6 |

---

## Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Embedding 150 snapshots is slow on a laptop | Phase 4 overruns | Cache embeddings by content hash; most functions are unchanged between commits of a repo |
| Reports that name the buggy file make every method look good | Inflated numbers | Tag `names_gold_file` and report results with those issues removed |
| Embedding models may have seen these repos in training | Optimistic dense results | State as a limitation; compare against the easy-case-removed numbers |
| django is 38% of the subset | Overall numbers dominated by one project | Report per-repo tables alongside overall |
| Course deadlines earlier than assumed | Demo or report squeezed | Minimum viable project defined above; CLI demo can come right after Phase 4 |

---

## Revised proposal text

**Title:** CodeLocator: Hybrid Retrieval for Bug Localization

**Keywords:** #information-retrieval, #code-search, #bug-localization, #software-engineering, #semantic-search

**Description:**

Finding the code responsible for a reported bug takes a lot of time in large
projects with hundreds or thousands of files. Developers often know what the
problem is but not where it lives. Keyword search helps, but it fails when the
bug report uses different words from the code.

This project builds CodeLocator, a bug localization tool: given a bug
description or error message, it ranks the files in a Python repository by how
likely they are to need the fix. This is the IR-based bug localization problem
studied by BugLocator (Zhou et al., 2012) and Ye et al. (2014). CodeLocator
compares three approaches on the same data: BM25 keyword search with code-aware
tokenization, semantic search with pretrained embedding models, and a hybrid
that fuses the two rankings. It also extracts file paths, identifiers and stack
traces from the report as extra signals.

The evaluation uses SWE-bench Lite, a public set of 300 real GitHub issues
from 12 Python projects paired with their fixes; the files changed by each fix
are the ground truth. I will report Acc@1/3/5/10, MRR and MAP at the file
level on at least 100–150 of these issues, and compare against published
results on the same benchmark (SweRank, 2025). My hypothesis is that fusing
keyword and semantic rankings beats either alone, with the largest gain over
BM25 on reports that share few words with the code. Because some
reports name the buggy file directly, and embedding models may have seen these
repositories, I will also report results with those easy cases removed.

The final demo is a small web app where a user points at a repository, enters
a bug description and sees the ranked files and functions. Function-level
ranking is a stretch goal.
