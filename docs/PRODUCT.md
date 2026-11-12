# CodeLocator: Product Overview

What CodeLocator is from a user's point of view: who uses it, what they see,
how it is added to a repository, and what is in scope for the course
deadline. The engineering plan is in [PLAN.md](PLAN.md).

## Contents

1. [In one sentence](#in-one-sentence)
2. [Who uses it and when](#who-uses-it-and-when)
3. [The product at a glance](#the-product-at-a-glance)
4. [Command-line tool](#1-command-line-tool-primary)
5. [Web app](#2-local-web-app-demo-and-exploration)
6. [GitHub issue bot](#3-github-issue-bot-stretch-goal)
7. [Python API](#4-python-api)
8. [Adding CodeLocator to any repository](#adding-codelocator-to-any-repository)
9. [What the user puts in, what they get back](#what-the-user-puts-in-what-they-get-back)
10. [How it works behind the scenes](#how-it-works-behind-the-scenes)
11. [Performance and cost](#performance-and-cost)
12. [Privacy](#privacy)
13. [Limitations](#limitations)
14. [Scope: course deadline vs. later](#scope-course-deadline-vs-later)
15. [Changes this implies for the plan](#changes-this-implies-for-the-plan)

---

## In one sentence

You paste a bug report or an error message, and CodeLocator tells you which
files and functions in your Python project are most likely responsible,
ranked, with the matching code shown.

It does **not** fix the bug. It answers the first question every developer
asks when a bug comes in: *where do I even start looking?*

## Who uses it and when

| User | Situation | What they need |
|---|---|---|
| **Developer fixing a bug** | Has an issue or a stack trace, doesn't know (or doesn't remember) which part of the codebase handles it | A short list of files and functions to open first |
| **Maintainer triaging issues** | New issues arrive daily in a large project and need to be routed to the right person or label | A quick guess at which module each issue touches |
| **New contributor** | Wants to fix a "good first issue" in a codebase they've never read | A starting point without reading thousands of files |

The common thread: the person knows *what* is wrong, written in plain words,
but not *where* in the code it lives. Plain keyword search (`grep`, GitHub
search) fails when the report says "the date in the header is parsed wrong"
and the code says `parse_http_date`.

## The product at a glance

> The terminal output, web app layout and issue comment below are mockups
> showing the intended design. File names are real django paths, but the
> scores and line numbers are illustrative, not real results.

CodeLocator is a **Python package** with four ways to use it, all built on
the same search engine:

| Surface | What it looks like | Who it's for | Status |
|---|---|---|---|
| **Command-line tool** | `codelocator search "..."` in a terminal | Developers, in any repo | Course deliverable (Phase 7) |
| **Local web app** | Browser page: text box, ranked results, code snippets | Demo, exploring results visually | Course deliverable (Phase 7) |
| **GitHub issue bot** | A comment on each new issue listing likely files | Maintainers | Stretch goal |
| **Python API** | `Locator(".").search("...")` | Other tools, notebooks, the evaluation itself | Comes free with the others |

Everything runs **on your machine**. There is no server to sign up for and
no code leaves your computer.

---

## 1. Command-line tool (primary)

This is the "add it to any repo" form. Install once, then run it from inside
any Python project.

```bash
pip install codelocator          # (from this repo: pip install -e .)
cd ~/code/my-python-project
codelocator index                # one-time: builds the index for this repo
codelocator search "Saving a model with a timezone-aware datetime raises TypeError"
```

What the user sees:

```
$ codelocator search "Saving a model with a timezone-aware datetime raises TypeError"

CodeLocator · my-python-project · hybrid (BM25 + CodeRankEmbed) · 9,940 chunks

  #  Score  File                                  Best match
  1  0.91   django/db/models/fields/__init__.py   DateTimeField.get_prep_value   L1580-1601
  2  0.74   django/utils/timezone.py              make_naive                     L243-257
  3  0.69   django/db/backends/utils.py           typecast_timestamp             L170-196
  4  0.52   django/db/models/base.py              Model.save_base                L800-842
  5  0.47   django/forms/fields.py                DateTimeField.to_python        L455-480

  Why #1: matched "datetime", "timezone", "aware"; semantic similarity 0.81

Show code for a result: codelocator show 1
```

```
$ codelocator show 1

django/db/models/fields/__init__.py  ·  DateTimeField.get_prep_value  ·  lines 1580-1601

1580      def get_prep_value(self, value):
1581          value = super().get_prep_value(value)
1582          value = self.to_python(value)
1583          if value is not None and settings.USE_TZ and timezone.is_naive(value):
....
```

**Commands**

| Command | What it does |
|---|---|
| `codelocator index [PATH]` | Build or update the index for the repo at `PATH` (default: current directory). Only changed files are re-processed. |
| `codelocator search "TEXT"` | Rank files for a bug description. Reads from stdin if `TEXT` is `-`, so a stack trace can be piped in. |
| `codelocator show N` | Print the code of result `N` from the last search, with line numbers. |
| `codelocator ui` | Open the web app (below) for this repo. |

**Useful options**

| Option | Meaning |
|---|---|
| `--method bm25 \| dense \| hybrid` | Which ranking to use (default `hybrid`) |
| `-k 10` | How many files to show |
| `--functions` | Rank functions instead of files |
| `--json` | Machine-readable output, for scripts and editors |
| `--include-tests` | Also search test files (skipped by default) |

**Pasting a stack trace** works directly:

```bash
python manage.py test 2>&1 | codelocator search -
```

File paths and function names in the traceback are pulled out and used as
strong hints (Phase 5).

---

## 2. Local web app (demo and exploration)

A small browser app that runs locally (Streamlit). It is the version shown in
the final presentation, because ranked results with highlighted code are
easier to follow visually than terminal output.

Started with `codelocator ui` (or `streamlit run app.py`), it opens at
`http://localhost:8501`:

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  CodeLocator                                                                  │
├──────────────────────┬────────────────────────────────────────────────────────┤
│ Repository           │  Describe the bug or paste an error                    │
│ [~/code/django    ]  │  ┌──────────────────────────────────────────────────┐  │
│ [ Index repo ]       │  │ Saving a model with a timezone-aware datetime    │  │
│ ✓ 715 files,         │  │ raises TypeError: can't compare offset-naive and │  │
│   9,940 chunks       │  │ offset-aware datetimes                           │  │
│                      │  └──────────────────────────────────────────────────┘  │
│ Method               │  [ Find relevant code ]                                │
│ (•) Hybrid           │                                                        │
│ ( ) Keyword (BM25)   │  Hints found: "TypeError", "offset-naive"              │
│ ( ) Semantic         │                                                        │
│                      │  1. django/db/models/fields/__init__.py      0.91  ▼   │
│ Results              │     DateTimeField.get_prep_value  (L1580-1601)         │
│ (•) Files            │     ┌────────────────────────────────────────────────┐ │
│ ( ) Functions        │     │1583  if value is not None and settings.USE_TZ  │ │
│                      │     │      and timezone.is_naive(value):             │ │
│ Show top [10 ▾]      │     └────────────────────────────────────────────────┘ │
│                      │     Matched: datetime · timezone · naive               │
│ ☐ Compare methods    │  2. django/utils/timezone.py                 0.74  ▶   │
│                      │  3. django/db/backends/utils.py              0.69  ▶   │
└──────────────────────┴────────────────────────────────────────────────────────┘
```

**Features**

- Repo path box and an **Index** button with a progress bar (first index of a large repo takes a few minutes, mostly embeddings; later updates are seconds).
- A text box for the bug report; pasting a traceback works.
- **Results list:** file, best-matching function, line range and score; expand a result to see the code with the matched terms highlighted.
- **"Why this result":** the shared keywords and the semantic similarity, so the ranking isn't a black box.
- **Compare methods** toggle: BM25, semantic and hybrid rankings side by side. This is the visual version of the project's research question and is the centerpiece of the demo.
- **Benchmark mode** (demo only): pick a SWE-bench issue from the evaluation set and see where the real fixed file landed in each method's ranking.

---

## 3. GitHub issue bot (stretch goal)

The most "drop it into any repo" form: a GitHub Action that runs whenever an
issue is opened and comments with the likely files. Adding it is one file in
the target repo, `.github/workflows/codelocator.yml`:

```yaml
name: CodeLocator
on:
  issues:
    types: [opened]
permissions:
  issues: write
  contents: read
jobs:
  locate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install codelocator
      - run: codelocator comment-issue --method bm25 -k 5
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

What maintainers see on the issue:

> **Likely relevant code** (CodeLocator, keyword + semantic search)
>
> | # | File | Function |
> |---|---|---|
> | 1 | `django/db/models/fields/__init__.py` | `DateTimeField.get_prep_value` |
> | 2 | `django/utils/timezone.py` | `make_naive` |
> | 3 | `django/db/backends/utils.py` | `typecast_timestamp` |
>
> Automatically generated suggestions; may be wrong.

Notes:
- Default to BM25 in CI: it needs no model download and runs in seconds. Semantic search in CI needs the embedding model downloaded and cached between runs (`actions/cache`), which is a later improvement.
- Uses only the built-in `GITHUB_TOKEN`; nothing to configure.
- Estimated effort: about 4 hours on top of the CLI.

---

## 4. Python API

The same engine, for scripts, notebooks and other tools. The evaluation
harness uses this too.

```python
from codelocator import Locator

loc = Locator("~/code/django")          # loads the saved index, or builds one
for r in loc.search("timezone-aware datetime raises TypeError", k=5):
    print(r.file, r.best_symbol, r.score)
```

---

## Adding CodeLocator to any repository

**Requirements:** a Python project (any size), Python 3.11+ on the machine.
Git is optional; if the folder is a git repo, unchanged files are detected
from git and re-indexing is faster.

**Steps**

1. `pip install codelocator` (one time, per machine).
2. `cd` into the project and run `codelocator index`.
3. Search with `codelocator search "..."` or open `codelocator ui`.

**What it creates in the repo:** a single `.codelocator/` folder holding the
index. It never edits project files. To keep the index out of version control
without touching the project's `.gitignore`, `codelocator index` adds
`.codelocator/` to `.git/info/exclude` (git's local, uncommitted ignore list).
Deleting the folder removes every trace.

```
my-python-project/
├── .codelocator/            ← created by `codelocator index`, ignored by git
│   ├── manifest.json        files, content hashes, model names, settings
│   ├── chunks.jsonl         every function/class chunk with its line range
│   ├── bm25/                keyword index
│   └── embeddings.npy       one vector per chunk
├── src/...
└── ...
```

**Keeping it up to date:** `codelocator index` compares each file's content
hash with the manifest and only re-chunks and re-embeds files that changed.
A search on a stale index still works and prints a one-line warning
suggesting a re-index.

**What gets indexed:** every `.py` file except tests, vendored code and
anything in `.gitignore`. `--include-tests` and an optional
`.codelocator.toml` (`exclude = ["docs/*"]`) change this.

---

## What the user puts in, what they get back

**Input:** free text, any of:
- an issue title and description ("Admin changelist crashes when list_filter uses a related field")
- an error message ("TypeError: can't compare offset-naive and offset-aware datetimes")
- a full stack trace
- a mix of the above, as GitHub issues usually are

**Output:** a ranked list. For each result:

| Field | Example | Meaning |
|---|---|---|
| Rank | 1 | Position in the list |
| File | `django/utils/timezone.py` | The file that may need the fix |
| Best match | `make_naive` (L243–257) | The function in that file that matched best |
| Score | 0.74 | Relative confidence; only meaningful compared to other results for the same query |
| Why | matched "timezone", "naive"; semantic 0.69 | Which signals put it there |

---

## How it works behind the scenes

```
 Bug report ──► Query processing ──────────────┐
                (pull out paths, function       │
                 names, stack frames)           ▼
                                        ┌──────────────┐
 Repository ──► Chunker ──► Index ─────►│  BM25 search │──┐
                (functions,  (built     └──────────────┘  │    ┌────────────┐
                 classes)     once,     ┌──────────────┐  ├───►│ Rank fusion│──► Ranked files
                              updated   │ Semantic     │──┘    │ + hints    │    + best function
                              by diff)  │ search       │       └────────────┘
                                        └──────────────┘
```

1. **Chunker:** splits each file into functions, methods and class headers (Phase 2, done).
2. **BM25 search:** keyword matching that understands `snake_case` and `camelCase` (Phase 3).
3. **Semantic search:** an embedding model trained on code (`CodeRankEmbed`) matches meaning, not just words (Phase 4).
4. **Rank fusion and hints:** combines both rankings and boosts files named in the report or stack trace (Phase 5).
5. **File ranking:** each file is scored by its best-matching function, which is also what the user sees as "best match".

---

## Performance and cost

Measured on the evaluation repos so far (MacBook, BM25 only):

| Repo size | Example | Files indexed | Chunks | BM25 index build | Search |
|---|---|---|---|---|---|
| Small | flask | 31 | ~400 | under 0.1 s | under 1 ms |
| Medium | sphinx | 180 | ~5,000 | ~0.5 s | ~2 ms |
| Large | django | ~715 | ~10,000 | ~1 s | ~4 ms |
| Large | sympy | ~610 | ~14,000 | ~2 s | ~5 ms |

Semantic search adds a one-time embedding cost when a repo is first indexed;
estimated at a few minutes on a laptop for a django-sized repo (to be
measured in Phase 4). After that, only changed functions are re-embedded, and
a search adds well under a second.

**Cost:** free. Everything runs locally; the embedding models are open
(`all-MiniLM-L6-v2`: Apache 2.0, `CodeRankEmbed`: MIT) and download once
(about 100–550 MB).

**Accuracy users can expect:** on SWE-bench Lite, published results put the
correct file first about 39% of the time for BM25 and about 53% for
CodeRankEmbed, and in the top 5 about 62% and 85% of the time. CodeLocator's
own BM25 baseline, measured on the 150-issue evaluation subset, puts the
correct file first 43% of the time, in the top 5 71% and in the top 10 81%.
Semantic and hybrid numbers will be added after Phases 4–5.

## Privacy

- No network access is needed after the embedding model is downloaded.
- Code and bug reports are never sent anywhere. (The GitHub bot runs inside the repo's own GitHub Actions, which already has the code.)
- The index lives only in `.codelocator/` inside the project.

## Limitations

- **Python only.** The chunker uses Python's own parser. Other languages are a future extension (via `tree-sitter`).
- **Points, doesn't fix.** It narrows the search; a person still reads the code.
- **Needs a description of the symptom.** "It's broken" gives nothing to match; an error message or a sentence about the behavior is enough.
- **Bugs spread across many files** are harder: the list shows the most related files, but the fix may also touch others.
- **First index of a large repo** takes a few minutes with semantic search on (keyword search alone is near-instant).
- **Scores are relative.** A score of 0.9 doesn't mean "90% likely"; it means "ranked above the others for this query".

---

## Scope: course deadline vs. later

| Feature | Course deliverable | Stretch (if time) | Future |
|---|---|---|---|
| Search engine (BM25, semantic, hybrid, hints) | ✓ | | |
| CLI: `index`, `search`, `show` | ✓ | | |
| Saved, incrementally updated index in `.codelocator/` | ✓ | | |
| Web app with method comparison and benchmark mode | ✓ | | |
| "Why this result" explanations | ✓ (matched terms) | semantic highlights | |
| Function-level results (`--functions`) | | ✓ | |
| GitHub issue bot | | ✓ | |
| `codelocator ui` launcher, `--json` output | | ✓ | |
| Semantic search inside the GitHub bot (cached model) | | | ✓ |
| Editor integration (VS Code "find code for this issue") | | | ✓ |
| Other languages | | | ✓ |
| Publishing to PyPI | | | ✓ |

**Recommendation:** the CLI is the real product, since it is what makes the
tool usable in any repository. The web app is the demo, since it makes the
research comparison visible. Build the GitHub bot only after Phase 6 if
there's time; it is the most impressive "add it to any repo" story for the
presentation, but it adds nothing to the evaluation.

## Changes this implies for the plan

Phase 7 in [PLAN.md](PLAN.md) already covers the CLI, the saved index and
the web app. This document adds detail that Phase 7 should include:

| Addition | Phase | Extra time |
|---|---|---|
| Index stored in `.codelocator/`, excluded via `.git/info/exclude` | 7 | small |
| Incremental re-indexing by content hash (reuses the Phase 4 embedding cache) | 7 | ~1 h |
| Reading uncommitted files from disk (not just from git objects) | 7 | ~0.5 h |
| `show N` command and stdin input for stack traces | 7 | ~0.5 h |
| "Why this result" (matched terms) in CLI and web app | 7 | ~1 h |
| Compare-methods view and benchmark mode in the web app | 7 | ~1.5 h |
| GitHub issue bot | Stretch | ~4 h |

Together this is about 4.5 hours more than Phase 7's current 6, so Phase 7
becomes about 10 hours. If that doesn't fit, cut benchmark mode first, then
`show N`.
