"""Streamlit web app over a local repository.

Start it with ``codelocator ui [PATH]`` or ``streamlit run app.py -- --repo PATH``.
The sidebar picks the repo (with an Index button), the method and how many
results to show; the main area takes the bug report and shows ranked files
with their best-matching code, matched terms highlighted. The compare toggle
shows every registered method's ranking side by side instead. Benchmark mode
replays an issue from the evaluation subset and shows where the file the real
fix changed lands under each method.

Everything heavy is cached across reruns with ``st.cache_resource``: the
``Locator`` keeps one built retriever per method, so switching methods or
searching again does not rebuild the index.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Sequence

import streamlit as st

from codelocator import benchmark
from codelocator.compare import file_ranks, side_by_side
from codelocator.explain import matched_terms
from codelocator.files import read_text
from codelocator.index import RepoIndex
from codelocator.locator import Locator, default_method, main_methods
from codelocator.methods import METHODS
from codelocator.render import snippet_html

LABELS = {
    "bm25": "Keyword (BM25)",
    "bm25-sum3": "Keyword (BM25, top-3 sum)",
    "dense-minilm": "Semantic (MiniLM)",
    "dense-coderank": "Semantic (CodeRankEmbed)",
    "hybrid": "Hybrid",
    "hybrid-hints": "Hybrid + hints",
}


def label(method: str) -> str:
    return LABELS.get(method, method)


def md_escape(text: str) -> str:
    """Escape Markdown so paths like ``fields/__init__.py`` are not read as bold text."""
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", text)


def methods() -> list[str]:
    """Every registry method: the main ones first (default leading), then research variants."""
    main = main_methods()
    return main + [m for m in METHODS if m not in main]


def start_repo() -> str:
    """The ``--repo`` passed after ``--`` on the streamlit command line, else the cwd."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--repo", default=".")
    args, _ = ap.parse_known_args(sys.argv[1:])
    return str(Path(args.repo).expanduser().resolve())


@st.cache_resource(show_spinner="Loading index...", max_entries=4)
def get_locator(root: str, include_tests: bool) -> Locator:
    return Locator(root, include_tests=include_tests)


@st.cache_data(ttl=20, show_spinner=False)
def stale_count(root: str, include_tests: bool, updated_at: str | None) -> int:
    # Checking means listing and stat-ing every file, so it is not redone on every rerun.
    return len(get_locator(root, include_tests).stale_files())


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def index_repo(root: Path, include_tests: bool) -> None:
    bar = st.sidebar.progress(0.0, text="Scanning files...")

    def progress(done: int, total: int, path: str) -> None:
        bar.progress(done / total, text=f"Indexing {done:,}/{total:,}: {Path(path).name}")

    _, stats = RepoIndex.open(root, include_tests=include_tests, progress=progress)
    bar.empty()
    get_locator.clear()
    stale_count.clear()
    st.session_state["index_note"] = f"{stats.summary()} ({stats.seconds:.1f}s)"


def sidebar() -> tuple[Locator | None, dict]:
    sb = st.sidebar
    mode = sb.radio("Mode", ["Search a repo", "Benchmark"], horizontal=True, key="mode")
    if mode == "Benchmark":
        sb.header("Benchmark")
        return None, {"mode": mode, "k": sb.selectbox("Show top", [5, 10, 20, 50], index=1, key="bench_k")}

    sb.header("Repository")
    root_text = sb.text_input("Repository path", value=start_repo(), key="repo")
    include_tests = sb.checkbox("Include test files", value=False, key="include_tests")
    root = Path(root_text).expanduser()
    clicked = sb.button("Index repo", type="primary", key="index")

    loc: Locator | None = None
    if not root.is_dir():
        sb.error("Not a folder.")
    else:
        root = root.resolve()
        if clicked:
            index_repo(root, include_tests)
        if not RepoIndex.exists(root):
            sb.info("Not indexed yet. Click **Index repo** (BM25 takes a few seconds).")
        else:
            loc = get_locator(str(root), include_tests)
            sb.success(f"Indexed: {len(loc.index.files):,} files, {len(loc.chunks):,} chunks")
            if note := st.session_state.pop("index_note", None):
                sb.caption(note)
            if n := stale_count(str(root), include_tests, loc.index.updated_at):
                sb.warning(f"{n} file(s) changed since indexing. Click **Index repo** to update.")
            if loc.missing_tests:
                sb.warning("The index has no test files. Click **Index repo** to add them.")

    sb.header("Search")
    opts = {
        "mode": mode,
        "method": sb.radio("Method", methods(), format_func=label, key="method"),
        "k": sb.selectbox("Show top", [5, 10, 20, 50], index=1, key="k"),
        "compare": sb.toggle("Compare methods", key="compare",
                             help="Rank with hybrid, CodeRankEmbed and BM25 and show the lists side by side"),
    }
    return loc, opts


# --------------------------------------------------------------------------- #
# Search view
# --------------------------------------------------------------------------- #
def show_results(loc: Locator, query: str, method: str, k: int) -> None:
    with st.spinner(f"Ranking with {label(method)}..."):
        results = loc.search(query, k=k, method=method)
    if not results:
        st.warning("No file shares any words with the report. Try adding an error message or names.")
        return
    st.caption(f"{label(method)} · {len(loc.chunks):,} chunks · "
               "scores are only comparable within one search")
    for i, r in enumerate(results, 1):
        chunk = loc.best_chunk(r)
        terms = matched_terms(query, chunk) if chunk else []
        a, b = r.best_lines
        title = f"**{i}. {md_escape(r.file)}**  ·  `{r.best_symbol}`  L{a}-{b}  ·  score {r.score:.3g}"
        with st.expander(title, expanded=(i == 1)):
            st.markdown("Matched: " + " · ".join(f"`{t}`" for t in terms) if terms
                        else "No shared words (ranked by meaning only).")
            if chunk:
                source = read_text(loc.root, r.file) if (loc.root / r.file).is_file() else None
                st.html(snippet_html(chunk, source, terms))


def rank_all(rank, names: list[str]) -> dict:
    """Full ranking per method; a method that fails (say, a missing model) is reported and skipped."""
    rankings = {}
    for m in names:
        try:
            with st.spinner(f"Ranking with {label(m)}..."):
                rankings[m] = rank(m)
        except Exception as e:  # noqa: BLE001  (show the error, keep the other methods)
            st.warning(f"{label(m)} failed: {e}")
    return rankings


def show_rank_tables(rankings: dict, k: int, gold: Sequence[str] = ()) -> None:
    import pandas as pd

    names = {m: label(m) for m in rankings}
    st.subheader("Top files per method")
    top = pd.DataFrame(side_by_side(rankings, k)).set_index("rank").rename(columns=names)
    if gold:
        top = top.style.map(lambda v: "background-color: rgba(60, 180, 90, 0.35)" if v in gold else "")
    st.dataframe(top, width="stretch")

    st.subheader("Where each file ranks")
    st.caption("Rank of every file that is in some method's top list; empty means not ranked.")
    ranks = pd.DataFrame(file_ranks(rankings, k, extra=gold)).set_index("file").rename(columns=names)
    st.dataframe(ranks.astype("Int64"), width="stretch")


def show_compare(loc: Locator, query: str, k: int) -> None:
    rankings = rank_all(lambda m: loc.search(query, k=None, method=m), main_methods())
    if rankings:
        show_rank_tables(rankings, k)


def search_view(loc: Locator | None, opts: dict) -> None:
    text = st.text_area("Describe the bug or paste an error", height=150, key="bug",
                        placeholder="Saving a model with a timezone-aware datetime raises TypeError ...")
    if st.button("Find relevant code", type="primary", key="find"):
        st.session_state["query"] = text
    query = st.session_state.get("query", "").strip()
    if loc is None:
        st.info("Pick a repository in the sidebar and index it to start.")
        return
    if query and opts["compare"]:
        show_compare(loc, query, opts["k"])
    elif query:
        show_results(loc, query, opts["method"], opts["k"])


# --------------------------------------------------------------------------- #
# Benchmark view
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the evaluation subset...")
def bench_instances() -> dict:
    return benchmark.load_instances()


@st.cache_resource(show_spinner=False, max_entries=2)
def bench_chunks(iid: str) -> list:
    return benchmark.snapshot_chunks(bench_instances()[iid])


@st.cache_resource(show_spinner=False, max_entries=24)
def bench_ranking(iid: str, method: str) -> list:
    inst = bench_instances()[iid]
    return benchmark.rank_snapshot(bench_chunks(iid), inst.problem_statement, method)


def benchmark_view(k: int) -> None:
    st.caption("Pick an issue from the 150-issue SWE-bench Lite evaluation subset. Each method "
               "ranks the repo as it was before the fix; the file the real fix changed is "
               "highlighted.")
    iid = st.selectbox("Issue", benchmark.subset_ids(), key="bench_issue")
    try:
        inst = bench_instances()[iid]
    except Exception as e:  # noqa: BLE001  (datasets missing, no cached copy, ...)
        st.error(f"Could not load the evaluation subset: {e}")
        return
    st.markdown(f"**{inst.repo}** at `{inst.base_commit[:10]}` · the fix changed "
                + ", ".join(f"`{g}`" for g in inst.gold_files))
    with st.expander("Issue text"):
        st.markdown(inst.problem_statement)
    if st.button("Rank with each method", type="primary", key="bench_run"):
        st.session_state["bench_ran"] = iid
    if st.session_state.get("bench_ran") != iid:
        return
    try:
        with st.spinner("Reading the snapshot from git..."):
            chunks = bench_chunks(iid)
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    st.caption(f"Snapshot: {len({c.file for c in chunks}):,} files, {len(chunks):,} chunks")

    rankings = rank_all(lambda m: bench_ranking(iid, m), main_methods())
    if not rankings:
        return
    st.subheader("Rank of the fixed file")
    for col, (m, ranking) in zip(st.columns(len(rankings)), rankings.items()):
        rank = benchmark.gold_rank(ranking, inst.gold_files)
        col.metric(label(m), "not ranked" if math.isinf(rank) else f"#{int(rank)}")
    show_rank_tables(rankings, k, gold=list(inst.gold_files))


def main() -> None:
    st.set_page_config(page_title="CodeLocator", layout="wide")
    st.title("CodeLocator")
    st.caption("Paste a bug report or an error; get the files most likely to need the fix.")
    loc, opts = sidebar()
    if opts["mode"] == "Benchmark":
        benchmark_view(opts["k"])
    else:
        search_view(loc, opts)
