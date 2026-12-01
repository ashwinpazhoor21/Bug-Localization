"""Command-line tool.

    codelocator index [PATH]            build or update the index of a repo
    codelocator search "TEXT"           rank files for a bug report
    codelocator search "TEXT" --functions   rank functions instead of files
    codelocator show N                  print the code of result N of the last search
    codelocator ui [PATH]               open the web app for a repo
    pytest 2>&1 | codelocator search -  read the report (a stack trace) from stdin

``search`` and ``show`` use the nearest indexed folder at or above the
current directory (or ``--repo``); ``search`` builds an index first if there
is none. The last search is saved in ``.codelocator/last_search.json`` so
``show`` can refer to its results by number.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .explain import chunk_line_numbers, highlight, matched_terms
from .files import INDEX_DIR_NAME, read_text
from .index import RepoIndex
from .locator import Locator, default_method, find_root, resolve_method, uses_embeddings
from .methods import METHODS
from .types import Chunk, SearchResult

LAST_SEARCH = "last_search.json"


def _progress(done: int, total: int, path: str) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r\033[KIndexing {done}/{total}  {path[-60:]}", end=end, file=sys.stderr, flush=True)


def _score_digits(scores: list[float]) -> int:
    # BM25 scores are in the tens; fused (RRF) scores are a few hundredths.
    return 2 if max((abs(x) for x in scores), default=0) >= 1 else 4


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #
def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.path).expanduser().resolve()
    if not root.is_dir():
        print(f"error: not a folder: {root}", file=sys.stderr)
        return 2
    existed = RepoIndex.exists(root)
    idx, stats = RepoIndex.open(root, include_tests=args.include_tests, progress=_progress)
    verb = "Updated" if existed else "Built"
    print(f"{verb} index for {root} in {stats.seconds:.1f}s: "
          f"{len(idx.files):,} files, {len(idx.chunks):,} chunks")
    if existed:
        print(f"  {stats.summary()}")
    method = args.method or default_method()
    if uses_embeddings(method):
        _prepare_embeddings(root, method, idx.include_tests)
    return 0


def _prepare_embeddings(root: Path, method: str, include_tests: bool) -> None:
    """Embed new or changed functions now, so the first search doesn't stall for minutes."""
    print(f"Preparing {method} search: embedding new and changed functions "
          "(the first run on a large repo can take several minutes)...", file=sys.stderr)
    t0 = time.perf_counter()
    r = Locator(root, method=method, include_tests=include_tests).retriever()
    stats = getattr(r, "stats", None)
    detail = f": {stats.embedded:,} embedded, {stats.cached:,} reused" if stats else ""
    print(f"  done in {time.perf_counter() - t0:.1f}s{detail}")


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def _open_locator(args: argparse.Namespace) -> Locator:
    root = find_root(args.repo)
    if not RepoIndex.exists(root):
        print(f"No index in {root}; building one (codelocator index)...", file=sys.stderr)
    return Locator(root, method=args.method, include_tests=args.include_tests, progress=_progress)


def _result_rows(loc: Locator, text: str, results: list[SearchResult]) -> list[dict]:
    rows = []
    for i, r in enumerate(results, 1):
        chunk = loc.best_chunk(r)
        rows.append({
            "rank": i, "file": r.file, "score": round(r.score, 5), "symbol": r.best_symbol,
            "start_line": r.best_lines[0], "end_line": r.best_lines[1],
            "matched_terms": matched_terms(text, chunk) if chunk else [],
        })
    return rows


def _why(row: dict, limit: int = 8) -> str:
    terms = row["matched_terms"]
    if not terms:
        return "no shared words (ranked by meaning only)"
    more = f" and {len(terms) - limit} more" if len(terms) > limit else ""
    return "matched " + ", ".join(f'"{t}"' for t in terms[:limit]) + more


def _print_table(loc: Locator, rows: list[dict], functions: bool = False) -> None:
    level = " · functions" if functions else ""
    print(f"CodeLocator · {loc.root.name} · {loc.method}{level} · {len(loc.chunks):,} chunks\n")
    if not rows:
        print("  No file shares any words with the report. Try adding an error message or names.")
        return
    header = ("#", "Score", "File", "Function" if functions else "Best match", "Lines")
    digits = _score_digits([r["score"] for r in rows])
    table = [(str(r["rank"]), f"{r['score']:.{digits}f}", r["file"], r["symbol"],
              f"L{r['start_line']}-{r['end_line']}") for r in rows]
    widths = [max(len(row[i]) for row in [header, *table]) for i in range(len(header))]
    for row in [header, *table]:
        cells = [row[0].rjust(widths[0]), row[1].rjust(widths[1]),
                 *(c.ljust(w) for c, w in zip(row[2:], widths[2:]))]
        print("  " + "  ".join(cells).rstrip())
    print(f"\n  Why #1: {_why(rows[0])}")
    print("\nShow code for a result: codelocator show 1")


def cmd_search(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    if not text.strip():
        print("error: empty bug report", file=sys.stderr)
        return 2
    if not Path(args.repo).expanduser().is_dir():
        print(f"error: not a folder: {args.repo}", file=sys.stderr)
        return 2
    loc = _open_locator(args)
    stale = [] if loc.built_stats else loc.stale_files()
    if stale:
        print(f"warning: {len(stale)} file(s) changed since the last index "
              f"(e.g. {stale[0]}); run `codelocator index` to update", file=sys.stderr)
    if loc.missing_tests:
        print("warning: the index has no test files; run `codelocator index --include-tests`",
              file=sys.stderr)
    try:
        results = (loc.search_functions(text, k=args.k) if args.functions
                   else loc.search(text, k=args.k))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    rows = _result_rows(loc, text, results)
    out = {"repo": str(loc.root), "method": loc.method, "level": "function" if args.functions else "file",
           "query": text, "n_chunks": len(loc.chunks), "stale_files": stale, "results": rows}
    (loc.index.dir / LAST_SEARCH).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        _print_table(loc, rows, functions=args.functions)
    return 0


# --------------------------------------------------------------------------- #
# show
# --------------------------------------------------------------------------- #
def _numbered(lines: list[str], nums: list[int]) -> list[str]:
    """Lines with their numbers; a "..." row marks lines skipped inside the chunk."""
    width = len(str(nums[-1])) if nums else 1
    out: list[str] = []
    for i, (n, line) in enumerate(zip(nums, lines)):
        if i and n != nums[i - 1] + 1:
            out.append("." * width)
        out.append(f"{n:>{width}}  {line}" if line else f"{n:>{width}}")
    return out


def cmd_show(args: argparse.Namespace) -> int:
    root = find_root(args.repo)
    saved = root / INDEX_DIR_NAME / LAST_SEARCH
    if not saved.is_file():
        print(f"error: no saved search in {root}; run `codelocator search` first", file=sys.stderr)
        return 2
    last = json.loads(saved.read_text(encoding="utf-8"))
    rows = last["results"]
    if not 1 <= args.n <= len(rows):
        print(f"error: the last search has {len(rows)} result(s); pick 1-{len(rows)}", file=sys.stderr)
        return 2
    row = rows[args.n - 1]
    lines = (row["start_line"], row["end_line"])
    chunk: Chunk | None = None
    if RepoIndex.exists(root):
        chunk = next((c for c in RepoIndex.load(root).file_chunks(row["file"])
                      if c.symbol == row["symbol"] and (c.start_line, c.end_line) == lines), None)
    source = read_text(root, row["file"]) if (root / row["file"]).is_file() else None

    if chunk and source is not None and (nums := chunk_line_numbers(chunk, source)):
        code = _numbered(chunk.text.split("\n"), nums)
    elif chunk:
        print("note: the file changed since it was indexed; showing the indexed code", file=sys.stderr)
        code = chunk.text.split("\n")
    elif source is not None:
        print("note: the index changed since the search; showing the current file", file=sys.stderr)
        file_lines = source.splitlines()[lines[0] - 1:lines[1]]
        code = _numbered(file_lines, list(range(lines[0], lines[0] + len(file_lines))))
    else:
        print(f"error: {row['file']} no longer exists", file=sys.stderr)
        return 1

    terms = row.get("matched_terms", [])
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
        code = [highlight(line, terms, lambda w: f"\033[1;33m{w}\033[0m") for line in code]
    print(f"{row['file']}  ·  {row['symbol']}  ·  lines {lines[0]}-{lines[1]}")
    if terms:
        print("Matched: " + " · ".join(terms))
    print()
    print("\n".join(code))
    return 0


# --------------------------------------------------------------------------- #
# ui
# --------------------------------------------------------------------------- #
def cmd_ui(args: argparse.Namespace) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("error: the web app needs Streamlit: pip install 'codelocator[app]'", file=sys.stderr)
        return 2
    root = find_root(args.path)
    # Streamlit runs a script file. A two-line launcher in a temp folder imports the
    # app from the package, so this works without the source checkout's app.py.
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        p for p in (pkg_parent, os.environ.get("PYTHONPATH")) if p)}
    with tempfile.TemporaryDirectory() as tmp:
        launcher = Path(tmp) / "codelocator_app.py"
        launcher.write_text("from codelocator.webapp import main\n\nmain()\n")
        # Usage statistics are off: nothing about the user's code or searches leaves the machine.
        cmd = [sys.executable, "-m", "streamlit", "run", str(launcher),
               "--server.port", str(args.port), "--browser.gatherUsageStats", "false"]
        if args.headless:
            cmd += ["--server.headless", "true"]
        cmd += ["--", "--repo", str(root)]
        try:
            return subprocess.call(cmd, env=env)
        except KeyboardInterrupt:
            return 0


# --------------------------------------------------------------------------- #
def _method(name: str) -> str:
    try:
        return resolve_method(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="codelocator",
                                 description="Find the files most likely to need a fix for a bug report.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="build or update the index of a repo")
    p.add_argument("path", nargs="?", default=".", help="repo folder (default: current directory)")
    p.add_argument("--include-tests", action=argparse.BooleanOptionalAction, default=None,
                   help="also index test files (the choice is remembered)")
    p.add_argument("--method", type=_method, default=None,
                   help=f"search method to prepare embeddings for (default: {default_method()})")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="rank files for a bug report")
    p.add_argument("text", help='bug report or error message; "-" reads it from stdin')
    p.add_argument("--repo", default=".", help="repo folder (default: nearest indexed folder)")
    p.add_argument("--method", type=_method, default=None,
                   help=f"one of {', '.join(sorted(METHODS))} (default: {default_method()})")
    p.add_argument("-k", type=int, default=10, help="number of results to show (default: 10)")
    p.add_argument("--functions", action="store_true",
                   help="rank functions and methods instead of files")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--include-tests", action="store_true", help="also rank test files")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("show", help="print the code of result N from the last search")
    p.add_argument("n", type=int, help="result number")
    p.add_argument("--repo", default=".", help="repo folder (default: nearest indexed folder)")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("ui", help="open the web app")
    p.add_argument("path", nargs="?", default=".", help="repo folder (default: nearest indexed folder)")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true", help="do not open a browser")
    p.set_defaults(func=cmd_ui)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
