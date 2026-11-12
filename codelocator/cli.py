"""Command-line tool.

    codelocator index [PATH]            build or update the index of a repo
    codelocator search "TEXT"           rank files for a bug report
    pytest 2>&1 | codelocator search -  read the report (a stack trace) from stdin

``search`` uses the nearest indexed folder at or above the current
directory (or ``--repo``), and builds an index first if there is none.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .explain import matched_terms
from .index import RepoIndex
from .locator import Locator, default_method, find_root, resolve_method
from .methods import METHODS
from .types import SearchResult


def _progress(done: int, total: int, path: str) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r\033[KIndexing {done}/{total}  {path[-60:]}", end=end, file=sys.stderr, flush=True)


def _fmt_score(score: float) -> str:
    return f"{score:.3f}" if abs(score) < 10 else f"{score:.2f}"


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
    return 0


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


def _print_table(loc: Locator, rows: list[dict]) -> None:
    n_files = len({c.file for c in loc.chunks})
    print(f"CodeLocator · {loc.root.name} · {loc.method} · "
          f"{n_files:,} files, {len(loc.chunks):,} chunks\n")
    if not rows:
        print("  No file shares any words with the report. Try adding an error message or names.")
        return
    header = ("#", "Score", "File", "Best match", "Lines")
    table = [(str(r["rank"]), _fmt_score(r["score"]), r["file"], r["symbol"],
              f"L{r['start_line']}-{r['end_line']}") for r in rows]
    widths = [max(len(row[i]) for row in [header, *table]) for i in range(len(header))]
    for row in [header, *table]:
        cells = [row[0].rjust(widths[0]), row[1].rjust(widths[1]),
                 *(c.ljust(w) for c, w in zip(row[2:], widths[2:]))]
        print("  " + "  ".join(cells).rstrip())
    print(f"\n  Why #1: {_why(rows[0])}")


def cmd_search(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    if not text.strip():
        print("error: empty bug report", file=sys.stderr)
        return 2
    loc = _open_locator(args)
    stale = [] if loc.built_stats else loc.stale_files()
    if stale:
        print(f"warning: {len(stale)} file(s) changed since the last index "
              f"(e.g. {stale[0]}); run `codelocator index` to update", file=sys.stderr)
    if loc.missing_tests:
        print("warning: the index has no test files; run `codelocator index --include-tests`",
              file=sys.stderr)
    results = loc.search(text, k=args.k)
    rows = _result_rows(loc, text, results)
    if args.json:
        out = {"repo": str(loc.root), "method": loc.method, "query": text,
               "n_chunks": len(loc.chunks), "stale_files": stale, "results": rows}
        print(json.dumps(out, indent=2))
    else:
        _print_table(loc, rows)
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
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="rank files for a bug report")
    p.add_argument("text", help='bug report or error message; "-" reads it from stdin')
    p.add_argument("--repo", default=".", help="repo folder (default: nearest indexed folder)")
    p.add_argument("--method", type=_method, default=None,
                   help=f"one of {', '.join(sorted(METHODS))} (default: {default_method()})")
    p.add_argument("-k", type=int, default=10, help="number of files to show (default: 10)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--include-tests", action="store_true", help="also rank test files")
    p.set_defaults(func=cmd_search)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
