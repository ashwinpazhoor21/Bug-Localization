from pathlib import Path

import pytest

from codelocator.chunker import chunk_file
from codelocator.cli import main
from codelocator.render import snippet_html

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_snippet_html_numbers_and_marks():
    source = "class A:\n    count = 1\n\n    def go(self):\n        pass\n\n    y = '<b>'\n"
    header = next(c for c in chunk_file("a.py", source) if c.symbol == "A")
    html = snippet_html(header, source, ["count"])
    assert "&#8942;" in html  # gap where the method was skipped
    assert "<mark" in html and ">count</mark>" in html
    assert "&lt;b&gt;" in html and "<b>" not in html
    assert ">7</span>" in html


def test_snippet_html_without_source_or_after_edit():
    source = "def f():\n    return 1\n"
    (c,) = chunk_file("a.py", source)
    assert "changed since it was indexed" not in snippet_html(c, None, [])
    assert "changed since it was indexed" in snippet_html(c, "def g():\n    pass\n", [])
    assert "1 more lines" in snippet_html(c, source, [], max_lines=1)


def test_ui_command_launches_streamlit(monkeypatch, plain_repo):
    pytest.importorskip("streamlit")
    calls = []

    def fake_call(cmd, env):
        launcher = Path(cmd[4])
        calls.append((cmd, launcher.read_text(), env))
        return 0

    monkeypatch.setattr("subprocess.call", fake_call)
    assert main(["ui", str(plain_repo), "--port", "8599", "--headless"]) == 0
    (cmd, launcher, env), = calls
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[-3:] == ["--", "--repo", str(plain_repo.resolve())]
    assert "--server.headless" in cmd and "8599" in cmd
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"
    assert "from codelocator.webapp import main" in launcher
    assert str(Path(__file__).resolve().parent.parent) in env["PYTHONPATH"]


@pytest.fixture
def app():
    testing = pytest.importorskip("streamlit.testing.v1")
    return testing.AppTest.from_file(str(APP), default_timeout=60)


def test_app_index_and_search(app, plain_repo):
    app.run()
    assert not app.exception
    app.text_input(key="repo").set_value(str(plain_repo)).run()
    assert any("Not indexed yet" in i.value for i in app.sidebar.info)

    app.button(key="index").click().run()
    assert not app.exception
    assert any("3 files" in s.value for s in app.sidebar.success)
    assert (plain_repo / ".codelocator" / "manifest.json").is_file()

    app.text_area(key="bug").set_value("Parsing the HTTP date header fails").run()
    app.button(key="find").click().run()
    assert not app.exception
    labels = [e.label for e in app.expander]
    assert labels and labels[0].startswith("**1. pkg/http.py**")
    html = "".join(h.proto.body for h in app.get("html"))
    assert "parse_http_date" in html and "<mark" in html


def test_app_rejects_missing_folder(app, tmp_path):
    app.run()
    app.text_input(key="repo").set_value(str(tmp_path / "nope")).run()
    assert not app.exception
    assert any("Not a folder" in e.value for e in app.sidebar.error)


def test_md_escape():
    webapp = pytest.importorskip("codelocator.webapp")
    assert webapp.md_escape("db/models/fields/__init__.py") == r"db/models/fields/\_\_init\_\_.py"


def test_app_compare_methods(app, plain_repo):
    from codelocator.locator import main_methods

    app.run()
    app.text_input(key="repo").set_value(str(plain_repo)).run()
    app.button(key="index").click().run()
    app.toggle(key="compare").set_value(True).run()
    app.text_area(key="bug").set_value("http date cache").run()
    app.button(key="find").click().run()
    assert not app.exception
    assert [h.value for h in app.subheader] == ["Top files per method", "Where each file ranks"]
    top, ranks = app.dataframe
    assert len(top.value.columns) == len(main_methods())
    assert set(ranks.value.index) == {"pkg/http.py", "pkg/cache.py"}


def test_app_benchmark_mode(app, monkeypatch):
    from codelocator import benchmark
    from codelocator.types import Instance

    iid = benchmark.subset_ids()[0]
    inst = Instance(iid, "acme/pkg", "abc1234def", "The HTTP date header is parsed wrong", "",
                    ("pkg/http.py",))
    files = {"pkg/http.py": "def parse_http_date(value):\n    return value\n",
             "pkg/cache.py": "def get(key):\n    return key\n"}
    monkeypatch.setattr(benchmark, "load_instances", lambda: {iid: inst})
    monkeypatch.setattr(benchmark, "snapshot_chunks",
                        lambda i: [c for p, s in files.items() for c in chunk_file(p, s)])

    app.run()
    app.radio(key="mode").set_value("Benchmark").run()
    assert not app.exception
    assert app.selectbox(key="bench_issue").value == iid
    app.button(key="bench_run").click().run()
    assert not app.exception
    assert app.subheader[0].value == "Rank of the fixed file"
    assert app.metric[0].value == "#1"
    assert "pkg/http.py" in app.dataframe[1].value.index
