import pytest

from codelocator.overlap import gold_overlap, overlap_bucket, term_overlap


def test_term_overlap():
    report = "Parsing an HTTP date header fails"
    src = "def parse_http_date(value):\n    return value\n"
    # report terms: parsing, http, date, header, fails -> http and date shared
    assert term_overlap(report, src) == pytest.approx(2 / 5)
    assert term_overlap(report, src, "utils/header.py") == pytest.approx(3 / 5)
    assert term_overlap("", src) == 0.0


def test_gold_overlap_takes_best_file():
    files = {"a.py": "def http(): pass", "b.py": "def http_date_header(): pass"}
    assert gold_overlap("http date header", ["a.py", "b.py"], files) == pytest.approx(1.0)
    assert gold_overlap("http", ["missing.py"], files) == 0.0


def test_overlap_bucket():
    assert [overlap_bucket(v, (0.4, 0.6)) for v in (0.1, 0.4, 0.7)] == ["low", "mid", "high"]
