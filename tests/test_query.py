from codelocator.chunker import chunk_file
from codelocator.query import (HintRetriever, PathResolver, extract_hints, hint_scores,
                               issue_tags, named_files)

TRACEBACK = '''Calling filter fails:
Traceback (most recent call last):
  File "/home/me/app/tests/test_pw.py", line 481, in test_checkpolicywarning
    for p in ProductMetaData.objects.filter(
  File "/usr/local/lib/python3.8/site-packages/django/db/models/query.py", line 904, in filter
    return self._filter_or_exclude(False, *args, **kwargs)
  File "/usr/local/lib/python3.8/site-packages/django/db/models/sql/query.py", line 1264, in build_filter
    self.check_filterable(value)
django.db.utils.NotSupportedError: ProductMetaDataType is disallowed in the filter clause.
'''

IPYTHON = '''```
~/Code/astropy/astropy/wcs/wcs.py in wcs_pix2world(self, *args, **kwargs)
   1352         return self._array_converter(
```'''

FILES = ["django/db/models/query.py", "django/db/models/sql/query.py", "django/db/utils.py",
         "django/db/models/__init__.py", "django/utils/text.py", "src/_pytest/python.py",
         "astropy/wcs/wcs.py"]


def test_traceback_frames():
    h = extract_hints(TRACEBACK)
    assert h.has_traceback
    assert h.frames[0] == ("home/me/app/tests/test_pw.py", "test_checkpolicywarning")
    assert h.frames[-1] == ("usr/local/lib/python3.8/site-packages/django/db/models/sql/query.py",
                            "build_filter")
    assert "django.db.utils.NotSupportedError" in h.modules


def test_ipython_frames():
    h = extract_hints(IPYTHON)
    assert h.frames == [("Code/astropy/astropy/wcs/wcs.py", "wcs_pix2world")]
    assert not h.has_traceback


def test_paths_and_identifiers():
    h = extract_hints("The bug is in `django/utils/text.py`: `slugify()` calls `Truncator.chars`.\n"
                      "```python\nfrom django.utils.text import slugify\nslugify(value, allow_unicode=True)\n```")
    assert h.paths == ["django/utils/text.py"]
    assert h.identifiers[:3] == ["django", "utils", "text"]
    assert "slugify" in h.identifiers and "Truncator" in h.identifiers
    assert "allow_unicode" in h.code_identifiers and "slugify" not in h.code_identifiers
    assert "django.utils.text" in h.modules


def test_resolver_suffix_and_modules():
    r = PathResolver(FILES)
    assert r.path("/usr/lib/site-packages/django/db/models/query.py") == ["django/db/models/query.py"]
    assert r.path("query.py") == []  # ambiguous bare name
    assert sorted(r.path("query.py", allow_ambiguous_basename=True)) == sorted(FILES[:2])
    assert r.path("wcs.py") == ["astropy/wcs/wcs.py"]  # unique bare name
    assert r.module("django.db.models.query.QuerySet") == ["django/db/models/query.py"]
    assert r.module("django.db.models") == ["django/db/models/__init__.py"]
    assert r.module("_pytest.python.Function") == ["src/_pytest/python.py"]
    assert r.module("self.assertEqual") == [] and r.module("django.Model") == []


def test_hint_scores_prefer_deepest_frame():
    r = PathResolver(FILES)
    scores = hint_scores(extract_hints(TRACEBACK), r)
    assert max(scores, key=scores.get) == "django/db/models/sql/query.py"
    assert "django/db/models/query.py" in scores and "django/db/utils.py" in scores


def test_hint_retriever_uses_definitions():
    chunks = (chunk_file("pkg/text.py", "def slugify(value):\n    return value\n")
              + chunk_file("pkg/other.py", "def helper():\n    pass\n"))
    h = HintRetriever()
    h.index(chunks)
    res = h.search("Calling `slugify` with unicode fails")
    assert [x.file for x in res] == ["pkg/text.py"]
    assert h.search("nothing to see here") == []


def test_issue_tags():
    assert issue_tags(TRACEBACK, FILES, ["django/db/models/sql/query.py"]) == {
        "has_traceback": True, "names_gold_file": True}
    assert issue_tags("slugify drops dashes", FILES, ["django/utils/text.py"]) == {
        "has_traceback": False, "names_gold_file": False}
    assert named_files(extract_hints("see django.utils.text"), PathResolver(FILES)) == {"django/utils/text.py"}
