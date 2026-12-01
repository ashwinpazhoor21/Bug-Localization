# Demo walkthrough

A 4–5 minute run through the tool on django, a repository with about 900
indexed files. Every output below was copied from a real run on an
Apple-silicon laptop.

## Before the demo

```bash
pip install -e ".[dense,app]"
git clone https://github.com/django/django.git /tmp/demo_django
cd /tmp/demo_django
codelocator index        # do this ahead of time: about 95 s the first time
```

```
Preparing hybrid search: embedding new and changed functions (the first run on a large repo can take several minutes)...
Built index for /private/tmp/demo_django in 0.9s: 928 files, 12,080 chunks
  done in 95.5s: 11,979 embedded, 0 reused
```

The outputs below are from django at commit `a0f2e29e0a` (November 2026); a
newer checkout can rank slightly differently. For benchmark mode, the SWE-bench clones must be in `data/repos/` (see
`scripts/verify_data.py`).

## 1. Search from the terminal (1 min)

```bash
codelocator search "Saving a model with a timezone-aware datetime raises TypeError" -k 5
```

```
CodeLocator · demo_django · hybrid · 12,080 chunks

  #   Score  File                                      Best match                                      Lines
  1  0.0315  django/db/models/fields/__init__.py       DateTimeField.get_prep_value                    L1702-1720
  2  0.0311  django/db/backends/oracle/operations.py   DatabaseOperations.adapt_datetimefield_value    L580-603
  3  0.0308  django/db/backends/sqlite3/operations.py  DatabaseOperations.convert_datetimefield_value  L288-294
  4  0.0305  django/utils/timezone.py                  make_aware                                      L237-245
  5  0.0304  django/templatetags/tz.py                 datetimeobject                                  L12-13

  Why #1: matched "model", "timezone", "aware", "datetime", "error"
```

Point out: the report is plain English, and the top hit is the function that
prepares datetimes before saving. The search takes about 9 s, most of it
loading the embedding model.

```bash
codelocator show 1
```

```
django/db/models/fields/__init__.py  ·  DateTimeField.get_prep_value  ·  lines 1702-1720
Matched: model · timezone · aware · datetime · error

1702      def get_prep_value(self, value):
1703          value = super().get_prep_value(value)
1704          value = self.to_python(value)
1705          if value is not None and settings.USE_TZ and timezone.is_naive(value):
...
1719              value = timezone.make_aware(value, default_timezone)
1720          return value
```

## 2. Keyword search alone, for contrast (30 s)

```bash
codelocator search "Saving a model with a timezone-aware datetime raises TypeError" -k 5 --method bm25
```

```
  #  Score  File                                      Best match                                      Lines
  1  11.41  django/utils/timezone.py                  make_aware                                      L237-245
  2  10.05  django/db/backends/oracle/operations.py   DatabaseOperations.adapt_datetimefield_value    L580-603
  3   9.43  django/forms/utils.py                     from_current_timezone                           L215-236
  4   9.16  django/db/models/fields/__init__.py       DateField.to_python                             L1521-1549
  5   9.06  django/db/backends/sqlite3/operations.py  DatabaseOperations.convert_datetimefield_value  L288-294
```

Point out: BM25 goes for the file with the most matching words
(`timezone.py`) and has `fields/__init__.py` only 4th, matched through a
different function.

## 3. Incremental re-index (20 s)

Edit any file, then:

```bash
codelocator index
```

```
  0 added, 1 changed, 0 removed, 927 unchanged
  done in 7.0s: 1 embedded, 12,079 reused
```

Only the changed functions are embedded again. `git status` stays clean: the
index lives in `.codelocator/`, which is listed in `.git/info/exclude`.

## 4. The web app (2 min)

```bash
codelocator ui           # http://localhost:8501
```

The first time Streamlit runs on a machine it asks for an email address in
the terminal; press Enter to skip.

1. **Search a repo.** Paste the same report and click *Find relevant code*.
   Each result expands to its best function with the matched words
   highlighted.

   ![Search](images/app-search.png)

2. **Compare methods.** Turn on *Compare methods* in the sidebar and search
   again. `fields/__init__.py` is 3rd for CodeRankEmbed and 4th for BM25,
   and the hybrid puts it 1st because both lists rank it high.

   ![Compare](images/app-compare.png)

3. **Benchmark.** Switch the mode to *Benchmark*, pick
   `django__django-12125` ("makemigrations produces incorrect path for inner
   classes") and click *Rank with each method*. The fixed file,
   `django/db/migrations/serializer.py`, is highlighted: #1 with the hybrid,
   #2 with CodeRankEmbed, #11 with BM25. These are the same ranks as in
   `results/runs/`.

   ![Benchmark](images/app-benchmark.png)

   Another good one is `matplotlib__matplotlib-23314` (`set_visible()` not
   working for 3D axes): BM25 ranks the fixed file 190th and CodeRankEmbed
   2nd.

## 5. Results (1 min)

Close on `report/figures/acc_at_k.png` and the one-line answer: fusion beats
BM25 by 7 to 11 points at every cutoff, but it is not clearly better than
CodeRankEmbed alone, and the gain is not largest on low-overlap reports.
