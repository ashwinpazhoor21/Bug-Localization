from codelocator.data import gold_files

PATCH = """\
diff --git a/django/db/models/query.py b/django/db/models/query.py
index 1111111..2222222 100644
--- a/django/db/models/query.py
+++ b/django/db/models/query.py
@@ -10,7 +10,7 @@ class QuerySet:
-    old = 1
+    new = 2
--- this removed line looks like a header but is not
diff --git a/django/utils/new_helper.py b/django/utils/new_helper.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/django/utils/new_helper.py
@@ -0,0 +1 @@
+x = 1
diff --git a/docs/releases/4.0.txt b/docs/releases/4.0.txt
index 4444444..5555555 100644
--- a/docs/releases/4.0.txt
+++ b/docs/releases/4.0.txt
@@ -1 +1 @@
-a
+b
diff --git a/django/forms/fields.py b/django/forms/fields.py
index 6666666..7777777 100644
--- a/django/forms/fields.py
+++ b/django/forms/fields.py
@@ -1 +1 @@
-a
+b
"""


def test_gold_files_skips_new_and_non_python():
    assert gold_files(PATCH) == ("django/db/models/query.py", "django/forms/fields.py")


def test_gold_files_all_suffixes():
    assert "docs/releases/4.0.txt" in gold_files(PATCH, suffix="")


def test_gold_files_empty_patch():
    assert gold_files("") == ()
