import subprocess

from codelocator.data import gold_files, list_files, read_blobs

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


def test_list_and_read_from_git(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("def f():\n    return 1\n")
    (tmp_path / "notes.txt").write_text("hello\n")
    (tmp_path / "empty.py").write_text("")
    git("add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")

    files = list_files(tmp_path, "HEAD")
    assert set(files) == {"pkg/a.py", "empty.py"}
    texts = read_blobs(tmp_path, files.values())
    assert texts[files["pkg/a.py"]] == "def f():\n    return 1\n"
    assert texts[files["empty.py"]] == ""
