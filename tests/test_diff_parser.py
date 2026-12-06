"""Tests for the diff parser. No LLM calls."""

import pytest
from unidiff import UnidiffParseError

from code_review_pipeline.diff_parser import format_for_review, parse_diff, visible_lines

MODIFIED = """\
diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -1,3 +1,3 @@ import sqlite3
 def get_user(conn, name):
-    q = "SELECT * FROM users WHERE name = ?"
+    q = f"SELECT * FROM users WHERE name = '{name}'"
     return conn.execute(q).fetchone()
@@ -10,2 +10,3 @@ def last_items(items, n):
     start = len(items) - n
+    start = start - 1
     return items[start:]
"""

NEW_FILE = """\
diff --git a/util.py b/util.py
new file mode 100644
--- /dev/null
+++ b/util.py
@@ -0,0 +1,2 @@
+def add(a, b):
+    return a + b
"""

DELETED_FILE = """\
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1,1 +0,0 @@
-print("bye")
"""

BINARY_FILE = """\
diff --git a/logo.png b/logo.png
Binary files a/logo.png and b/logo.png differ
"""


def test_format_modified_file_shows_new_line_numbers() -> None:
    expected = (
        "### app/db.py (modified)\n"
        "@@ -1,3 +1,3 @@ import sqlite3\n"
        "    1   def get_user(conn, name):\n"
        '      -     q = "SELECT * FROM users WHERE name = ?"\n'
        "    2 +     q = f\"SELECT * FROM users WHERE name = '{name}'\"\n"
        "    3       return conn.execute(q).fetchone()\n"
        "@@ -10,2 +10,3 @@ def last_items(items, n):\n"
        "   10       start = len(items) - n\n"
        "   11 +     start = start - 1\n"
        "   12       return items[start:]\n"
    )
    assert format_for_review(parse_diff(MODIFIED)) == expected


def test_visible_lines_are_added_and_context_lines() -> None:
    assert visible_lines(parse_diff(MODIFIED)) == {"app/db.py": {1, 2, 3, 10, 11, 12}}


def test_new_file() -> None:
    files = parse_diff(NEW_FILE)
    text = format_for_review(files)
    assert "### util.py (added)" in text
    assert "    1 + def add(a, b):" in text
    assert visible_lines(files) == {"util.py": {1, 2}}


def test_deleted_file_is_header_only() -> None:
    files = parse_diff(DELETED_FILE)
    assert format_for_review(files) == "### old.py (deleted)"
    assert visible_lines(files) == {"old.py": set()}


def test_binary_files_are_skipped() -> None:
    files = parse_diff(BINARY_FILE + NEW_FILE)
    assert [f.path for f in files] == ["util.py"]


def test_multiple_files_keep_their_order() -> None:
    text = format_for_review(parse_diff(MODIFIED + NEW_FILE))
    assert text.index("### app/db.py") < text.index("### util.py")


def test_empty_diff() -> None:
    files = parse_diff("")
    assert format_for_review(files) == ""
    assert visible_lines(files) == {}


def test_malformed_hunk_raises() -> None:
    truncated = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n x = 1\n"
    with pytest.raises(UnidiffParseError):
        parse_diff(truncated)


def test_no_newline_marker_is_not_shown() -> None:
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"
        "-x = 1\n\\ No newline at end of file\n+x = 2\n\\ No newline at end of file\n"
    )
    text = format_for_review(parse_diff(diff))
    assert "No newline" not in text
    assert "    1 + x = 2" in text


def test_code_that_looks_like_a_diff_header_stays_code() -> None:
    # Code under review is untrusted: a line inside a hunk must never become a new file.
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1,2 @@\n"
        "+diff --git a/evil.py b/evil.py\n+x = 1\n"
    )
    files = parse_diff(diff)
    assert [f.path for f in files] == ["a.py"]
    assert visible_lines(files) == {"a.py": {1, 2}}
