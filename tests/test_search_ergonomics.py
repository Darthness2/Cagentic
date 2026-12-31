"""grep context/filter/mode options, and glob's mtime order.

grep could only ever answer "every matching line in full". No surrounding
context, so the model re-read whole files to see what a hit was inside; no file
filter, so a search for a Python symbol also dredged up its own name out of
lockfiles and minified bundles; no cheap mode, so "which files mention X" cost
the text of every hit.

Both search branches are tested — ripgrep when it is installed, and the pure
Python fallback with `rg` hidden. They have to agree: an answer that changes
depending on what happens to be installed is worse than either answer alone,
and the existing `--no-require-git` comment in `t_grep` exists because that bug
has already happened once here.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import cagentic.tools as tools
from cagentic import search, text_files
from cagentic.state import AppState
from cagentic.tools import ToolContext, t_glob, t_grep


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    root = tmp_path.resolve()
    (root / "code.py").write_text("import os\nTARGET = 1\nprint(TARGET)\ntrailer\n")
    (root / "notes.txt").write_text("TARGET appears here as well\n")
    return root


@pytest.fixture()
def ctx(tree: Path) -> ToolContext:
    return ToolContext(root=tree, state=AppState(workspace=tree, home=tree))


@pytest.fixture(params=["ripgrep", "fallback"])
def either_backend(request, monkeypatch):
    """Run the test once per search implementation."""
    if request.param == "fallback":
        real = shutil.which
        monkeypatch.setattr(shutil, "which", lambda n: None if n == "rg" else real(n))
    elif shutil.which("rg") is None:
        pytest.skip("ripgrep not installed")
    return request.param


def rels(out: str, root: Path) -> list[str]:
    return [ln.replace(f"{root}/", "") for ln in out.splitlines()]


def test_context_includes_surrounding_lines(ctx, tree, either_backend):
    out = rels(t_grep({"pattern": "TARGET = 1", "context": 1}, ctx), tree)
    body = "\n".join(out)
    assert "import os" in body, "the line before the hit should be included"
    assert "print(TARGET)" in body, "the line after the hit should be included"


def test_no_context_by_default(ctx, tree, either_backend):
    body = "\n".join(rels(t_grep({"pattern": "TARGET = 1"}, ctx), tree))
    assert "import os" not in body


def test_before_and_after_are_separately_controllable(ctx, tree, either_backend):
    before = "\n".join(rels(t_grep({"pattern": "TARGET = 1", "before": 1}, ctx), tree))
    assert "import os" in before
    assert "print(TARGET)" not in before

    after = "\n".join(rels(t_grep({"pattern": "TARGET = 1", "after": 1}, ctx), tree))
    assert "print(TARGET)" in after
    assert "import os" not in after


def test_glob_restricts_which_files_are_searched(ctx, tree, either_backend):
    body = "\n".join(rels(t_grep({"pattern": "TARGET", "glob": "*.py"}, ctx), tree))
    assert "code.py" in body
    assert "notes.txt" not in body


def test_files_with_matches_lists_filenames_only(ctx, tree, either_backend):
    out = rels(t_grep({"pattern": "TARGET", "mode": "files_with_matches"}, ctx), tree)
    assert sorted(out) == ["code.py", "notes.txt"]


def test_count_reports_per_file_totals(ctx, tree, either_backend):
    out = sorted(rels(t_grep({"pattern": "TARGET", "mode": "count"}, ctx), tree))
    assert out == ["code.py:2", "notes.txt:1"]


def test_an_unknown_mode_falls_back_to_content(ctx, tree, either_backend):
    body = "\n".join(rels(t_grep({"pattern": "TARGET", "mode": "nonsense"}, ctx), tree))
    assert "TARGET = 1" in body


def test_context_is_capped_rather_than_unbounded(ctx, tree, either_backend):
    # A model asking for context=100000 should not get the whole repository.
    out = t_grep({"pattern": "TARGET = 1", "context": 10**6}, ctx)
    assert out.count("\n") < 50


def test_glob_sorts_by_name_by_default(tmp_path):
    root = tmp_path.resolve()
    for name in ("c.py", "a.py", "b.py"):
        (root / name).write_text("x\n")
        time.sleep(0.02)
    ctx = ToolContext(root=root, state=AppState(workspace=root, home=root))
    assert t_glob({"pattern": "**/*.py"}, ctx).split() == ["a.py", "b.py", "c.py"]


def test_glob_can_sort_newest_first(tmp_path):
    root = tmp_path.resolve()
    for name in ("oldest.py", "middle.py", "newest.py"):
        (root / name).write_text("x\n")
        time.sleep(0.02)
    ctx = ToolContext(root=root, state=AppState(workspace=root, home=root))
    out = t_glob({"pattern": "**/*.py", "sort": "mtime"}, ctx).split()
    assert out == ["newest.py", "middle.py", "oldest.py"]


def test_grep_option_parsing_is_defensive():
    assert tools._grep_options({}) == (0, 0, "", "content")
    # Junk must not raise on the way to the search.
    assert tools._grep_options({"context": "lots"}) == (0, 0, "", "content")
    assert tools._grep_options({"context": -5}) == (0, 0, "", "content")
    before, after, _, _ = tools._grep_options({"context": 3})
    assert (before, after) == (3, 3)


def test_a_path_in_the_answer_can_be_read(ctx, tree, either_backend):
    # Searching in one folder printed paths from that folder (or absolute ones, or for a single
    # file none at all), and the model then asked read_file for a file that isn't there.
    (tree / "src").mkdir()
    (tree / "src" / "deep.py").write_text("TARGET = 3\n")
    for path in ("src", "src/deep.py", "."):
        out = t_grep({"pattern": "TARGET = 3", "path": path}, ctx)
        assert out == "src/deep.py:1: TARGET = 3"


def test_a_file_filter_means_what_it_does_everywhere_else(ctx, tree, either_backend):
    (tree / "src" / "app").mkdir(parents=True)
    for name in ("src/main.py", "src/app/view.ts", "src/app/page.tsx"):
        (tree / name).write_text("TARGET\n")

    def files(glob: str) -> list[str]:
        out = t_grep({"pattern": "TARGET", "glob": glob, "mode": "files_with_matches"}, ctx)
        return sorted(out.splitlines())

    assert files("*.{ts,tsx}") == ["src/app/page.tsx", "src/app/view.ts"]
    assert files("src/**/*.py") == ["src/main.py"]
    assert files("**/*.py") == files(".py") == ["code.py", "src/main.py"]


def test_text_that_is_no_regular_expression_is_searched_as_it_is(ctx, tree, either_backend):
    (tree / "call.py").write_text("run(x)\n")
    out = t_grep({"pattern": "run("}, ctx)
    assert out.startswith("call.py:1: run(x)\n[Not a regular expression")


def test_the_hit_in_a_very_long_line_is_shown(ctx, tree, either_backend):
    (tree / "min.js").write_text("a" * 50_000 + "NEEDLE" + "b" * 50_000 + "\n")
    out = t_grep({"pattern": "NEEDLE"}, ctx)
    assert "NEEDLE" in out and len(out) < 400


def test_a_pattern_that_starts_with_anything_does_not_stop_the_app(ctx, tree, monkeypatch):
    # Python tried `.*` again from every one of a million letters, and nothing else could run.
    monkeypatch.setattr(shutil, "which", lambda n: None)
    (tree / "min.js").write_text("a" * 1_000_000 + "\n")
    started = time.monotonic()
    assert "code.py:2: TARGET = 1" in t_grep({"pattern": ".*TARGET.*"}, ctx)
    assert time.monotonic() - started < 5


def test_every_file_is_searched_not_the_first_two_thousand(ctx, tree, either_backend):
    for i in range(45):
        (tree / f"d{i:02}").mkdir()
        for j in range(50):
            (tree / f"d{i:02}" / f"{j}.txt").write_text("nothing\n")
    (tree / "d44" / "last.txt").write_text("NEEDLE\n")
    assert t_grep({"pattern": "NEEDLE"}, ctx) == "d44/last.txt:1: NEEDLE"


def test_a_search_that_had_to_stop_says_so(ctx, tree, either_backend, monkeypatch):
    (tree / "many.txt").write_text("NEEDLE\n" * 500)
    out = t_grep({"pattern": "NEEDLE"}, ctx)
    assert out.count("NEEDLE") == 200
    assert "There are more" in out.splitlines()[-1]

    monkeypatch.setattr(tools, "_GREP_SECONDS", -1.0)
    out = t_grep({"pattern": "nowhere"}, ctx)
    assert "not every file was searched" in out


def test_a_pipe_among_the_files_is_not_waited_for(ctx, tree, either_backend):
    import os

    if not hasattr(os, "mkfifo"):
        pytest.skip("no pipes in folders here")
    os.mkfifo(tree / "pipe")
    assert t_grep({"pattern": "appears"}, ctx).startswith("notes.txt:1:")
    assert t_grep({"pattern": "x", "path": "pipe"}, ctx).startswith("ERROR")


def test_a_search_does_not_download_what_is_only_in_onedrive(ctx, tree, monkeypatch):
    """Looking for one word fetched every file of somebody's OneDrive, and took as long."""
    for n in range(7):
        (tree / f"online{n}.txt").write_text("the needle\n")
    (tree / "here.txt").write_text("a needle\n")
    read = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: pytest.fail("read") if "online" in self.name else read(self),
    )
    online = {os.stat(p).st_ino for p in tree.glob("online*")}
    monkeypatch.setattr(text_files, "elsewhere", lambda info: info.st_ino in online)
    monkeypatch.setenv("OneDrive", str(tree.parent))  # or ripgrep, which reads them, is asked
    out = t_grep({"pattern": "needle"}, ctx)
    assert "here.txt:1: a needle" in out and "the needle" not in out
    assert "only online (OneDrive, iCloud): online0.txt, " in out and "and 2 more" in out
    # One that is named is wanted.
    monkeypatch.setattr(Path, "read_bytes", read)
    assert "the needle" in t_grep({"pattern": "needle", "path": "online3.txt"}, ctx)


def test_a_file_that_is_only_online_is_known_by_what_the_system_says(tree):
    plain = tree / "plain.txt"
    plain.write_text("here")
    assert not text_files.elsewhere(os.stat(plain))
    assert not text_files.elsewhere(SimpleNamespace(st_file_attributes=0x20))
    assert text_files.elsewhere(SimpleNamespace(st_file_attributes=5248544))  # OneDrive's
    assert text_files.elsewhere(SimpleNamespace(st_flags=0x40000000))  # iCloud's
    if sys.platform == "win32":
        import ctypes

        assert ctypes.windll.kernel32.SetFileAttributesW(str(plain), 0x1000)
        assert text_files.elsewhere(os.stat(plain))


def test_ripgrep_is_not_asked_where_onedrive_is(tmp_path, monkeypatch):
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    assert search._in_onedrive(tmp_path) and search._in_onedrive(tmp_path / "OneDrive" / "Taxes")
    assert not search._in_onedrive(tmp_path / "Code")
