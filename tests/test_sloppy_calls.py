"""Small local models get a call nearly right. Where it is clear what was meant, do that; where it
isn't, answer with what is wrong and what to send instead.

A refusal costs the person a wrong turn: the model tries the same thing again, gives up, or says
that it did something it did not do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cagentic.engine import QueryEngine
from cagentic.state import AppState
from cagentic.tools import (
    TOOL_GROUPS,
    ToolContext,
    all_tool_schemas,
    dispatch,
    preview_change,
    tidy_arguments,
)

PY = "def f():\n    if x:\n        return 1\n    return 2\n"


@pytest.fixture()
def ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path.resolve()
    return ToolContext(root=root, state=AppState(workspace=root, home=root), read_cache={})


def change(ctx: ToolContext, tool: str, before: str, **args) -> tuple[str, str]:
    """(answer, file afterwards). Also checks that the approval prompt showed exactly that."""
    path = ctx.root / "f.py"
    path.write_bytes(before.encode())
    dispatch("read_file", {"path": "f.py"}, ctx)
    args = {"path": "f.py", **args}
    preview = preview_change(tool, args, ctx.root)
    out = dispatch(tool, args, ctx)
    after = path.read_bytes().decode()
    assert (preview is None) == out.startswith("ERROR"), out
    if preview is not None:
        assert preview == ("f.py", before, after), "the diff that was approved is not what happened"
    return out, after


@pytest.mark.parametrize(
    "old, new, expected",
    [
        # read_file's line numbers copied along
        ("    3          return 1", "    3          return 3", PY.replace("1", "3")),
        (
            "    3          return 1\n    4      return 2\n",
            "        return 3\n",
            PY[:19] + "        return 3\n",
        ),
        # the indentation left out
        (
            "if x:\n    return 1",
            "if x:\n    y()\n    return 1",
            PY.replace("        r", "        y()\n        r"),
        ),
        # spaces at the line ends, blank lines around
        ("    if x:  \n        return 1 ", "    if y:\n        return 1", PY.replace("x", "y")),
        ("\n    return 2\n\n", "\n    return 3\n\n", PY.replace("2", "3")),
    ],
)
def test_an_edit_that_is_clear_is_made(ctx, old, new, expected):
    out, after = change(ctx, "edit_file", PY, old_string=old, new_string=new)
    assert out.startswith("OK"), out
    assert after == expected


def test_the_same_edits_work_in_a_batch_and_on_windows_line_endings(ctx):
    crlf = PY.replace("\n", "\r\n")
    edits = [
        {"old_string": "if x:\n    return 1", "new_string": "if y:\n    return 1"},
        {"old_string": "    4      return 2", "new_string": "    4      return 3"},
    ]
    out, after = change(ctx, "multi_edit", crlf, edits=edits)
    assert out.startswith("OK"), out
    assert after == crlf.replace("x", "y").replace("2", "3")


@pytest.mark.parametrize(
    "old, new, says",
    [
        ("", "z", "old_string is empty"),
        ("return", "yield", "matches 2 times (lines 3, 4)"),
        ("return 1", "return 1", "are the same"),
        ("return 7", "return 8", "    3          return 1"),  # shows the closest lines
        ("  if x:\n    return 1", "  pass", "not found"),  # no single shift makes that fit
    ],
)
def test_an_edit_that_is_not_clear_changes_nothing_and_says_why(ctx, old, new, says):
    out, after = change(ctx, "edit_file", PY, old_string=old, new_string=new)
    assert out.startswith("ERROR") and says in out, out
    assert after == PY


def test_a_batch_is_all_or_nothing(ctx):
    edits = [
        {"old_string": "return 1", "new_string": "return 5"},
        {"old_string": "return 1", "new_string": "return 6"},
    ]
    out, after = change(ctx, "multi_edit", PY, edits=edits)
    assert "edit #2 of 2 failed" in out and "already changed that text" in out
    assert after == PY


def test_replace_lines(ctx):
    out, after = change(
        ctx,
        "replace_lines",
        PY,
        start_line="3",
        end_line="3",
        new_content="    3          return 9",
    )
    assert after == PY.replace("1", "9"), out
    # What comes after has moved, and the model still has the old numbers.
    out, after = change(ctx, "replace_lines", PY, start_line=1, end_line=1, new_content="a\nb\n")
    assert "what was line 2 is now line 3" in out
    out, after = change(ctx, "replace_lines", PY, start_line=5, end_line=5, new_content="end")
    assert after == PY + "end\n"
    out, after = change(ctx, "replace_lines", PY[:-1], start_line=4, end_line=4, new_content="end")
    assert after == PY[:-1].replace("    return 2", "end")
    # Left out, new_content used to count as "", which deletes the lines.
    out, after = change(ctx, "replace_lines", PY, start_line=1, end_line=3)
    assert "missing argument 'new_content'" in out and after == PY


def test_numbers_that_belong_to_the_text_stay(ctx):
    contents = "1  Introduction\n2  Method\n"
    dispatch("write_file", {"path": "toc.txt", "content": contents}, ctx)
    assert (ctx.root / "toc.txt").read_text() == contents


@pytest.mark.parametrize("name", ["essay.docx", "table.xlsx", "report.pdf", "cat.png"])
def test_text_is_not_saved_as_something_no_program_opens(ctx, name):
    out = dispatch("write_file", {"path": name, "content": "Hello"}, ctx)
    assert out.startswith("ERROR") and "." in out
    assert not (ctx.root / name).exists()


def test_a_word_document_survives_an_edit(ctx):
    import zipfile

    path = ctx.root / "letter.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello wrold</w:t></w:r></w:p></w:body></w:document>",
        )
    before = path.read_bytes()
    assert "Hello wrold" in dispatch("read_file", {"path": "letter.docx"}, ctx)
    calls = {
        "write_file": {"content": "Hello world"},
        "edit_file": {"old_string": "wrold", "new_string": "world"},
        "replace_lines": {"start_line": 1, "end_line": 1, "new_content": "Hello world"},
        "multi_edit": {"edits": [{"old_string": "wrold", "new_string": "world"}]},
    }
    for tool, args in calls.items():
        out = dispatch(tool, {"path": "letter.docx", **args}, ctx)
        assert out.startswith("ERROR") and ".docx document" in out, out
    assert path.read_bytes() == before


def test_a_wrong_path_says_which_one_was_probably_meant(ctx):
    (ctx.root / "src").mkdir()
    (ctx.root / "src" / "config.yaml").write_text("a: 1\n")
    assert "Did you mean src/config.yaml?" in dispatch("read_file", {"path": "config.yaml"}, ctx)
    assert "Did you mean src/config.yaml?" in dispatch(
        "edit_file", {"path": "src/confg.yaml", "old_string": "a", "new_string": "b"}, ctx
    )
    assert "is a folder" in dispatch("read_file", {"path": "src"}, ctx)
    assert "is a file" in dispatch("list_dir", {"path": "src/config.yaml"}, ctx)


def test_a_long_file_is_cut_between_lines_and_says_where_to_go_on(ctx):
    (ctx.root / "big.txt").write_text("".join(f"line {i}\n" for i in range(1, 5001)))
    out = dispatch("read_file", {"path": "big.txt"}, ctx)
    last = int(out.splitlines()[-2].split()[0])
    assert out.splitlines()[-2].endswith(f"line {last}")
    assert f"start_line={last + 1}" in out.splitlines()[-1]
    more = dispatch("read_file", {"path": "big.txt", "start_line": last + 1}, ctx)
    assert f"line {last + 1}\n" in more
    assert "only 5,000 lines" in dispatch("read_file", {"path": "big.txt", "start_line": 9999}, ctx)


@pytest.mark.parametrize(
    "tool, sent, meant",
    [
        (
            "read_file",
            {"file_path": " a.txt\n", "start_line": "2"},
            {"path": "a.txt", "start_line": 2},
        ),
        ("read_file", {"path": '"a b.txt"', "end_line": None}, {"path": "a b.txt"}),
        ("cat", {"filename": "`a.txt`"}, {"path": "a.txt"}),
        ("write_file", {"file": "a.txt", "text": "hi"}, {"path": "a.txt", "content": "hi"}),
        (
            "edit_file",
            {"path": "a", "old_str": "x", "new_str": "y", "replace_all": "false"},
            {"path": "a", "old_string": "x", "new_string": "y", "replace_all": False},
        ),
        (
            "multi_edit",
            {"path": "a", "edits": '[{"old_str": "x", "new_string": "y"}]'},
            {"path": "a", "edits": [{"old_string": "x", "new_string": "y"}]},
        ),
        ("git_diff", {"path": "a.py", "staged": "true"}, {"paths": ["a.py"], "staged": True}),
        ("git_commit", {"message": 5, "paths": "a.py"}, {"message": "5", "paths": ["a.py"]}),
        (
            "git_commit",
            {"commit_message": "Fix it", "files": '["a.py", "b.py"]'},
            {"message": "Fix it", "paths": ["a.py", "b.py"]},
        ),
        ("git_log", {"limit": "3"}, {"count": 3}),
        # These were left aside without a word: the open issues for the closed ones, the file of
        # another branch, the folder's repository for the one that was named.
        ("gh_list_issues", {"status": "closed", "count": 5}, {"state": "closed", "limit": 5}),
        ("gh_get_file", {"file": "a.py", "branch": "dev"}, {"path": "a.py", "ref": "dev"}),
        (
            "gh_get_issue",
            {"repository": "ada/tool", "issue_number": "12"},
            {"repo": "ada/tool", "number": 12},
        ),
        (
            "gh_create_issue",
            {"title": "It crashes", "description": "On save"},
            {"title": "It crashes", "body": "On save"},
        ),
        ("web_search", {"q": "rain", "max_results": "3"}, {"query": "rain", "limit": 3}),
        # Right already, or not clear: as it was.
        (
            "edit_file",
            {"old_string": "null", "new_string": " 1 "},
            {"old_string": "null", "new_string": " 1 "},
        ),
        ("replace_lines", {"start_line": "10-20"}, {"start_line": "10-20"}),
        ("mcp_call", {"server": "x", "file": "a"}, {"server": "x", "file": "a"}),
    ],
)
def test_arguments_that_are_nearly_right(tool, sent, meant):
    assert tidy_arguments(tool, sent) == meant


def test_a_windows_path_whose_backslashes_were_not_written_twice(monkeypatch):
    r"""The \n of C:\notes came as a line break, and there is no file "C:", line break, "otes"."""
    monkeypatch.setattr("cagentic.tools._WINDOWS", True)
    sent = {"path": r"C:\Users\Ada" + "\notes" + "\temp.txt\n"}
    assert tidy_arguments("read_file", sent) == {"path": r"C:\Users\Ada\notes\temp.txt"}


@pytest.fixture()
def run(ctx, tmp_path, monkeypatch):
    """Let a scripted model make these calls, one after the other; gives the events."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def go(*calls: tuple[str, dict], resolver=None) -> list:
        left = list(calls)

        class Client:
            def chat(self, **_kwargs):
                if not left:
                    return {"role": "assistant", "content": "done"}
                name, args = left.pop(0)
                call = {"function": {"name": name, "arguments": args}}
                return {"role": "assistant", "content": "", "tool_calls": [call]}

        engine = QueryEngine(
            client=Client(),
            state=ctx.state,
            model="m",
            stream=False,
            config={},
            permission_resolver=resolver,
        )
        engine.learning = False
        return [e for e in engine.submit_message("go") if e.kind.startswith("tool_")]

    return go


def results(events) -> list[str]:
    return [e.data["result"] for e in events if e.kind == "tool_result"]


def test_the_rules_judge_what_the_tool_will_really_get(ctx, run):
    """Tidied after the check, `file` would have read what a rule on `path` forbids."""
    (ctx.root / "secret.txt").write_text("TOP\n")
    (ctx.root / "open.txt").write_text("FREE\n")
    ctx.state.update(permission_rules={"deny": ["read_file(secret*)"]})
    out = results(run(("read_file", {"file": "secret.txt"}), ("read_file", {"file": "open.txt"})))
    assert "denied by rule" in out[0] and "TOP" not in out[0]
    assert "FREE" in out[1]


def test_switching_folders_works_by_any_name_and_with_the_file_itself(ctx, run):
    (ctx.root / "here").mkdir()
    (ctx.root / "there").mkdir()
    wanted = ctx.root / "there" / "a.txt"
    wanted.write_text("found it\n")
    ctx.state.update(workspace=ctx.root / "here", yolo=True)
    there = {"path": str(wanted)}
    out = results(run(("read_file", there), ("cd", there), ("read_file", {"path": "a.txt"})))
    assert "set_workspace switches to its folder" in out[0]
    assert "found it" in out[2], out
    assert ctx.state.workspace == ctx.root / "there"


def test_nobody_is_asked_about_a_change_that_cannot_be_made(ctx, run):
    (ctx.root / "a.txt").write_text("one\n")
    (ctx.root / "b.txt").write_text("PRIVATE\n")
    ctx.state.update(permission_rules={"deny": ["edit_file(b.txt)"]})
    asked = []

    def resolver(name, args, _state):
        asked.append((name, args.get("new_string")))
        return "yes"

    events = run(
        ("read_file", {"path": "a.txt"}),
        ("edit_file", {"path": "a.txt", "old_string": "zzz", "new_string": "1"}),
        ("write_file", {"path": "essay.docx", "content": "Hello"}),
        ("edit_file", {"path": "a.txt", "old_string": "one", "new_string": "2"}),
        ("edit_file", {"path": "b.txt", "old_string": "PRIVATf", "new_string": "3"}),
        resolver=resolver,
    )
    out = results(events)
    assert asked == [("edit_file", "2")]
    assert "old_string not found" in out[1] and ".html" in out[2] and out[3].startswith("OK")
    # Nobody refused the first two. The last one was, and its text must not leak out that way.
    assert [e.data["name"] for e in events if e.kind == "tool_denied"] == ["edit_file"]
    assert "denied by rule" in out[4] and "PRIVATE" not in out[4]


def test_the_model_reads_every_description_to_the_end():
    # The model gets the first line of a description, up to 140 characters.
    groups = ("files", "coding", "workspace", "git")
    mine = {tool for group in groups for tool in TOOL_GROUPS[group]}
    cut = [
        schema["function"]["name"]
        for schema in all_tool_schemas(set(groups), compact=True)
        if schema["function"]["name"] in mine and schema["function"]["description"].endswith("…")
    ]
    assert not cut
