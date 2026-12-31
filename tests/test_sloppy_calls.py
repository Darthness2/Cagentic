"""Small local models get a call nearly right. Where it is clear what was meant, do that; where it
isn't, answer with what is wrong and what to send instead.

A refusal costs the person a wrong turn: the model tries the same thing again, gives up, or says
that it did something it did not do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cagentic import tools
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
        # too much of it, as when the gap behind read_file's numbers is copied along
        (
            "      if x:\n          return 1",
            "      if x:\n          if y:\n              return 1",
            PY.replace("        return 1", "        if y:\n            return 1"),
        ),
        # two spaces for the file's four, and tabs for spaces
        (
            "  if x:\n    return 1",
            "  if x:\n    y(\n      1)",
            PY[:19] + "        y(\n            1)\n" + PY[36:],
        ),
        (
            "\tif x:\n\t\treturn 1",
            "\tif x:\n\t\tif y:\n\t\t\tz()",
            PY[:19] + "        if y:\n            z()\n" + PY[36:],
        ),
        # line breaks as a backslash and an n
        (
            r"if x:\n        return 1",
            r"if y:\n        return \"1\"",
            PY.replace("x", "y").replace("1", '"1"'),
        ),
        # the new text without its indentation, or with it in the first line alone
        ("        return 1\n", "return 3\n", PY.replace("1", "3")),
        ("return 1", "y = 1\nreturn y", PY.replace("return 1", "y = 1\n        return y")),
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
        ("if x:\nreturn 1", "pass", "not found"),  # one indentation would have to be two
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


def test_a_file_with_tabs_keeps_them(ctx):
    go = "func f() {\n\tif x {\n\t\treturn\n\t}\n}\n"
    out, after = change(
        *(ctx, "edit_file", go),
        old_string="    if x {\n        return",
        new_string="    if x {\n        if y {\n            g()\n        }\n        return",
    )
    assert out.startswith("OK"), out
    assert after == go.replace("\t\treturn", "\t\tif y {\n\t\t\tg()\n\t\t}\n\t\treturn")


def test_new_lines_get_the_indentation_that_python_needs(ctx):
    out, after = change(
        ctx, "replace_lines", PY, start_line=3, end_line=3, new_content="y = 1\nreturn y"
    )
    assert after == PY.replace("return 1", "y = 1\n        return y")
    assert "without its indentation" in out
    # Already right, or wrong in another way as well: then it is left as it was sent.
    assert change(ctx, "replace_lines", PY, start_line=1, end_line=1, new_content="def g():")[
        1
    ] == PY.replace("f()", "g()")
    broken = change(ctx, "replace_lines", PY, start_line=3, end_line=3, new_content="return (")[1]
    assert broken == PY.replace("        return 1", "return (")


@pytest.mark.parametrize(
    "name, content, text",
    [
        # line breaks as a backslash and an n, everywhere
        ("a.py", 'def f():\\n    print(\\"hi\\")\\n', 'def f():\n    print("hi")\n'),
        ("a.md", "# It's here\\n\\nMore", "# It's here\n\nMore"),
        # and where they are meant that way
        ("a.py", 'print("a\\nb\\n")', 'print("a\\nb\\n")'),
        ("a.json", '{"a": "x\\ny\\n"}', '{"a": "x\\ny\\n"}'),
        ("a.txt", "C:\\new\\notes", "C:\\new\\notes"),
        ("a.tex", "\\newcommand{\\nu}{n}\\n", "\\newcommand{\\nu}{n}\\n"),
        # a whole answer in a code block
        ("a.py", "```python\nx = 1\n```", "x = 1\n"),
        ("a.md", "```python\nx = 1\n```", "```python\nx = 1\n```"),
        # the object where its text was asked for
        ("a.json", {"ü": [1]}, '{\n  "ü": [\n    1\n  ]\n}\n'),
    ],
)
def test_a_new_file_says_what_was_meant(ctx, name, content, text):
    out = dispatch("write_file", {"path": name, "content": content}, ctx)
    assert out.startswith("OK"), out
    assert (ctx.root / name).read_bytes().decode() == text


def test_text_that_is_there_word_for_word_can_be_changed_unread(ctx):
    """From a search, or read before Cagentic was started again. A guess still isn't enough."""
    (ctx.root / "f.py").write_text(PY)
    edit = {"path": "f.py", "old_string": "return 1", "new_string": "return 3"}
    assert dispatch("edit_file", edit, ctx).startswith("OK")
    (ctx.root / "g.py").write_text(PY)
    guess = {"path": "g.py", "old_string": "if x:\n    return 1", "new_string": "pass"}
    assert "read g.py before editing it" in dispatch("edit_file", guess, ctx)
    lines = {"path": "g.py", "start_line": 1, "end_line": 1, "new_content": "x"}
    assert "read g.py before editing it" in dispatch("replace_lines", lines, ctx)


def test_a_path_from_the_top_means_the_folder(ctx, monkeypatch):
    (ctx.root / "src").mkdir()
    (ctx.root / "src" / "f.py").write_text(PY)
    assert "return 1" in dispatch("read_file", {"path": "/src/f.py"}, ctx)
    assert dispatch("list_dir", {"path": "/src"}, ctx).startswith("/src")
    out = dispatch("write_file", {"path": "/new.md", "content": "x"}, ctx)
    assert out.startswith("ERROR") and "write new.md, without the slash" in out
    # Somewhere else on the disk is still somewhere else.
    assert "outside" in dispatch("read_file", {"path": "/etc/hostname"}, ctx)
    # What `pwd` answers in Git Bash.
    monkeypatch.setattr(tools, "_WINDOWS", True)
    assert tools._resolve("/c/Users/me/a.py", Path("/x")).as_posix().endswith("C:/Users/me/a.py")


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
        # To the end, which is what leaving it out means. A real Llama 3.2 sent this.
        ("read_file", {"path": "a.txt", "end_line": "inf"}, {"path": "a.txt"}),
        ("read_file", {"path": "a.txt", "end_line": "Infinity"}, {"path": "a.txt"}),
        ("web_search", {"query": "rain", "limit": "all"}, {"query": "rain"}),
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
        # as other programs name them, and models have learned it
        (
            "edit_file",
            {"filePath": "a", "oldString": "x", "newString": "y", "replaceAll": "true"},
            {"path": "a", "old_string": "x", "new_string": "y", "replace_all": True},
        ),
        (
            "edit_file",
            {"path": "a", "edits": [{"oldText": "x", "newText": "y"}]},
            {"path": "a", "edits": [{"old_string": "x", "new_string": "y"}]},
        ),
        (
            "Read",
            {"file_path": "a", "offset": "40", "limit": 20},
            {"path": "a", "start_line": 40, "end_line": 59},
        ),
        ("read_file", {"path": "a", "lines": "3-9"}, {"path": "a", "start_line": 3, "end_line": 9}),
        (
            "Grep",
            {"pattern": "x", "include": "*.py", "output_mode": "count", "-i": True},
            {"pattern": "x", "glob": "*.py", "mode": "count", "case_insensitive": True},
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


def test_a_pattern_as_the_place_to_search(ctx):
    for name in ("src/a.py", "src/deep/b.py", "src/c.js", "d.py"):
        (ctx.root / name).parent.mkdir(parents=True, exist_ok=True)
        (ctx.root / name).write_text("needle\n")

    def found(path: str) -> list[str]:
        args = {"pattern": "needle", "path": path, "mode": "files_with_matches"}
        return sorted(dispatch("grep", args, ctx).splitlines())

    assert found("src/**/*.py") == ["src/a.py", "src/deep/b.py"]
    assert found("src/*.py") == ["src/a.py"]
    assert found(f"{ctx.root}/src/*.js") == ["src/c.js"]
    assert found("*.py") == ["d.py", "src/a.py", "src/deep/b.py"]
    assert "outside" in dispatch("grep", {"pattern": "x", "path": "../*.py"}, ctx)


def test_a_tool_by_the_name_another_program_gives_it(ctx):
    (ctx.root / "a.py").write_text(PY)
    assert "return 1" in dispatch("Grep", {"pattern": "return"}, ctx)
    # "Did you mean write_file?" emptied the file that was to be deleted.
    assert "run_bash" in dispatch("delete_file", {"path": "a.py"}, ctx)


def test_what_a_small_model_leaves_blank_stays_as_it_was(ctx, monkeypatch):
    """It fills in every argument there is, with "" or "none". "Move the meeting to Friday" took the
    place of the meeting away, and an event was refused for its end "null"."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(ctx.root / "config"))

    def call(tool: str, **args) -> str:
        return dispatch(tool, tidy_arguments(tool, args), ctx)

    added = call(
        "calendar_event_add",
        title="Meeting",
        start="2027-01-04 15:00",
        end="null",
        location="Room 4",
        description="N/A",
    )
    assert "15:00 to 16:00, Room 4" in added
    blank = {"title": "", "end": "", "location": "none", "description": ""}
    moved = call("calendar_event_update", id="meeting", start="2027-01-05", **blank)
    assert "Tuesday 5 January" in moved and "15:00 to 16:00, Room 4" in moved
    # Alone, it is meant.
    assert "Room 4" not in call("calendar_event_update", id="meeting", location="")
    # `new_` says which of the two names is the one it is to have.
    renamed = call("calendar_event_update", title="Meeting", new_title="Sync", new_start="16:00")
    assert "Sync" in renamed and "16:00 to 17:00" in renamed

    call("routine_create", name="Plan", prompt="Plan my day", when="every day at 8")
    assert "every day at 09:00)" in call("routine_update", id="plan", prompt="", when="9:00")
    assert "off)" in call("routine_update", id="plan", status="paused")
    assert tidy_arguments("memory", {"action": "forget", "text": "x"})["op"] == "forget"


def test_nobody_is_asked_about_a_reminder_that_is_not_there(ctx, run, monkeypatch):
    """ "Delete a reminder: r12345678" was asked, allowed, and then there was none. "When: after
    lunch" was agreed to, and not understood."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(ctx.root / "config"))
    ctx.state.update(tool_groups=set(TOOL_GROUPS))
    asked = []
    calls = (
        ("reminder_delete", {"id": "r12345678"}),
        ("reminder_add", {"text": "Call mum", "when": "after lunch"}),
        ("calendar_event_add", {"title": "Dentist", "start": "soonish"}),
        ("goal_create", {"title": "Run", "target": "someday"}),
        ("note_delete", {"name": "heating"}),
        ("routine_create", {"prompt": "News", "when": "every 2 hours"}),
    )
    events = run(*calls, resolver=lambda name, *_: asked.append(name) or "yes")
    assert asked == [] and all(out.startswith("ERROR") for out in results(events))
