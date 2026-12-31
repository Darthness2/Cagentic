"""A finished step says what came of it in plain words, and opens to the rest.

A tool answers the model, and the chat showed the first line of that as it was: "Read file
notes.md  file not found: notes.md. glob with **/part-of-the-name* finds files by name.". What a
command had printed, or what had been written, could not be seen at all.
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import gateway as gateway_module
from cagentic import open_file, paired_devices, permissions
from cagentic.agent import Agent
from cagentic.engine import _summarize_args
from cagentic.gateway import Gateway, _tool_details
from cagentic.state import AppState
from cagentic.steps import LIMIT, STOPPED, told
from cagentic.tools import ToolContext, command_result, dispatch


def line(tool: str, args: dict, result: str) -> str:
    """The step as it reads on the page: name, what it was about, what came of it."""
    about = _summarize_args(tool, args)
    step = told(tool, args, result, about)
    return " ".join(part for part in (step["step"], about, step["outcome"]) if part)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs a tool for real and gives its arguments and answer."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.md").write_text("one\ntwo\nthree\n", encoding="utf-8")
    state = AppState(workspace=work, home=tmp_path)
    ctx = ToolContext(root=work, state=state)
    ctx.read_cache = {}

    def call(tool: str, **args) -> tuple[str, dict, str]:
        return tool, args, dispatch(tool, args, ctx)

    return call


def test_a_step_reads_as_one_sentence(run) -> None:
    assert line(*run("read_file", path="notes.md")) == "Read notes.md 3 lines"
    assert line(*run("read_file", path="nope.md")) == "Couldn’t read nope.md It isn’t there"
    assert line(*run("list_dir", path=".")) == "Looked in . 1 item"
    assert line(*run("write_file", path="new.md", content="a\nb\n")) == "Wrote new.md 2 lines added"
    again = run("write_file", path="new.md", content="a\nb\n")
    assert line(*again) == "Wrote new.md Nothing to change"
    changed = run("edit_file", path="new.md", old_string="b", new_string="c\nd")
    assert line(*changed) == "Edited new.md +2 −1"
    lost = run("edit_file", path="new.md", old_string="nowhere", new_string="x")
    assert line(*lost) == "Couldn’t edit new.md It didn’t find the place to change"
    assert line(*run("glob", pattern="*.md")) == "Looked for *.md 2 matches"
    assert line(*run("grep", pattern="two")) == "Searched for two 1 line"
    assert line(*run("grep", pattern="ninety")) == "Searched for ninety Nothing found"
    assert line(*run("read_file", path="/etc/hostname")).endswith(
        "Outside the folder Cagentic works in"
    )


def test_an_answer_without_the_things_meant_for_the_model(run) -> None:
    """Ids, "OK:", "(s)" and advice on what to call next say nothing to a person."""
    title = run("goal_create", title="Read more")
    assert line(*title) == "Added a goal Read more"
    assert line(*run("goal_list")) == "Listed goals 1 goal"
    body = told(*run("goal_list"))["body"]
    assert body["text"] == "Read more"  # its id stood in front
    items = [{"text": "Read it", "status": "completed"}, {"text": "Change it"}]
    listed = run("checklist", items=items)  # "[c] Read it"
    assert line(*listed) == "Kept a checklist 1 of 2 done"
    assert told(*listed)["body"]["text"] == "✓ Read it\n○ Change it"
    reminder = run("reminder_add", text="Call mum", when="tomorrow 9am")
    assert line(*reminder).startswith("Set a reminder Call mum tomorrow at 09:00")
    assert line(*run("reminder_list")) == "Checked reminders 1 reminder"
    # Changed by its number: which one that was is only in the answer.
    number = reminder[2].split()[1]
    moved = line(*run("reminder_update", id=number, when="2099-01-05 10:00"))
    assert moved == "Updated a reminder Call mum, on Monday 5 January 2099 at 10:00"
    unclear = told(*run("reminder_add", text="Call mum", when="after lunch"))
    assert unclear["outcome"] == "It didn’t understand the time"
    assert "no time could be read from 'after lunch'" in unclear["body"]["text"]
    assert line(*run("reminder_delete", id=number)) == "Deleted a reminder Call mum"
    routine = run("routine_create", name="News", prompt="Sum up the news", when="daily at 8:00")
    assert line(*routine) == "Added a routine News every day at 08:00"
    assert "routine_update" in routine[2] and "routine_update" not in told(*routine)["body"]["text"]
    run("read_file", path="notes.md")
    wrong = run("replace_lines", path="notes.md")
    assert line(*wrong) == "Couldn’t edit notes.md The model used this tool the wrong way"
    untitled = "ERROR: missing argument 'title': what the issue is called"
    in_words = "Couldn’t create a GitHub issue The model used this tool the wrong way"
    assert line("gh_create_issue", {"body": "It crashes"}, untitled) == in_words


def test_a_command_opens_to_what_it_printed_and_nothing_else() -> None:
    printed = command_result(0, [("output", "hello\n\nthere\n")], notes=["NOTE: NOT sandboxed (x)"])
    step = told("run_bash", {"command": "echo hello"}, printed, "echo hello")
    assert (step["went"], step["step"], step["outcome"]) == ("ok", "Ran", "")
    assert step["body"] == {
        "command": "echo hello",
        "text": "hello\n\nthere",
        "note": "Nothing limited what this command could reach.",
    }
    # It ran, so it isn't "couldn't run". Only what it ran went wrong.
    broken = command_result(2, [("stdout", "a"), ("stderr", "EOFError: b")])
    step = told("run_bash", {"command": "x"}, broken, "x")
    assert (step["went"], step["step"]) == ("bad", "Ran")
    assert step["outcome"] == "Ended with an error (code 2)"
    assert step["body"]["text"] == "a\nEOFError: b"
    late = command_result(1, [("output", "up")], ended="timed out after 60 seconds")
    step = told("run_bash", {"command": "x"}, late, "x")
    assert (step["step"], step["outcome"]) == ("Ran", "Stopped, because it took too long")
    assert step["body"]["text"] == "up"
    # By Stop, and it was running until then: "Couldn't run … Stopped by the user" in red was wrong.
    halted = command_result(-1, [("stdout", "tick")], ended="stopped by the user")
    step = told("run_bash", {"command": "x"}, halted, "x")
    assert (step["went"], step["step"], step["outcome"]) == ("unrun", "Ran", "Stopped")
    assert step["body"] == {"command": "x", "text": "tick"}
    quiet = command_result(0, [("output", "")]) + "\n[note: 'bash' is an alias for 'run_bash']"
    assert told("run_bash", {"command": "true"}, quiet, "true")["body"] == {"command": "true"}


@pytest.mark.parametrize(
    ("tool", "args", "answer", "drawn"),
    [
        ("web_fetch", {"url": "https://a.test/b"}, "Bread\nhttps://a.test/b\n\n# Flour", True),
        ("web_fetch", {"view": "source"}, "Bread\nhttps://a.test/b\n\n<h1>Flour</h1>", False),
        (
            "web_fetch",
            {"url": "https://a.test/b.py"},
            "b.py (12 KB)\nhttps://a.test/b.py\n\n# 1",
            False,
        ),
        ("web_fetch", {}, "ERROR: fetch failed: no such **host**\nTry another.", False),
        ("web_search", {"query": "bread"}, "- [Bread](https://a.test/b)", False),
        ("note_get", {"name": "plan"}, "--- plan (/n/plan.md) ---\n# Plan", True),
        ("skill", {"op": "use", "name": "tidy"}, "OK: these are the steps\n\n1. **Look**", True),
        ("skill", {"op": "list"}, "- tidy  (yours)\n- pack  (yours)", False),
        ("skill", {"name": "tidy", "file": "run.sh"}, "# not a heading\nls", False),
        ("agent_call", {}, "[The helper's answer]\n**B** is best.", True),
        ("agent_call", {}, "ERROR: the helper failed: it ran out of **steps** and time", False),
    ],
)
def test_what_is_written_like_a_reply_is_drawn_like_one(tool, args, answer, drawn) -> None:
    """A helper's answer and a page that was read stood there with their "**" and "##"."""
    body = told(tool, args, answer, "")["body"]
    assert body["text"] and bool(body.get("markdown")) is drawn


def test_a_long_answer_is_cut_and_says_so() -> None:
    step = told("read_file", {"path": "a.txt"}, "a.txt  (1 line)\n" + "x" * (LIMIT + 5))
    assert len(step["body"]["text"]) == LIMIT and step["body"]["more"] == 5
    cut = command_result(0, [("output", "y" * 40_000)])
    text = told("run_bash", {"command": "x"}, cut)["body"]["text"]
    assert "characters left out …" in text and "ask for a smaller part" not in text


def test_a_change_opens_as_the_lines_that_changed(run) -> None:
    edits = [{"old_string": "one", "new_string": "1"}, {"old_string": "three", "new_string": "3"}]
    run("read_file", path="notes.md")
    step = told(*run("multi_edit", path="notes.md", edits=edits))
    assert step["body"]["diff"] == "-one\n+1\n\n-three\n+3"
    assert step["body"]["wrote"] and step["body"]["opens"]
    # Arguments a model made up don't stop the reply.
    assert told("multi_edit", {"edits": "all of it"}, "OK: edited a +1 -1")["body"] is None


def test_a_step_that_was_not_run_says_who_or_what_stopped_it() -> None:
    def why(reason: str, tool: str = "run_bash") -> tuple[str, str, str]:
        step = told(tool, {"command": "rm x"}, permissions.denial_text(reason, tool), "rm x")
        return step["went"], step["step"], step["outcome"]

    asked = "Run a command"
    assert why(permissions.USER_DENIED) == ("unrun", asked, "You said no")
    assert why(permissions.ALREADY_DENIED) == ("unrun", asked, "You said no")
    assert why(permissions.NEVER_ALLOWED) == ("unrun", asked, "You said never for this tool")
    assert why(permissions.NOT_ANSWERED) == ("unrun", asked, "Nobody answered in time")
    assert why(permissions.PLAN_MODE) == ("unrun", asked, "Plan mode is on")
    assert why(permissions.DRY_RUN) == ("unrun", asked, "Dry run is on")
    assert why("denied by rule Bash(rm:*)")[2] == "Your rule Bash(rm:*) forbids it"
    assert why("tool 'x' is not in an enabled tool group")[2] == (
        "This tool is turned off in Settings"
    )
    assert why("permission denied (user denied)")[2] == "You said no"  # chats from before
    assert why(permissions.USER_DENIED, "exit_plan_mode")[2] == "You said no"
    hook = told("write_file", {}, "ERROR: blocked by hook (no writing at night)")
    assert (hook["went"], hook["outcome"]) == ("unrun", "Your hook stopped it: No writing at night")
    # A file by that name is not a refusal.
    lost = told("read_file", {}, "ERROR: file not found: denied by the user.txt")
    assert (lost["went"], lost["outcome"]) == ("bad", "It isn’t there")


def test_a_chat_opened_again_tells_a_step_like_the_live_reply(run) -> None:
    for tool, args, result in (
        run("read_file", path="notes.md"),
        run("read_file", path="nope.md"),
        run("write_file", path="a.html", content="<p>hi</p>\n"),
        run("glob", pattern="*.zip"),
        ("run_bash", {"command": "ls"}, command_result(1, [("output", "no")])),
    ):
        calls = [{"function": {"name": tool, "arguments": json.dumps(args)}}]
        saved = [{"role": "tool", "name": tool, "content": result}]
        [detail] = _tool_details(calls, saved, 0)
        live = told(tool, args, result, _summarize_args(tool, args))
        assert {key: detail[key] for key in live} == live
    # A step that was cut off by Stop has no result, and nothing is made up for it.
    [detail] = _tool_details(calls, [], 0)
    assert detail["ok"] is None and "outcome" not in detail


def test_a_step_that_stop_came_before_says_so_when_the_chat_is_opened_again() -> None:
    """A reminder that was never approved stood there as "reminder_add" with a tick beside it."""
    asked = [
        {"function": {"name": "reminder_add", "arguments": {"text": "Call the dentist"}}},
        {"function": {"name": "read_file", "arguments": {"path": "notes.md"}}},
    ]

    def unrun(name: str, why: str) -> dict:
        return {"role": "tool", "name": name, "content": f"ERROR: {why}", "_unrun": True}

    stopped = [unrun("reminder_add", STOPPED), unrun("read_file", STOPPED)]
    first, second = _tool_details(asked, stopped, 0)
    assert (first["step"], first["outcome"], first["went"]) == (
        "Create a reminder",
        "Stopped",
        "unrun",
    )
    assert (second["step"], second["outcome"]) == ("Read a file", "Stopped")
    # The same step once more is dropped before it is told to anybody.
    dropped = [unrun("reminder_add", "skipped, because it was the same step again. Try a …")]
    assert _tool_details(asked[:1], dropped, 0) == []


# ------------------------------------------------ taking back a change to a file --


class _Writer:
    """Writes plan.md and corrects it, both in its first answer."""

    host = "http://127.0.0.1:1"

    def __init__(self) -> None:
        self.asked: list[list[dict]] = []

    def chat(self, **_k) -> dict:
        return {"role": "assistant", "content": "A plan"}

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        self.asked.append([dict(m) for m in messages])
        steps = [
            ("write_file", {"path": "plan.md", "content": "one\n"}),
            ("edit_file", {"path": "plan.md", "old_string": "one", "new_string": "two"}),
        ]
        said: dict = {"role": "assistant", "content": "Done."}
        if "write a plan" in messages[-1]["content"]:
            said["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in steps]
        yield "done", {"message": said}


def _written(gateway, work: Path) -> tuple[_Writer, list[str]]:
    """Have a reply change plan.md twice, and say by which ids that can be undone."""
    model = _Writer()
    gateway._open.engine.client = gateway._open.client = model
    gateway.agent.state.update(yolo=True)
    told_live: list[str] = []
    gateway.run_turn(
        "write a plan",
        lambda kind, data: told_live.append(data["edit"]) if kind == "tool_result" else None,
    )
    assert (work / "plan.md").read_text() == "two\n"
    assert [step["edit"] for step in _steps(gateway)] == told_live and all(told_live)
    return model, told_live


def _steps(gateway) -> list[dict]:
    messages = gateway.current_chat()["messages"]
    return [step for m in messages for step in m.get("tool_details", ())]


def test_what_a_step_did_to_a_file_can_be_undone(gateway, tmp_path) -> None:
    """Only the terminal had an /undo."""
    plan = tmp_path / "work" / "plan.md"
    model, (wrote, corrected) = _written(gateway, plan.parent)
    left = gateway._open
    gateway.new_chat()
    gateway.load_chat(left.id)  # a look at another chat takes nothing away
    chat = gateway._open
    assert chat is not left and [step.get("edit") for step in _steps(gateway)] == [wrote, corrected]
    assert "later step changed plan.md" in gateway.undo_edit(wrote, chat)["error"]
    assert plan.read_text() == "two\n"
    undone = gateway.undo_edit(corrected, chat)
    assert (undone["said"], undone["gone"]) == ("plan.md is as it was before", False)
    assert plan.read_text() == "one\n"
    undone = gateway.undo_edit(wrote, chat)
    assert (undone["said"], undone["gone"]) == ("plan.md was deleted again", True)
    assert not plan.exists()
    assert "can't be undone any more" in gateway.undo_edit(wrote, chat)["error"]
    # The chat says so, and lists no file that isn't there. So does the model hear it.
    gateway.new_chat()
    gateway.load_chat(chat.id)
    shown = _steps(gateway)
    assert [step["outcome"] for step in shown] == ["1 line added, undone", "+1 \u22121, undone"]
    assert not any("edit" in step or "wrote" in step["body"] for step in shown)
    assert [bool(step["body"].get("gone")) for step in shown] == [True, False]
    gateway.run_turn("and now?", lambda *_: None)
    heard = [m["content"] for m in model.asked[-1] if m["role"] == "tool"]
    assert "The file it made is deleted again" in heard[0] and "as it was before" in heard[1]


def test_undo_leaves_a_file_alone_that_has_changed_since(gateway, tmp_path) -> None:
    plan = tmp_path / "work" / "plan.md"
    _model, (_wrote, corrected) = _written(gateway, plan.parent)
    with gateway._open.lock:
        assert "reply is being written" in gateway.undo_edit(corrected, gateway._open)["error"]
    plan.write_text("my own words\n")
    assert gateway.undo_edit(corrected, gateway._open) == {
        "error": "plan.md changed after Cagentic's edit, so it was left as it is."
    }
    assert plan.read_text() == "my own words\n"


def test_after_a_restart_no_undo_is_offered(gateway, tmp_path) -> None:
    """What the files held before is only in memory. What was undone is said all the same."""
    _model, (_wrote, corrected) = _written(gateway, tmp_path / "work")
    assert gateway.undo_edit(corrected, gateway._open)["ok"]
    again = Gateway(Agent(_NoModel(), "test-model", tmp_path / "work", stream=True), {})
    shown = again.load_chat(gateway._open.id)["messages"]
    steps = [step for m in shown for step in m.get("tool_details", ())]
    assert [step["outcome"] for step in steps] == ["1 line added", "+1 \u22121, undone"]
    assert not any("edit" in step for step in steps)


# ------------------------------------------------ opening a file, and its folder --


def test_nothing_that_runs_is_opened_by_a_click() -> None:
    for name in ("page.html", "notes.md", "C:\\My files\\report.PDF", "a/b.docx", "x.csv"):
        assert open_file.opens(name), name
    runs = "bat cmd com exe hta js jse lnk msi ps1 py reg scr sh vbs wsf jar app command docm xlsm"
    for ending in runs.split():
        assert not open_file.opens(f"thing.{ending}"), ending
    # On Windows this is a stream inside the program, and what is opened is the program.
    assert not open_file.opens("evil.exe:notes.txt")
    assert not open_file.opens("Makefile") and not open_file.opens("")
    with pytest.raises(ValueError):
        open_file.open_file(Path("run.bat"))


def programs(monkeypatch, *ends: int | None) -> list:
    """What was started. *ends* are their exit codes, 0 after that; None goes on running."""
    started: list = []
    codes = iter(ends)

    def start(command, **_kw):
        started.append(command)
        code = next(codes, 0)

        def wait(seconds):
            if code is None:
                raise subprocess.TimeoutExpired(command, seconds)
            return code

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(subprocess, "Popen", start)
    return started


def test_a_file_without_a_program_for_it(monkeypatch) -> None:
    """Windows' own "how do you want to open this?" on Windows, the text editor on a Mac, and an
    error where nothing opens. "Open" did nothing at all, or said that it couldn't."""
    monkeypatch.setattr(open_file.sys, "platform", "win32")
    why = 1155

    def startfile(path: str) -> None:
        problem = OSError(22, "No application is associated with the specified file")
        problem.winerror = why  # type: ignore[attr-defined]
        raise problem

    monkeypatch.setattr(open_file.os, "startfile", startfile, raising=False)
    monkeypatch.setenv("SystemRoot", "C:/Windows")
    started = programs(monkeypatch)
    open_file.open_file(Path("notes.md"))
    assert [Path(started[0][0]).name, started[0][1]] == ["OpenWith.exe", "notes.md"]
    why = 5  # access denied, which picking a program doesn't help
    with pytest.raises(OSError):
        open_file.open_file(Path("notes.md"))
    monkeypatch.setattr(open_file.sys, "platform", "darwin")
    started = programs(monkeypatch, 1)
    open_file.open_file(Path("notes.md"))
    assert started == [["open", "notes.md"], ["open", "-t", "notes.md"]]
    programs(monkeypatch, 1)
    with pytest.raises(OSError):
        open_file.open_file(Path("report.docx"))
    monkeypatch.setattr(open_file.sys, "platform", "linux")
    programs(monkeypatch, 3)
    with pytest.raises(OSError):
        open_file.open_file(Path("report.docx"))
    started = programs(monkeypatch, None)
    open_file.open_file(Path("page.html"))  # a browser that xdg-open stays with
    assert started == [["xdg-open", "page.html"]]


@pytest.mark.parametrize(
    "system, wanted",
    [
        ("win32", 'explorer /select,"{file}"'),
        ("darwin", ["open", "-R", "{file}"]),
        ("linux", ["xdg-open", "{folder}"]),
    ],
)
def test_the_folder_opens_with_the_file_selected(tmp_path, monkeypatch, system, wanted) -> None:
    monkeypatch.setattr(open_file.sys, "platform", system)
    started = programs(monkeypatch)
    file = tmp_path / "my report.pdf"
    file.write_text("x")
    open_file.show_in_folder(file)
    names = {"file": file, "folder": tmp_path}
    filled = (
        wanted.format(**names) if isinstance(wanted, str) else [w.format(**names) for w in wanted]
    )
    assert started == [filled]


class _NoModel:
    host = "http://127.0.0.1:1"


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    work = tmp_path / "work"
    work.mkdir()
    (work / "page.html").write_text("<p>hi</p>")
    (work / "run.bat").write_text("echo hi")
    gw = Gateway(Agent(_NoModel(), "test-model", work, stream=True), {})
    opened: list = []
    monkeypatch.setattr(open_file, "_start", lambda path: opened.append(("open", path.name)))
    monkeypatch.setattr(
        open_file, "show_in_folder", lambda path: opened.append(("folder", path.name))
    )
    gw.opened = opened
    return gw


def test_only_files_of_the_folder_it_works_in_are_shown(gateway, tmp_path) -> None:
    assert gateway.show_file("page.html", "open") == ({"ok": True}, 200)
    assert gateway.show_file("page.html", "folder") == ({"ok": True}, 200)
    # Opening a script would start it, so its folder is shown instead.
    assert gateway.show_file("run.bat", "open") == ({"ok": True}, 200)
    assert gateway.opened == [("open", "page.html"), ("folder", "page.html"), ("folder", "run.bat")]
    (tmp_path / "secret.txt").write_text("x")
    for path, how, status in (
        ("../secret.txt", "open", 400),
        (str(tmp_path / "secret.txt"), "folder", 400),
        ("gone.html", "open", 404),
        ("", "folder", 404),
    ):
        answer, code = gateway.show_file(path, how)
        assert (code, bool(answer.get("error"))) == (status, True), path
    assert len(gateway.opened) == 3


def test_a_chats_files_open_after_it_went_to_another_folder(gateway, tmp_path) -> None:
    """ "page.html isn't there any more", though it had just been written: the chat was asked to go
    on in another folder after that."""
    chat = gateway._open
    for name in ("site", "letters"):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.txt").write_text("x")
        chat.engine.state.update(workspace=tmp_path / name)
        gateway._note_folder(chat)
    for path in ("letters.txt", "site.txt", "page.html"):
        assert gateway.show_file(path, "open") == ({"ok": True}, 200), path


def test_an_older_chats_file_opens_after_the_folder_was_changed(gateway, tmp_path) -> None:
    letters = tmp_path / "letters"
    letters.mkdir()
    (letters / "note.txt").write_text("x")
    assert "error" not in gateway.choose_workspace(str(letters))
    assert gateway.show_file("note.txt", "open") == ({"ok": True}, 200)
    assert gateway.show_file("page.html", "open") == ({"ok": True}, 200)
    assert gateway.show_file(str(tmp_path / "work" / "page.html"), "folder") == ({"ok": True}, 200)
    (tmp_path / "secret.txt").write_text("x")
    assert gateway.show_file(str(tmp_path / "secret.txt"), "open")[1] == 400


def test_a_paired_phone_cannot_open_files_on_the_computer(gateway) -> None:
    gateway.port = gateway.requested_port = 18993
    assert gateway.start()
    try:
        phone, _device = paired_devices.pair("phone")

        def ask(token: str) -> int:
            request = urllib.request.Request(
                f"http://127.0.0.1:{gateway.port}/api/files/show",
                data=json.dumps({"path": "page.html", "how": "open"}).encode(),
                headers={"X-Cagentic-Token": token, "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=5) as answer:
                    return answer.status
            except urllib.error.HTTPError as error:
                return error.code

        assert ask(phone) == 403 and gateway.opened == []
        assert ask(gateway.token) == 200 and gateway.opened == [("open", "page.html")]
    finally:
        gateway.stop()
