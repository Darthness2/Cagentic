"""Tasks, the checklist of a chat and the inbox: what somebody puts on a list is found on it again.

Small models name the fields as they please, ask for the "open" ones, and say which one they mean by
its words. Each of these was an error or, worse, an empty list under an "OK".
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
from test_cli_experience import _agent, _ScriptedPrompt

from cagentic import agent, cli, inbox, reminders, sessions, ui
from cagentic.background import BackgroundExecutor
from cagentic.engine import Message, _summarize_args
from cagentic.permissions import can_use_tool
from cagentic.state import AppState
from cagentic.steps import told
from cagentic.tasks import TaskGraph
from cagentic.tool_labels import label_pair
from cagentic.tools import (
    ToolContext,
    all_tool_schemas,
    dispatch,
    tidy_arguments,
    times_and_names,
)

Call = Callable[..., str]
DAY = 86400


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    state = AppState(workspace=tmp_path, home=tmp_path)
    state.update(tool_groups={"tasks", "planning", "reminders", "life"})
    return ToolContext(
        root=tmp_path, state=state, tasks=TaskGraph(), background=BackgroundExecutor()
    )


@pytest.fixture
def call(ctx: ToolContext) -> Call:
    return lambda name, **args: dispatch(name, tidy_arguments(name, args), ctx)


def _step(name: str, args: dict, result: str) -> str:
    """The row of a step, as the page has it: "Added a task Buy milk"."""
    args = tidy_arguments(name, args)
    about = _summarize_args(name, args)
    step = told(name, args, result, about)
    return " ".join(part for part in (step["step"], about, step["outcome"]) if part)


def _rows(result: str) -> list[str]:
    """What a list says without the numbers and without what only the model reads."""
    return [line.split("  ", 1)[-1] for line in result.splitlines() if not line.startswith("[")]


# ---------------------------------------------------------------- tasks ----


def test_the_open_tasks_are_found_by_any_word_for_open(call: Call) -> None:
    for title in ("Set up the project", "Write the tests", "Ship it"):
        call("task_create", title=title)
    assert "in progress" in call("task_update", id="write the tests", status="in_progress")
    assert "done" in call("task_update", id="set up", status="Completed")
    # What has begun comes first, then the rest in the order they were noted down.
    left = ["Write the tests  (in progress)", "Ship it"]
    for word in (None, "open", "todo", "unfinished", "in the works"):
        listed = call("task_list", **({"status": word} if word else {}))
        assert _rows(listed) == left, word
        assert "1 finished" in listed  # so that nobody says there never were others
    assert _rows(call("task_list", status="finished")) == ["Set up the project  (done)"]
    assert _rows(call("task_list", status="in progress")) == left[:1]
    assert len(_rows(call("task_list", status="all"))) == 3
    # Nothing is "active", but there are tasks: an empty answer would say there are none.
    call("task_update", id="write the tests", status="done")
    listed = call("task_list", status="active")
    assert _rows(listed) == ["Ship it"] and "None of them is active" in listed


def test_a_task_nobody_came_back_to_says_since_when(ctx: ToolContext, call: Call) -> None:
    call("task_create", title="Write the tests", status="active")
    graph = TaskGraph()
    task = graph.list()[0]
    task.created_at = task.updated_at = time.time() - 40 * DAY
    graph._write(task)
    assert "in progress, last changed on " in call("task_list")


def test_the_same_task_is_not_noted_twice(call: Call) -> None:
    first = call("task_create", title="Buy milk")
    again = call("task_create", task="buy  milk", description="2 litres")
    assert first.split()[2] == again.split()[2]
    assert _rows(call("task_list")) == ["Buy milk — 2 litres"]
    row = _step("task_create", {"title": "Buy milk"}, again)
    assert row == "Added a task Buy milk it was on the list already"
    # Once it is done, buying milk is a new task.
    call("task_update", id="milk", status="done")
    assert call("task_create", title="Buy milk").split()[2] != first.split()[2]
    assert call("task_create", title="  ").startswith("ERROR: missing argument 'title'")


def test_a_task_can_come_after_another_one_by_its_title(ctx: ToolContext, call: Call) -> None:
    first = call("task_create", title="Set up the project").split()[2]
    second = call("task_create", title="Write the tests", deps=["set up the project"]).split()[2]
    assert TaskGraph().get(second).deps == [first]
    assert "Comes after: Set up the project" in call("task_get", id=second)
    # Kept as it came, nothing was ever done after something that isn't there.
    wrong = call("task_create", title="Ship it", deps=["the tests of last year"])
    assert wrong.startswith("ERROR: no task 'the tests of last year'. There is:")
    assert "Ship it" not in call("task_list")


def test_a_person_reads_of_a_task_what_it_is_and_how_it_stands(call: Call) -> None:
    made = call("task_create", title="Write the tests", description="for the parser")
    tid = made.split()[2]
    assert _step("task_create", {"title": "Write the tests"}, made) == (
        "Added a task Write the tests"
    )
    args = {"id": tid, "status": "done"}
    assert _step("task_update", args, call("task_update", **args)) == (
        "Updated a task Write the tests, done"
    )
    step = told("task_get", {"id": tid}, call("task_get", id=tid))
    assert step["body"]["text"] == "Details: for the parser"
    everything = call("task_list", status="all")
    assert told("task_list", {}, everything)["body"]["text"] == (
        "Write the tests — for the parser  (done)"
    )
    # The card before it is deleted says what goes, not its number.
    assert times_and_names("task_delete", {"id": tid}) == {
        "task": "Write the tests — for the parser  (done)"
    }
    assert _step("task_delete", {"id": tid}, call("task_delete", id=tid)) == (
        "Deleted a task Write the tests"
    )
    assert call("task_update", id="nothing like it", status="done").startswith("ERROR: no task")


def test_the_terminal_says_it_in_the_same_words(
    call: Call, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # "Started a task  Buy milk  created t9f3e2c1  [pending ] Buy milk", "3 todo(s): · 3 more lines".
    monkeypatch.setenv("NO_COLOR", "1")
    seen = agent._RenderState()

    def row(name: str, **args) -> str:
        result, args = call(name, **args), tidy_arguments(name, args)
        about = _summarize_args(name, args)
        one, many = label_pair(name)
        event = {"name": name, "args": args, "summary": about, "label": one, "label_plural": many}
        event |= {"result": result, "first_line": result.split("\n")[0], "ok": True}
        event |= told(name, args, result, about)
        capsys.readouterr()
        agent.render_event(Message("tool_result", event), seen)
        seen.run = None
        return " ".join(ui._strip_ansi(capsys.readouterr().out).split())

    assert row("task_create", title="Buy milk") == "✓ Added a task Buy milk"
    assert row("checklist", items=["Read it", "Change it"]) == "✓ Updated its checklist 2 steps"
    assert row("task_list") == "✓ Listed tasks 1 task"
    # Ctrl-O shows the list itself, without the numbers.
    assert agent.step_results[-1] == ("Listed tasks", "Buy milk")
    assert row("task_update", id="milk", status="done") == "✓ Updated a task Buy milk, done"


# ------------------------------------------------------------ checklist ----


@pytest.mark.parametrize(
    "args",
    [
        {"items": [{"text": "Read it", "status": "done"}, {"text": "Change it", "status": ""}]},
        {
            "items": [
                {"content": "Read it", "status": "completed", "activeForm": "Reading it"},
                {"content": "Change it", "status": "pending", "activeForm": "Changing it"},
            ]
        },
        {"todos": [{"title": "Read it", "done": True}, {"task": "Change it", "done": False}]},
        {"items": "- [x] Read it\n- [ ] Change it"},
        {"items": '[{"step": "Read it", "status": "finished"}, "2. Change it"]'},
    ],
)
def test_a_checklist_is_read_however_it_was_written(
    ctx: ToolContext, call: Call, args: dict
) -> None:
    result = call("checklist", **args)
    assert ctx.state.todos == [
        {"text": "Read it", "status": "done"},
        {"text": "Change it", "status": "pending"},
    ]
    assert _step("checklist", args, result) == "Kept a checklist 1 of 2 done"
    shown = told("checklist", tidy_arguments("checklist", args), result)["body"]["text"]
    assert shown == "✓ Read it\n○ Change it"


def test_a_checklist_that_cannot_be_read_leaves_the_old_one(ctx: ToolContext, call: Call) -> None:
    call("checklist", items=["Read it"])
    assert call("checklist", items=[{"id": 1, "status": "done"}]).startswith("ERROR: nothing was")
    assert call("checklist").startswith("ERROR: missing argument 'items'")
    assert [todo["text"] for todo in ctx.state.todos] == ["Read it"]
    call("checklist", items=[])
    assert ctx.state.todos == []


def test_a_checklist_that_looks_like_the_persons_own_list_says_where_that_is(
    ctx: ToolContext, call: Call
) -> None:
    # "Add 'renew my passport' to my to-do list", asked of a real small model. It took this tool,
    # which had "todo" in its name, and the next chat had nothing on the list.
    names = [schema["function"]["name"] for schema in all_tool_schemas()]
    assert "checklist" in names and not [name for name in names if "todo" in name]
    args = {"items": ["Renew my passport"]}
    result = call("checklist", **args)
    assert "[This checklist is for your own steps" in result and "reminder_add" in result
    assert "reminder_add" not in str(told("checklist", args, result))
    assert "reminder_add" not in call("checklist", items=[{"text": "It", "status": "done"}])
    call("checklist", items=[])
    assert "reminder_add" not in call("checklist", items=["Read it", "Change it", "Test it"])
    ctx.state.update(todos=[], tool_groups={"planning"})
    assert "reminder_add" not in call("checklist", **args)


def test_todo_in_the_terminal_says_whose_list_it_is(tmp_path, monkeypatch, capsys) -> None:
    # What the assistant had put "on my to-do list" was not there, and what /todo had added was gone
    # in the next chat. Neither said that there are two.
    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    there = _agent(tmp_path, monkeypatch)
    lines = ("/todo", "/remind add Renew my passport", "/todo", "/todo add Read it", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(there, {}) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert said.count("nothing on the checklist of this chat") == 2
    assert said.count("1 open on your own list, which every chat has: /remind") == 1
    assert "only in this chat; /remind add keeps it for all of them" in said


def test_the_checklist_answers_to_its_old_name(ctx: ToolContext, call: Call) -> None:
    # In saved chats, in rules, and in models that know it from elsewhere.
    for name in ("todo_write", "TodoWrite"):
        ctx.state.update(todos=[], permission_rules={"deny": [name]})
        assert call(name, todos=[{"content": "Read it"}]).startswith("OK: 1 on the checklist")
        assert not can_use_tool("checklist", {}, ctx.state, lambda *_: "always")[0]


def test_what_the_person_put_on_the_checklist_stays_there(ctx: ToolContext, call: Call) -> None:
    # `/todo add` in the terminal. The model had never heard of it, and its next list took it away.
    ctx.state.update(todos=[{"text": "Call mum", "status": "pending", "by": "user"}])
    assert "Call mum" in call("checklist", items=["Read it"]).splitlines()[-1]
    call("checklist", items=[{"text": "Read it", "status": "done"}])
    assert [todo["text"] for todo in ctx.state.todos] == ["Read it", "Call mum"]
    call("checklist", items=["Read it", {"text": "call mum", "status": "done"}])
    call("checklist", items=["Read it"])
    assert [todo["text"] for todo in ctx.state.todos] == ["Read it"]


def test_the_checklist_is_there_when_a_chat_is_opened_again_in_the_terminal(
    ctx: ToolContext,
) -> None:
    session = sessions.make("test")
    said = [{"role": "user", "content": "hello"}]
    at_work = SimpleNamespace(state=ctx.state, model="test", messages=said)
    ctx.state.update(todos=[{"text": "Call mum", "status": "pending", "by": "user"}])
    cli._autosave(session, at_work)
    assert sessions.checklist_of(sessions.load(session["id"])) == ctx.state.todos
    ctx.state.update(todos=[])
    cli._autosave(session, at_work)
    assert sessions.checklist_of(sessions.load(session["id"])) == []


# ---------------------------------------------------------------- inbox ----


def test_something_for_the_inbox_is_kept_whatever_it_is_called(call: Call) -> None:
    args = {
        "title": "Call the bank",
        "kind": "todo",
        "priority": "high",
        "summary": "about the card",
    }
    kept = call("inbox_capture", **args)
    assert _step("inbox_capture", args, kept) == (
        "Saved to the inbox Call the bank task, high priority"
    )
    call("inbox_capture", title="Idea for the garden", kind="idea")
    again = call("inbox_capture", title="call the bank", priority="urgent")
    assert "it was in the inbox already" in again
    listed = call("inbox_list")
    assert _rows(listed) == [
        "Call the bank — about the card  (task, urgent)",
        "Idea for the garden",
    ]
    assert told("inbox_list", {}, listed)["outcome"] == "2 items"


def test_an_inbox_item_is_done_by_its_words_and_leaves_the_list(call: Call) -> None:
    call("inbox_capture", title="Call the bank")
    call("inbox_capture", title="Water the plants")
    done = call("inbox_update", id="the bank", status="completed")
    assert _step("inbox_update", {"id": "the bank", "status": "completed"}, done) == (
        "Updated an inbox item Call the bank, done"
    )
    listed = call("inbox_list", status="open")
    assert _rows(listed) == ["Water the plants"]
    assert "1 done" in listed
    assert _rows(call("inbox_list", status="done")) == ["Call the bank  (done)"]
    assert _rows(call("inbox_list", status="all")) == ["Water the plants", "Call the bank  (done)"]
    assert call("inbox_update", id="plants", status="sort of").startswith("ERROR: status is one of")
    assert _step("inbox_delete", {"id": "plants"}, call("inbox_delete", id="plants")) == (
        "Deleted an inbox item Water the plants"
    )


def test_an_inbox_item_comes_back_when_the_person_said(call: Call) -> None:
    call("inbox_capture", title="Call the bank")
    later = call("inbox_update", id="bank", status="snoozed", until="tomorrow at 9:00")
    assert "put off until " in later and "09:00" in later and "reminder_add" in later
    listed = call("inbox_list")
    assert _rows(listed) == ["(no items in the inbox)"] and "1 put off" in listed
    assert inbox.list_items(now=time.time() + 2 * DAY)[0]["title"] == "Call the bank"
    unclear = call("inbox_update", id="bank", snoozed_until="when I feel like it")
    assert unclear.startswith("ERROR: nothing was saved: no time could be read")


# ------------------------------------------------- one thing, four lists ----


def test_a_list_says_what_stands_on_the_others(ctx: ToolContext, call: Call) -> None:
    """Saved as a reminder on Monday, looked up as a task on Tuesday: "your list is empty"."""
    call("reminder_add", text="Renew my passport")
    assert "[Also open: 1 in reminder_list.]" in call("task_list")
    call("task_create", title="Write the tests")
    call("inbox_capture", title="Call the bank")
    call("checklist", items=["Read [it]"])
    assert "[Also open: 1 in task_list, 1 in inbox_list, on this chat's checklist: Read (it).]" in (
        call("reminder_list")
    )
    # Neither what is done nor a list this model has no tool for.
    reminders.done(reminders.list_all()[0].id)
    ctx.state.update(tool_groups={"tasks", "reminders"}, todos=[])
    assert "Also open" not in call("task_list")
    # It is said to the model. The person sees what they asked for.
    listed = call("reminder_list")
    assert "Also open: 1 in task_list" in listed
    assert told("reminder_list", {}, listed)["body"] is None


def test_the_one_that_is_meant_is_found_and_never_one_that_only_looks_like_it(call: Call) -> None:
    """ "Delete all my reminders" came as the id "all", and "Call Ben" was deleted: it stands in it."""
    call("reminder_add", text="Call Ben", when="tomorrow at 9")
    for every in ("all", "all reminders", "*", "everything"):
        answer = call("reminder_delete", id=every)
        assert answer.startswith("ERROR: one reminder at a time") and "Call Ben" in answer
    call("reminder_add", text="Dentist, bring the card", when="tomorrow at 10")
    for said in ("the dentist one", "my dentist reminder", "dentist card", ["dentist"]):
        assert call("reminder_update", id=said, tags=["health"]).startswith("OK"), said
    assert "Call Ben" in call("reminder_done", id="the vet")  # not there: these are


@pytest.mark.parametrize(
    ("said", "kept"),
    [
        ("Remind me to call the bank.", "Call the bank"),
        ("remind the user to stretch", "stretch"),
        ("to buy milk", "buy milk"),
        ("Please remind me that the car is at the garage", "The car is at the garage"),
        ("To Kill a Mockingbird is due back...", "To Kill a Mockingbird is due back..."),
        ("Remind Ben of the party", "Remind Ben of the party"),
    ],
)
def test_a_reminder_rings_with_what_to_do(call: Call, said: str, kept: str) -> None:
    """It rang with "Remind me to call the bank.", and said twice in both ways it was two."""
    call("reminder_add", text=said, when="tomorrow at 9")
    call("reminder_add", text=kept, when="tomorrow at 9")
    assert [r.text for r in reminders.list_all()] == [kept]


def test_a_list_without_what_was_asked_for_does_not_say_that_there_is_nothing(call: Call) -> None:
    """ "What have I done?" came back as "(no reminders)", and that as "you have no reminders"."""
    call("reminder_add", text="Call Ben", when="tomorrow at 9")
    answer = call("reminder_list", status="done")
    assert "(none are done)" in answer and "1 are open" in answer
    call("reminder_done", id="ben")
    assert call("reminder_list").startswith("(no reminders)")
    assert "Call Ben" in call("reminder_list", status="done")
