"""What a chat hears of the work it has running in the background.

"Do it in the background and tell me when it's done." Until Dec 2026 the answer waited, out of
sight, for the next message; it was cut after 2,000 characters, an error counted as done, and all
the page showed of it was "background d39f00d3b done - injected".
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import pytest
from test_before_the_first_word import FakeOllama, Turn, _for_an_errand, _until

from cagentic import (
    background,
    cli,
    proactive,
    processes,
    sessions,
    terminal_background,
    terminal_models,
    versions,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent, _RenderState, render_event, show_ended
from cagentic.background import BackgroundExecutor, message
from cagentic.engine import Message, QueryEngine
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient, OllamaError
from cagentic.prompt import above_the_prompt
from cagentic.state import AppState
from cagentic.steps import reported
from cagentic.tools import ToolContext, dispatch, windows_posix_shell


@pytest.fixture(autouse=True)
def nothing_left_over():
    yield
    background.end_quietly(lambda _job: True)


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


@pytest.fixture
def gw(ollama, tmp_path, monkeypatch) -> Iterator[Gateway]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    (tmp_path / "root").mkdir()
    config = {"host": ollama.url, "ollama": {"num_ctx": 32768}, "gateway": {"port": 19562}}
    agent = Agent(OllamaClient(ollama.url, num_ctx=32768), "big", tmp_path / "root", config=config)
    gw = Gateway(agent, config, port=19562)
    gw.engine.learning = False
    gw.engine.state.permissions["agent_call_async"] = "always"
    yield gw
    background.end_quietly(lambda _job: True)
    gw.proactive_monitor.enabled = False  # what just ended would ring in the next test's folder


# The stand-in for a server is a loop in sh.
SH = pytest.mark.skipif(
    sys.platform == "win32" and not windows_posix_shell(), reason="needs Git Bash"
)


def run_a_command(gw: Gateway, ollama: FakeOllama, folder: Path) -> Path:
    """A chat in which the model has started a server, and the file that says it still runs. A file
    named "end" beside that ends it."""
    gw.engine.state.permissions["bash_async"] = "always"
    beat = folder / "root" / "beat"
    command = "while [ ! -e end ]; do date +%N > beat; sleep 0.05; done"
    call = {"name": "bash_async", "arguments": {"command": command}}
    ollama.tool_calls = [{"function": call}]
    assert Turn(gw, "Start the server").ends_within(5)
    _until(beat.exists)
    return beat


def beats(beat: Path) -> bool:
    """Whether the server from above is still at it."""
    before = beat.read_text()
    time.sleep(0.4)
    return beat.read_text() != before


def send_a_helper(gw: Gateway, ollama: FakeOllama, title: str = "Read it all") -> str:
    """A chat in which the model has just sent a helper off, which is at work. Its job."""
    ollama.can_work.clear()
    job = {"title": title, "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]
    before = len(ollama.worked())
    assert Turn(gw, "Do it in the background").ends_within(5)
    _until(lambda: len(ollama.worked()) > before)
    return gw.engine.background.list()[-1].id


class ChatAndHelper:
    """A model that starts a helper, and goes on with its reply once that has ended."""

    def __init__(self, helper: str | Exception) -> None:
        self.helper = helper
        self.asked: list[list[dict]] = []
        self.jobs: BackgroundExecutor

    def chat(self, model, messages, **_k):
        first = next(m for m in messages if m["role"] == "user")
        if first["content"].startswith("JOB"):
            # Never before the chat's second request, which would already have the answer in it.
            _until(lambda: len(self.asked) > 1)
            if isinstance(self.helper, Exception):
                raise self.helper
            return {"content": self.helper}
        self.asked.append(messages)
        if len(self.asked) == 1:
            job = {"prompt": "JOB: read notes.txt", "title": "Check the notes"}
            return {
                "content": "",
                "tool_calls": [{"function": {"name": "agent_call_async", "arguments": job}}],
            }
        if len(self.asked) == 2:
            _until(lambda: all(job.status != "running" for job in self.jobs.list()))
            return {
                "content": "",
                "tool_calls": [{"function": {"name": "list_dir", "arguments": {}}}],
            }
        return {"content": "That is all."}

    chat_stream_assembled = chat


def reply_with(helper: str | Exception, folder: Path) -> tuple[QueryEngine, list]:
    client = ChatAndHelper(helper)
    state = AppState(workspace=folder, home=folder, permissions={"agent_call_async": "always"})
    chat = QueryEngine(client, state, "test", config={}, stream=False)
    client.jobs = chat.background
    events = list(chat.submit_message("Have a helper check my notes, and look around meanwhile"))
    return chat, events


# ------------------------------------------------------- while a reply is written --


def test_a_reply_takes_up_all_of_what_a_helper_found(tmp_path) -> None:
    found = "\n".join(f"{n}. Line {n} of the notes is fine." for n in range(1, 201))
    chat, events = reply_with(found, tmp_path)
    [told] = [m for m in chat.messages if m.get("_job")]
    assert told["content"].startswith('[background] The helper for "Check the notes" is done.')
    assert "200. Line 200 of the notes is fine." in told["content"]  # it ended after 2,000
    assert told["content"] in str(chat.client.asked[-1][-1]["content"])
    assert not [e for e in events if e.kind in ("warn", "info")]
    [step] = [
        e.data for e in events if e.kind == "tool_result" and e.data["name"] == "helper_report"
    ]
    assert (step["step"], step["summary"]) == ("A helper finished", "Check the notes")
    assert step["body"]["text"] == found


def test_a_helper_that_failed_in_the_background_has_failed(tmp_path) -> None:
    error = OllamaError("Ollama couldn't load this model: not enough memory. Try another.")
    chat, _events = reply_with(error, tmp_path)
    [job] = chat.background.list()
    assert job.status == "failed"  # it was "done", with an error as its result
    [told] = [m for m in chat.messages if m.get("_job")]
    assert 'The helper for "Check the notes" didn\'t finish.' in told["content"]
    step = reported(told)
    assert step["ok"] is False and step["step"] == "A helper didn\u2019t finish"
    assert step["outcome"].startswith("Ollama couldn't load this model")


def test_a_chat_opened_again_shows_the_same_step(gw, tmp_path) -> None:
    chat, events = reply_with("All three are fine.", tmp_path)
    live = next(e.data for e in events if e.data.get("name") == "helper_report")
    shown = gw.render_messages(chat.messages)
    [saved] = [m["tool_details"][0] for m in shown if m.get("tools") == ["helper_report"]]
    assert saved == {key: value for key, value in live.items() if key != "result"}


@pytest.mark.parametrize("status, result, words", [
    ("done", "OK: the helper's answer:\nIt is b.txt.", ["A helper finished", "It is b.txt."]),
    (
        "failed",
        "ERROR: the helper ended without an answer: Ollama isn't running.",
        ["A helper didn\u2019t finish", "Ollama isn't running."],
    ),
    ("cancelled", "ERROR: x", ["A helper didn\u2019t finish", "You stopped it"]),
])  # fmt: skip
def test_the_terminal_says_it_as_well(capsys, status, result, words) -> None:
    note = {"id": "d1", "kind": "dream", "label": "Check", "status": status, "result": result}
    shown = _RenderState()
    for kind in ("tool_call", "tool_result"):
        render_event(Message(kind, reported(message(note))), shown)
    said = capsys.readouterr().out
    assert all(word in said for word in words), said
    assert "without an answer" not in said


def test_the_terminal_says_what_was_started_in_words_for_a_person(tmp_path, capsys) -> None:
    # "a helper has started on it in the background (dea10952c). Its answer comes to this ..."
    _, events = reply_with("The second one is wrong.", tmp_path)
    screen = _RenderState()
    for event in events:
        render_event(event, screen)
    [started] = [row for row in capsys.readouterr().out.splitlines() if "Started a helper" in row]
    # True then and for as long as the line is there: "It goes on" was not.
    assert started.split() == "✓ Started a helper Check the notes In the background".split()


def test_what_the_model_has_read_itself_is_not_told_again(tmp_path) -> None:
    jobs = BackgroundExecutor()
    ctx = ToolContext(root=tmp_path, background=jobs)
    for tool, name in (("task_wait", "task_id"), ("task_output", "id")):
        job = jobs.submit_dream("look", lambda _: "OK: the helper's answer:\nFound it.")
        jobs.wait(job, timeout=5)
        assert "Found it." in dispatch(tool, {name: job}, ctx)
        assert jobs.drain_notifications() == []


# ------------------------------------------------------ and when nothing is written --


def rung(chat: str = "") -> list[dict]:
    """The notices about work in the background, which the bell shows."""
    return [n for n in proactive.board()["items"] if n["kind"] == "background"]


def test_what_a_helper_found_is_there_without_another_message(gw, ollama) -> None:
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    [job] = gw.beside(chat)["running"]
    assert (job["title"], gw.beside(chat)["ended"]) == ("Read it all", [])
    ollama.can_work.set()
    _until(lambda: gw.beside(chat)["ended"])
    now = gw.beside(chat, looking=True)
    assert (now["running"], now["more"]) == ([], False)
    [shown] = now["ended"]
    assert shown["content"] == "All done."
    assert shown["tool_details"][0]["step"] == "A helper finished"
    # It is kept, so closing Cagentic doesn't lose it, and it looks the same when opened again.
    assert sessions.load(chat)["messages"][-1]["content"].endswith("All done.")
    assert gw.current_chat()["messages"][-1] == shown
    # The model hears of it with the next message, once.
    assert Turn(gw, "What did it find?").ends_within(5)
    asked = ollama.chats()[-1]["messages"]
    assert str(asked).count("The helper for") == 1
    # The two go out as one message, and only the first part is "not a message from the user".
    assert asked[-1]["content"].endswith("All done.\n\n[The user's message]\nWhat did it find?")
    assert gw.beside(chat)["ended"] == []  # that was before this message


def test_the_page_says_what_a_helper_is_at(gw, ollama) -> None:
    """In the chat that waits for it, and above the message box for one in the background."""
    gw.engine.state.permissions["agent_call"] = "always"
    look = [{"function": {"name": "list_dir", "arguments": {}}}]
    ollama.work_calls = [look]
    job = {"title": "Look", "prompt": "ERRAND: what is there?"}
    ollama.tool_calls = [{"function": {"name": "agent_call", "arguments": job}}]
    waits = Turn(gw, "Have a helper look")

    def at() -> list[dict]:
        return [d for k, d in waits.events if k == "tool_progress"]

    _until(lambda: len(at()) == 2)  # it is still at work: its second step waits
    assert [d["text"] for d in at()] == ["Looking in a folder", "Looked in root, 0 items"]
    [call] = [d for k, d in waits.events if k == "tool_call"]
    assert {d["id"] for d in at()} == {call["id"]}
    ollama.can_work.set()
    assert waits.ends_within(5)

    ollama.work_calls = [look]
    send_a_helper(gw, ollama)
    ollama.can_work.set()
    _until(lambda: gw.beside(gw.session["id"])["running"][0]["now"] == "Looked in root, 0 items")


def test_the_bell_says_it_when_nobody_was_looking(gw, ollama, monkeypatch) -> None:
    monkeypatch.setattr(gateway_module, "LOOKING", 0.2)
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    gw.beside(chat, looking=True)
    gw.new_chat()
    assert gw.notices()["next"] <= 3  # the page of another chat asks often meanwhile
    ollama.can_work.set()
    _until(rung)
    [notice] = rung()
    assert notice["title"] == "A helper finished: Read it all"
    assert (notice["detail"], notice["chat"]) == ("All done.", chat)
    assert gw.current_chat()["messages"] == []  # not into the chat that is open by now
    gw.load_chat(chat)
    assert gw.beside(chat, looking=True)["ended"][0]["content"] == "All done."
    assert rung() == []


@pytest.mark.parametrize("stopped", [False, True])
def test_the_bell_is_quiet_about_what_the_person_sees_or_stopped(
    gw, ollama, monkeypatch, stopped
) -> None:
    monkeypatch.setattr(gateway_module, "LOOKING", 0.5)
    job = send_a_helper(gw, ollama)
    chat = gw.session["id"]
    if stopped:
        gw.stop_beside({"stop": job, "chat": "another"})
    ollama.can_work.set()
    _until(lambda: gw.beside(chat, looking=not stopped)["ended"])
    [step] = gw.beside(chat)["ended"][0]["tool_details"]
    assert step["outcome"] == ("You stopped it" if stopped else "")
    time.sleep(0.8)
    assert rung() == []


def test_the_list_of_chats_says_where_a_helper_works_and_what_it_left(
    gw, ollama, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(gateway_module, "LOOKING", 0.2)
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    gw.new_chat()
    assert gw.chat_marks() == {chat: "helping"}
    ollama.can_work.set()
    _until(lambda: gw.chat_marks() == {chat: "new"})
    gw.load_chat(chat)
    assert gw.chat_marks() == {}

    # A server has no end to wait for, and one that somebody looks at is no news.
    run_a_command(gw, ollama, tmp_path)
    assert gw.chat_marks() == {}
    gw.beside(chat, looking=True)
    gw.engine.background.stop(gw.engine.background.list()[-1].id, quiet=False)
    _until(lambda: gw.beside(chat, looking=True)["ended"])
    time.sleep(0.5)
    assert gw.chat_marks() == {}


def test_the_list_of_chats_has_no_gap_between_a_helper_and_its_news(
    gw, ollama, monkeypatch
) -> None:
    """The page asks until a chat says "helping" no more. Between that and "new" lay the seconds in
    which it is found out whether somebody looks, and it had stopped asking."""
    monkeypatch.setattr(gateway_module, "LOOKING", 0.6)
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    gw.new_chat()
    ollama.can_work.set()
    _until(lambda: not background.running() and not gw.engine.background.untold(chat))
    seen = []
    while not seen or (seen[-1] != "new" and len(seen) < 300):
        seen.append(gw.chat_marks().get(chat, ""))
        time.sleep(0.01)
    assert list(dict.fromkeys(seen)) == ["helping", "new"]


@SH
@pytest.mark.parametrize("bell", [True, False])
def test_the_page_of_another_chat_hears_that_a_command_has_ended(
    gw, ollama, tmp_path, monkeypatch, bell
) -> None:
    # It doesn't ask for the marks because of a server. What it does ask for says it, also when the
    # notifications are off.
    monkeypatch.setattr(gateway_module, "LOOKING", 0.2)
    gw.proactive_monitor.enabled = bell
    beat = run_a_command(gw, ollama, tmp_path)
    chat = gw.session["id"]
    gw.new_chat()
    assert (gw.chat_marks(), gw.notices()["chats"]) == ({}, [])
    beat.with_name("end").touch()
    _until(lambda: gw.notices()["chats"] == [chat])
    assert gw.chat_marks() == {chat: "new"}
    _until(lambda: len(rung()) == bell)
    gw.load_chat(chat)
    assert gw.notices()["chats"] == []


def test_a_chat_that_was_cleared_hears_nothing_of_what_it_had_started(gw, ollama) -> None:
    send_a_helper(gw, ollama)
    assert gw.handle_cmd("clear")["ok"]
    assert gw.engine.background.list() == []
    ollama.can_work.set()
    time.sleep(0.3)
    assert gw.current_chat()["messages"] == []


def test_a_chat_that_was_deleted_stays_deleted(gw, ollama) -> None:
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    sessions.delete(chat)  # in the terminal
    gw.new_chat()
    ollama.can_work.set()
    _until(lambda: gw.engine.background.list()[-1].status == "done")
    time.sleep(0.3)
    assert sessions.load(chat) is None and rung() == []


# ------------------------------------------------------- when its chat is there no more --


@SH
@pytest.mark.parametrize("how", ["delete_chat", "delete_all_chats", "erase_all_data"])
def test_what_runs_ends_with_its_chat(gw, ollama, tmp_path, how) -> None:
    # A server kept its port and a helper the model, with nothing on the page to stop either.
    beat = run_a_command(gw, ollama, tmp_path)
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    args = [chat] if how == "delete_chat" else []
    assert "error" not in getattr(gw, how)(*args)
    assert background.running() == [] and not beats(beat)
    _until(lambda: "/api/chat" in ollama.hung_up)
    assert background.jobs_of(chat) == [], "what it found is erased, too"
    assert sessions.load(chat) is None and rung() == []


def test_deleting_one_chat_leaves_the_work_of_another(gw, ollama) -> None:
    send_a_helper(gw, ollama)
    gw.new_chat()
    gw.engine.messages.append({"role": "user", "content": "Something else"})
    gw.delete_chat(gw.session["id"])
    assert len(background.running()) == 1


def test_a_reply_that_is_written_anew_ends_what_the_old_one_had_started(gw, ollama) -> None:
    # Two helpers did the same work beside each other, and each brought its answer.
    first = send_a_helper(gw, ollama)
    job = {"title": "Read it all", "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]
    gw.edit_and_resend(0, "Do it in the background", lambda *_: None)
    [left] = background.running()
    assert left.id != first


# ------------------------------------------------------- in a version not on show --


def titles(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m["_job"]["title"], m["_job"]["status"]) for m in messages if m.get("_job")]


def go_to(gw: Gateway, version: int) -> list[dict]:
    asked = next(m for m in gw.engine.messages if m.get("_id"))
    assert "error" not in gw.show_version(asked["_id"], version)
    return gw.engine.messages


def test_what_a_helper_found_goes_to_the_version_that_sent_it(gw, ollama, monkeypatch) -> None:
    """It stood in the version on show, where nobody had asked for it, and the model read it there."""
    monkeypatch.setattr(gateway_module, "LOOKING", 0.2)
    assert Turn(gw, "Hello").ends_within(5)
    ollama.can_work.clear()
    job = {"title": "Read it all", "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]
    gw.edit_and_resend(0, "Do it in the background", lambda *_: None)
    _until(lambda: len(ollama.worked()) == 1)
    go_to(gw, 0)
    chat = gw.session["id"]
    gw.beside(chat, looking=True)  # the person has the chat before them, and not that version

    ollama.can_answer.clear()
    ollama.tool_calls = [{"function": {"name": "list_dir", "arguments": {}}}]
    # It ends while a reply is written here. A message that reaches the model first has the helper
    # ask again after that reply, which waits for the helper in this test: on a slow Mac that was
    # the order now and then. So this model answers both at once, and the message is there first.
    monkeypatch.setattr(gw, "_go_first", lambda _spec: None)
    before = len(ollama.chats())
    turn = Turn(gw, "And now?")
    _until(lambda: len(ollama.chats()) > before)
    ollama.can_work.set()
    _until(lambda: not background.running())
    ollama.can_answer.set()
    assert turn.ends_within(5)
    _until(lambda: not gw.engine.background.untold(chat))
    assert titles(gw.engine.messages) == []
    assert "All done." not in str(ollama.chats()[-1]["messages"])

    # The bell says it, also to somebody who looks at the chat, and opens it where it stands.
    _until(lambda: bool(gw.notices()["items"]))
    gw.beside(chat, looking=True)
    [notice] = gw.notices()["items"]
    assert (notice["title"], notice["detail"]) == ("A helper finished: Read it all", "All done.")
    gw.new_chat()
    shown = gw.load_chat(notice["chat"], notice["job"])
    assert shown["messages"][-1]["content"] == "All done."
    assert titles(sessions.load(chat)["messages"]) == [("Read it all", "done")]
    # And the version it was called away from has all that was said there.
    assert [m["content"] for m in go_to(gw, 0) if m.get("_id")] == ["Hello", "And now?"]


def test_a_version_that_was_replaced_says_what_came_of_its_helpers(gw, ollama) -> None:
    # That they had been started was the last that was heard of them there.
    ollama.can_work.clear()
    names = ("First", "Second")
    ollama.tool_calls = [
        {
            "function": {
                "name": "agent_call_async",
                "arguments": {"title": name, "prompt": f"ERRAND: {name}"},
            }
        }
        for name in names
    ]
    assert Turn(gw, "Do both in the background").ends_within(5)
    _until(lambda: len(ollama.worked()) == 2)
    first = gw.engine.background.list()[0]

    ollama.can_answer.clear()
    again = threading.Thread(
        target=gw.edit_and_resend, args=(0, "Do both in the background", lambda *_: None)
    )
    again.start()
    _until(lambda: len(ollama.chats()) == 3)
    gw.engine.background._finish(first.id, "done", "OK: the helper's answer:\nIt is fine.")
    ollama.can_answer.set()
    again.join(5)
    assert titles(gw.engine.messages) == [] and background.running() == []
    assert "It is fine." not in str(ollama.chats()[-1]["messages"])
    before = go_to(gw, 0)
    assert titles(before) == [("First", "done"), ("Second", "cancelled")]
    assert "It is fine." in before[-2]["content"]


def test_the_next_start_says_it_in_the_version_that_sent_the_helper(
    gw, ollama, monkeypatch
) -> None:
    assert Turn(gw, "Hello").ends_within(5)
    ollama.can_work.clear()
    job = {"title": "Read it all", "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]
    gw.edit_and_resend(0, "Do it in the background", lambda *_: None)
    go_to(gw, 0)
    next_start(monkeypatch)
    [chat] = sessions.list_all()
    assert titles(sessions.load(chat["id"])["messages"]) == []
    [notice] = proactive.board()["items"]
    assert (notice["chat"], bool(notice["job"])) == (chat["id"], True)
    gw.delete_chat(chat["id"])
    assert proactive.board()["items"] == []


def test_a_message_that_is_deleted_takes_the_work_of_all_its_versions_with_it(gw, ollama) -> None:
    assert Turn(gw, "Hello").ends_within(5)
    ollama.can_work.clear()
    job = {"title": "Read it all", "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]
    gw.edit_and_resend(0, "Do it in the background", lambda *_: None)
    go_to(gw, 0)
    assert len(background.running()) == 1
    gw.delete_message(0)
    assert background.running() == []


# --------------------------------------------------------- when Cagentic was closed --


def next_start(monkeypatch) -> None:
    """What the next start does, in a process of its own: the one that wrote it down is gone."""
    monkeypatch.setattr(background, "_lives", lambda _sign: False)
    background.catch_up()


def test_a_quit_says_what_it_would_end(gw, ollama, tmp_path) -> None:
    assert gw.background_warning() == "" and not gw.is_busy()
    send_a_helper(gw, ollama)
    assert gw.background_warning() == (
        "A helper is still at work: Read it all. If you quit now, it stops."
    )
    assert gw.is_busy(), "an update restarted the app in the middle of it"
    assert gw.works_alone(), "the computer went to sleep in the middle of it"
    gw.engine.background.submit_dream("look", lambda _: time.sleep(9) or "", title="Look twice")
    assert gw.background_warning() == (
        "2 helpers are still at work: Read it all, Look twice. If you quit now, they stop."
    )


def test_a_command_is_no_reason_to_stay_awake(gw) -> None:
    gw.engine.background.submit_bash("sleep 9", gw.agent.state.workspace)
    assert gw.background_warning() == (
        "A command is still running: sleep 9. If you quit now, it stops."
    )
    assert gw.is_busy() and not gw.works_alone()


def test_the_next_start_ends_a_server_that_was_left_behind(tmp_path, monkeypatch) -> None:
    """After a crash it ran on and kept its port, while its chat said that it had ended."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    chat = sessions.make("a model") | {"messages": [{"role": "user", "content": "Start it"}]}
    sessions.save(chat)
    server = (
        "import time\nwhile True: open('beat', 'w').write(str(time.time_ns())); time.sleep(.05)"
    )
    (tmp_path / "server.py").write_text(server)
    app = f"""
import os, sys, time
from pathlib import Path
from cagentic.background import BackgroundExecutor
work, here = BackgroundExecutor(), Path({str(tmp_path)!r})
work.submit_bash(f'"{{sys.executable}}" server.py', here, sandbox=False, chat={chat["id"]!r})
while not (here / "beat").exists(): time.sleep(0.05)
time.sleep(0.5)
os._exit(9)  # as when it is killed: nothing of it gets to tidy up
"""
    subprocess.run([sys.executable, "-c", app], timeout=60, check=False)
    beat = tmp_path / "beat"
    assert beats(beat), "or there is nothing to end"
    background.catch_up()
    assert not beats(beat)
    ended = sessions.load(chat["id"])["messages"][-1]["content"]
    assert ended.endswith("was still at work when Cagentic was closed, and ended with it.")


def test_a_program_that_only_has_the_number_of_an_old_one_is_left_alone(tmp_path) -> None:
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], **processes.own_group()
    )
    try:
        assert processes.born(other.pid) == processes.born(other.pid) != ""
        processes.end_left_behind(other.pid, "Mon Jan 1 00:00:00 2024")
        processes.end_left_behind(other.pid, "")
        assert other.poll() is None
    finally:
        processes.kill_tree(other)
    assert processes.born(other.pid) == ""


@pytest.mark.parametrize("quit_first", [True, False], ids=["quit", "power cut"])
def test_the_next_start_says_what_was_cut_off(gw, ollama, monkeypatch, quit_first) -> None:
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    if quit_first:
        background.close_all()
    next_start(monkeypatch)
    ended = sessions.load(chat)["messages"][-1]
    assert "was still at work when Cagentic was closed" in ended["content"]
    [shown] = gw.render_messages([ended])
    step = shown["tool_details"][0]
    assert (step["step"], step["outcome"]) == (
        "A helper didn\u2019t finish",
        "Cagentic was closed",
    )
    # A quit asks first. After a power cut nobody knows.
    assert [n["title"] for n in rung()] == (
        [] if quit_first else ["A helper didn\u2019t finish: Read it all"]
    )
    background.catch_up()
    assert sessions.load(chat)["messages"][-2].get("_job") is None  # said once


def test_a_result_that_came_while_the_app_was_closing_is_kept(gw, ollama, monkeypatch) -> None:
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    gw.end_replies(0.1)  # nothing is written into a chat from here on
    ollama.can_work.set()
    _until(lambda: gw.engine.background.list()[-1].status == "done")
    background.close_all()
    next_start(monkeypatch)
    ended = sessions.load(chat)["messages"][-1]
    assert ended["content"].endswith("All done.") and ended["_job"]["status"] == "done"
    assert [n["title"] for n in rung()] == ["A helper finished: Read it all"]


def test_what_a_chat_has_been_told_is_not_told_again(gw, ollama, monkeypatch) -> None:
    send_a_helper(gw, ollama)
    chat = gw.session["id"]
    ollama.can_work.set()
    _until(lambda: gw.beside(chat, looking=True)["ended"])
    before = len(sessions.load(chat)["messages"])
    next_start(monkeypatch)
    assert len(sessions.load(chat)["messages"]) == before


def test_it_waits_for_the_reply_that_is_being_written(gw, ollama) -> None:
    # Between the calls of a reply's tools and their results nothing else may stand: OpenAI and
    # Anthropic refuse such a chat from then on.
    send_a_helper(gw, ollama)
    said = len(gw.engine.messages)
    chat = gw._claim(gw._open)
    assert chat is not None
    try:
        chat.emit = lambda *_: None
        ollama.can_work.set()
        _until(lambda: gw.engine.background.list()[-1].status == "done")
        time.sleep(0.3)
        assert len(gw.engine.messages) == said
        assert gw._claim(chat) is None  # it is a reply that holds this
        chat.emit = None
    finally:
        chat.lock.release()
    _until(lambda: len(gw.engine.messages) == said + 1)


# ------------------------------------------------------------------------ Stop --


def test_stopping_a_helper_ends_what_it_asks_its_model(gw, ollama) -> None:
    # Only its report was dropped. The model worked on for nobody, and a message had to wait.
    job = send_a_helper(gw, ollama)
    assert gw.engine.background.stop(job).status == "cancelled"
    _until(lambda: ollama.hung_up == ["/api/chat"])
    assert gw.engine.background.drain_notifications(gw.session["id"]) == []
    time.sleep(0.2)
    assert len(ollama.worked()) == 1


@pytest.mark.parametrize("status, title, result, words", [
    ("done", "npm run build", "PASS (exit code 0)\n(no output)", ("Ran in the background", "")),
    (
        "failed",
        "npm test",
        "FAIL (exit code 1)\n--- stdout ---\n2 failed",
        ("Ran in the background", "Ended with an error (code 1)"),
    ),
    (
        "cancelled",
        "npm run dev",
        "ERROR: stopped\n--- stdout so far ---\nup on 3000",
        ("Ran in the background", "You stopped it"),
    ),
])  # fmt: skip
def test_a_command_that_ended_says_how(status, title, result, words) -> None:
    note = {"id": "b1", "kind": "bash", "label": title, "status": status, "result": result}
    step = reported(message(note))
    assert (step["step"], step["outcome"]) == words
    assert step["ok"] is (status == "done")
    assert step["body"]["command"] == title


# -------------------------------------------------------------------- in the terminal --


class Typed:
    """The prompt, with somebody who types these lines. A call among them happens while it is open."""

    status_note = None

    def __init__(self, *lines: str | Callable[[], object]) -> None:
        self.lines = list(lines)

    def ask(self, _prefix: str, default: str = "") -> str:
        while callable(line := self.lines.pop(0)):
            line()
        return line


@pytest.fixture
def terminal(ollama, tmp_path, monkeypatch) -> Iterator[Agent]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "root").mkdir()
    config = {"host": ollama.url, "ollama": {"num_ctx": 32768}}
    client = OllamaClient(ollama.url, num_ctx=32768)
    agent = Agent(client, "big", tmp_path / "root", config=config)
    agent.engine.learning = False
    agent.state.permissions["agent_call_async"] = "always"
    agent.state.update(yolo=False)
    yield agent
    background.end_quietly(lambda _job: True)
    terminal_models.close()


def typed(agent: Agent, monkeypatch, *lines: str | Callable[[], object]) -> None:
    monkeypatch.setattr(cli, "Prompt", lambda: Typed(*lines, "/quit"))
    assert cli.repl(agent, agent.engine.config) == 0


def one_helper(ollama: FakeOllama) -> None:
    """What the next reply does: it sends a helper off, which is at work until `can_work`."""
    ollama.can_work.clear()
    job = {"title": "Read it all", "prompt": "ERRAND: read it all"}
    ollama.tool_calls = [{"function": {"name": "agent_call_async", "arguments": job}}]


def its_end(ollama: FakeOllama) -> None:
    ollama.can_work.set()
    _until(lambda: not background.running())


def test_the_terminal_says_it_as_soon_as_it_is_done(terminal, ollama, monkeypatch, capsys) -> None:
    # "Tell me when it's done" was answered with the next message, whenever that came.
    one_helper(ollama)
    typed(terminal, monkeypatch, "In the background", lambda: its_end(ollama), "")
    said = capsys.readouterr().out
    assert "✓ A helper finished  Read it all\n  ● All done.\n" in said
    [chat] = sessions.list_all()
    told = [m for m in sessions.load(chat["id"])["messages"] if m.get("_job")]
    assert len(told) == 1 and "The user sees it too." in told[0]["content"]


def test_what_ended_is_printed_above_the_open_prompt() -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    assert above_the_prompt(lambda: None) is False  # nothing is open
    where: list[threading.Thread] = []
    with create_pipe_input() as keys:
        session: PromptSession = PromptSession(input=keys, output=DummyOutput())

        def ends() -> None:
            keys.send_text("half a sen")
            _until(lambda: session.default_buffer.text == "half a sen")
            above_the_prompt(lambda: where.append(threading.current_thread()))
            _until(lambda: bool(where))
            keys.send_text("tence\r")

        threading.Thread(target=ends, daemon=True).start()
        assert session.prompt("> ") == "half a sentence"
    assert where == [threading.main_thread()]


def test_a_helper_of_another_chat_says_where_its_answer_is(
    terminal, ollama, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(terminal_background, "above_the_prompt", lambda show: show() or True)
    one_helper(ollama)

    said: list[str] = []

    def told() -> bool:
        said.append(capsys.readouterr().out)
        return "/resume" in "".join(said)

    typed(
        terminal,
        monkeypatch,
        "In the background",
        "/new",
        lambda: its_end(ollama),
        lambda: _until(told),
    )
    [chat] = sessions.list_all()
    assert "A helper finished: Read it all" in "".join(said)
    assert f"/resume {chat['id']}" in "".join(said)
    assert sessions.load(chat["id"])["messages"][-1]["_job"]["title"] == "Read it all"
    assert not [m for m in terminal.messages if m.get("_job")]


def test_a_message_in_the_terminal_goes_before_a_helper(terminal, ollama, monkeypatch) -> None:
    """One local model answers one request after the other: the person waited for the helper's."""
    one_helper(ollama)

    def ask() -> None:
        _until(lambda: len(ollama.worked()) == 1)

    typed(
        terminal,
        monkeypatch,
        "In the background",
        ask,
        "Meanwhile",
        lambda: _until(lambda: len(ollama.worked()) == 2),  # it is asked again after that
        lambda: its_end(ollama),
        "",
    )
    assert ollama.hung_up == ["/api/chat"]
    assert "All done." in str(terminal.messages[-1]["content"])


def test_quitting_the_terminal_asks_about_what_it_ends(terminal, ollama, monkeypatch) -> None:
    one_helper(ollama)
    asked: list[str] = []

    def no_then_yes(question: str) -> bool:
        asked.append(question)
        return len(asked) > 1

    monkeypatch.setattr(cli, "_agreed", no_then_yes)
    typed(terminal, monkeypatch, "In the background", "/exit", "quit")
    assert (
        asked
        == ["A helper is still at work: Read it all. If you quit now, it stops. Quit anyway?"] * 2
    )


def test_the_terminal_says_what_is_at_work_and_ends_it(
    terminal, ollama, monkeypatch, tmp_path, capsys
) -> None:
    """Only the model could end it there, and nothing said what it was at."""
    one_helper(ollama)
    listed: list[str] = []

    def and_a_server() -> None:
        jobs = terminal.engine.background
        job = jobs.status(jobs.submit_bash("echo ready; sleep 60", tmp_path, sandbox=False))
        _until(lambda: job.command is not None and "ready" in "".join(job.command.output()))

    def the_helper_ends() -> None:
        listed.append(capsys.readouterr().out)
        ollama.can_work.set()
        _until(lambda: len(background.running()) == 1)

    typed(
        terminal,
        monkeypatch,
        "In the background",
        and_a_server,
        "/background",
        the_helper_ends,
        "/background stop 1",
        "/background stop 3",
        "/background stop 2",
        "/background",
    )
    assert "In the background\n  1 Read it all\n    helper \u00b7 " in listed[0]
    assert "  2 echo ready; sleep 60\n    command \u00b7 " in listed[0]
    assert " \u00b7 ready\n" in listed[0]
    said = capsys.readouterr().out
    assert "Read it all: it has ended already" in said and "there is no number 3" in said
    assert background.running() == [] and "nothing is at work in the background" in said


def test_the_person_ends_a_helper_in_the_terminal(terminal, ollama, monkeypatch, capsys) -> None:
    one_helper(ollama)
    typed(terminal, monkeypatch, "In the background", "/background stop")
    row = "  \u00d7 A helper didn\u2019t finish  Read it all  You stopped it\n"
    assert capsys.readouterr().out.count(row) == 1
    assert [m["_job"]["status"] for m in terminal.messages if m.get("_job")] == ["cancelled"]


def test_a_chat_opened_again_in_the_terminal_has_the_whole_answer(tmp_path, capsys) -> None:
    # The row had the first words of it, "The file has three lines: one, two, three. Nothing i\u2026".
    found = (
        "OK: the helper's answer:\nThe second report is out of date.\n\nIt names the old prices."
    )
    broke = "ERROR: the helper ended without an answer: The model is damaged. Download it again."
    ended = [
        message(
            {"id": f"d{n}", "kind": "dream", "label": "Look", "status": status, "result": result},
            apart=True,
        )
        for n, (status, result) in enumerate([("done", found), ("failed", broke)])
    ]
    for one in ended:
        show_ended(one)
    live = capsys.readouterr().out
    assert "\u2713 A helper finished  Look\n  \u25cf The second report is out of date.\n" in live
    assert "It names the old prices." in live
    assert live.count("The model is damaged.") == 1 and "Download it again." in live
    asked = {"role": "user", "content": "In the background", "_id": "a"}
    cli._replay_conversation([asked, {"role": "assistant", "content": "It is on it."}, *ended])
    assert live in capsys.readouterr().out


@pytest.mark.parametrize("command", ["/unload", "/load small"])
def test_who_frees_the_memory_in_the_terminal_ends_what_needs_it(
    terminal, ollama, monkeypatch, capsys, command
) -> None:
    one_helper(ollama)
    begun: list[float] = []

    def at_work() -> None:
        _until(lambda: len(ollama.worked()) == 1)
        begun.append(time.monotonic())

    typed(terminal, monkeypatch, "In the background", at_work, command)
    assert time.monotonic() - begun[0] < 5  # not after everything the helper had to do
    assert "Its model was unloaded" in (said := capsys.readouterr().out) or (
        "Another model was loaded meanwhile." in said
    )


@pytest.mark.parametrize("where", ["app", "terminal"])
def test_unload_right_away_waits_for_a_helper(request, ollama, monkeypatch, where) -> None:
    """The chat's reply was over, so the model was on its way out, and the helper took that for
    gone: "Its model was needed for something else"."""
    look = {"function": {"name": "list_dir", "arguments": {}}}
    ollama.work_calls = [[look]]
    if where == "app":
        gw = request.getfixturevalue("gw")
        gw.config["ollama"]["keep_alive"] = gw.engine.client.keep_alive = "0"
        send_a_helper(gw, ollama)
        rows, jobs = gw.model_memory.status, gw.engine.background
    else:
        agent = request.getfixturevalue("terminal")
        agent.engine.config["ollama"]["keep_alive"] = agent.client.keep_alive = "0"
        rows, jobs = (
            terminal_models.engines(agent.engine.config).memory.status,
            (agent.engine.background),
        )

    def goes_on() -> None:
        # In memory for as long as the helper needs it, and as good as gone after that.
        _until(lambda: [(r["state"], r["expires_in"]) for r in rows()["models"]] == [("loaded", 1)])
        ollama.can_work.set()  # the first step; the second one waits again
        _until(lambda: len(ollama.worked()) == 2)
        its_end(ollama)

    if where == "app":
        goes_on()
    else:
        one_helper(ollama)
        typed(agent, monkeypatch, "In the background", goes_on, "")
    [job] = jobs.list()
    assert (job.status, "All done." in job.result) == ("done", True)
    _until(lambda: not ollama.loaded)  # and then it goes


@pytest.mark.parametrize("command", ["/clear", "/retry", "/rewind 1", "/delete"])
def test_what_runs_ends_with_what_asked_for_it(terminal, ollama, monkeypatch, command) -> None:
    monkeypatch.setattr(cli, "_agreed", lambda _question: True)
    one_helper(ollama)
    lines = [command]
    if command == "/delete":
        monkeypatch.setattr(sessions, "delete", lambda _id: True)
        lines = ["/new", "/sessions", "/delete 1"]
    typed(terminal, monkeypatch, "In the background", *lines)
    assert background.running() == []


def test_a_chat_left_in_the_terminal_gets_it_where_it_was_asked_for(
    terminal, ollama, monkeypatch
) -> None:
    """Its reply was written anew in the app meanwhile, and nobody had asked for it there."""
    monkeypatch.setattr(terminal_background, "above_the_prompt", lambda show: show() or True)

    def stored() -> dict:
        return sessions.load(sessions.list_all()[0]["id"])

    def written_anew() -> None:
        chat = stored()
        anew = [{**chat["messages"][0], "_id": "2"}, {"role": "assistant", "content": "No."}]
        chat["messages"] = versions.keep(chat["messages"], anew, 0)
        sessions.save(chat)
        its_end(ollama)
        _until(lambda: "All done." in str(stored()["messages"]))

    one_helper(ollama)
    typed(terminal, monkeypatch, "In the background", "/new", written_anew)
    messages = stored()["messages"]
    [left] = messages[0]["_versions"]["others"]
    assert (titles(messages), titles(left)) == ([], [("Read it all", "done")])


def test_a_retry_that_gets_no_reply_ends_nothing(terminal, ollama, monkeypatch, capsys) -> None:
    """The reply that had sent the helper off stays, so what it finds out is still wanted."""
    one_helper(ollama)
    at_work = []

    def is_gone() -> None:
        # Only for the retry. The helper gives way to it and asks again afterwards, and one that
        # finds no model then has a reason of its own to end.
        ollama.gone_for = lambda body: "messages" in body and not _for_an_errand(body)

    def is_back() -> None:
        at_work.extend(background.running())
        its_end(ollama)

    lines = ("In the background", is_gone, "/retry", is_back, "")
    typed(terminal, monkeypatch, *lines)
    out = capsys.readouterr().out
    assert len(at_work) == 1 and "the earlier one stays" in out
    assert "✓ A helper finished  Read it all" in out


@pytest.mark.parametrize("tool", ["agent_call_async", "bash_async"])
def test_where_cagentic_ends_with_its_answer_nothing_goes_on(
    ollama, tmp_path, tool, capsys
) -> None:
    """`cagentic -p` said that it would tell when it was done, and ended."""
    job = {"title": "Look", "prompt": "ERRAND: look", "command": "echo hi"}
    ollama.tool_calls = [{"function": {"name": tool, "arguments": job}}]
    options = {"prompt": "In the background", "host": ollama.url, "model": "big", "yolo": True}
    assert cli._run_runtime(cli.RuntimeOptions(mode="chat", cwd=tmp_path, **options)) == 0
    assert background.running() == [] and ollama.worked() == []
    [answer] = [m for m in ollama.chats()[-1]["messages"] if m["role"] == "tool"]
    assert "nothing can go on in the background here" in answer["content"]
    assert "Error" not in capsys.readouterr().out
