"""What a chat hears of the work it has running in the background.

"Do it in the background and tell me when it's done." Until Dec 2026 the answer waited, out of
sight, for the next message; it was cut after 2,000 characters, an error counted as done, and all
the page showed of it was "background d39f00d3b done - injected".
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterator

import pytest
from test_before_the_first_word import FakeOllama, Turn, _until

from cagentic import background, proactive, sessions
from cagentic import gateway as gateway_module
from cagentic.agent import Agent, _RenderState, render_event
from cagentic.background import BackgroundExecutor, message
from cagentic.engine import Message, QueryEngine
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient, OllamaError
from cagentic.state import AppState
from cagentic.steps import reported
from cagentic.tools import ToolContext, dispatch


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


def run_a_command(gw: Gateway, ollama: FakeOllama, folder: Path) -> str:
    """A chat in which the model has started a server, and the file that says it still runs."""
    gw.engine.state.permissions["bash_async"] = "always"
    beat = folder / "root" / "beat"
    command = "while true; do date +%N > beat; sleep 0.05; done"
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
    assert (
        started.split() == "✓ Started a helper Check the notes It goes on in the background".split()
    )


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
    assert str(ollama.chats()[-1]["messages"]).count("The helper for") == 1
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


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for a server is a sh loop")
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
