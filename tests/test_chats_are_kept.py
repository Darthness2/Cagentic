"""A chat is never lost, doubled or mixed with another one.

The app, the terminal, a second window and a phone can all have one chat open, each with its own
copy in memory. They used to write those copies over each other whole: a reply from the terminal
was gone as soon as the app refreshed its list, and a deleted chat came back.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cagentic import cli, processes, projects, sessions, storage
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.engine import CLOSED, CLOSED_AT_ONCE
from cagentic.gateway import Gateway
from cagentic.services.compact import SUMMARY_MARKER, view
from cagentic.tasks import TaskGraph


class ScriptedClient:
    """Answers "re: <question>", and names chats "Named: <first words>"."""

    def __init__(self) -> None:
        self.asked: list[list[dict]] = []

    def chat(self, _model, messages, **_kwargs):
        return {"content": "Named: " + str(messages[-1]["content"]).rsplit("user: ", 1)[-1][:20]}

    def chat_stream(self, *_args, **_kwargs):
        yield ""

    def chat_stream_assembled(self, model, messages, *_args, **_kwargs):
        self.asked.append([dict(m) for m in messages])
        text = "re: " + str(messages[-1]["content"])
        yield "delta", text
        yield "done", {"message": {"role": "assistant", "content": text}}

    def list_models(self):
        return ["test-model"]


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    return tmp_path


def make_gateway(home: Path, client=None) -> Gateway:
    client = client or ScriptedClient()
    agent = Agent(client, "test-model", home, stream=True)
    gw = Gateway(agent, {"model": "test-model"}, port=18991)
    # Every other chat gets its own engine; none of them may look for a real Ollama.
    gw._model_for_chat = lambda _spec: "test-model"  # type: ignore[method-assign]
    return gw


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: ScriptedClient())


def say(gw: Gateway, text: str, chat_id: str | None = None) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    if chat_id is None or chat_id == gw.session["id"]:
        gw.run_turn(text, lambda kind, data: events.append((kind, data)))
    else:
        gw.run_session_turn(chat_id, text, lambda kind, data: events.append((kind, data)))
    return events


def said(chat_id: str) -> list[str]:
    session = sessions.load(chat_id)
    return [m["content"] for m in session["messages"]] if session else []


def seed(*texts: str, title: str = "Seeded", updated_at: float = 1000.0) -> str:
    session = sessions.make("test-model", title=title)
    roles = ("user", "assistant")
    session["messages"] = [{"role": roles[i % 2], "content": t} for i, t in enumerate(texts)]
    session["updated_at"] = updated_at
    sessions.save(session, touch=False)
    return session["id"]


def terminal_says(chat_id: str, question: str) -> None:
    """What another process does: it has its own copy and saves that."""
    copy = sessions.load(chat_id)
    copy["messages"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"terminal: {question}"},
    ]
    sessions.save(copy)


# -- the same chat in two places -----------------------------------------------------


def test_what_the_terminal_adds_to_the_open_chat_stays(home):
    client = ScriptedClient()
    gw = make_gateway(home, client)
    say(gw, "one")
    chat_id = gw.session["id"]

    terminal_says(chat_id, "two")
    gw.list_chats()

    want = ["one", "re: one", "two", "terminal: two"]
    assert said(chat_id) == want
    assert [m["content"] for m in gw.current_chat()["messages"]] == want

    terminal_says(chat_id, "three")
    say(gw, "four")
    assert said(chat_id) == [*want, "three", "terminal: three", "four", "re: four"]
    assert "terminal: three" in [m["content"] for m in client.asked[-1]]


def test_a_chat_deleted_in_the_terminal_stays_deleted(home):
    gw = make_gateway(home)
    say(gw, "one")
    chat_id = gw.session["id"]

    sessions.delete(chat_id)

    assert gw.list_chats() == []
    assert sessions.load(chat_id) is None


def test_a_phone_and_the_window_take_turns_in_one_chat(home):
    gw = make_gateway(home)
    shared, other = seed("start", "ok"), seed("elsewhere", "ok")

    gw.load_chat(other)
    say(gw, "from the phone", shared)
    gw.load_chat(shared)
    say(gw, "from the window")
    gw.rename_chat(shared, "My name for it")
    gw.load_chat(other)
    say(gw, "phone again", shared)

    assert [t for t in said(shared) if not t.startswith("re: ")] == [
        "start",
        "ok",
        "from the phone",
        "from the window",
        "phone again",
    ]
    assert sessions.load(shared)["title"] == "My name for it"


def test_two_turns_at_once_are_both_kept_in_a_sensible_order(home):
    chat_id = seed("one", "1")
    app, terminal = sessions.load(chat_id), sessions.load(chat_id)

    # The app stores the question first and its answer when that is done.
    app["messages"].append({"role": "user", "content": "app asks"})
    sessions.save(app)
    terminal["messages"] += [
        {"role": "user", "content": "terminal asks"},
        {"role": "assistant", "content": "terminal answer"},
    ]
    sessions.save(terminal)
    app["messages"] = [*app["messages"], {"role": "assistant", "content": "app answer"}]
    sessions.save(app)

    assert said(chat_id) == [
        "one",
        "1",
        "app asks",
        "app answer",
        "terminal asks",
        "terminal answer",
    ]


def test_a_question_stored_twice_is_in_the_chat_once(home):
    """The question is stored when it is sent and again with its reply. Two copies of the chat
    that both hold it (a second window opened while the reply was written) agree on it."""
    chat_id = seed()
    app, window = sessions.load(chat_id), sessions.load(chat_id)
    question = {"role": "user", "content": "one"}

    window["messages"] = [question]
    sessions.save(window)
    app["messages"] = [question, {"role": "assistant", "content": "1"}]
    sessions.save(app)
    window["messages"] = [question, {"role": "user", "content": "two"}]
    sessions.save(window)

    assert said(chat_id) == ["one", "1", "two"]
    assert len(sessions.list_all()) == 1


def test_a_rewritten_chat_and_a_continued_one_are_both_kept(home):
    chat_id = seed("one", "1", "two", "2")
    edited, continued = sessions.load(chat_id), sessions.load(chat_id)

    edited["messages"] = [{"role": "user", "content": "one, differently"}]
    sessions.save(edited)
    continued["messages"] = [*continued["messages"], {"role": "user", "content": "three"}]
    sessions.save(continued)

    chats = {tuple(said(c["id"])) for c in sessions.list_all()}
    assert chats == {("one", "1", "two", "2", "three"), ("one, differently",)}


def test_the_terminal_goes_on_from_what_was_said_in_the_app(home, monkeypatch):
    shown: list[str] = []
    monkeypatch.setattr(cli.ui, "meta", shown.append)
    agent = Agent(ScriptedClient(), "test-model", home, stream=False)
    chat_id = seed("one", "1")
    session = sessions.load(chat_id)
    agent.load_messages(session["messages"])

    terminal_says(chat_id, "written in the app")  # here the other process is the app
    cli._catch_up(session, agent)

    assert [m["content"] for m in agent.messages if m["role"] != "system"] == said(chat_id)
    assert shown and "app" in shown[0]

    agent.messages.append({"role": "user", "content": "and on"})
    terminal_says(chat_id, "at the same moment")
    cli._autosave(session, agent)
    assert said(chat_id)[-3:] == ["at the same moment", "terminal: at the same moment", "and on"]
    assert [m["content"] for m in agent.messages if m["role"] != "system"] == said(chat_id)


def test_refreshing_the_list_during_a_switch_does_not_mix_two_chats(home):
    gw = make_gateway(home)
    first, second = seed("first chat", "1"), seed("second chat", "2")
    gw.load_chat(first)
    say(gw, "more in the first")
    load_messages = gw.engine.load_messages

    def slow_load(messages):
        # The record is the new chat's by now and the engine still has the old messages.
        refresh = threading.Thread(target=gw._save_current)
        refresh.start()
        refresh.join(0.3)
        load_messages(messages)

    gw.engine.load_messages = slow_load
    gw.load_chat(second)

    assert said(second) == ["second chat", "2"]
    assert said(first)[:2] == ["first chat", "1"]
    assert len(gw.list_chats()) == 2


# -- from the moment it is sent ------------------------------------------------------


class SlowTitleClient(ScriptedClient):
    """The title call takes until `go` is set, the way it does while a model loads."""

    def __init__(self) -> None:
        super().__init__()
        self.asked_for_title, self.go = threading.Event(), threading.Event()

    def chat(self, _model, messages, **_kwargs):
        self.asked_for_title.set()
        assert self.go.wait(5)
        return super().chat(_model, messages)


def test_leaving_a_new_chat_before_it_has_a_title_keeps_the_message(home):
    client = SlowTitleClient()
    gw = make_gateway(home, client)
    chat_id = gw.session["id"]
    turn = threading.Thread(target=say, args=(gw, "What is a monad, in plain words?"))
    turn.start()
    assert client.asked_for_title.wait(5)

    # Already there while the model is still thinking of a title.
    assert [c["title"] for c in gw.list_chats()] == ["What is a monad, in plain words?"]
    assert said(chat_id) == ["What is a monad, in plain words?"]
    assert [m["content"] for m in gw.current_chat()["messages"]] == said(chat_id)

    gw.new_chat()
    client.go.set()
    turn.join(5)
    question, reply = gw.load_chat(chat_id)["messages"]
    assert question["content"] == "What is a monad, in plain words?"
    assert reply["content"] == "re: What is a monad, in plain words?" and "ending" not in reply

    say(gw, "And in one word?")
    kept = "\n".join(said(chat_id))
    assert "What is a monad" in kept and "And in one word?" in kept and "re: " in kept


def test_a_chat_named_before_its_first_message_is_listed_with_that_message(home):
    gw = make_gateway(home)
    gw.handle_cmd("/new", "My title")
    events = say(gw, "hi")
    # The page adds a chat to its list when it hears of its name, which used to need a title call.
    before_the_reply = events[: [kind for kind, _data in events].index("delta")]
    assert [d["title"] for kind, d in before_the_reply if kind == "chat_titled"] == ["My title"]
    assert [c["title"] for c in gw.list_chats()] == ["My title"]


@pytest.mark.parametrize("where", ["here", "in the terminal"])
@pytest.mark.parametrize("which", ["the open chat", "another chat"])
def test_a_name_given_while_the_title_is_written_stays(home, where, which):
    client = SlowTitleClient()
    gw = make_gateway(home, client)
    if which == "another chat":
        gw._model_for_chat = lambda _spec: "test-model"
        chat_id = seed(title="untitled")
        gateway_module._build_client = lambda _cfg, _provider: client
    else:
        chat_id = gw.session["id"]
    turn = threading.Thread(target=say, args=(gw, "the first words of a chat", chat_id))
    turn.start()
    assert client.asked_for_title.wait(5)

    if where == "here":
        gw.rename_chat(chat_id, "My name for it")
    else:
        copy = sessions.load(chat_id)
        copy["title"] = "My name for it"
        sessions.save(copy, touch=False)
    client.go.set()
    turn.join(5)

    assert {c["id"]: c["title"] for c in gw.list_chats()}[chat_id] == "My name for it"
    assert said(chat_id) == ["the first words of a chat", "re: the first words of a chat"]


def test_a_reply_that_ends_while_its_chat_is_being_named_is_stored(home, monkeypatch):
    # A name is saved by a thread of its own. What the reply added while that was writing to the
    # disk counted as stored: after a restart the chat ended with the question.
    client = ScriptedClient()
    gw = make_gateway(home, client)
    chat_id, asked, go = gw.session["id"], threading.Event(), threading.Event()
    answer, note = client.chat_stream_assembled, sessions.note

    def wait_first(*args, **kwargs):
        asked.set()
        assert go.wait(5)
        yield from answer(*args, **kwargs)

    def the_reply_ends_meanwhile(session, **fields):
        note(session, **fields)
        go.set()
        deadline = time.monotonic() + 5
        while gw.engine.messages[-1]["role"] != "assistant" and time.monotonic() < deadline:
            time.sleep(0.01)

    monkeypatch.setattr(client, "chat_stream_assembled", wait_first)
    turn = threading.Thread(target=say, args=(gw, "what is a monad?"))
    turn.start()
    assert asked.wait(5)
    monkeypatch.setattr(sessions, "note", the_reply_ends_meanwhile)
    gw.rename_chat(chat_id, "My name for it")
    turn.join(5)

    assert said(chat_id) == ["what is a monad?", "re: what is a monad?"]
    assert sessions.load(chat_id)["title"] == "My name for it"


def test_a_long_turn_is_stored_step_by_step(home):
    """Closed or killed in the middle of a long job, the app had kept nothing of it."""

    class TwoSteps(ScriptedClient):
        stored: list[list[str]] = []

        def chat_stream_assembled(self, model, messages, *_args, **_kwargs):
            self.stored.append([m["role"] for m in sessions.load(chat_id)["messages"]])
            if messages[-1]["role"] != "tool":
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                yield "delta", "Looking."
                answer = {"role": "assistant", "content": "Looking.", "tool_calls": [call]}
                yield "done", {"message": answer}
            else:
                yield from super().chat_stream_assembled(model, messages)

    client = TwoSteps()
    gw = make_gateway(home, client)
    chat_id = gw.session["id"]
    say(gw, "hello")
    client.stored.clear()
    say(gw, "look around")

    before = ["user", "assistant", "tool", "assistant"]
    assert client.stored == [[*before, "user"], [*before, "user", "assistant", "tool"]]


@pytest.mark.parametrize("steps", [0, 1])
def test_a_reply_that_ended_with_the_app_says_so(home, monkeypatch, steps):
    """After a crash, or with the power gone, the question stood there without a word below it, or a
    job that looked done after its first step."""
    left: list[str] = []  # what is on the disk while the model is asked

    class Looks(ScriptedClient):
        def chat_stream_assembled(self, model, messages, *_args, **_kwargs):
            left.append(storage.text("sessions", chat_id) or "")
            answer = {"role": "assistant", "content": "Looking."}
            if len(left) <= steps:
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                answer["tool_calls"] = [call]
            yield "done", {"message": answer}

    gone = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE, text=True)
    with monkeypatch.context() as there:
        there.setattr(sessions, "_this_program", lambda: [gone.pid, processes.born(gone.pid)])
        gw = make_gateway(home, Looks())
        chat_id = gw.session["id"]
        say(gw, "look around")
    assert "answering" not in sessions.load(chat_id)
    storage.edit("sessions", chat_id, lambda _now: [(chat_id, left[-1], 1.0)])

    def ending(gw: Gateway) -> dict:
        return gw.load_chat(chat_id)["messages"][-1].get("ending", {})

    # Another program is still at it, the terminal for instance.
    assert not ending(make_gateway(home))

    gone.communicate("\n")
    gw = make_gateway(home)
    # What has begun can go on, with "Continue". Without a word of it, it is asked again.
    assert ending(gw) == (CLOSED if steps else CLOSED_AT_ONCE)
    say(gw, "go on", chat_id)
    roles = [m["role"] for m in sessions.load(chat_id)["messages"]]
    step = ["assistant", "tool"] * steps
    assert roles == ["user", *step, "assistant", "user", "assistant"]

    storage.edit("sessions", chat_id, lambda _now: [(chat_id, left[-1], 1.0)])
    agent, resumed = Agent(ScriptedClient(), "test-model", home), sessions.load(chat_id)
    cli._open_stored(resumed, agent)
    assert resumed["messages"][-1]["ending"]["text"].startswith("Cagentic was closed")


def test_the_steps_of_an_edited_message_are_stored_too(home):
    """Half an hour of work on a message that was edited was gone when the app was killed, where
    the steps of any other message were kept."""
    left: list[str] = []  # what is on the disk while the model is asked

    class Looks(ScriptedClient):
        def chat_stream_assembled(self, model, messages, *_args, **_kwargs):
            left.append(storage.text("sessions", chat_id) or "")
            answer = {"role": "assistant", "content": f"Look {len(left)}."}
            if len(left) == 2:
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                answer["tool_calls"] = [call]
            yield "done", {"message": answer}

    gw = make_gateway(home, Looks())
    chat_id = gw.session["id"]
    say(gw, "look around")
    gw.edit_and_resend(0, "look there", lambda *_event: None)

    # Without a word of the new answer, the chat as it was is the one to keep.
    assert [m["content"] for m in json.loads(left[1])["messages"]] == ["look around", "Look 1."]
    # Killed after the first step: the edit and its step are there, and the reply before it.
    storage.edit("sessions", chat_id, lambda _now: [(chat_id, left[2], 1.0)])
    kept = json.loads(left[2])["messages"]
    assert [m["role"] for m in kept] == ["user", "assistant", "tool"]
    gw = make_gateway(home)
    assert gw.load_chat(chat_id)["messages"][0]["content"] == "look there"
    shown = gw.show_version(kept[0]["_id"], 0)["messages"]
    assert [m["content"] for m in shown] == ["look around", "Look 1."]

    # The terminal's /edit and /retry.
    agent, session = Agent(ScriptedClient(), "test-model", home), sessions.load(chat_id)
    agent.load_messages(session["messages"])
    replaced = agent.messages, 1
    agent.load_messages([{"role": "user", "content": "retried", "_id": "new"}])
    cli._autosave(session, agent, answering=True, replaced=replaced)
    assert said(chat_id) == ["look around", "Look 1."]
    agent.messages.append({"role": "assistant", "content": "Working."})
    cli._autosave(session, agent, answering=True, replaced=replaced)
    assert said(chat_id) == ["retried", "Working."]
    assert sessions.load(chat_id)["messages"][0]["_versions"]["at"] == 2


def test_a_chat_that_cannot_be_saved_says_so_and_can_go_on(home, monkeypatch):
    gw = make_gateway(home)
    other = seed("one", "1")

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(gateway_module.sessions, "save", full)
    for chat_id in (gw.session["id"], other):
        events = say(gw, "hi", chat_id)
        assert ("warn", {"text": gateway_module.NOT_SAVED}) in events
        assert "error" not in [kind for kind, _data in events]  # the reply itself is fine
    unsaved = gw.session["id"]
    gw.new_chat()  # it stood in no list then, and there was no way back to it
    assert [(c["id"], c["title"], c["turns"]) for c in gw.list_chats()] == [
        (unsaved, "hi", 1),
        (other, "Seeded", 1),
    ]
    assert [m["content"] for m in gw.load_chat(unsaved)["messages"]] == ["hi", "re: hi"]
    monkeypatch.undo()
    os.environ["XDG_CONFIG_HOME"] = str(home / "config")

    say(gw, "again")
    say(gw, "again", other)
    assert said(gw.session["id"]) == ["hi", "re: hi", "again", "re: again"]
    assert said(other) == ["one", "1", "hi", "re: hi", "again", "re: again"]


@pytest.mark.parametrize(
    "failed",
    [sqlite3.OperationalError("database or disk is full"), OSError(28, "No space left on device")],
)
def test_a_disk_that_is_almost_full_is_told_as_that(home, failed):
    """There is still room for the few bytes that are tried, and there was none for a chat."""
    assert storage.cannot_save() == ""
    assert gateway_module._in_plain_words(failed).startswith("Your disk is full")
    assert "disk" not in gateway_module._in_plain_words(ValueError("something else"))


def test_half_of_an_emoji_does_not_stop_a_chat_from_being_saved(home):
    chat_id = seed("cut \ud83d", "ok")
    assert said(chat_id) == ["cut \ud83d", "ok"]


# -- two windows ---------------------------------------------------------------------


def post(gw: Gateway, path: str, body: dict) -> tuple[int, str]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{gw.port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Cagentic-Token": gw.token},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as reply:
        return reply.code, reply.read().decode()


def test_what_a_window_does_happens_in_the_chat_it_shows(home):
    """The desktop app and the side panel in Chrome can show two chats. A message typed in one
    went into whatever chat the other had opened last, and Regenerate cut that one short."""
    gw = make_gateway(home)
    app, panel = seed("app", "1", "app again", "2"), seed("panel", "1")
    assert gw.start()
    try:
        gw.load_chat(app)
        gw.load_chat(panel)  # in the other window

        assert post(gw, "/api/chat", {"message": "hi", "chat": app})[0] == 200
        assert said(app)[-2:] == ["hi", "re: hi"] and said(panel) == ["panel", "1"]

        gw.load_chat(panel)
        assert post(gw, "/api/chat/edit", {"index": 1, "message": "app", "chat": app})[0] == 200
        assert said(app) == ["app", "1", "app", "re: app"] and said(panel) == ["panel", "1"]

        gw.load_chat(panel)
        post(gw, "/api/cmd", {"cmd": "clear", "chat": app})
        assert said(app) == [] and said(panel) == ["panel", "1"]

        # A window with a new chat in it, which is in no file yet, after the other moved on.
        gw.load_chat(panel)
        fresh = {"chat": sessions.new_id(), "empty": True}
        assert post(gw, "/api/chat", {"message": "first", **fresh})[0] == 200
        assert said(fresh["chat"]) == ["first", "re: first"] and said(panel) == ["panel", "1"]

        gw.load_chat(panel)
        gw.delete_chat(app)
        status, answer = post(gw, "/api/chat", {"message": "hi", "chat": app})
        assert status == 409 and "deleted" in answer and said(panel) == ["panel", "1"]

        with gw._turn_lock:  # the other window is being answered, which is nothing to this one
            assert post(gw, "/api/chat", {"message": "hi", "chat": fresh["chat"]})[0] == 200
        assert said(fresh["chat"])[-2:] == ["hi", "re: hi"] and said(panel) == ["panel", "1"]
    finally:
        gw.stop()


# -- looking is not changing ---------------------------------------------------------


def test_opening_or_filing_an_old_chat_leaves_its_date_alone(home):
    gw = make_gateway(home)
    old, new = seed("old", "ok", updated_at=1000.0), seed("new", "ok", updated_at=2000.0)
    stored = storage.text("sessions", old)

    assert [c["id"] for c in gw.load_chat(old) and gw.list_chats()] == [new, old]
    assert storage.text("sessions", old) == stored  # not even rewritten

    gw.rename_chat(old, "Renamed while open")
    gw.load_chat(new)
    gw.rename_chat(old, "Renamed")
    project = gw.create_project("P")["project"]
    gw.add_chat_to_project(project["id"], old)
    gw.remove_chat_from_project(project["id"], old)
    gw.set_chat_config(old, mode="restricted")

    chats = gw.list_chats()
    assert [(c["id"], c["updated_at"]) for c in chats] == [(new, 2000.0), (old, 1000.0)]
    assert chats[1]["title"] == "Renamed"


# -- found again --------------------------------------------------------------------


def save_chat(*messages: dict, title: str = "Seeded") -> str:
    session = {**sessions.make("test-model", title=title), "messages": list(messages)}
    sessions.save(session)
    return session["id"]


def user(content: str, **extra) -> dict:
    return {"role": "user", "content": content, **extra}


@pytest.fixture
def library(home) -> dict[str, str]:
    """Chats as they are stored, by a short name."""
    attached = "sum up @notes.txt\n\n--- @notes.txt (2 lines total) ---\nPINEAPPLE\n"
    return {
        "attached": save_chat(user(attached, _display_content="sum up @notes.txt"), title="Sum up"),
        "tools": save_chat(
            user("what is here?"),
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "ls"}}]},
            {"role": "tool", "name": "ls", "content": "COCONUT.md"},
            user("STOP. You have called ls 3 times with BANANA."),
            {"role": "assistant", "content": "One file.", "thinking": "zebras, perhaps"},
            title="Files",
        ),
        "quotes": save_chat(user('she said "good morning"\nand left'), title="Quotes"),
        "turkish": save_chat(user("İstanbul'da öğle yemeği, ışıklar IĞDIR"), title="Gezi"),
        "accents": save_chat(user("Un café à Zürich, straße"), title="Reise"),
        "title": save_chat(user("hi"), title="Quarterly tax return"),
    }


@pytest.mark.parametrize(
    ("query", "found"),
    [
        # What a person can see, however it is typed.
        ('said "good morning" and', "quotes"),
        ("istanbul", "turkish"),
        ("ISTANBUL", "turkish"),
        ("İstanbul", "turkish"),
        ("isiklar ığdır", "turkish"),
        ("cafe zurich", "accents"),
        ("CAFÉ", "accents"),
        ("strasse", "accents"),
        ("tax quarterly", "title"),
        ("notes.txt", "attached"),
        # What it can't: files, tool output, notes to the model, reasoning, the record itself.
        ("pineapple", None),
        ("coconut", None),
        ("banana", None),
        ("zebras", None),
        ("assistant", None),
        ("test-model", None),
        ("%", None),
        ("_", None),
    ],
)
def test_search_finds_what_was_said_and_nothing_else(home, library, query, found):
    results = make_gateway(home).search_chats(query)["results"]
    assert [r["id"] for r in results] == ([library[found]] if found else [])
    if found and found != "title":
        assert results[0]["snippet"]


@pytest.mark.parametrize("tag", ["hud", "json"])
def test_a_chart_is_found_by_its_words_and_not_by_its_json(home, tag):
    """ "values" and "title" found every chat with a chart, and what was found stood between
    brackets and quotes."""
    chart = (
        '{"panel":"pie","title":"Where it went","labels":["Rent","K\\u00fcche"],"values":[40,35.5]}'
    )
    chat_id = seed("where did it go", f"Look.\n\n```{tag}\n{chart}\n```\n\nMostly rent.")
    for word in ("values", "labels", "panel", "hud"):
        assert sessions.search(word) == [], word
    [found] = make_gateway(home).search_chats("k\u00fcche")["results"]
    assert found["id"] == chat_id
    assert found["snippet"] == "Look. Where it went Rent K\u00fcche 40 35.5 Mostly rent."


def test_search_notices_what_changed_since_the_last_one(home):
    chat_id = seed("apples", "ok")
    assert [c["id"] for c in sessions.search("apples")] == [chat_id]
    renamed = sessions.load(chat_id)
    renamed["title"] = "Fruit"
    sessions.save(renamed, touch=False)
    assert [c["id"] for c in sessions.search("fruit apples")] == [chat_id]
    sessions.delete(chat_id)
    assert sessions.search("apples") == []


def test_the_closest_match_comes_first(home):
    apart = seed("the tax form, and how to return it")
    together = seed("my tax return")
    named = seed("hi", title="Tax return 2026")
    assert [c["id"] for c in sessions.search("tax return")] == [named, together, apart]


def test_the_model_reads_past_chats_the_way_a_person_does(home, library):
    from cagentic import tools

    ctx = None  # neither tool looks at it
    found = tools.t_chat_search({"query": "good morning"}, ctx)
    assert library["quotes"] in found and '[user] she said "good morning" and left' in found
    assert tools.t_chat_search({"query": "zebras"}, ctx).startswith("(no previous chats")
    read = tools.t_chat_get({"id": library["tools"]}, ctx)
    assert read.splitlines() == ["# Files", "[user] what is here?", "[assistant] One file."]


def test_the_export_holds_what_the_person_wrote(home, library):
    chats = {c["title"]: c["messages"] for c in make_gateway(home).export_chats()["chats"]}
    assert chats["Sum up"] == [{"role": "user", "content": "sum up @notes.txt"}]
    assert chats["Files"] == [
        {"role": "user", "content": "what is here?"},
        {"role": "assistant", "content": "One file."},
    ]


def test_a_deleted_chat_leaves_no_copy_behind(home):
    """The page says "It will be removed from this computer"."""
    gw = make_gateway(home)
    say(gw, "my SECRET-PLAN")
    chat_id = gw.session["id"]
    gw.delete_chat(chat_id)
    left = [f for f in (home / "config").rglob("*") if f.is_file() and chat_id in f.name]
    assert left == []


def test_one_deleted_chat_is_gone_from_the_file_without_writing_all_of_it_anew(home):
    """Every deleted chat had the whole file written again, over a second with a year of chats and
    photos in it, and until then no reply could be stored."""
    gw, file = make_gateway(home), storage.database_path()
    small, large, _kept = (seed(f"SECRET {n} " + "x" * n, "ok") for n in (5_000, 900_000, 900_000))
    old = seed("WORDS an older version only marked as free")
    with contextlib.closing(sqlite3.connect(file)) as db, db:
        db.execute("PRAGMA secure_delete=OFF")
        db.execute("DELETE FROM objects WHERE key=?", (old,))
    sessions._path(old).unlink()
    assert b"WORDS an older" in file.read_bytes()
    gw.delete_chat(seed("the first one cleans up after that"))
    assert b"WORDS an older" not in file.read_bytes()
    size = file.stat().st_size

    gw.delete_chat(small)
    assert b"SECRET 5000 " not in file.read_bytes() and file.stat().st_size == size
    gw.delete_chat(large)
    assert b"SECRET 900000 " in file.read_bytes() and file.stat().st_size < size * 0.7


# -- names ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "title"),
    [
        ("Hi", "Hi"),
        (
            "Explain how a binary search works and why it is so much faster than a loop",
            "Explain how a binary search works and why it is so much…",
        ),
        (
            "What does this say?\n\n@.cagentic/uploads/ab12/report.pdf",
            "What does this say? report.pdf",
        ),
        ('@".cagentic/uploads/ab12/my report.pdf"', "my report.pdf"),
        ("ask @sam about it", "ask @sam about it"),
        ("字" * 70, "字" * 60 + "…"),
    ],
)
def test_the_first_words_make_a_readable_name(message, title):
    assert sessions.derive_title([{"role": "user", "content": message}]) == title


# -- projects ------------------------------------------------------------------------


def test_a_projects_instructions_reach_the_model_while_the_chat_is_in_it(home, monkeypatch):
    client = ScriptedClient()
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: client)
    gw = make_gateway(home, client)
    chat_id, other = seed("one", "1"), seed("two", "2")
    project = gw.create_project("Thesis")["project"]["id"]

    def told(chat: str) -> tuple[bool, bool]:
        say(gw, "hi", chat)
        system = client.asked[-1][0]["content"]
        return "IN RHYME" in system, "ABOUT BEES" in system

    gw.load_chat(other)
    assert told(chat_id) == (False, False)  # answered from a phone, with another chat open
    gw.add_chat_to_project(project, chat_id)
    gw.update_project_config(project, "Answer IN RHYME", "It is ABOUT BEES")
    assert told(chat_id) == (True, True)
    assert told(other) == (False, False)

    gw.load_chat(chat_id)
    assert told(chat_id) == (True, True)
    gw.delete_project(project)
    assert told(chat_id) == (False, False)
    assert "error" in gw.update_project_config(project, "x", "y")


def test_a_new_chat_knows_the_project_it_was_started_in(home, monkeypatch):
    client = ScriptedClient()
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: client)
    gw = make_gateway(home, client)
    project = gw.create_project("House move")["project"]["id"]
    assert gw.new_chat()["project_id"] == ""
    gw.add_chat_to_project(project, gw.session["id"])
    assert gw.current_chat()["project_id"] == project
    assert not [c for c in gw.list_chats() if c["id"] == gw.session["id"]]  # nothing else says so
    saved = gw.update_project_config(project, "Lists only", "", "The move")["project"]
    assert (saved["name"], saved["system_prompt"]) == ("The move", "Lists only")
    assert gw.update_project_config(project, "Lists", "", " ")["project"]["name"] == "The move"


def test_one_damaged_project_does_not_keep_the_app_from_opening(home):
    storage.put("projects", "p1", {"id": "p1", "name": None, "chats": None, "updated_at": None})
    storage.put("projects", "p2", {"chats": []})
    gw = make_gateway(home)
    chat_id = seed("one", "1")
    assert [p["name"] for p in gw.bootstrap()["projects"]] == ["Untitled Project"]
    assert gw.add_chat_to_project("p1", chat_id)["project"]["chats"] == [chat_id]


# -- when something a chat used is gone ----------------------------------------------


def test_a_chat_made_with_a_provider_that_has_no_key_any_more_still_opens(home, monkeypatch):
    """Removing the key locked every chat ever made with it."""

    def build(_cfg, provider):
        if provider == "openai":
            raise RuntimeError("OPENAI_API_KEY not set")
        return ScriptedClient()

    monkeypatch.setattr(gateway_module, "_build_client", build)
    session = sessions.make("openai:gpt-9", title="Cloud")
    session["messages"] = [user("hi"), {"role": "assistant", "content": "hello"}]
    sessions.save(session)
    gw = make_gateway(home)
    gw._model_for_chat = lambda spec: spec  # type: ignore[method-assign]

    shown = gw.load_chat(session["id"])
    assert [m["content"] for m in shown["messages"]] == ["hi", "hello"]
    assert shown["model"] == "test-model"
    say(gw, "still there?")
    assert said(session["id"])[-1] == "re: still there?"


# -- damaged and foreign records -----------------------------------------------------


def test_a_record_in_another_shape_does_not_take_the_others_with_it(home):
    good = seed("fine", "ok")
    folder = sessions.sessions_dir()
    odd = {
        "nulls": {"id": "nulls", "messages": None, "title": None, "updated_at": None},
        "dates": {"id": "dates", "messages": [], "updated_at": "2026-12-01T10:00:00"},
        "parts": {
            "id": "parts",
            "title": "Parts",
            "from_the_future": {"keep": "me"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "in parts"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "answered"}]},
                "not a message",
            ],
        },
        "list": ["not", "a", "chat"],
    }
    for name, value in odd.items():
        (folder / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    (folder / "empty.json").write_text("", encoding="utf-8")
    (folder / "half.json").write_text('{"id": "half", "messages": [{"ro', encoding="utf-8")
    storage._MIGRATED.clear()

    gw = make_gateway(home)
    assert {c["id"] for c in gw.bootstrap()["chats"]} == {good, "nulls", "dates", "parts"}
    for chat_id in (good, "nulls", "dates", "parts"):
        assert "error" not in gw.load_chat(chat_id), chat_id

    say(gw, "go on")  # the last one opened
    assert said("parts") == ["in parts", "answered", "go on", "re: go on"]
    assert sessions.load("parts")["from_the_future"] == {"keep": "me"}


# -- another program has the file ----------------------------------------------------


def test_the_list_reads_only_the_chats_that_changed(home, monkeypatch):
    """It read every chat at each start and after each reply. Fifty with pictures in them are
    250 MB, and the window stayed empty for seconds."""
    for name in ("one", "two", "three"):
        chat = sessions.make("m", title=name)
        chat |= {"id": name, "messages": [{"role": "user", "content": f"about {name}"}]}
        sessions.save(chat)
    known = sessions.list_all()
    assert [(c["title"], c["turns"]) for c in known] == [("three", 1), ("two", 1), ("one", 1)]

    read, really = [], sessions._read
    monkeypatch.setattr(
        sessions, "_read", lambda key, stored: (read.append(key), really(key, stored))[1]
    )
    from_files: list[Path] = []
    monkeypatch.setattr(storage, "_from_file", from_files.append)
    storage._MIGRATED.clear()  # as at the next start
    assert sessions.list_all() == known
    assert read == [] and from_files == []

    chat = sessions.load("one")
    chat["messages"].append({"role": "user", "content": "more"})
    sessions.save(chat)
    read.clear()
    assert [(c["title"], c["turns"]) for c in sessions.list_all()][0] == ("one", 2)
    assert read == ["one"]
    sessions.delete("two")
    assert b"two" not in storage.database_path().read_bytes(), "nor what is kept for the list"
    assert [c["title"] for c in sessions.list_all()] == ["one", "three"]


def test_the_list_is_right_after_an_older_version_was_used(home):
    """0.7.0 knows nothing of what is kept for the list. It writes the chats, and that is all."""
    chats = [sessions.make("m", title=name) for name in ("one", "two")]
    for chat in chats:
        sessions.save(chat)
    assert {c["title"] for c in sessions.list_all()} == {"one", "two"}
    renamed = {**chats[0], "title": "renamed in 0.7.0"}
    with contextlib.closing(sqlite3.connect(storage.database_path())) as db, db:
        db.execute(
            """INSERT INTO objects(namespace,key,payload,updated_at) VALUES('sessions',?,?,?)
               ON CONFLICT(namespace,key) DO UPDATE SET
                 payload=excluded.payload, updated_at=excluded.updated_at""",
            (renamed["id"], json.dumps(renamed), renamed["updated_at"]),
        )
        db.execute("DELETE FROM objects WHERE key=?", (chats[1]["id"],))
    assert [c["title"] for c in sessions.list_all()] == ["renamed in 0.7.0"]


def test_a_reply_is_saved_even_when_its_file_is_locked(home, monkeypatch):
    gw = make_gateway(home)

    def locked(*_args, **_kwargs):
        raise PermissionError("in use by another process")

    monkeypatch.setattr(sessions.os, "replace", locked)
    say(gw, "one")
    monkeypatch.undo()
    os.environ["XDG_CONFIG_HOME"] = str(home / "config")

    assert said(gw.session["id"]) == ["one", "re: one"]


def test_a_chat_whose_file_is_locked_is_not_half_deleted(home, monkeypatch):
    gw = make_gateway(home)
    chat_id = seed("one", "1")

    def locked(*_args, **_kwargs):
        raise PermissionError("in use by another process")

    monkeypatch.setattr(sessions.Path, "unlink", locked)
    result = gw.delete_chat(chat_id)

    assert "Another program" in result["error"]
    assert said(chat_id) == ["one", "1"]


def test_a_project_or_a_task_whose_file_is_locked_is_not_half_deleted(home, monkeypatch):
    """Gone from the list, with its file left behind, it was imported again at the next start."""
    gw = make_gateway(home)
    project = projects.create("Paint")["id"]
    graph = TaskGraph()
    task = graph.create("Buy a brush").id

    def locked(*_args, **_kwargs):
        raise PermissionError("in use by another process")

    monkeypatch.setattr(projects.Path, "unlink", locked)
    assert "Another program" in gw.delete_project(project)["error"]
    assert not graph.delete(task)
    assert projects.load(project) and graph.get(task)
    monkeypatch.undo()
    os.environ["XDG_CONFIG_HOME"] = str(home / "config")
    assert "error" not in gw.delete_project(project) and graph.delete(task)
    storage._MIGRATED.clear()  # as after a restart
    assert not projects.list_all() and not TaskGraph().list()


def _condensed_by_an_older_version(chat_id: str) -> None:
    """0.7.0 put a summary in the place of the older messages, and had written each to a transcript."""
    from cagentic.services import transcript

    call = {"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
    for role, content, extra in (
        ("user", "Part 1", {}),
        ("assistant", "", {"tool_calls": [call, {**call, "id": "c2"}]}),
        ("tool", "the file", {"name": "read_file"}),
        ("assistant", "One.", {}),
        ("user", "go on", {}),
        ("assistant", "Two.", {}),
        ("user", "go on", {}),
        ("assistant", "Three.", {}),
        ("user", "Part 4", {}),
        ("assistant", "Four.", {}),
    ):
        transcript.record(chat_id, role, content, **extra)
    with transcript.transcript_path(chat_id).open("a", encoding="utf-8") as f:
        f.write('{"role": "user", "con')  # the computer was switched off just then
    session = sessions.make("test-model", "")
    session["id"] = chat_id
    session["messages"] = [
        {"role": "system", "content": f"{SUMMARY_MARKER}\n- user: Part 1"},
        {"role": "user", "content": "go on"},
        {"role": "assistant", "content": "Three."},
        {"role": "user", "content": "Part 4"},
        {"role": "assistant", "content": "Four."},
    ]
    sessions.save(session)


def test_a_chat_that_an_older_version_had_shortened_is_whole_again(home):
    _condensed_by_an_older_version("long-one")
    gw = make_gateway(home)
    messages = sessions.load("long-one")["messages"]
    assert [m["content"] for m in messages if m["role"] in ("user", "assistant")] == [
        *("Part 1", "", "One.", "go on", "Two.", "go on", "Three.", "Part 4", "Four."),
    ]
    # Each call has its one result, also the one that nothing is known of.
    results = [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"]
    assert results == [("c1", "the file"), ("c2", "(not run)")]
    # The model goes on with the summary, as in a chat that was condensed today.
    assert [m["content"] for m in view(messages)][1:] == ["go on", "Three.", "Part 4", "Four."]
    say(gw, "Part 5", "long-one")
    stored = sessions.load("long-one")["messages"]
    assert [m["content"] for m in stored].count("Part 1") == 1
    assert [m["content"] for m in stored][-2:] == ["Part 5", "re: Part 5"]


def test_two_that_have_a_shortened_chat_open_still_write_into_one(home):
    _condensed_by_an_older_version("long-one")
    ours, theirs = sessions.load("long-one"), sessions.load("long-one")
    theirs["messages"].append({"role": "user", "content": "from the terminal"})
    sessions.save(theirs)
    ours["messages"].append({"role": "user", "content": "from the app"})
    sessions.save(ours)
    assert len(sessions.list_all()) == 1
    said = [m["content"] for m in sessions.load("long-one")["messages"]]
    assert said.count("Part 1") == 1 and said[-2:] == ["from the terminal", "from the app"]


def test_a_transcript_that_does_not_fit_the_chat_changes_nothing(home):
    _condensed_by_an_older_version("long-one")
    session = sessions.load("long-one")
    session["messages"] = [session["messages"][0], {"role": "user", "content": "Something else"}]
    before = [m["content"] for m in session["messages"]]
    session["messages"][0] = {"role": "system", "content": f"{SUMMARY_MARKER}\n- user: x"}
    sessions.save(session)
    assert [m["content"] for m in sessions.load("long-one")["messages"]][1:] == before[1:]
