"""A reply goes on when nobody is looking, and is there when somebody comes back.

It used to be a connection: reloading the page, closing the window or opening another chat ended
the reply, and no page could show one that was already being written.
"""

from __future__ import annotations

import http.client
import json
import queue
import socket
import threading
import time
from pathlib import Path

import pytest

from cagentic import sessions
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.replies import Reply


class Model:
    """A model that says what a test puts in `says`, when the test puts it there.

    None ends its message. A list is the tools it asks for, which ends it too."""

    def __init__(self) -> None:
        self.says: queue.Queue = queue.Queue()
        self.asked: list[str] = []

    def chat_stream_assembled(self, model=None, messages=(), **_options):
        self.asked.append(str(messages[-1]["content"]))
        text, calls = "", []
        while not calls and (piece := self.says.get(timeout=20)) is not None:
            if isinstance(piece, list):
                calls = [{"function": call} for call in piece]
            elif isinstance(piece, tuple):
                yield piece
            else:
                text += piece
                yield ("delta", piece)
        said = {"role": "assistant", "content": text, "tool_calls": calls}
        yield ("done", {"message": said, "stop_reason": "stop"})

    def chat(self, *_args, **_options) -> dict:
        return {"role": "assistant", "content": ""}

    def say(self, *pieces) -> None:
        for piece in pieces:
            self.says.put(piece)


@pytest.fixture
def model() -> Model:
    return Model()


@pytest.fixture
def gw(tmp_path: Path, monkeypatch, model):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (tmp_path / "work").mkdir()
    gateway = Gateway(Agent(model, "test", tmp_path / "work"), {}, port=port)
    gateway.engine.learning = False
    assert gateway.start(), gateway.error
    yield gateway
    model.say(None, None, None)
    gateway.end_replies()
    gateway.stop()


class Page:
    """A window: reads a reply on a thread, and can go away in the middle of it."""

    def __init__(self, gw: Gateway, method: str, path: str, body: dict | None = None) -> None:
        self.events: list[dict] = []
        self.status = 0
        self.answer: dict = {}
        self.connection = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=20)
        self.connection.request(
            method, path, json.dumps(body or {}), {"X-Cagentic-Token": gw.token}
        )
        self.socket = self.connection.sock  # http.client lets go of it once an answer has begun
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        try:
            response = self.connection.getresponse()
            self.status = response.status
            if response.status != 200:
                self.answer = json.loads(response.read())
                self.connection.close()
                return
            while line := response.readline():
                if line.startswith(b"data: "):
                    self.events.append(json.loads(line[6:]))
        except (OSError, ValueError, AttributeError, http.client.HTTPException):
            pass  # it left

    def leave(self) -> None:
        self.socket.shutdown(socket.SHUT_RDWR)
        self.connection.close()
        self.thread.join(5)

    def kinds(self) -> list[str]:
        return [event["kind"] for event in self.events]

    def text(self) -> str:
        return "".join(e["data"]["text"] for e in self.events if e["kind"] == "delta")

    def first(self, kind: str) -> dict:
        until(lambda: kind in self.kinds())
        return next(e["data"] for e in self.events if e["kind"] == kind)

    def ends(self) -> None:
        self.thread.join(10)
        assert self.kinds()[-1:] == ["end"], self.events[-3:]


def until(check, seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def send(gw: Gateway, message: str, **more) -> Page:
    return Page(gw, "POST", "/api/chat", {"message": message, **more})


def join(gw: Gateway, chat: str, after: int = 0, reply: str = "") -> Page:
    return Page(gw, "GET", f"/api/chat/events?chat={chat}&after={after}&reply={reply}")


def ask(gw: Gateway, path: str, body: dict | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=20)
    method = "GET" if body is None else "POST"
    connection.request(method, path, json.dumps(body or {}), {"X-Cagentic-Token": gw.token})
    response = connection.getresponse()
    answer = json.loads(response.read())
    connection.close()
    return response.status, answer


def saved(chat: str) -> list[str]:
    stored = sessions.load(chat) or {"messages": []}
    return [m["content"] for m in stored["messages"] if m["role"] in ("user", "assistant")]


def writers() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name == "cagentic-reply"]


# -- the events of a reply --------------------------------------------------------------------


def _read(reply: Reply, after: int = 0) -> list[dict]:
    return [json.loads(event) for event in reply.read(after) if event is not None]


def test_whoever_comes_late_gets_all_of_it_and_the_text_in_one_piece() -> None:
    reply = Reply("chat")
    reply("user", {"text": "hello", "id": "1"})
    for word in ("one ", "two ", "three"):
        reply("delta", {"text": word})
    reply("done", {})
    reply.end()
    events = _read(reply)
    assert [e["kind"] for e in events] == ["user", "delta", "done", "end"]
    assert events[1]["data"] == {"text": "one two three"} and events[1]["n"] == 4
    # And whoever was cut off goes on where that was, without missing or repeating a word.
    assert [e["data"].get("text") for e in _read(reply, after=2)] == ["two three", None, None]


def test_thoughts_are_joined_only_with_thoughts_of_the_same_kind() -> None:
    reply = Reply("chat")
    reply("thinking", {"text": "a", "delta": True})
    reply("thinking", {"text": "b", "delta": True})
    reply("thinking", {"text": "c", "delta": True, "reclaim": True})
    reply("thinking", {"text": "whole"})
    reply("thinking", {"text": "again"})
    reply.end()
    texts = [e["data"].get("text") for e in _read(reply)]
    assert texts == ["ab", "c", "whole", "again", None]


def test_an_event_is_what_it_was_when_it_was_written() -> None:
    reply, call = Reply("chat"), {"name": "read_file", "args": {"path": "a.txt"}}
    reply("tool_call", call)
    call["args"]["path"] = "changed since"
    reply.end()
    assert _read(reply)[0]["data"]["args"]["path"] == "a.txt"


def test_what_has_been_answered_is_not_asked_again() -> None:
    reply = Reply("chat")
    for kind, name in (("permission", "p"), ("question", "q"), ("permission", "open")):
        reply(kind, {"id": name, "question": "Which?"})
    reply.answered("p", "yes")
    reply.answered("q", "Blue")
    reply.end()
    events = _read(reply)
    assert [e["data"].get("id") for e in events] == ["q", "open", "p", "q", None]
    assert events[0]["data"]["answer"] == "Blue" and "answer" not in events[1]["data"]
    # A page that shows the card already hears that it is done with.
    assert [e["data"].get("answer") for e in _read(reply, after=3)] == ["yes", "Blue", None]


def test_reading_waits_for_what_is_still_to_come_and_ends_with_the_reply() -> None:
    reply, got = Reply("chat"), []

    def read() -> None:
        for event in reply.read():
            if event is not None:
                got.append(json.loads(event))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reply("delta", {"text": "a"})
    until(lambda: len(got) == 1)
    reply("delta", {"text": "b"})
    until(lambda: len(got) == 2)
    reply.end()
    reply("delta", {"text": "too late"})
    reader.join(5)
    assert not reader.is_alive() and [e["kind"] for e in got] == ["delta", "delta", "end"]


def test_a_reader_with_nothing_to_send_can_see_whether_it_is_wanted() -> None:
    assert next(Reply("chat").read(patience=0.01)) is None


# -- a page that leaves and one that comes ----------------------------------------------------


def test_a_reply_goes_on_when_its_page_is_closed(gw, model) -> None:
    page, chat = send(gw, "tell me a story"), gw.session["id"]
    model.say("Once ")
    until(lambda: page.text() == "Once ")
    page.leave()
    time.sleep(1.2)  # longer than a page that is gone went unnoticed
    model.say("upon a time.", None)
    until(lambda: not gw.is_busy())
    assert saved(chat) == ["tell me a story", "Once upon a time."]
    until(lambda: not writers())


def test_a_page_that_comes_later_is_shown_what_the_first_one_saw(gw, model) -> None:
    first, chat = send(gw, "tell me a story"), gw.session["id"]
    model.say(("thinking", "A story. "), ("thinking", "About what?"), "Once ", "upon ")
    until(lambda: first.text() == "Once upon ")

    current = ask(gw, "/api/bootstrap")[1]["current"]
    assert [m["content"] for m in current["messages"]] == ["tell me a story"]
    reply = current["reply"]
    assert reply["age"] >= 0 and not reply["replaces"] and reply["events"] >= 5
    second = join(gw, chat, reply=reply["id"])
    until(lambda: second.text() == "Once upon ")
    model.say("a time.", None)
    first.ends()
    second.ends()

    def joined(page: Page) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for event in page.events:
            kind, text = event["kind"], str(event["data"].get("text") or "")
            if out and out[-1][0] == kind and kind in ("delta", "thinking"):
                out[-1] = (kind, out[-1][1] + text)
            else:
                out.append((kind, text))
        return out

    assert joined(first) == joined(second)
    assert first.events[-1]["n"] == second.events[-1]["n"]
    assert "reply" not in ask(gw, "/api/bootstrap")[1]["current"]


def test_a_page_that_was_cut_off_goes_on_where_it_was(gw, model) -> None:
    page, chat = send(gw, "tell me a story"), gw.session["id"]
    model.say("Once ", "upon ")
    until(lambda: page.text() == "Once upon ")
    page.leave()
    model.say("a ", "time.", None)
    rest = join(gw, chat, after=page.events[-1]["n"])
    rest.ends()
    assert page.text() + rest.text() == "Once upon a time."


def test_a_reply_that_is_done_can_be_read_for_a_moment(gw, model, monkeypatch) -> None:
    # The page was told that it is being written, and it was done before the page asked for it.
    model.say("Done.", None)
    page, chat = send(gw, "quickly"), gw.session["id"]
    page.ends()
    late = join(gw, chat)
    late.ends()
    assert late.text() == "Done."
    # Not for ever: the next reply, in whichever chat, clears it away.
    monkeypatch.setattr("cagentic.gateway.REPLY_KEPT", 0.0)
    ask(gw, "/api/chats/new", {})
    model.say("Another.", None)
    send(gw, "and again").ends()
    gone = join(gw, chat)
    gone.thread.join(10)
    assert gone.status == 404 and "error" in gone.answer


def test_nobody_reads_on_for_a_page_that_is_gone(gw, model) -> None:
    before = set(threading.enumerate())  # one of an earlier test can still be on its way out

    def readers() -> int:
        here = set(threading.enumerate()) - before
        return len([t for t in here if "process_request" in t.name])

    page, chat = send(gw, "tell me a story"), gw.session["id"]
    others = [join(gw, chat) for _ in range(5)]
    until(lambda: readers() == 6)
    for other in (page, *others):
        other.leave()
    until(lambda: not readers(), 5)
    assert writers()  # and the reply goes on
    model.say("The end.", None)
    until(lambda: not writers())


def test_the_message_is_shown_before_it_is_in_the_chat(gw, model, monkeypatch) -> None:
    # A hook can look at the message for seconds first.
    let_go, looking = threading.Event(), threading.Event()

    def slow(*_a, **_k):
        looking.set()
        let_go.wait(10)
        return "allow", ""

    monkeypatch.setattr("cagentic.engine.hooks.decision", slow)
    page = send(gw, "tell me a story")
    assert looking.wait(5)
    current = ask(gw, "/api/bootstrap")[1]["current"]
    assert [m["content"] for m in current["messages"]] == ["tell me a story"]
    assert current["reply"]
    let_go.set()
    model.say("Once.", None)
    page.ends()


def test_while_a_message_is_answered_again_the_old_answer_is_not_shown(gw, model) -> None:
    for text in ("one", "two"):
        model.say(f"re: {text}", None)
        send(gw, text).ends()
    chat = gw.session["id"]
    first = ask(gw, "/api/bootstrap")[1]["current"]["messages"][0]
    page = Page(gw, "POST", "/api/chat/edit", {"id": first["id"], "message": "one again"})
    page.first("user")
    current = ask(gw, "/api/bootstrap")[1]["current"]
    assert [m["content"] for m in current["messages"]] == ["one again"]
    assert current["reply"]["replaces"]
    # Stopped before a word: the old answers are back, and whoever joined is told to look again.
    ask(gw, "/api/abort", {"chat": chat})
    page.ends()
    assert page.events[-1]["data"] == {"undone": True}
    assert saved(chat) == ["one", "re: one", "two", "re: two"]


# -- approvals and questions ------------------------------------------------------------------


def test_an_approval_waits_for_somebody_to_come_back(gw, model, tmp_path) -> None:
    page, chat = send(gw, "write it down"), gw.session["id"]
    model.say([{"name": "write_file", "arguments": {"path": "a.txt", "content": "hello"}}])
    prompt = page.first("permission")["id"]
    page.leave()
    time.sleep(1.2)
    assert gw.is_busy() and not (tmp_path / "work" / "a.txt").exists()

    back, other = join(gw, chat), join(gw, chat)
    assert back.first("permission")["id"] == other.first("permission")["id"] == prompt
    assert ask(gw, "/api/permission", {"id": prompt, "answer": "yes"})[0] == 200
    # Both windows hear of it, and neither can answer again.
    assert other.first("answered") == {"id": prompt, "answer": "yes"}
    assert ask(gw, "/api/permission", {"id": prompt, "answer": "no"})[0] == 409
    late = join(gw, chat)
    model.say("Done.", None)
    for window in (back, other, late):
        window.ends()
    assert "permission" not in late.kinds()
    assert (tmp_path / "work" / "a.txt").read_text() == "hello"


def test_a_question_that_was_answered_is_shown_with_its_answer(gw, model) -> None:
    page, chat = send(gw, "paint it"), gw.session["id"]
    model.say([{"name": "ask_user_question", "arguments": {"question": "Which colour?"}}])
    asked = page.first("question")
    assert ask(gw, "/api/answer", {"id": asked["id"], "answer": "Blue"})[0] == 200
    late = join(gw, chat)
    assert late.first("question")["answer"] == "Blue"
    model.say("Blue it is.", None)
    late.ends()


# -- Stop -------------------------------------------------------------------------------------


def test_stop_names_the_reply_it_is_for(gw, model) -> None:
    page, chat = send(gw, "tell me a story", reply="first"), gw.session["id"]
    model.say("Once ")
    until(lambda: page.text() == "Once ")
    # One that comes late, for a reply that is long over, leaves this one alone.
    assert ask(gw, "/api/abort", {"chat": chat, "reply": "an older one"})[0] == 200
    model.say("upon ")
    until(lambda: page.text() == "Once upon ")
    ask(gw, "/api/abort", {"chat": chat, "reply": "first"})
    model.say(" a time")
    page.ends()
    # The other windows hear that it was stopped: they pressed nothing.
    assert page.events[-1]["data"]["ending"]["how"] == "stopped"
    assert saved(chat)[0] == "tell me a story" and saved(chat)[1].startswith("Once upon")


def test_a_stop_that_is_faster_than_its_message_still_stops_it(gw, model) -> None:
    chat = gw.session["id"]
    ask(gw, "/api/abort", {"chat": chat, "reply": "hasty"})
    page = send(gw, "no, wait", reply="hasty")
    page.ends()
    assert saved(chat)[0] == "no, wait" and not model.asked
    assert (sessions.load(chat) or {})["messages"][-1]["ending"]["how"] == "stopped"


def test_a_stop_from_a_client_that_names_nothing_is_for_the_open_chat(gw, model) -> None:
    page = send(gw, "tell me a story")
    page.first("user")
    ask(gw, "/api/abort", {})
    page.ends()
    assert not gw._turn_lock.locked()


# -- what goes wrong --------------------------------------------------------------------------


def test_a_failure_nobody_sees_is_in_the_chat_and_the_next_message_is_taken(gw, model) -> None:
    page, chat = send(gw, "tell me a story"), gw.session["id"]
    page.first("user")
    page.leave()

    def broken(*_a, **_k):
        raise RuntimeError("the model went away")

    model.chat_stream_assembled = model.chat = broken  # type: ignore[method-assign]
    model.say(None)  # nothing came, so it is asked once more
    until(lambda: not gw.is_busy())
    assert (sessions.load(chat) or {})["messages"][-1]["ending"]["how"] == "failed"
    assert not gw._turn_lock.locked()


def test_without_a_thread_to_be_had_the_message_is_answered_all_the_same(
    gw, model, monkeypatch
) -> None:
    start = threading.Thread.start

    def refuse(self):
        if self.name == "cagentic-reply":
            raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    model.say("Here.", None)
    page = send(gw, "are you there?")
    page.ends()
    assert page.text() == "Here." and not gw._turn_lock.locked()


def test_quitting_ends_a_reply_that_waits_for_somebody_who_left(gw, model) -> None:
    page, chat = send(gw, "write it down"), gw.session["id"]
    model.say([{"name": "write_file", "arguments": {"path": "a.txt", "content": "hello"}}])
    page.first("permission")
    page.leave()
    began = time.monotonic()
    gw.end_replies(3.0)
    assert time.monotonic() - began < 3
    until(lambda: not writers(), 3)
    assert saved(chat)[0] == "write it down"
    gw._turn_lock.release()
