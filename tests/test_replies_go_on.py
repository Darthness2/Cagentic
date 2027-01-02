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

from cagentic import gateway as gateway_module
from cagentic import sessions, storage
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaError
from cagentic.replies import Reply


class Model:
    """A model that says what a test puts in `says`, when the test puts it there.

    None ends its message. A list is the tools it asks for, which ends it too. What it says in one
    chat among several is put in `in_chat`, by how that chat begins."""

    def __init__(self) -> None:
        self.says: queue.Queue = queue.Queue()
        self.in_chat: dict[str, queue.Queue] = {}
        self.asked: list[str] = []

    def chat_stream_assembled(self, model=None, messages=(), **_options):
        self.asked.append(str(messages[-1]["content"]))
        begins = next((str(m["content"]) for m in messages if m["role"] == "user"), "")
        says = next((q for words, q in self.in_chat.items() if words in begins), self.says)
        text, calls = "", []
        while not calls and (piece := says.get(timeout=20)) is not None:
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

    def say(self, *pieces, to: str = "") -> None:
        says = self.in_chat.setdefault(to, queue.Queue()) if to else self.says
        for piece in pieces:
            says.put(piece)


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
    for chat in ("", *model.in_chat):
        model.say(None, None, None, to=chat)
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
    assert reply["age"] >= 0 and reply["events"] >= 5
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
    page.first("user")  # there is nothing to join before the reply has begun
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
    assert current["reply"] and "versions" not in current["messages"][0]
    # Stopped before a word: the old answers are back, and whoever joined is told to look again.
    ask(gw, "/api/abort", {"chat": chat})
    page.ends()
    assert page.events[-1]["data"] == {"undone": True} and "versions" not in page.kinds()
    assert saved(chat) == ["one", "re: one", "two", "re: two"]


def test_a_second_try_that_fails_leaves_a_stopped_reply_as_it_was(gw, model, monkeypatch) -> None:
    # Its half answer seemed to have failed as well after a reload, and for the new reason.
    page = send(gw, "tell me a story")
    model.say("Once upon")
    page.first("delta")
    chat = gw.session["id"]
    ask(gw, "/api/abort", {"chat": chat})
    model.say(" a time", None)
    page.ends()
    first = ask(gw, "/api/bootstrap")[1]["current"]["messages"][0]

    def fails(self, model=None, messages=(), **_options):
        raise OllamaError("llama runner process has terminated")
        yield

    monkeypatch.setattr(Model, "chat_stream_assembled", fails)
    page = Page(gw, "POST", "/api/chat/edit", {"id": first["id"], "message": "tell me a story"})
    page.ends()
    last = sessions.load(chat)["messages"][-1]
    assert last["content"].startswith("Once upon") and last["ending"]["how"] == "stopped"


def test_a_page_that_comes_during_a_second_answer_is_told_that_there_are_two(gw, model) -> None:
    # Which version this is can only be said once it stays. A page that asked for the answer, one
    # that came while it was written and one that is opened later draw the same arrows.
    model.say("First.", None)
    send(gw, "tell me").ends()
    chat = gw.session["id"]
    first = ask(gw, "/api/bootstrap")[1]["current"]["messages"][0]
    asked = Page(gw, "POST", "/api/chat/edit", {"id": first["id"], "message": "tell me"})
    asked.first("user")
    came = join(gw, chat)
    model.say("Second.", None)
    for page in (asked, came):
        page.ends()
    told = asked.first("versions")
    assert came.first("versions") == told and told["id"] == asked.first("user")["id"]
    assert told["versions"]["reply"] == {"n": 2, "of": 2, "back": 0, "on": None}
    shown = ask(gw, "/api/bootstrap")[1]["current"]["messages"]
    assert (shown[0]["id"], shown[0]["versions"]) == (told["id"], told["versions"])
    # Going back is for the window that asks, and the other chats have nothing to do with it.
    status, back = ask(gw, "/api/chat/version", {"id": told["id"], "version": 0, "chat": chat})
    assert status == 200 and [m["content"] for m in back["messages"]] == ["tell me", "First."]


@pytest.mark.parametrize(
    "path, change",
    [
        ("/api/chats/rename", {"title": "Mine"}),
        ("/api/chats/config", {"mode": "ask_all"}),
    ],
)
def test_the_answer_that_is_replaced_is_kept_until_the_new_one_is_there(
    gw, model, path, change
) -> None:
    # A new name was stored together with the messages in memory, which end at the question then.
    # Closed in that moment, the app had lost the old answer and everything that came after it.
    for text in ("one", "two"):
        model.say(f"re: {text}", None)
        send(gw, text).ends()
    chat = gw.session["id"]
    first = ask(gw, "/api/bootstrap")[1]["current"]["messages"][0]
    page = Page(gw, "POST", "/api/chat/edit", {"id": first["id"], "message": "one again"})
    page.first("user")
    status, _said = ask(gw, path, {"id": chat, **change})
    assert status == 200 and saved(chat) == ["one", "re: one", "two", "re: two"]
    model.say("new", None)
    page.ends()
    assert saved(chat) == ["one again", "new"]
    stored = sessions.load(chat) or {}
    assert stored["title"] == change.get("title", stored["title"])
    assert (stored.get("chat_config") or {}).get("mode") == change.get("mode")


def test_a_chat_is_stored_step_by_step_after_it_was_put_in_a_project(gw, model, tmp_path) -> None:
    # Filed while it worked, a chat looked as if somebody else had written in it, and nothing more
    # of that reply was stored until its end.
    (tmp_path / "work" / "notes.txt").write_text("hello")
    page = send(gw, "read my notes")
    until(lambda: bool(model.asked))
    chat = gw.session["id"]
    project = ask(gw, "/api/projects/create", {"name": "Garden"})[1]["project"]["id"]
    ask(gw, "/api/projects/add_chat", {"project_id": project, "chat_id": chat})
    model.say([{"name": "read_file", "arguments": {"path": "notes.txt"}}])
    until(lambda: len(model.asked) == 2)
    stored = sessions.load(chat) or {}
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant", "tool"]
    assert stored["project_id"] == project
    model.say("done", None)
    page.ends()
    assert saved(chat)[-1] == "done" and (sessions.load(chat) or {})["project_id"] == project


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
    # The answer has been taken; the reply hears of it on its own thread a moment later. A page
    # that opens in between gets the question and this event after it.
    assert page.first("answered")["answer"] == "Blue"
    late = join(gw, chat)
    assert late.first("question")["answer"] == "Blue"
    model.say("Blue it is.", None)
    late.ends()


def test_what_is_answered_is_known_before_the_turn_that_asked_is_awake(gw, model) -> None:
    # Two windows had the question on the screen. One said "Blue", and the model got "Red" of the
    # other. A window that was opened just then asked it again.
    page, chat = send(gw, "paint it"), gw.session["id"]
    model.say([{"name": "ask_user_question", "arguments": {"question": "Which colour?"}}])
    asked = page.first("question")["id"]
    with gw._ask_cv:  # the turn can't wake up as long as this is held
        assert gw.deliver_answer("Blue", asked) and not gw.deliver_answer("Red", asked)
        assert join(gw, chat).first("question")["answer"] == "Blue"
        assert gw.waiting() == {} and gw.chat_marks()[chat] == "answering"
    model.say([{"name": "write_file", "arguments": {"path": "a.txt", "content": "blue"}}])
    prompt = page.first("permission")["id"]
    with gw._perm_cv:
        assert gw.deliver_permission("no", prompt) and not gw.deliver_permission("yes", prompt)
        late = join(gw, chat)
        assert late.first("answered")["answer"] == "Blue"
    model.say("Blue it is, on paper only.", None)
    for window in (page, late):
        window.ends()
    assert [e["data"]["result"] for e in page.events if e["kind"] == "tool_result"][0] == "Blue"
    assert page.kinds().count("answered") == 2 and "permission" not in late.kinds()


# -- several chats ----------------------------------------------------------------------------


def new_chat(gw: Gateway) -> str:
    status, answer = ask(gw, "/api/chats/new", {})
    assert status == 200 and answer["current"]["messages"] == []
    return answer["current"]["id"]


def open_chat(gw: Gateway, chat: str) -> dict:
    return ask(gw, "/api/chats/load", {"id": chat})[1]["current"]


def write_file(name: str) -> list[dict]:
    return [{"name": "write_file", "arguments": {"path": name, "content": "hello"}}]


def test_a_reply_goes_on_when_another_chat_is_opened(gw, model) -> None:
    old = sessions.make("test")
    old["messages"] = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    sessions.save(old)
    chat, page = gw.session["id"], send(gw, "tell me a story")
    model.say("Once ")
    until(lambda: page.text() == "Once ")

    began = time.monotonic()
    empty = new_chat(gw)
    shown = open_chat(gw, old["id"])
    assert time.monotonic() - began < 2, "opening a chat waits for no reply"
    assert [m["content"] for m in shown["messages"]] == ["hello", "hi"] and "reply" not in shown
    page.leave()
    model.say("upon ")

    back = open_chat(gw, chat)
    assert [m["content"] for m in back["messages"]] == ["tell me a story"]
    again = join(gw, chat, reply=back["reply"]["id"])
    until(lambda: again.text() == "Once upon ")
    model.say("a time.", None)
    again.ends()
    assert saved(chat) == ["tell me a story", "Once upon a time."]
    assert saved(old["id"]) == ["hello", "hi"] and not sessions.load(empty)


def test_two_chats_are_answered_at_once_each_where_it_works(gw, model, tmp_path) -> None:
    # There was one engine, one folder and one approval for the whole app.
    site = tmp_path / "work" / "site"
    site.mkdir()
    first, one = gw.session["id"], send(gw, "first, write it down")
    model.say(write_file("first.txt"), to="first")
    here = one.first("permission")["id"]

    pinned = {"client": "collama", "project": {"kind": "gatewayFolder", "value": str(site)}}
    second = ask(gw, "/api/chats/new", pinned)[1]["current"]["id"]
    two = send(gw, "second, write it down", chat=second, empty=True)
    model.say(write_file("second.txt"), to="second")
    there = two.first("permission")["id"]
    assert here != there and gw.session["id"] == second

    # Each is answered by its own card, in whichever order.
    for card in (there, here):
        assert ask(gw, "/api/permission", {"id": card, "answer": "yes"})[0] == 200
    model.say("Written there.", None, to="second")
    model.say("Written here.", None, to="first")
    one.ends()
    two.ends()
    assert (tmp_path / "work" / "first.txt").exists() and (site / "second.txt").exists()
    assert (one.text(), two.text()) == ("Written here.", "Written there.")
    assert saved(first)[0] == "first, write it down" and saved(first)[-1] == "Written here."
    assert saved(second)[0] == "second, write it down" and saved(second)[-1] == "Written there."


def test_stop_and_delete_end_only_the_reply_of_their_chat(gw, model) -> None:
    pages, chats = [], []
    for words in ("first", "second", "third"):
        chats.append(gw.session["id"])
        pages.append(send(gw, f"{words} story"))
        model.say(f"{words} begins, ", to=words)
        until(lambda: pages[-1].text().endswith("begins, "))
        new_chat(gw)

    ask(gw, "/api/abort", {"chat": chats[0]})
    pages[0].ends()
    assert pages[0].events[-1]["data"]["ending"]["how"] == "stopped"
    status, left = ask(gw, "/api/chats/delete", {"id": chats[1]})
    pages[1].ends()
    assert status == 200 and {c["id"] for c in left["chats"]} == {chats[0], chats[2]}

    model.say("and ends.", None, to="third")
    pages[2].ends()
    until(lambda: not gw.is_busy())
    assert saved(chats[2]) == ["third story", "third begins, and ends."]
    # Whatever is left of the deleted one doesn't bring it back.
    gw.list_chats()
    assert not sessions.load(chats[1])
    assert ask(gw, "/api/chat", {"message": "hello?", "chat": chats[1]})[0] == 409


def marks(gw: Gateway) -> dict[str, str]:
    """What the list of chats says beside them, told twice: with the list, and alone."""
    alone = ask(gw, "/api/chats/marks")[1]["marks"]
    listed = {chat["id"]: chat["mark"] for chat in gw.list_chats() if chat["mark"]}
    assert listed == alone
    return alone


def test_the_list_says_what_goes_on_in_a_chat_that_was_left(gw, model, monkeypatch) -> None:
    chat, page = gw.session["id"], send(gw, "write it down")
    page.first("user")
    new_chat(gw)
    page.leave()
    assert marks(gw) == {chat: "answering"}
    model.say(write_file("a.txt"))
    until(lambda: gw.chat_marks() == {chat: "waiting"})
    assert marks(gw) == {chat: "waiting"}
    (prompt,) = gw.waiting()
    ask(gw, "/api/permission", {"id": prompt, "answer": "yes"})
    until(lambda: gw.chat_marks() == {chat: "answering"})

    # Nothing in between: a window that looked just then would never look again.
    at_the_end, store = [], gw._save_after_turn
    monkeypatch.setattr(
        gw, "_save_after_turn", lambda *a: (at_the_end.append(gw.chat_marks()), store(*a))
    )
    model.say("Done.", None)
    until(lambda: gw.chat_marks() == {chat: "new"})
    assert at_the_end == [{chat: "answering"}] and marks(gw) == {chat: "new"}
    open_chat(gw, chat)
    assert marks(gw) == {}


def done(gw: Gateway) -> list[tuple[str, str]]:
    """What is said about replies that are done, when the reply's thread has got that far."""
    until(lambda: not gw.is_busy() and not writers())
    return [(news["title"], news["body"]) for news in gw.unnoticed().values()]


def test_a_long_reply_that_is_done_is_said_to_whoever_does_something_else(
    gw, model, monkeypatch
) -> None:
    """A model on the person's own computer can take minutes, and nothing said that it was done."""
    chat = gw.session["id"]
    gw.session["title"] = "Paint for the bathroom ceiling"
    page = send(gw, "which paint?")
    model.say("**Any** that is\n\n| Paint | Price |\n|---|---|\n", None)
    page.ends()
    assert done(gw) == [], "they sat there and waited for this one"

    monkeypatch.setattr(gateway_module, "LONG_REPLY", 0.3)
    page = send(gw, "and which is the best?")
    page.first("user")
    assert ask(gw, f"/api/background?chat={chat}&looking=1")[0] == 200
    time.sleep(0.3)
    model.say("## In short\n\n**Matt** paint.\n\n```hud\n{}\n```\n| a | b |\n|---|---|", None)
    page.ends()
    said = [("“Paint for the bathroom…” is answered", "In short Matt paint.")]
    assert done(gw) == said, "they looked while it was being written, and not since"
    assert next(iter(gw.unnoticed().values()))["chat"] == chat
    # Another page than the app's window can have it before somebody: one in Chrome's side panel.
    ask(gw, f"/api/background?chat={chat}")
    assert done(gw) == said, "nobody looks at that page"
    ask(gw, f"/api/background?chat={chat}&looking=1")
    assert done(gw) == []


def test_only_the_end_of_all_that_was_asked_is_said(gw, model, monkeypatch) -> None:
    monkeypatch.setattr(gateway_module, "LONG_REPLY", 0.3)
    page = send(gw, "one")
    page.first("user")
    time.sleep(0.3)
    model.say("First.", None)
    page.ends()
    # The page sends the message that waited as soon as the reply before it has ended.
    page = send(gw, "two")
    model.say("Second.", None)
    page.ends()
    assert done(gw) == [("“one” is answered", "Second.")], "though that one took no time"

    page = send(gw, "three")
    page.first("user")
    time.sleep(0.3)
    ask(gw, "/api/abort", {})
    page.ends()
    assert done(gw) == [], "who stopped it knows"


def test_a_long_reply_that_failed_is_said_as_well(gw, model, monkeypatch) -> None:
    monkeypatch.setattr(gateway_module, "LONG_REPLY", 0.3)

    def fails(**_options):
        time.sleep(0.3)
        raise OllamaError("Ollama ran out of memory.", retry=False)

    monkeypatch.setattr(model, "chat_stream_assembled", fails)
    gw.session["title"] = "Paint"
    send(gw, "which paint?").ends()
    assert done(gw) == [("“Paint” wasn't answered", "Ollama ran out of memory.")]


def test_a_reply_that_a_window_has_shown_to_the_end_is_not_new(gw, model) -> None:
    chat, page = gw.session["id"], send(gw, "tell me a story")
    model.say("Once ")
    until(lambda: page.text() == "Once ")
    page.leave()
    back = join(gw, chat)
    until(lambda: back.text() == "Once ")
    model.say("upon a time.", None)
    back.ends()
    until(lambda: not gw.is_busy())
    assert marks(gw) == {}


def test_a_new_reply_is_marked_until_it_is_seen_or_deleted(gw, model, tmp_path) -> None:
    chats = []
    for words in ("first", "second"):
        chats.append(gw.session["id"])
        model.say("The ", to=words)
        page = send(gw, f"{words} story")
        page.first("delta")
        new_chat(gw)
        page.leave()
        model.say("end.", None, to=words)
    until(lambda: gw.chat_marks() == dict.fromkeys(chats, "new"))

    # The computer was off since: a mark that is gone by then has told nobody.
    until(lambda: len(storage.texts("chats_unseen")) == 2)
    later = Gateway(Agent(model, "test", tmp_path / "work"), {}, port=0)
    assert later.chat_marks() == dict.fromkeys(chats, "new")
    assert "chats_unseen" not in later.export_everything()["store"]
    sessions.delete(chats[0])  # in the terminal
    later.list_chats()
    assert later.chat_marks() == {chats[1]: "new"}
    assert [chat for chat, _ in storage.texts("chats_unseen")] == [chats[1]]


def test_one_chat_waits_for_somebody_and_the_computer_stays_awake_for_the_other(gw, model) -> None:
    # Windows would have put it to sleep in the middle of the second reply.
    first = send(gw, "first, write it down")
    model.say(write_file("a.txt"), to="first")
    prompt = first.first("permission")["id"]
    assert not gw.works_alone()
    new_chat(gw)
    model.say("The ", to="second")
    second = send(gw, "second story")
    second.first("delta")
    assert gw.works_alone()
    model.say("end.", None, to="second")
    second.ends()
    until(lambda: not gw.works_alone())
    ask(gw, "/api/permission", {"id": prompt, "answer": "no"})
    until(gw.works_alone)
    model.say("Then not.", None, to="first")
    first.ends()


def test_a_chat_is_put_away_when_nobody_needs_it_and_comes_back_as_it_was(gw, model) -> None:
    chat, page = gw.session["id"], send(gw, "tell me a story")
    page.first("user")
    todos = [{"content": "find an ending", "status": "pending"}]
    gw.engine.state.update(todos=todos)
    new_chat(gw)
    assert len(gw._chats) == 2
    model.say("Once upon a time.", None)
    page.ends()
    until(lambda: not gw.is_busy())
    ask(gw, "/api/bootstrap")
    assert list(gw._chats) == [gw.session["id"]] != [chat]

    open_chat(gw, chat)
    assert gw.engine.state.todos == todos
    assert [m["content"] for m in gw.engine.messages[1:]] == [
        "tell me a story",
        "Once upon a time.",
    ]


def test_the_checklist_of_a_chat_is_still_there_after_a_restart(gw, model) -> None:
    chat, page = gw.session["id"], send(gw, "tell me a story")
    page.first("user")
    todos = [{"text": "find an ending", "status": "pending", "by": "user"}]
    gw.engine.state.update(todos=todos)
    model.say("Once upon a time.", None)
    page.ends()
    new_chat(gw)
    until(lambda: not gw.is_busy())
    ask(gw, "/api/bootstrap")
    gw._left.clear()  # it was only kept in memory
    open_chat(gw, chat)
    assert gw.engine.state.todos == todos


def test_a_chat_is_in_memory_once_however_many_ask_for_it(gw) -> None:
    # Two copies would each know half of what is said in it, and the later one saved would win.
    kept = sessions.make("test")
    kept["messages"] = [{"role": "user", "content": "hello"}]
    sessions.save(kept)
    found: list = []
    asking = [
        threading.Thread(target=lambda: found.append(gw._find_chat(kept["id"]))) for _ in range(8)
    ]
    for thread in asking:
        thread.start()
    for thread in asking:
        thread.join()
    assert len(found) == 8 and all(chat is found[0] for chat in found)

    # One that was put away between finding it and using it is not a second copy either.
    gw._let_go(found[0])
    current = gw._find_chat(kept["id"])
    assert current is not found[0]
    for take in (gw._claim, gw._interrupt_turn):
        assert take(found[0]) is current
        current.lock.release()
    assert gw._show(found[0]) is current is gw._open


def test_a_message_from_the_phone_is_answered_where_the_chat_works(gw, model, tmp_path) -> None:
    # "Use my site folder" moves a chat, and a phone's message was still answered in the folder
    # the app began in.
    site = tmp_path / "work" / "site"
    site.mkdir()
    moved = sessions.make("test")
    moved["messages"] = [{"role": "user", "content": "use my site folder"}]
    moved["workspace"] = str(site)
    sessions.save(moved)
    page = Page(gw, "POST", "/api/chat", {"id": moved["id"], "message": "write it down"})
    model.say(write_file("a.txt"))
    assert ask(gw, "/api/permission", {"id": page.first("permission")["id"], "answer": "yes"})
    model.say("Done.", None)
    page.ends()
    assert (site / "a.txt").exists() and not (tmp_path / "work" / "a.txt").exists()
    # And the chat that is open on the computer stays open.
    assert gw.session["id"] != moved["id"]


def test_a_message_that_is_sent_twice_is_answered_once(gw, model) -> None:
    # A waiting message is known to every window of a browser, and each of them can send it.
    page, chat = send(gw, "tell me a story", reply="one"), gw.session["id"]
    model.say("Once ")
    until(lambda: page.text() == "Once ")
    again = send(gw, "tell me a story", reply="one", chat=chat)
    until(lambda: again.text() == "Once ")
    model.say("upon a time.", None)
    page.ends()
    again.ends()
    model.say("Another.", None)
    send(gw, "another", reply="two").ends()
    late = send(gw, "tell me a story", reply="one", chat=chat)
    late.thread.join(5)
    assert (late.status, late.answer["code"]) == (409, "sent")
    assert saved(chat) == ["tell me a story", "Once upon a time.", "another", "Another."]


def test_a_waiting_message_goes_out_in_the_chat_that_was_left(gw, model) -> None:
    model.say("Once upon a time.", None)
    chat, page = gw.session["id"], send(gw, "tell me a story")
    page.ends()
    shown = new_chat(gw)
    model.say("And then the end.", None)
    page = send(gw, "and then?", chat=chat, away=True)
    page.ends()
    until(lambda: not gw.is_busy())
    assert saved(chat)[-2:] == ["and then?", "And then the end."]
    assert gw.session["id"] == shown, "the chat on the screen stays open"


def test_a_waiting_message_does_not_follow_a_reply_that_was_stopped(gw, model) -> None:
    chat, page = gw.session["id"], send(gw, "tell me a story")
    model.say("Once ")
    until(lambda: page.text() == "Once ")
    new_chat(gw)
    ask(gw, "/api/abort", {"chat": chat})
    page.ends()
    late = {"message": "and then?", "chat": chat, "away": True, "reply": "the next one"}
    status, answer = ask(gw, "/api/chat", late)
    assert (status, answer["code"]) == (409, "held")
    # It holds nothing up: the person can send it, under the same name.
    model.say(None, "The end.", None)
    page = send(gw, "and then?", chat=chat, reply="the next one")
    page.ends()
    assert saved(chat)[-2:] == ["and then?", "The end."]


@pytest.mark.parametrize("done", [False, True])
def test_two_windows_send_a_waiting_message_in_the_same_moment(
    gw, model, monkeypatch, done
) -> None:
    # Neither knew of the other's when it looked, and the later one waited for the first to be
    # answered and was answered as well.
    claim, other = gw._claim, []

    def overtaken(chat, *more):
        monkeypatch.setattr(gw, "_claim", claim)
        other.append(send(gw, "hello?", reply="one name"))
        other[0].first("user")
        if done:
            model.say("Hi.", None)
            other[0].ends()
        return claim(chat, *more)

    monkeypatch.setattr(gw, "_claim", overtaken)
    page = send(gw, "hello?", reply="one name")
    if not done:
        page.first("user")
        model.say("Hi.", None)
    page.ends()
    other[0].ends()
    assert page.text() == other[0].text() == "Hi." and model.asked == ["hello?"]
    until(lambda: not gw._turn_lock.locked())  # it is given back


def test_a_model_is_for_the_chat_it_was_chosen_in_although_that_is_left_at_once(
    gw, model, monkeypatch
) -> None:
    # Looking the model up takes a moment, and the choice went to the chat that was open by then: that
    # window named one model and another one answered, and the chat it was for kept its old one.
    first = gw.session["id"]
    model.say("Once upon a time.", None)
    send(gw, "tell me a story").ends()
    second = new_chat(gw)
    model.say("Hi.", None)
    send(gw, "hello").ends()
    ask(gw, "/api/chats/load", {"id": first})
    looking, found = threading.Event(), threading.Event()

    def why_not(_spec):
        looking.set()
        assert found.wait(10)
        return ""

    monkeypatch.setattr(gw, "_why_not", why_not)
    said: list = []
    wish = {"model": "other:1b", "chat": first}
    choice = threading.Thread(target=lambda: said.append(ask(gw, "/api/model", wish)))
    choice.start()
    assert looking.wait(5)
    ask(gw, "/api/chats/load", {"id": second})
    found.set()
    choice.join(10)

    assert said == [(200, {"model": "other:1b"})]
    now = [ask(gw, f"/api/bootstrap?chat={chat}")[1]["model"] for chat in (first, second)]
    assert now == ["other:1b", "test"]
    assert gw.session["id"] == second
    assert (sessions.load(first) or {})["model"] == "other:1b", "also after a restart"


def test_a_window_says_which_chat_it_shows(gw, model, tmp_path) -> None:
    # With two windows, a reload came back with the other one's chat, and so did the meter, a file
    # that was added and the model that was chosen.
    model.say("Once upon a time.", None)
    first, page = gw.session["id"], send(gw, "tell me a story")
    page.ends()
    second = new_chat(gw)
    model.say("Hi.", None)
    send(gw, "hello").ends()

    begun = ask(gw, f"/api/bootstrap?chat={first}")[1]
    assert begun["current"]["id"] == first and len(begun["current"]["messages"]) == 2
    assert ask(gw, f"/api/context?chat={first}")[1]["id"] == first
    file = {"name": "a.txt", "data": "aGk=", "chat": first}
    assert f"/{first}/" in ask(gw, "/api/upload", file)[1]["path"]
    assert gw.session["id"] == second, "looking opens nothing"
    assert ask(gw, "/api/chats/shown", {"chat": first})[0] == 200
    assert gw.session["id"] == first
    # Deleted in another window, or a new chat that never had a message.
    ask(gw, "/api/chats/delete", {"id": first})
    assert ask(gw, f"/api/bootstrap?chat={first}")[1]["current"]["id"] == gw.session["id"]
    empty = ask(gw, "/api/bootstrap?chat=0123456789ab&empty=1")[1]["current"]
    assert (empty["id"], empty["messages"]) == ("0123456789ab", [])


def test_what_the_chats_have_in_common_counts_in_all_of_them_at_once(gw, model) -> None:
    first, page = gw._open, send(gw, "first story")
    page.first("user")
    new_chat(gw)
    ask(gw, "/api/settings", {"yolo": True})
    ask(gw, "/api/effort", {"effort": "high"})
    for state in (first.engine.state, gw.engine.state):
        assert state.yolo and state.effort == "high"
    gw.engine.state.update(plan_mode=True, workspace=Path("/elsewhere"))
    assert not first.engine.state.plan_mode and first.engine.state.workspace != Path("/elsewhere")


def test_quitting_ends_every_reply_and_keeps_what_there_is_of_it(gw, model) -> None:
    assert gw.replies_warning() == ""
    chats, pages, asked_first = [], [], []
    for words in ("first", "second"):
        chats.append(gw.session["id"])
        pages.append(send(gw, f"{words} story"))
        model.say(f"{words} begins", to=words)
        until(lambda: pages[-1].text().endswith("begins"))
        asked_first.append(gw.replies_warning())
        new_chat(gw)
    assert asked_first == [
        'The reply in "first story" isn\'t finished. If you quit now, it ends there.',
        '2 replies aren\'t finished: in "first story" and "second story". '
        "If you quit now, they end there.",
    ]
    model.say(" and goes on", to="first")
    model.say(" and goes on", to="second")
    gw.end_replies()
    for chat, words in zip(chats, ("first", "second")):
        asked, answer = saved(chat)
        assert asked == f"{words} story" and answer.startswith(f"{words} begins")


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


def test_what_fails_before_a_reply_begins_does_not_lock_the_chat(gw, model, monkeypatch) -> None:
    # Every later message was refused as "still working" until the app was started again.
    model.say("Hi.", None)
    send(gw, "hello").ends()
    until(lambda: not gw.is_busy())
    catch_up = gw._catch_up
    monkeypatch.setattr(gw, "_catch_up", lambda chat: 1 / 0)
    message_id = gw.engine.messages[1]["_id"]
    for path, body in (
        ("/api/chat", {"message": "and now?"}),
        ("/api/chat/edit", {"id": message_id, "index": 0, "message": "hello?"}),
    ):
        page = Page(gw, "POST", path, body)
        page.ends()
        assert page.first("error")["code"] == "other"
        assert not gw.is_busy()
    monkeypatch.setattr(gw, "_catch_up", catch_up)
    assert saved(gw.session["id"]) == ["hello", "Hi."]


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
