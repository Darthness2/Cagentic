"""Leaving a reply and coming back to it, in a real browser.

A reply went with the page: a reload, a closed window or another chat ended it, and a window that
was opened during one showed neither the reply nor a way to stop it or to answer what it asked.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import contextlib
import os
import socket
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaError  # noqa: E402

PORT = 18983


class Storyteller:
    """Writes the first half of an answer, and the second once the test lets it (`go`).

    A message with "write" in it asks for a file first, one with "ask" for a colour, one with "run"
    for a command that takes a while, and one with "plan" for a yes to a plan. One with "break" fails
    after the first half."""

    host = "http://127.0.0.1:1"

    def __init__(self) -> None:
        self._gates: dict[str, threading.Event] = {}
        self.asked: list[str] = []
        self.turn = contextlib.nullcontext()  # a lock: it answers one chat after the other

    def gate(self, message: str) -> threading.Event:
        return self._gates.setdefault(message, threading.Event())

    def go(self, message: str) -> None:
        self.gate(message).set()

    def list_models(self):
        return ["test-model"]

    def list_models_detailed(self):
        return [{"name": "test-model", "size": 5}]

    def loaded_models(self, **_k):
        return []

    def load(self, *_a, **_k):
        return {}

    def chat(self, model=None, messages=(), **_k):
        return {"content": "About " + str(messages[-1]["content"]).rsplit("user: ", 1)[-1]}

    def chat_stream(self, *_a, **_k):
        yield ""

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        said = [str(m["content"]) for m in messages if m["role"] == "user"][-1]
        self.asked.append(said)
        text, calls = "", []
        if messages[-1]["role"] != "tool" and "write" in said:
            calls = [{"name": "write_file", "arguments": {"path": "a.txt", "content": "hello"}}]
        elif messages[-1]["role"] != "tool" and "ask" in said:
            calls = [{"name": "ask_user_question", "arguments": {"question": "Which colour?"}}]
        elif messages[-1]["role"] != "tool" and "run" in said:
            calls = [{"name": "run_bash", "arguments": {"command": "sleep 3"}}]
        elif messages[-1]["role"] != "tool" and "plan" in said:
            calls = [{"name": "exit_plan_mode", "arguments": {"plan": "1. Pack\n2. Drive"}}]
        else:
            with self.turn:
                yield "thinking", "Let me see."
                text = f"First of {said}. "
                yield "delta", text
                self.gate(said).wait(30)
                if "break" in said:
                    raise OllamaError("model runner has unexpectedly stopped")
                yield "delta", "And the rest."
                text += "And the rest."
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [{"function": call} for call in calls]
        yield "done", {"message": message}


@pytest.fixture()
def model():
    return Storyteller()


@pytest.fixture()
def app(tmp_path, monkeypatch, model):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: model)
    agent = Agent(model, "test-model", tmp_path, stream=True)
    gw = Gateway(agent, {"model": "test-model", "gateway": {"port": PORT}}, port=PORT)
    monkeypatch.setattr(gw, "_model_for_chat", lambda spec: spec)
    assert gw.start()
    try:
        yield gw
    finally:
        for gate in model._gates.values():
            gate.set()
        gw.end_replies()
        gw.stop()


@pytest.fixture()
def window(app):
    """Opens a window on the app; each call is another one."""
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        errors: list[str] = []

        def another():
            page = browser.new_context().new_page()
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{app.port}/")
            page.wait_for_selector("#input:enabled")
            return page

        yield another
        browser.close()
        assert errors == []


class Line:
    """The connections of all windows to the app. The browser cuts them when the computer goes to
    sleep; `set_offline` only refuses new ones, and a reply went on under it."""

    def __init__(self, server) -> None:
        self._open: list[socket.socket] = []
        self._cut = False
        self._server, self._take = server, server.process_request

    def process_request(self, request, address) -> None:
        if self._cut:
            self._server.shutdown_request(request)
            return
        self._open.append(request)
        self._take(request, address)

    def cut(self) -> None:
        self._cut = True
        for connection in self._open:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)

    def mend(self) -> None:
        self._cut = False


@pytest.fixture()
def line(app, monkeypatch):
    line = Line(app._server)
    monkeypatch.setattr(app._server, "process_request", line.process_request)
    return line


def until(read, wanted, seconds=10.0):
    """Wait for `read()` to be `wanted`, and fail with what it was instead."""
    end = time.monotonic() + seconds
    while read() != wanted and time.monotonic() < end:
        time.sleep(0.05)
    assert read() == wanted


def send(page, text):
    page.fill("#input", text)
    page.press("#input", "Enter")
    page.wait_for_selector(f".msg-row.user:has-text('{text}')")


def open_chat(page, title):
    page.click(f"#sessionList .ci-title:has-text('{title}')")
    until(lambda: page.locator(".msg-row.user").first.inner_text().startswith(title), True)


def new_chat(page):
    page.click("#sidebarNewChatBtn")
    page.wait_for_selector(".j-empty")


def reply(page):
    """What the last reply says so far."""
    rows = page.locator(".msg-row.assistant .msg-body")
    return rows.last.inner_text() if rows.count() else ""


def answering(page):
    return page.locator("#stopBtn").is_visible()


def saved(title):
    """What the chat of that name holds in the store."""
    named = {chat["title"]: chat["id"] for chat in sessions.list_all()}
    assert title in named
    return [m["content"] for m in sessions.load(named[title])["messages"]]


def test_a_reload_finds_the_reply_where_it_is(model, window):
    page = window()
    send(page, "a tale")
    until(lambda: reply(page), "First of a tale.")
    page.reload()
    until(lambda: reply(page), "First of a tale.")
    assert answering(page) and page.inner_text(".think-label").startswith("Thought")
    model.go("a tale")
    until(lambda: reply(page), "First of a tale. And the rest.")
    until(lambda: answering(page), False)
    assert model.asked == ["a tale"]


def test_a_reply_goes_on_while_no_window_is_open(app, model, window):
    page = window()
    send(page, "a tale")
    until(lambda: reply(page), "First of a tale.")
    page.close()
    time.sleep(1)
    model.go("a tale")
    until(app.is_busy, False)
    assert saved("a tale") == ["a tale", "First of a tale. And the rest."]
    again = window()
    until(lambda: reply(again), "First of a tale. And the rest.")
    assert not answering(again)


def test_what_a_reply_asks_can_be_answered_in_another_window(app, model, window, tmp_path):
    here = window()
    send(here, "write it down")
    here.wait_for_selector(".perm-box .yes")
    there = window()
    there.click(".perm-box .yes")
    # The card goes here too, without a click of its own.
    until(lambda: here.locator(".perm-box").count(), 0)
    model.go("write it down")
    for page in (here, there):
        until(lambda page=page: reply(page), "First of write it down. And the rest.")
        assert page.locator(".perm-box").count() == 0
    assert (tmp_path / "a.txt").read_text() == "hello"


def versions(page):
    return page.locator(".msg-row .versions").all_inner_texts()


def test_an_answer_that_was_asked_for_again_is_the_second_one_after_a_reload(app, model, window):
    here = window()
    send(here, "a tale")
    model.go("a tale")
    until(lambda: answering(here), False)
    model.gate("a tale").clear()
    here.hover(".msg-row.assistant")
    here.click('.msg-row.assistant [data-act="regen"]')
    until(lambda: reply(here), "First of a tale.")
    here.reload()
    # The first answer is out of sight while the second is written, and nothing counts them yet.
    until(lambda: reply(here), "First of a tale.")
    assert here.locator(".msg-row").count() == 2 and versions(here) == [] and answering(here)
    model.go("a tale")
    until(lambda: versions(here), ["2/2"])
    assert reply(here) == "First of a tale. And the rest."
    here.click('.versions [aria-label="Earlier reply"]')
    until(lambda: versions(here), ["1/2"])

    # Asked for again, and another chat is open when it is done.
    model.gate("a tale").clear()
    here.hover(".msg-row.assistant")
    here.click('.msg-row.assistant [data-act="regen"]')
    until(lambda: reply(here), "First of a tale.")
    new_chat(here)
    model.go("a tale")
    until(app.is_busy, False)
    open_chat(here, "a tale")
    until(lambda: versions(here), ["3/3"])


def test_a_second_answer_that_was_stopped_leads_back_to_the_first(model, window):
    # The arrows come with the end of the reply, and after Stop the page didn't hear that any more:
    # the first answer seemed to be gone for good.
    page = window()
    send(page, "a tale")
    model.go("a tale")
    until(lambda: answering(page), False)
    model.gate("a tale").clear()
    page.hover(".msg-row.assistant")
    page.click('.msg-row.assistant [data-act="regen"]')
    until(lambda: reply(page), "First of a tale.")
    page.click("#stopBtn")
    until(lambda: versions(page), ["2/2"])
    assert not answering(page)
    page.click('.versions [aria-label="Earlier reply"]')
    until(lambda: reply(page), "First of a tale. And the rest.")


def test_what_was_written_until_the_stop_got_there_is_shown(model, window):
    # The page let go of the reply first. What the model wrote in that moment was in the chat, and on
    # the page only after a reload, and a reply that was done by then stood there as stopped.
    page = window()
    page.evaluate(
        """() => { const ask = window.fetch; window.fetch = async (url, how) => {
          if (url === '/api/abort') await new Promise(go => setTimeout(go, 500));
          return ask(url, how); }; }"""
    )
    send(page, "a tale")
    until(lambda: reply(page), "First of a tale.")
    page.click("#stopBtn")
    model.go("a tale")
    until(lambda: answering(page), False)
    assert reply(page) == "First of a tale. And the rest."
    assert page.locator(".note-row").count() == 0


def to_front(page):
    """The person comes to this window, some seconds after they were last in it."""
    page.evaluate("_caughtUpAt = 0; window.dispatchEvent(new Event('focus'))")
    page.wait_for_timeout(600)


def test_a_window_shows_what_another_one_has_done_to_its_chat(app, model, window):
    # Asked again, or another version, and the number of messages is the same: the other window kept
    # an answer that was no longer in the chat, and could do nothing with it.
    here = window()
    send(here, "a tale")
    model.go("a tale")
    until(lambda: answering(here), False)
    there = window()
    assert versions(there) == []
    for page, arrows in ((here, ["2/2"]), (there, ["3/3"])):
        to_front(page)
        page.hover(".msg-row.assistant")
        page.click('.msg-row.assistant [data-act="regen"]')
        until(lambda page=page, arrows=arrows: versions(page), arrows)
    to_front(here)
    until(lambda: versions(here), ["3/3"])
    there.click('.versions [aria-label="Earlier reply"]')
    until(lambda: versions(there), ["2/3"])

    # Not in front when it changed, and used before it could look: it is told, and nothing is done
    # to the version that is there now.
    asked = len(model.asked)
    here.hover(".msg-row.assistant")
    here.click('.msg-row.assistant [data-act="regen"]')
    here.wait_for_selector(".note-row.err:has-text('changed in another window')")
    assert versions(here) == ["2/3"] and not answering(here) and len(model.asked) == asked


def test_a_message_from_another_window_is_seen_before_one_from_here(model, window):
    """Only the last question was compared, so the one just before it stayed unseen for good."""

    def ask(page, text):
        send(page, text)
        model.go(text)
        until(lambda: answering(page), False)

    here = window()
    ask(here, "first")
    ask(window(), "from there")
    ask(here, "from here")
    to_front(here)
    until(
        lambda: here.locator(".user-message-text").all_inner_texts(),
        ["first", "from there", "from here"],
    )


def test_a_chat_that_was_deleted_elsewhere_is_left_for_a_new_one(app, model, window):
    """Its messages stood there all the same, and every Enter said once more that it is gone."""
    said = ".note-row:has-text('deleted in another window. This is a new one')"
    here, box = window(), "#input"
    for how in ("sent", "looked at"):
        send(here, f"a tale {how}")
        model.go(f"a tale {how}")
        until(lambda: answering(here), False)
        until(lambda: here.evaluate("state.chats.some(c => c.id === state.currentId)"), True)
        here.fill(box, "and tomorrow?")
        app.delete_chat(here.evaluate("state.currentId"))
        if how == "sent":
            here.press(box, "Enter")
        else:
            to_front(here)
        here.wait_for_selector(said)
        assert here.input_value(box) == "and tomorrow?" and here.locator(".msg-row").count() == 0
    # And that is a chat like any other.
    model.go("and tomorrow?")
    here.press(box, "Enter")
    until(lambda: reply(here), "First of and tomorrow?. And the rest.")
    assert here.locator(said).count() == 0


def test_a_question_waits_for_the_next_window(model, window):
    page = window()
    send(page, "ask me")
    page.wait_for_selector(".ask-box .ask-input")
    page.close()
    page = window()
    page.wait_for_selector(".ask-box:not(.fresh)")  # a card that has just come takes no answer
    page.fill(".ask-box .ask-input", "Blue")
    page.press(".ask-box .ask-input", "Enter")
    page.reload()
    page.wait_for_selector(".perm-box.decided:has-text('Blue')")
    model.go("ask me")
    until(lambda: reply(page), "First of ask me. And the rest.")


def test_the_plan_that_was_agreed_on_is_still_there_after_a_reload(app, model, window):
    app.engine.state.update(plan_mode=True)
    page = window()
    send(page, "plan the move")
    page.click(".perm-box .yes")
    until(lambda: reply(page), "First of plan the move.")
    page.reload()
    until(lambda: reply(page), "First of plan the move.")
    assert page.locator(".plan-kept li").all_inner_texts() == ["Pack", "Drive"]
    assert page.inner_text(".plan-kept-head span") == "Approved"
    assert page.locator(".perm-box").count() == 0


def test_the_time_a_step_takes_begins_with_the_answer(app, window):
    """After a reload the time that the card had waited was the command's own."""
    page = window()
    send(page, "run it")
    page.wait_for_selector(".perm-box .yes")
    app.reply_in("").began -= 60  # the card has been there for a minute
    page.click(".perm-box .yes")
    page.wait_for_selector(".thinking-label:has-text('Running')")
    page.reload()
    page.wait_for_selector(".thinking-label:has-text('Running')")
    assert "m" not in page.inner_text(".thinking-timer")


def test_stop_in_one_window_is_stop_in_all_of_them(model, window):
    here = window()
    send(here, "a tale")
    until(lambda: reply(here), "First of a tale.")
    there = window()
    until(lambda: reply(there), "First of a tale.")
    there.click("#stopBtn")
    for page in (here, there):
        page.wait_for_selector(".ending:has-text('This reply was stopped.')")
        assert not answering(page)


@pytest.mark.parametrize("away", [0, 2], ids=["for a moment", "for seconds"])
def test_a_connection_that_breaks_costs_nothing(app, model, window, line, away):
    # When the second try failed as well, the window said that the app isn't responding and left it
    # at that, with the message box off, though the app was there and went on with the reply.
    page = window()
    send(page, "a tale")
    until(lambda: reply(page), "First of a tale.")
    page.fill("#input", "typed meanwhile")
    line.cut()
    if away:
        page.wait_for_selector(".note-row:has-text('isn\u2019t responding')")
        time.sleep(away)
    line.mend()
    model.go("a tale")
    until(lambda: reply(page), "First of a tale. And the rest.")
    until(lambda: answering(page), False)
    assert page.locator(".note-row").count() == 0
    assert page.is_enabled("#input") and page.input_value("#input") == "typed meanwhile"


# -- another chat ------------------------------------------------------------------------------


def test_a_reply_goes_on_while_another_chat_is_open(app, model, window):
    page = window()
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    new_chat(page)
    assert not answering(page) and page.input_value("#input") == ""
    assert page.evaluate("document.activeElement.id") == "input"
    send(page, "tale two")
    until(lambda: reply(page), "First of tale two.")

    # Both are being written. Each has its own Stop, and what comes is drawn where it belongs.
    open_chat(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    assert answering(page) and page.inner_text(".think-label").startswith("Thought")
    model.go("tale one")
    until(lambda: reply(page), "First of tale one. And the rest.")
    until(lambda: answering(page), False)
    open_chat(page, "tale two")
    until(lambda: reply(page), "First of tale two.")
    page.click("#stopBtn")
    page.wait_for_selector(".ending:has-text('This reply was stopped.')")
    until(app.is_busy, False)
    assert saved("tale one") == ["tale one", "First of tale one. And the rest."]
    assert saved("tale two") == ["tale two", "First of tale two."]


def test_a_reply_that_ended_meanwhile_is_all_there(app, model, window):
    page = window()
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    new_chat(page)
    model.go("tale one")
    until(app.is_busy, False)
    open_chat(page, "tale one")
    until(lambda: reply(page), "First of tale one. And the rest.")
    assert not answering(page) and page.locator(".note-row").count() == 0


def test_an_approval_waits_in_its_own_chat(model, window, tmp_path):
    page = window()
    send(page, "write it down")
    page.wait_for_selector(".perm-box .yes")
    new_chat(page)
    assert page.locator(".perm-box").count() == 0
    open_chat(page, "write it down")
    page.click(".perm-box .yes")
    model.go("write it down")
    until(lambda: reply(page), "First of write it down. And the rest.")
    assert (tmp_path / "a.txt").read_text() == "hello"


def send_and_leave(page, text):
    page.fill("#input", text)
    page.evaluate(
        "() => { document.querySelector('#send').click();"
        " document.querySelector('#sidebarNewChatBtn').click(); }"
    )
    page.wait_for_selector(".j-empty")


def test_a_message_that_is_sent_and_left_at_once_is_answered(app, model, window):
    page = window()
    send_and_leave(page, "tale one")
    model.go("tale one")
    until(lambda: model.asked, ["tale one"])
    until(app.is_busy, False)
    assert saved("tale one") == ["tale one", "First of tale one. And the rest."]
    assert page.input_value("#input") == "" and page.locator(".j-empty").count() == 1


@pytest.mark.parametrize("late", [0, 2], ids=["soon", "late"])
def test_a_chat_that_was_left_at_once_is_in_the_list(app, model, window, late):
    # The message got there after the new chat had been made, and its reply was done before the page
    # looked: "No chats yet".
    page, on_its_way = window(), []
    page.route("**/api/chat", lambda route: on_its_way.append(route))
    model.go("tale one")
    send_and_leave(page, "tale one")
    page.wait_for_timeout(late * 1000)
    on_its_way[0].continue_()
    until(lambda: page.locator("#sessionList .ci-title").all_inner_texts(), ["tale one"])
    until(lambda: mark(page, "tale one"), "New reply")


def test_a_deleted_chat_takes_only_its_own_reply_and_leaves_an_empty_one(app, model, window):
    page = window()
    for title in ("tale one", "tale two", "tale three"):
        send(page, title)
        until(lambda title=title: reply(page), f"First of {title}.")
        if title != "tale three":
            new_chat(page)

    def delete(title):
        page.click(f"[aria-label='Open menu for {title}']")
        page.click("[data-action='delete']")
        page.click("#confirmOk")
        until(lambda: page.locator(".ci-title", has_text=title).count(), 0)

    delete("tale one")
    assert answering(page) and reply(page) == "First of tale three."
    delete("tale three")
    page.wait_for_selector(".j-empty")
    until(lambda: page.evaluate("document.activeElement.id"), "input")
    assert not answering(page)
    model.go("tale two")
    until(app.is_busy, False)
    assert [chat["title"] for chat in sessions.list_all()] == ["tale two"]
    assert saved("tale two")[-1] == "First of tale two. And the rest."


def test_after_a_reload_each_window_shows_its_own_chat(model, window):
    here = window()
    send(here, "tale one")
    until(lambda: reply(here), "First of tale one.")
    there = window()
    new_chat(there)
    send(there, "tale two")
    until(lambda: reply(there), "First of tale two.")
    here.reload()
    until(lambda: reply(here), "First of tale one.")
    assert answering(here)


def test_a_message_waits_for_the_reply_another_window_asked_for(app, model, window):
    here, there = window(), window()  # the same empty chat
    send(here, "tale one")
    until(lambda: reply(here), "First of tale one.")
    there.fill("#input", "tale two")
    there.press("#input", "Enter")
    # It was refused, with a red line, and nothing showed what the chat was busy with.
    there.wait_for_selector(".queue-row:has-text('tale two')")
    until(lambda: reply(there), "First of tale one.")
    assert there.locator(".note-row").count() == 0
    model.go("tale one")
    until(lambda: reply(there), "First of tale two.")
    model.go("tale two")
    until(app.is_busy, False)
    assert [text for text in saved("tale one") if "First" not in text] == ["tale one", "tale two"]


# -- messages that wait ------------------------------------------------------------------------


def waits(page):
    """The messages above the box."""
    return page.locator(".queue-row .queue-text").all_inner_texts()


def test_a_waiting_message_goes_out_while_another_chat_is_open(app, model, window):
    page = window()
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    for text in ("tale two", "tale three"):
        page.fill("#input", text)
        page.press("#input", "Enter")
    new_chat(page)
    assert waits(page) == []  # they are for the other chat
    open_chat(page, "tale one")
    assert waits(page) == ["tale two", "tale three"]
    new_chat(page)
    for title in ("tale one", "tale two"):
        model.go(title)
    until(lambda: model.asked, ["tale one", "tale two", "tale three"])
    open_chat(page, "tale one")
    until(lambda: reply(page), "First of tale three.")
    assert waits(page) == [] and page.input_value("#input") == ""
    model.go("tale three")
    until(app.is_busy, False)
    assert [text for text in saved("tale one") if "First" not in text] == model.asked


def test_a_message_that_waits_for_a_model_goes_out_though_its_chat_was_left(
    app, model, window, monkeypatch
):
    """It said "Sent when Qwen3 8B is ready", was refused as soon as its chat was left, because there
    was no model yet, and lay in the box there when the chat was opened again."""
    page = window()
    for tale in ("tale one", "tale two"):
        model.go(tale)
        send(page, tale)
        until(lambda tale=tale: reply(page), f"First of {tale}. And the rest.")
        new_chat(page)
    monkeypatch.setattr(app, "_model_for_chat", lambda _spec: "")  # it was deleted
    app._select_no_model()
    page.reload()
    page.wait_for_selector("#input:enabled")
    open_chat(page, "tale one")
    page.fill("#input", "tale three")
    page.press("#input", "Enter")
    until(lambda: waits(page), ["tale three"])
    open_chat(page, "tale two")
    page.wait_for_timeout(2500)  # the page looks at the other chats every second and a half
    open_chat(page, "tale one")
    assert waits(page) == ["tale three"] and page.input_value("#input") == ""
    open_chat(page, "tale two")
    model.go("tale three")
    monkeypatch.setattr(app, "_model_for_chat", lambda spec: spec)
    page.evaluate("() => { chooseModel('test-model'); }")  # as when its download is through
    until(lambda: model.asked, ["tale one", "tale two", "tale three"])
    open_chat(page, "tale one")
    until(lambda: reply(page), "First of tale three. And the rest.")


@pytest.mark.parametrize("how", ["stopped", "failed"])
def test_a_waiting_message_is_back_in_the_box_after_a_reply_that_ended_badly(
    app, model, window, how
):
    page = window()
    title = "tale one" if how == "stopped" else "break off"
    send(page, title)
    until(lambda: reply(page), f"First of {title}.")
    page.fill("#input", "tale two")
    page.press("#input", "Enter")
    new_chat(page)
    if how == "stopped":  # in another window, or on a phone
        app.abort_generation(sessions.list_all()[0]["id"])
    else:
        model.go(title)
    until(lambda: mark(page, title), "New reply")
    time.sleep(2)  # it is looked at once more
    open_chat(page, title)
    until(lambda: page.input_value("#input"), "tale two")
    assert waits(page) == [] and model.asked == [title]


def test_a_message_waits_while_no_window_is_open(app, model, window):
    page = window()
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    page.fill("#input", "tale two")
    page.press("#input", "Enter")
    profile = page.context
    page.close()
    model.go("tale one")
    until(app.is_busy, False)
    page = profile.new_page()
    page.goto(f"http://127.0.0.1:{app.port}/")
    until(lambda: reply(page), "First of tale two.")
    assert waits(page) == [] and page.input_value("#input") == ""


def test_a_message_that_waits_in_two_windows_is_answered_once(app, model, window):
    here = window()
    send(here, "tale one")
    until(lambda: reply(here), "First of tale one.")
    here.fill("#input", "tale two")
    here.press("#input", "Enter")
    there, elsewhere = here.context.new_page(), here.context.new_page()
    for page in (there, elsewhere):
        page.goto(f"http://127.0.0.1:{app.port}/")
        until(lambda page=page: waits(page), ["tale two"])
    new_chat(elsewhere)
    model.go("tale one")
    for page in (here, there):
        until(lambda page=page: reply(page), "First of tale two.")
    model.go("tale two")
    time.sleep(2)
    until(app.is_busy, False)
    assert model.asked == ["tale one", "tale two"]
    for page in (here, there):
        assert page.locator(".msg-row.user").count() == 2 and waits(page) == []
        assert page.locator(".note-row").count() == 0 and page.input_value("#input") == ""


def test_a_chat_says_which_reply_it_waits_for(app, model, window, monkeypatch):
    model.turn = threading.Lock()
    monkeypatch.setattr(app, "_runs_here", lambda _engine: True)
    monkeypatch.setattr(app, "_bring_in_model", lambda *_a: 0)
    page = window()
    send_and_leave(page, "a tale of two cities")
    send(page, "the weather in the alps")

    def says():
        line = page.locator(".thinking-row")
        return line.inner_text().split("\n") if line.count() else [""]

    def waits_for_the_other():
        # By the name it has in the list, which changes when the model has thought of one.
        name = page.locator(".chat-item-j:not(.active) .ci-title").inner_text()
        assert "tale of two cities" in name
        return says()[0] == f"Waiting for the reply in \u201c{name}\u201d"

    until(waits_for_the_other, True)
    until(lambda: says()[-1], "Models on this computer answer one chat after the other.")
    page.reload()
    page.wait_for_selector(".chat-item-j .ci-title")
    until(waits_for_the_other, True)
    model.go("a tale of two cities")
    until(lambda: reply(page), "First of the weather in the alps.")
    assert says() == [""]
    model.go("the weather in the alps")
    until(lambda: answering(page), False)


def test_its_turn_does_not_mean_that_the_model_is_in_memory(app, model, window, monkeypatch):
    # The end of the line and the end of a load are told with the same word. The page took the first
    # for the second: a green dot, and "Loaded" in the menu, over a model that was about to load.
    loaded, second = threading.Event(), []

    def bring_in(engine, *_a):
        if engine.model == "other-model":
            second.append(engine)
            loaded.wait(10)
        return 0

    monkeypatch.setattr(app, "_runs_here", lambda _engine: True)
    monkeypatch.setattr(app, "_in_memory", lambda _spec: ({}, True))
    monkeypatch.setattr(app, "_bring_in_model", bring_in)
    page = window()
    send_and_leave(page, "a tale of two cities")
    page.evaluate("chooseModel('other-model')")
    send(page, "the weather in the alps")
    line, dot = page.locator(".thinking-label"), page.locator("#msDot")
    until(lambda: line.inner_text().startswith("Waiting for the reply in"), True)
    model.go("a tale of two cities")
    until(lambda: line.inner_text(), "Reading your message")
    assert second and "ready" not in dot.get_attribute("class").split()
    loaded.set()
    until(lambda: reply(page), "First of the weather in the alps.")
    until(lambda: "ready" in dot.get_attribute("class").split(), True)
    model.go("the weather in the alps")
    until(lambda: answering(page), False)


# -- what the list says about the other chats --------------------------------------------------


def mark(page, title):
    """What stands beside a chat in the list, or beside the project it is folded into."""
    row = page.locator(".chat-item-j, .sess-project").filter(has_text=title)
    found = row.locator(".chat-mark")
    return found.get_attribute("title") if found.count() else ""


def test_the_list_says_what_goes_on_in_another_chat(app, model, window):
    page = window()
    send_and_leave(page, "write it down")
    until(lambda: mark(page, "write it down"), "Waiting for you")
    assert page.get_attribute("#logsBtn", "aria-label").endswith(", a chat is waiting for you")
    page.click("#appToast:has-text('\u201cwrite it down\u201d is waiting for you.') .toast-act")
    page.wait_for_selector(".perm-box .yes")
    assert mark(page, "write it down") == ""  # it is the one that is shown
    new_chat(page)
    until(lambda: mark(page, "write it down"), "Waiting for you")
    assert page.locator("#appToast.show").count() == 0  # the card was on the screen

    open_chat(page, "write it down")
    page.click(".perm-box .yes")
    until(lambda: reply(page), "First of write it down.")
    new_chat(page)
    until(lambda: mark(page, "write it down"), "Writing a reply")
    row = page.locator(".ci-title", has_text="write it down")
    assert row.get_attribute("aria-label") == "write it down, writing a reply"
    model.go("write it down")
    until(lambda: mark(page, "write it down"), "New reply")
    page.reload()
    until(lambda: mark(page, "write it down"), "New reply")
    open_chat(page, "write it down")
    until(lambda: mark(page, "write it down"), "")
    new_chat(page)
    assert mark(page, "write it down") == ""
    assert page.get_attribute("#logsBtn", "aria-label") == "Show or hide the sidebar"


def test_a_mark_stands_in_line_and_makes_room_for_the_menu(app, model, window):
    # Beside the dot the three dots stood elsewhere than in every other row, 4px from it.
    page = window()
    page.emulate_media(reduced_motion="reduce")  # a ring that turns is wider than it is
    send(page, "tale one")
    model.go("tale one")
    until(lambda: answering(page), False)
    new_chat(page)
    send_and_leave(page, "tale two")
    until(lambda: mark(page, "tale two"), "Writing a reply")

    def sides(selector):
        return page.evaluate(
            """s => [...document.querySelectorAll(s)].map(e => {
                const r = e.getBoundingClientRect();
                return [Math.round(r.left), Math.round(r.right)];
            })""",
            selector,
        )

    assert sides(".chat-mark")[0][1] == sides("#sidebarNewChatBtn kbd")[0][1]
    title = page.locator(".ci-title", has_text="tale two")
    title.hover()
    assert not page.locator(".chat-mark").is_visible()
    assert title.get_attribute("title") == "Writing a reply"
    assert len({tuple(row) for row in sides(".ci-menu-btn")}) == 1
    page.mouse.move(700, 400)
    assert page.locator(".chat-mark").is_visible()
    model.go("tale two")


def test_a_folded_project_says_it_for_the_chats_in_it(app, model, window):
    page = window()
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    (chat,) = [c["id"] for c in app.list_chats()]
    app.add_chat_to_project(app.create_project("Moving house")["project"]["id"], chat)
    page.reload()
    until(lambda: reply(page), "First of tale one.")
    new_chat(page)
    until(lambda: mark(page, "tale one"), "Writing a reply")
    assert mark(page, "Moving house") == ""
    page.click(".sess-project .sg-disclosure")
    until(lambda: mark(page, "Moving house"), "Writing a reply")
    model.go("tale one")
    until(lambda: mark(page, "Moving house"), "New reply")


def test_nothing_is_asked_while_nothing_goes_on(app, model, window):
    page = window()
    asked = []
    page.on("request", lambda r: asked.append(r.url) if r.url.endswith("/api/chats/marks") else 0)
    send(page, "tale one")
    until(lambda: reply(page), "First of tale one.")
    time.sleep(2)
    assert asked == []  # the reply comes by itself
    new_chat(page)
    until(lambda: mark(page, "tale one"), "Writing a reply")
    model.go("tale one")
    until(lambda: mark(page, "tale one"), "New reply")
    before = len(asked)
    time.sleep(2)
    assert 0 < before == len(asked)


def test_the_wait_says_how_far_the_model_has_read(app, model, window, monkeypatch):
    # "Hey" was "Reading your message" for 19 minutes, and it looked like a hang (Jan 2027).
    from cagentic.model_memory import blank_row

    name = app._model_spec
    row = {**blank_row(name), "size": 12 * 10**9, "spilled": True}
    status = {
        **{"available": True, "ollama": "running", "problem": "", "unified": True, "total": 1},
        **{"big": False, "models": [row], "reading": {"share": 0.33, "seconds_left": 720}},
    }
    monkeypatch.setattr(app, "_runs_here", lambda _engine: True)
    monkeypatch.setattr(app, "_in_memory", lambda _spec: (row, True))
    monkeypatch.setattr(app, "_bring_in_model", lambda *_a: 0)
    monkeypatch.setattr(app, "memory_status", lambda wait=True: status)
    model.turn = threading.Lock()
    model.turn.acquire()  # it is still reading
    page = window()
    send(page, "the weather in the alps")
    until(lambda: page.locator(".thinking-label").inner_text(), "Reading your message")
    page.evaluate("wait.since-=20000")
    until(lambda: page.locator(".thinking-at").inner_text(), "\u00b7 33%")
    hint = page.locator(".thinking-hint")
    until(lambda: hint.inner_text().startswith("About 12 minutes left. Part of this model"), True)
    status["reading"], row["spilled"] = None, False
    until(lambda: page.locator(".thinking-at").inner_text(), "")
    until(lambda: hint.inner_text().startswith("The first message takes longest"), True)
    model.turn.release()
    model.go("the weather in the alps")
    until(lambda: answering(page), False)
