"""Leaving a reply and coming back to it, in a real browser.

A reply went with the page: a reload, a closed window or another chat ended it, and a window that
was opened during one showed neither the reply nor a way to stop it or to answer what it asked.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

PORT = 18983


class Storyteller:
    """Writes the first half of an answer, and the second once the test lets it (`go`).

    A message with "write" in it asks for a file first, one with "ask" for a colour."""

    def __init__(self) -> None:
        self._gates: dict[str, threading.Event] = {}
        self.asked: list[str] = []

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
        else:
            yield "thinking", "Let me see."
            text = f"First of {said}. "
            yield "delta", text
            self.gate(said).wait(30)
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


def test_a_question_waits_for_the_next_window(model, window):
    page = window()
    send(page, "ask me")
    page.wait_for_selector(".ask-box .ask-input")
    page.close()
    page = window()
    page.fill(".ask-box .ask-input", "Blue")
    page.press(".ask-box .ask-input", "Enter")
    page.reload()
    page.wait_for_selector(".perm-box.decided:has-text('Blue')")
    model.go("ask me")
    until(lambda: reply(page), "First of ask me. And the rest.")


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


def test_a_connection_that_breaks_costs_nothing(app, model, window):
    page = window()
    send(page, "a tale")
    until(lambda: reply(page), "First of a tale.")
    page.context.set_offline(True)
    time.sleep(0.3)
    model.go("a tale")
    page.context.set_offline(False)
    until(lambda: reply(page), "First of a tale. And the rest.")
    until(lambda: answering(page), False)
    assert page.locator(".note-row").count() == 0
