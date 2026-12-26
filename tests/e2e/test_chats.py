"""Moving between chats in the page, in a real browser.

Which chat a window shows is known only to the page, and the gateway has to be told: these are the
journeys that put a message in the wrong chat or lost it.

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

PORT = 18979


class EchoClient:
    """Answers "re: <question>" and calls a chat "About <question>" once `title` is set."""

    def __init__(self) -> None:
        self.title = threading.Event()
        self.title.set()

    def list_models(self):
        return ["test-model"]

    def list_models_detailed(self):
        return [{"name": "test-model", "size": 5}]

    def loaded_models(self, **_k):
        return []

    def chat(self, model=None, messages=(), **_k):
        self.title.wait(20)
        return {"content": "About " + str(messages[-1]["content"]).rsplit("user: ", 1)[-1]}

    def chat_stream(self, *_a, **_k):
        yield ""

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        text = "re: " + str(messages[-1]["content"])
        yield "delta", text
        yield "done", {"message": {"role": "assistant", "content": text}}


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    client = EchoClient()
    # Opening a chat makes a client for its model.
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: client)
    agent = Agent(client, "test-model", tmp_path, stream=True)
    gw = Gateway(agent, {"model": "test-model", "gateway": {"port": PORT}}, port=PORT)
    monkeypatch.setattr(gw, "_model_for_chat", lambda spec: spec)
    assert gw.start()
    try:
        yield gw
    finally:
        gw.stop()


@pytest.fixture()
def window(app):
    """Opens a window on the app; each call is another one."""
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)

        def another():
            page = browser.new_context().new_page()
            page.goto(f"http://127.0.0.1:{app.port}/")
            page.wait_for_selector("#input:enabled")
            return page

        yield another
        browser.close()


def until(read, wanted, seconds=10.0):
    """Wait for `read()` to be `wanted`, and fail with what it was instead."""
    end = time.monotonic() + seconds
    while read() != wanted and time.monotonic() < end:
        time.sleep(0.05)
    assert read() == wanted


def send(page, text):
    page.fill("#input", text)
    page.press("#input", "Enter")


def say(page, text):
    send(page, text)
    page.wait_for_selector(f".msg-row.assistant:has-text('re: {text}')")
    page.wait_for_selector("#stopBtn", state="hidden")


def listed(page):
    return page.locator("#sessionList .ci-title").all_inner_texts()


def test_each_window_stays_in_the_chat_it_shows(app, window):
    here, there = window(), window()
    say(here, "apples for a pie")
    there.click("#sidebarNewChatBtn")
    say(there, "pears for a cake")

    say(here, "more apples")

    chats = {c["title"]: sessions.load(c["id"])["messages"] for c in sessions.list_all()}
    said = {title: [m["content"] for m in messages] for title, messages in chats.items()}
    assert said == {
        "About apples for a pie": [
            "apples for a pie",
            "re: apples for a pie",
            "more apples",
            "re: more apples",
        ],
        "About pears for a cake": ["pears for a cake", "re: pears for a cake"],
    }
    assert here.inner_text("#conversationTitle") == "About apples for a pie"


def test_a_new_chat_is_in_the_list_before_it_has_a_name(app, window):
    page = window()
    say(page, "one about some trees")
    app.engine.client.title.clear()  # the model is still loading
    page.click("#sidebarNewChatBtn")
    send(page, "two about some rivers")
    until(lambda: listed(page), ["two about some rivers", "About one about some trees"])

    page.click(".ci-title:has-text('About one about some trees')")
    page.wait_for_selector(".msg-row.assistant:has-text('re: one about some trees')")
    page.click(".ci-title:text-is('two about some rivers')")
    until(lambda: page.locator(".user-message-text").all_inner_texts(), ["two about some rivers"])
    assert listed(page) == ["two about some rivers", "About one about some trees"]
    app.engine.client.title.set()
    until(lambda: listed(page), ["About two about some rivers", "About one about some trees"])


def test_a_question_typed_while_the_new_chat_opens_goes_into_it(app, window, monkeypatch):
    page = window()
    say(page, "one about some trees")
    opened = app.new_chat
    monkeypatch.setattr(app, "new_chat", lambda *how: time.sleep(0.8) or opened(*how))
    page.click("#sidebarNewChatBtn")
    time.sleep(0.3)
    send(page, "two about some rivers")

    until(lambda: listed(page), ["About two about some rivers", "About one about some trees"])
    until(lambda: page.locator(".user-message-text").all_inner_texts(), ["two about some rivers"])
    page.click(".ci-title:has-text('About one about some trees')")
    until(lambda: page.locator(".user-message-text").all_inner_texts(), ["one about some trees"])
    assert page.input_value("#input") == ""


def test_a_chat_that_cannot_be_opened_says_why(app, window):
    page = window()
    say(page, "one about some trees")
    page.click("#sidebarNewChatBtn")
    say(page, "two about some rivers")
    gone = next(c["id"] for c in sessions.list_all() if c["title"] == "About one about some trees")
    sessions.delete(gone)  # in the terminal

    page.click(".ci-title:has-text('About one about some trees')")
    note = page.wait_for_selector(".note-row.err")
    assert note.inner_text() == "That chat could not be opened. It has been deleted."
    assert listed(page) == ["About two about some rivers"]
    assert page.inner_text("#gatewayStatusText") == ""


def test_selecting_text_past_the_edge_does_not_close_the_dialog(app, window):
    """Letting go of the mouse outside the dialog counts as a click there, and closed it."""
    page = window()
    project = app.create_project("Thesis")["project"]["id"]
    page.reload()
    page.click("[aria-label='Open menu for Thesis']")
    page.click("[data-action='proj-config']")
    page.fill("#projConfigPrompt", "five minutes of writing")
    box = page.locator("#projConfigPrompt").bounding_box()
    page.mouse.move(box["x"] + 100, box["y"] + 15)
    page.mouse.down()
    page.mouse.move(20, box["y"] + 15, steps=5)
    page.mouse.up()
    page.mouse.click(20, 20)  # and a click beside it doesn't throw unsaved text away
    assert page.input_value("#projConfigPrompt") == "five minutes of writing"
    page.click("#projConfigSave")
    page.wait_for_selector("#projConfigModal", state="hidden")
    saved = {p["id"]: p["system_prompt"] for p in app.list_projects()}
    assert saved == {project: "five minutes of writing"}


def test_coming_back_to_the_window_shows_what_was_added_elsewhere(app, window):
    page = window()
    say(page, "one about some trees")
    shared = sessions.load(app.session["id"])  # opened in the terminal too
    shared["messages"].append({"role": "user", "content": "asked in the terminal"})
    sessions.save(shared)
    sessions.save(
        {**sessions.make("test-model", title="Terminal chat"), "messages": shared["messages"][:1]}
    )

    time.sleep(3)  # not again right after the last time
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    until(lambda: listed(page), ["Terminal chat", "About one about some trees"])
    until(
        lambda: page.locator(".user-message-text").all_inner_texts(),
        ["one about some trees", "asked in the terminal"],
    )
