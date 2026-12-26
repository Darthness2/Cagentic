"""What works on beside the chat, in a real browser: it is there to be seen, and to be stopped.

"Do it in the background and tell me when it's done" left no trace on the page until Dec 2026, and
what the helper had found came with the next message.
"""

from __future__ import annotations

import os
import sys
import threading

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

from .test_browser_smoke import ScriptedClient  # noqa: E402
from .test_settings_page import until  # noqa: E402

PORT = 18989
FOUND = "The second one is wrong: its <b>date</b> is from last year."


class SendsHelpers(ScriptedClient):
    """A model that hands everything to a helper, which looks around, then works until `can_end`
    is set."""

    def __init__(self) -> None:
        super().__init__()
        self.can_end = threading.Event()

    def _reply(self, messages):
        asked = [str(m.get("content")) for m in messages if m.get("role") == "user"]
        if asked and asked[0].startswith("JOB"):
            if messages[-1].get("role") == "user":
                return self._call("grep", {"pattern": "a <b>date</b>"})
            self.can_end.wait(20)
            return {"role": "assistant", "content": FOUND}
        if messages[-1].get("role") != "user":
            return {"role": "assistant", "content": "I have sent a helper."}
        if asked[-1] == "Build it":
            command = f'"{sys.executable}" -c "import time; time.sleep(1.5)"'
            return self._call("bash_async", {"command": command})
        tool = "agent_call_async" if "background" in asked[-1] else "agent_call"
        return self._call(tool, {"prompt": "JOB: read all three", "title": "Read all <three>"})

    def chat(self, model=None, messages=(), **k):
        told = super().chat(model, messages, **k)
        return told.get("message", told)  # with the calls: this is how a helper asks

    def _call(self, name, arguments):
        call = {"function": {"name": name, "arguments": arguments}}
        return {"role": "assistant", "content": "", "tool_calls": [call]}


@pytest.fixture()
def client():
    client = SendsHelpers()
    yield client
    client.can_end.set()


@pytest.fixture()
def pg(client, tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(gateway_module, "LOOKING", 0.5)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    agent = Agent(client, "test-model", tmp_path, stream=True)
    config = {"gateway": {"port": PORT}, "proactive": {"desktop_notifications": False}}
    gateway = Gateway(agent, config, port=PORT)
    gateway.engine.learning = False
    allowed = dict.fromkeys(("agent_call", "agent_call_async", "bash_async"), "always")
    gateway.engine.state.permissions.update(allowed)
    assert gateway.start()
    try:
        with sync_api.sync_playwright() as p:
            exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
            browser = p.chromium.launch(executable_path=exe)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{PORT}/")
            until(lambda: page.evaluate("state.bootReady"))
            yield page
            browser.close()
    finally:
        gateway.stop()


def ask(pg) -> None:
    pg.fill("#input", "Which of the three is wrong? Do it in the background")
    pg.press("#input", "Enter")
    pg.wait_for_selector("#besideList li", timeout=10000)
    until(lambda: not pg.evaluate("state.busy"))


def test_what_a_helper_found_appears_by_itself(client, pg):
    ask(pg)
    assert "Read all <three>" in pg.inner_text("#besideBox")
    client.can_end.set()
    pg.wait_for_selector(".msg-row.apart", timeout=8000)
    assert not pg.is_visible("#besideBox")
    told = pg.inner_text(".msg-row.apart")
    assert "A helper finished" in told and "The second one is wrong" in told
    assert not pg.is_visible(".msg-row.apart [data-act='regen']")
    live = pg.inner_text("#log")
    pg.reload()
    pg.wait_for_selector(".msg-row.apart")
    assert pg.locator(".msg-row.apart").count() == 1
    assert pg.inner_text(".msg-row.apart") in live


def test_the_arrows_stay_with_the_reply_when_a_helper_has_finished(client, pg):
    """After a reload they stood under what the helper had found, and before it under the reply."""
    ask(pg)
    pg.click(".msg-row.assistant [data-act='regen']", force=True)
    reply = pg.locator(".msg-row.assistant:not(.apart) .versions")
    until(lambda: reply.all_inner_texts() == ["2/2"])
    client.can_end.set()
    pg.wait_for_selector(".msg-row.apart", timeout=8000)
    pg.reload()
    pg.wait_for_selector(".msg-row.apart")
    assert reply.all_inner_texts() == ["2/2"]
    assert not pg.locator(".msg-row.apart .versions").count()


def test_the_page_says_what_a_helper_is_at(client, pg):
    looked = "Searched for a <b>date</b>"
    pg.fill("#input", "Which of the three is wrong?")
    pg.press("#input", "Enter")
    until(lambda: looked in pg.inner_text(".thinking-row .thinking-at"))
    assert pg.inner_text(".thinking-row .thinking-label") == "Asking a helper"
    client.can_end.set()
    until(lambda: not pg.evaluate("state.busy"))
    client.can_end.clear()
    ask(pg)
    until(lambda: looked in pg.inner_text("#besideBox"))


def test_a_helper_can_be_stopped_beside_the_chat(pg):
    ask(pg)
    pg.click("#besideList button")
    pg.wait_for_selector(".msg-row.apart:has-text('You stopped it')", timeout=8000)
    assert not pg.is_visible("#besideBox")


def test_the_bell_leads_back_to_the_chat_where_it_ended(client, pg):
    ask(pg)
    pg.evaluate("newChat()")
    until(lambda: not pg.is_visible("#besideBox"))
    client.can_end.set()
    until(lambda: pg.is_visible("#noticeBtn"), 10)
    pg.click("#noticeBtn")
    assert "A helper finished: Read all <three>" in pg.inner_text("#noticePanel")
    pg.click("#noticePanel [data-act='open']")
    pg.wait_for_selector(".msg-row.apart:has-text('The second one is wrong')")
    until(lambda: not pg.is_visible("#noticeBtn"))


def test_the_list_of_chats_says_where_a_command_has_ended(pg):
    # The page asks after the other chats while a reply or a helper is at work there, and a command
    # is neither: the list said nothing until the page was loaded again.
    pg.fill("#input", "Build it")
    pg.press("#input", "Enter")
    pg.wait_for_selector("#besideList li", timeout=10000)
    assert pg.is_visible("#besideList .queue-text.code")  # in the letters it has in its step
    until(lambda: not pg.evaluate("state.busy"))
    pg.evaluate("newChat()")
    pg.wait_for_selector("#sessionList .chat-mark.new", timeout=12000)
    pg.click("#sessionList .chat-item-j[data-id] .ci-title")
    pg.wait_for_selector(".msg-row.apart:has-text('Ran in the background')")
    assert pg.locator("#sessionList .chat-mark").count() == 0
