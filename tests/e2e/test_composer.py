"""What a person does to a conversation in the page, in a real browser.

Sending, stopping, queueing, editing, regenerating, attaching and commands are held together by
state that lives only in the page: which chat is open, which reply is running, what is still in
the message box. Python tests can't see it go wrong. Each test here is a journey that lost a
message, sent one twice, or left a person without a way on.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaError  # noqa: E402

PORT = 18981


class EchoClient:
    """Answers "re: <last line>". A last line with "slow" streams for a while; "fail" fails."""

    def __init__(self) -> None:
        self.requests: list[list[dict]] = []

    def list_models(self):
        return [{"name": "test-model"}]

    def _answer(self, messages) -> str:
        self.requests.append(list(messages))
        users = [str(m["content"]) for m in messages if m["role"] == "user"]
        asked = users[-1].strip().splitlines()[-1]
        if "fail" in asked:
            raise OllamaError("model runner has unexpectedly stopped")
        return f"re: {asked}"

    def chat(self, model=None, messages=(), **_k):
        if "short title" in str(messages[-1]["content"]):
            return {"role": "assistant", "content": "Echo"}
        return {"role": "assistant", "content": self._answer(messages)}

    def chat_stream(self, model=None, messages=(), **_k):
        yield self._answer(messages)

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        said = self._answer(messages)
        if "slow" in said:
            for i in range(60):
                yield ("delta", f"word{i} ")
                time.sleep(0.05)
        yield ("delta", said)
        message = {"role": "assistant", "content": said}
        yield (
            "done",
            {"message": message, "eval_count": 5, "prompt_eval_count": 5, "total_duration_ns": 1},
        )


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    agent = Agent(EchoClient(), "test-model", workspace, stream=True)
    gw = Gateway(agent, {"gateway": {"port": PORT}}, port=PORT)
    gw.engine.learning = False
    # Opening a chat switches to its model, which would replace the scripted client.
    monkeypatch.setattr(gw, "_activate_model", lambda *_a, **_k: None)
    assert gw.start()
    try:
        yield gw, Path(workspace)
    finally:
        gw.stop()


@pytest.fixture()
def page(app):
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        pg = browser.new_page()
        pg.set_default_timeout(8000)
        errors: list[str] = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto(f"http://127.0.0.1:{app[0].port}/")
        pg.wait_for_selector("#input:enabled")
        yield pg
        browser.close()
    assert errors == []


def until(check, timeout: float = 10.0):
    """Wait for `check()` to be true and return what it gave (the page's CSP blocks
    wait_for_function)."""
    end = time.time() + timeout
    while True:
        got = check()
        if got or time.time() > end:
            return got
        time.sleep(0.05)


def busy(pg) -> bool:
    return pg.is_visible("#stopBtn")


def say(pg, text: str, wait: bool = True) -> None:
    pg.fill("#input", text)
    pg.press("#input", "Enter")
    if wait:
        assert until(lambda: not busy(pg) and not pg.input_value("#input"))


def rows(pg) -> list[str]:
    """The conversation on the page: user messages and replies, in order."""
    return pg.eval_on_selector_all(
        ".msg-row",
        "els => els.map(e => e.querySelector('.user-message-text, .msg-body').textContent.trim())",
    )


def saved(gw) -> list[str]:
    data = sessions.load(gw.session["id"]) or {}
    return [m["content"] for m in data.get("messages") or []]


def act(pg, row: int, name: str) -> None:
    pg.locator(".msg-row").nth(row).locator(f'[data-act="{name}"]').click(force=True)


# -- editing and regenerating -------------------------------------------------


def test_regenerate_in_a_long_chat_replaces_only_that_reply(page, app):
    # The page keeps the last 240 rows. Regenerate sent the row's place among those, which in
    # the saved chat was a message 41 turns earlier: all of them were deleted.
    gw, _workspace = app
    turns = []
    for i in range(200):
        turns += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    chat = {"id": "long", "title": "Long", "model": gw._model_spec, "messages": turns}
    sessions.save(chat)
    page.evaluate("loadChat('long')")
    assert until(lambda: rows(page)[-1:] == ["a199"])
    assert len(rows(page)) < 400
    act(page, len(rows(page)) - 1, "regen")
    assert until(lambda: rows(page)[-1] == "re: q199" and not busy(page))
    assert until(lambda: len(saved(gw)) == 400)
    assert saved(gw)[-3:] == ["a198", "q199", "re: q199"]


def test_editing_after_a_failed_turn_changes_the_message_that_was_picked(page, app):
    gw, _workspace = app
    say(page, "alpha fail")
    say(page, "bravo")
    say(page, "charlie")
    act(page, 1, "edit")
    page.fill(".edit-area", "bravo two")
    page.press(".edit-area", "Enter")
    page.click("#confirmOk")
    assert until(lambda: rows(page) == ["alpha fail", "bravo two", "re: bravo two"])
    assert until(lambda: saved(gw) == ["alpha fail", "bravo two", "re: bravo two"])


def test_a_condensed_message_keeps_its_text_and_so_does_the_edit(page, app):
    # The page still shows messages that were condensed out of the saved chat. Editing one
    # ended in "invalid message index 6" and emptied the page down to what was left.
    gw, _workspace = app
    say(page, "one")
    say(page, "two")
    gw.engine.messages = [m for m in gw.engine.messages if m["content"] not in ("one", "re: one")]
    act(page, 0, "edit")
    page.fill(".edit-area", "one again")
    page.press(".edit-area", "Enter")
    page.click("#confirmOk")
    assert until(lambda: page.query_selector(".note-row.err:has-text('were condensed')"))
    assert rows(page) == ["one", "re: one", "two", "re: two"]
    assert page.input_value("#input") == "one again"
