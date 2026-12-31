"""The one search, and the list it opens chats in, in a real browser.

There were two searches: a box in the sidebar, and a window behind Ctrl+K that found less. Skipped
unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import os
import re
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import projects, sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

PORT = 18980
DAY = 86400
expect = sync_api.expect


class Quiet:
    """A client nobody asks anything: opening a chat makes one."""

    def list_models(self):
        return ["test-model"]

    def list_models_detailed(self):
        return [{"name": "test-model", "size": 5}]

    def loaded_models(self, **_k):
        return []


@pytest.fixture()
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: Quiet())
    trip = projects.create("Lisbon trip")["id"]
    for age, title, said, project in (
        (0.0, "Compare two laptops", "The second has the faster graphics card.", ""),
        (1.0, "Letter from the landlord", "The heating will be replaced in March.", ""),
        (9.0, "Seven days in May", "Alfama on foot, then the tram 28.", trip),
        (40.0, "Tax deductions", "Work equipment and settings for a home office.", ""),
    ):
        chat = sessions.make("test-model", title=title, project_id=project)
        chat["messages"] = [
            {"role": "user", "content": f"About: {title}"},
            {"role": "assistant", "content": said},
        ]
        chat["updated_at"] = time.time() - age * DAY
        sessions.save(chat, touch=False)
    agent = Agent(Quiet(), "test-model", tmp_path, stream=True)
    gw = Gateway(agent, {"model": "test-model", "gateway": {"port": PORT}}, port=PORT)
    monkeypatch.setattr(gw, "_model_for_chat", lambda spec: spec)
    assert gw.start()
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        pg = browser.new_page(viewport={"width": 1280, "height": 840})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{PORT}/")
        pg.wait_for_selector("#input:enabled")
        yield pg
        browser.close()
    gw.stop()
    assert not errors


def rows(page):
    return page.locator("#paletteList .pal-label").all_inner_texts()


def test_the_sidebar_opens_the_one_search(page) -> None:
    page.click("#sidebarSearchBtn")
    expect(page.locator("#paletteInput")).to_be_focused()
    # Nothing typed: a new chat, the last ones, then what else can be done from here.
    assert rows(page)[:5] == [
        "New chat",
        "Compare two laptops",
        "Letter from the landlord",
        "Seven days in May",
        "Tax deductions",
    ]
    hints = page.locator("#paletteList .pal-hint").all_inner_texts()
    assert hints[1] == "Yesterday" and hints[2].startswith("Lisbon trip · ")
    assert re.fullmatch(r"[0-2]\d:[0-5]\d", hints[0])  # as reminders say it, in every country
    page.keyboard.press("Control+k")
    expect(page.locator("#paletteModal")).to_be_hidden()


def test_what_was_said_is_found_too_and_opening_it_shows_where_it_is(page) -> None:
    project = page.locator(".sess-project")
    expect(project).not_to_have_class("sess-group-head sess-project open")
    page.keyboard.press("Control+k")
    page.keyboard.type("alfama tram")
    expect(page.locator("#paletteList .pal-group")).to_have_text(["In messages"])
    expect(page.locator("#paletteList .pal-sub")).to_have_text("Alfama on foot, then the tram 28.")
    page.keyboard.press("Enter")
    expect(page.locator("#conversationTitle")).to_have_text("Seven days in May")
    # It is in a project that was closed, so nothing in the list was marked as open.
    active = page.locator("#sessionList .chat-item-j.active")
    expect(active).to_be_visible()
    expect(active).to_have_text("Seven days in May")
    page.click(".sess-project .sg-disclosure")
    expect(active).to_be_hidden()  # and it can be closed again


def test_the_first_letters_after_the_shortcut_arrive(page) -> None:
    # The cursor came a frame late: "the fence" searched for "nce", and Enter opened Settings.
    for opens, box in (("openPalette()", "paletteInput"), ("toggleModelMenu(true)", "mmSearch")):
        assert page.evaluate(f"{opens}, document.activeElement.id") == box
        page.keyboard.press("Escape")


@pytest.mark.parametrize(
    "words, found",
    [("south wall canes", "Plant the raspberry canes along the south wall."), ("the fence", None)],
)
def test_a_long_chat_opens_where_the_words_are(page, words, found) -> None:
    messages = []
    for week in range(30):
        said = "Plant the **raspberry canes** along the south wall." if week == 9 else "Water it."
        asked = "And next to the fence?" if week == 4 else f"What about week {week}?"
        messages.append({"role": "user", "content": asked})
        messages.append({"role": "assistant", "content": f"Week {week}:\n\n{said}"})
    chat = sessions.make("test-model", title="The garden")
    sessions.save({**chat, "messages": messages})
    page.keyboard.press("Control+k")
    page.keyboard.type(words)
    page.keyboard.press("Enter")
    place = page.locator(".found")
    expect(place).to_have_text(found or "And next to the fence?")
    expect(place).to_be_in_viewport()
    expect(page.locator("#jumpBtn")).to_be_visible()  # the end is one click away
    expect(place).to_have_count(0)  # lit up for a moment only


def test_enter_waits_for_the_answer_instead_of_doing_nothing(page) -> None:
    page.keyboard.press("Control+k")
    page.keyboard.type("heating")
    expect(page.locator("#paletteList")).to_have_text("Searching your messages…")
    page.keyboard.press("Enter")
    expect(page.locator("#conversationTitle")).to_have_text("Letter from the landlord")


def test_a_late_answer_moves_nothing_that_is_already_there(page) -> None:
    page.keyboard.press("Control+k")
    page.keyboard.type("settings")
    before = rows(page)
    assert "Open settings" in before
    expect(page.locator("#paletteList .pal-group").last).to_have_text("In messages")
    assert rows(page) == [*before, "Tax deductions"]


def test_nothing_found_says_so_once_it_has_looked(page) -> None:
    page.keyboard.press("Control+k")
    page.keyboard.type("zebra")
    expect(page.locator("#paletteList")).to_have_text("Searching your messages…")
    expect(page.locator("#paletteList")).to_have_text("Nothing found for “zebra”")


def test_a_search_that_failed_is_not_nothing_found(page, monkeypatch) -> None:
    def full(*_a, **_k):
        raise OSError("disk I/O error")

    with monkeypatch.context() as broken:
        broken.setattr(sessions, "search", full)
        page.keyboard.press("Control+k")
        page.keyboard.type("heating")
        expect(page.locator("#paletteList")).to_have_text(
            "What was said in your chats couldn’t be searched. Try again."
        )
    page.keyboard.press("Backspace")
    expect(page.locator("#paletteList .pal-group").last).to_have_text("In messages")


@pytest.mark.parametrize("edge", ["top", "bottom"])
def test_a_row_opens_its_chat_wherever_it_is_clicked(page, edge) -> None:
    # Only the words reacted: 11px above and below them lit up and did nothing.
    box = page.locator(".chat-item-j", has_text="Letter from the landlord").bounding_box()
    y = box["y"] + 2 if edge == "top" else box["y"] + box["height"] - 2
    page.mouse.click(box["x"] + 60, y)
    expect(page.locator("#conversationTitle")).to_have_text("Letter from the landlord")
