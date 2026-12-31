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
from cagentic import projects, sessions  # noqa: E402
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


def test_a_name_that_comes_after_the_reply_is_shown_by_itself(app, window, monkeypatch):
    # With a slow model a chat was called what had been typed, for good.
    monkeypatch.setattr(gateway_module, "TITLE_PATIENCE", 0.1)
    app.engine.client.title.clear()
    page = window()
    say(page, "one about some trees")
    assert listed(page) == ["one about some trees"]
    app.engine.client.title.set()
    until(lambda: page.inner_text("#conversationTitle").startswith("About one"), True)
    assert listed(page)[0].startswith("About one")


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
    assert note.inner_text() == "Couldn’t open the chat. It has been deleted."
    assert listed(page) == ["About two about some rivers"]
    assert page.inner_text("#gatewayStatusText") == ""


def test_the_keyboard_keeps_its_place_in_the_sidebar(app, window):
    # The list is drawn anew at each change, and the keyboard was at the top of the page after
    # every chat that was deleted.
    page = window()
    for n in ("one", "two", "three"):
        page.click("#sidebarNewChatBtn")
        say(page, f"{n} about some trees")
    left = ["About three about some trees", "About one about some trees"]
    gone = "About two about some trees"
    until(lambda: listed(page), [left[0], gone, left[1]])
    at = "document.activeElement.getAttribute('aria-label')"
    page.focus(f"[aria-label='Open menu for {gone}']")
    page.evaluate("renderSessions()")
    assert page.evaluate(at) == f"Open menu for {gone}"
    page.keyboard.press("Enter")  # and the same while its menu is open
    page.evaluate("renderSessions()")
    page.keyboard.press("Escape")
    until(lambda: page.evaluate(at), f"Open menu for {gone}")
    for key in ("Enter", "End", "Enter", "Tab"):
        page.keyboard.press(key)
        page.wait_for_timeout(60)
    # The app can answer before the next picture is drawn, and only then the dialog let go.
    page.evaluate("window.requestAnimationFrame=go=>setTimeout(go,300)")
    page.keyboard.press("Enter")
    until(lambda: listed(page), left)
    until(lambda: page.evaluate(at), f"Open menu for {left[1]}")


def test_a_first_screen_forgets_a_project_that_was_deleted(app, window):
    project = projects.create("House")["id"]
    page = window()
    page.evaluate("id => newChatInProject(id)", project)
    page.wait_for_selector(".j-empty-title:has-text('New chat in House')")
    page.evaluate("id => startNaming('project', id)", project)
    page.keyboard.type("Garden")
    page.keyboard.press("Enter")
    page.wait_for_selector(".j-empty-title:has-text('New chat in Garden')")
    page.click("#sessionList .sg-menu")
    page.click("#ctxMenu [data-action=proj-delete]")
    page.click("#confirmOk")
    page.wait_for_selector(".j-empty-title:has-text('What should we work on')")


def test_the_chat_that_was_clicked_stands_out_at_once(app, window, monkeypatch):
    # The one before it stayed lit until the answer was there, as if the click had missed.
    page = window()
    say(page, "one about some trees")
    page.click("#sidebarNewChatBtn")
    say(page, "two about some rivers")
    lit = lambda: page.locator("#sessionList .chat-item-j.active").all_inner_texts()  # noqa: E731
    until(lit, ["About two about some rivers"])
    opened, go = app.load_chat, threading.Event()
    monkeypatch.setattr(app, "load_chat", lambda *how: go.wait(10) and opened(*how))

    page.click(".ci-title:has-text('About one about some trees')")
    until(lit, ["About one about some trees"], seconds=2)
    assert page.inner_text("#conversationTitle") == "About two about some rivers"
    go.set()
    until(lambda: page.inner_text("#conversationTitle"), "About one about some trees")

    def refuse(*_how):
        raise OSError("The disk is full.")

    monkeypatch.setattr(app, "load_chat", refuse)
    page.click(".ci-title:has-text('About two about some rivers')")
    page.wait_for_selector(".note-row.err")
    assert lit() == ["About one about some trees"]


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
    assert page.is_visible("#projConfigModal")
    page.mouse.click(20, 20)  # a click beside it closes it, and what was written is saved
    page.wait_for_selector("#projConfigModal", state="hidden", timeout=5000)
    saved = lambda: {p["id"]: p["system_prompt"] for p in app.list_projects()}  # noqa: E731
    until(saved, {project: "five minutes of writing"})


def test_a_chat_called_after_a_link_fits_into_what_is_asked_about_it(app, window):
    # One long word ran out of the dialog, and pushed its close button far beside it.
    link = (
        "https://www.example.com/kitchen/washing-machines?brand=bosch&energy=a&width=60&sort=price"
    )
    page = window()
    say(page, "one")
    app.rename_chat(sessions.list_all()[0]["id"], link)
    projects.create(
        "University_Theoretical_Computer_Science_II_winter_term_2026_2027_exam_preparation"
    )
    page.reload()
    page.wait_for_selector("#input:enabled")
    page.set_viewport_size({"width": 420, "height": 800})
    page.evaluate("confirmDeleteChat(state.chats[0].id)")
    inside = (
        "([a, b]) => { const r = document.querySelector(a).getBoundingClientRect(), "
        "w = document.querySelector(b).getBoundingClientRect(); "
        "return r.width > 0 && r.left >= w.left && r.right <= w.right; }"
    )
    for part in ("#confirmTitle", "#confirmClose"):
        assert page.evaluate(inside, [part, "#confirmModal .modal-card"]), part
    page.keyboard.press("Escape")
    page.evaluate("showProjectPicker(state.chats[0].id)")
    card = page.locator("#projectModal .modal-card").bounding_box()
    assert card["x"] > 0 and card["x"] + card["width"] < 420
    page.keyboard.press("Escape")
    page.evaluate("toast(state.chats[0].title + ' is waiting for you.', false, {label: 'Open'})")
    assert page.evaluate(inside, [".toast-act", "#appToast"])


def test_what_is_written_about_a_project_is_kept(app, window, monkeypatch):
    # Esc, Cancel and the x closed the window, and three sentences were gone without a question.
    page = window()
    project = app.create_project("Thesis")["project"]["id"]
    page.reload()
    page.click("[aria-label='Open menu for Thesis']")
    page.click("[data-action='proj-config']")
    page.keyboard.type("Quote every source.")
    page.wait_for_selector("#projConfigStatus:has-text('Saved')", timeout=5000)
    page.keyboard.type(" Write in German.")
    page.keyboard.press("Escape")
    now = lambda: next(p for p in app.list_projects() if p["id"] == project)  # noqa: E731
    until(lambda: now()["system_prompt"], "Quote every source. Write in German.")

    # Its name is the title, and is changed right there.
    page.evaluate("id=>showProjectConfig(id)", project)
    page.fill("#projConfigName", "Master's thesis")
    page.keyboard.press("Enter")
    page.wait_for_selector('.sg-name:has-text("Master\'s thesis")', timeout=5000)
    page.fill("#projConfigName", "")  # a project always has a name
    page.keyboard.press("Escape")
    until(lambda: now()["name"], "Master's thesis")

    # One that could not be saved is said, and is there again when the window is opened.
    real = app.update_project_config
    monkeypatch.setattr(app, "update_project_config", lambda *_a: {"error": "The disk is full."})
    page.evaluate("id=>showProjectConfig(id)", project)
    page.fill("#projConfigContext", "Due in May")
    page.keyboard.press("Escape")
    page.wait_for_selector("#appToast.show:has-text('The disk is full.')", timeout=5000)
    monkeypatch.setattr(app, "update_project_config", real)
    page.click("#appToast button:has-text('Open')")
    assert page.input_value("#projConfigContext") == "Due in May"
    page.keyboard.press("Escape")
    until(lambda: now()["context"], "Due in May")


def test_a_new_chat_in_a_project_says_which(app, window):
    # The ordinary first screen, and "No chats yet" under the very project one was writing in.
    page = window()
    app.create_project("House move")
    page.reload()
    page.click("[aria-label='New chat in House move']")
    page.wait_for_selector(".j-empty-title:has-text('New chat in House move')", timeout=5000)
    assert "no instructions of its own" in page.inner_text(".j-empty-sub")
    assert page.inner_text(".sess-in-project .chat-item-j.active") == "New chat"
    page.click(".j-link")
    page.keyboard.type("Lists only.")
    page.keyboard.press("Escape")
    page.wait_for_selector(".j-empty-sub:has-text('instructions apply')", timeout=5000)
    page.reload()  # it is still the one in the project
    page.wait_for_selector(".j-empty-title:has-text('New chat in House move')", timeout=5000)
    say(page, "one about some trees")
    assert page.inner_text("#conversationProject") == "House move"
    assert page.locator(".sess-in-project .chat-item-j").all_inner_texts() == [
        "About one about some trees"
    ]
    page.click("#sidebarNewChatBtn")
    page.wait_for_selector(".j-empty-title:has-text('What should we work on')", timeout=5000)
    assert not page.is_visible("#conversationProject")


def test_the_sidebar_stays_as_it_was_left(app, window):
    # Folds were forgotten at every start, and renaming a project or moving a chat changed the
    # order of the projects while using them didn't.
    page = window()
    first = app.create_project("First")["project"]["id"]
    time.sleep(1.1)  # the time is kept in seconds
    app.create_project("Second")
    page.reload()
    names = lambda: page.locator(".sess-project .sg-name").all_inner_texts()  # noqa: E731
    until(names, ["Second", "First"])
    app.rename_project(first, "First of all")
    page.reload()
    until(names, ["Second", "First of all"])
    page.click("[aria-label='New chat in First of all']")
    say(page, "one")
    until(names, ["First of all", "Second"])
    assert page.locator(".sess-project.open .sg-name").all_inner_texts() == ["First of all"]
    page.click("[aria-label='Expand Second']")
    page.click("[aria-label='Collapse First of all']")
    page.click("#sidebarNewChatBtn")
    page.reload()
    page.wait_for_selector(".sess-project")
    assert page.locator(".sess-project.open .sg-name").all_inner_texts() == ["Second"]


def answers_late(page, path, seconds):
    """The gateway does it at once, and its answer takes a while to come in."""

    def answer(route):
        made = route.fetch()
        time.sleep(seconds)
        route.fulfill(response=made)

    page.route(f"**{path}", answer)


def test_an_answer_that_comes_in_late_does_not_bring_back_an_old_list(app, window):
    # Each answer brings the whole list as it was. "New chat in this project" was answered after the
    # first message, and that chat was gone from the list.
    page = window()
    project = app.create_project("Trips")["project"]["id"]
    page.reload()
    answers_late(page, "/api/projects/add_chat", 0.4)
    page.click("[aria-label='New chat in Trips']")
    say(page, "a weekend in Lisbon")
    time.sleep(0.8)
    assert listed(page) == ["About a weekend in Lisbon"]
    assert page.evaluate("state.chats.map(c => c.project_id)") == [project]
    # Nor does it take a new name back: a double click opens the chat too.
    page.click("#sidebarNewChatBtn")
    say(page, "pears for a cake")
    answers_late(page, "/api/chats/load", 0.6)
    page.locator(".ci-title", has_text="About a weekend in Lisbon").dblclick()
    page.wait_for_selector("#sessionList .name-field:focus")
    page.keyboard.type("Portugal")
    page.keyboard.press("Enter")
    until(lambda: page.inner_text("#conversationTitle"), "Portugal")
    time.sleep(1.2)
    assert sorted(listed(page)) == ["About pears for a cake", "Portugal"]
    assert page.inner_text("#conversationTitle") == "Portugal"


def test_coming_back_to_the_window_shows_what_was_added_elsewhere(app, window):
    page = window()
    say(page, "one about some trees")
    back = "window.dispatchEvent(new Event('focus'))"
    page.evaluate(back)
    page.wait_for_timeout(600)
    shared = sessions.load(app.session["id"])  # opened in the terminal too
    shared["messages"].append({"role": "user", "content": "asked in the terminal"})
    sessions.save(shared)
    sessions.save(
        {**sessions.make("test-model", title="Terminal chat"), "messages": shared["messages"][:1]}
    )

    # Back again a moment after the last time: that look was left out, and what is new was missing.
    page.evaluate(back)
    until(lambda: listed(page), ["Terminal chat", "About one about some trees"])
    until(
        lambda: page.locator(".user-message-text").all_inner_texts(),
        ["one about some trees", "asked in the terminal"],
    )


def test_a_new_name_greets_in_every_window(app, window):
    page = window()
    assert page.inner_text(".j-empty-title") == "What should we work on?"
    app.update_settings({"user_name": "Nora"})
    page.evaluate("_caughtUpAt = 0; window.dispatchEvent(new Event('focus'))")
    until(lambda: page.inner_text(".j-empty-title"), "What should we work on, Nora?")


def test_a_chat_is_renamed_where_its_name_stands(app, window):
    """It took a window over the whole app. A double click opened the chat a second time, and the
    name that was typed after it went out as a message."""
    page = window()
    say(page, "apples for a pie")
    until(lambda: listed(page), ["About apples for a pie"])
    page.click("#sidebarNewChatBtn")
    say(page, "pears for a cake")
    until(lambda: listed(page), ["About pears for a cake", "About apples for a pie"])
    field = page.locator(".name-field")

    page.locator(".ci-title", has_text="About apples for a pie").dblclick()
    page.wait_for_selector("#sessionList .name-field:focus")
    assert page.evaluate("getSelection().toString()") == "About apples for a pie"
    page.keyboard.type("Fruit")
    # The list is drawn again while a reply comes in or a title is found. The field stays.
    page.evaluate("() => { _listedChat = ''; state.chats[0].title += '!'; renderSessions(); }")
    assert field.input_value() == "Fruit"
    page.keyboard.type(" and nuts")
    page.keyboard.press("Enter")
    until(lambda: page.inner_text("#conversationTitle"), "Fruit and nuts")
    until(
        lambda: sorted(c["title"] for c in sessions.list_all()),
        ["About pears for a cake", "Fruit and nuts"],
    )
    assert field.count() == 0
    said = [m["content"] for c in sessions.list_all() for m in sessions.load(c["id"])["messages"]]
    assert sorted(said) == [
        "apples for a pie",
        "pears for a cake",
        "re: apples for a pie",
        "re: pears for a cake",
    ]

    # The open chat, from the message box: its title at the top turns into the field.
    page.click("#input")
    page.keyboard.press("F2")
    page.wait_for_selector(".conversation-heading .name-field:focus")
    page.keyboard.type("Not this")
    page.keyboard.press("Escape")
    assert field.count() == 0 and page.inner_text("#conversationTitle") == "Fruit and nuts"
    assert page.evaluate("document.activeElement === input")
    # A click elsewhere keeps what was typed, and an empty name isn't one.
    page.click("#conversationTitle")
    page.keyboard.type("Nuts")
    page.click("#log")
    until(lambda: page.inner_text("#conversationTitle"), "Nuts")
    page.click("#conversationTitle")
    page.keyboard.press("Delete")
    page.keyboard.press("Enter")
    assert page.inner_text("#conversationTitle") == "Nuts"
    until(
        lambda: sorted(c["title"] for c in sessions.list_all()), ["About pears for a cake", "Nuts"]
    )


def test_what_was_opened_with_the_mouse_leaves_no_ring_behind(app, window):
    """To the browser Esc is the keyboard: "Models" had a thick ring around it once its window was
    closed again, and a chat kept its three dots after a right click."""
    page = window()
    say(page, "apples for a pie")
    at = "document.activeElement.id || document.activeElement.className"
    ring = "document.activeElement.matches(':focus-visible')"
    dots = "getComputedStyle(document.querySelector('#sessionList .ci-menu-btn')).opacity"

    page.click("#sidebarModelsBtn")
    page.wait_for_selector("#modelsModal:not(.hidden)")
    page.keyboard.press("Escape")
    until(lambda: page.evaluate(at), "sidebarModelsBtn")
    assert not page.evaluate(ring)
    page.locator("#sessionList .chat-item-j").click(button="right")
    page.wait_for_selector("#ctxMenu .ctx-item:focus")
    page.keyboard.press("Escape")
    page.mouse.move(700, 300)
    until(lambda: page.evaluate(at), "ci-menu-btn")
    until(lambda: page.evaluate(dots), "0")

    # Who goes there with the keys sees where they are, there and back.
    page.keyboard.press("Tab")
    page.keyboard.press("Shift+Tab")
    until(lambda: page.evaluate(dots), "1")
    page.keyboard.press("Enter")
    page.wait_for_selector("#ctxMenu .ctx-item:focus")
    page.keyboard.press("Escape")
    until(lambda: page.evaluate(at), "ci-menu-btn")
    assert page.evaluate(ring) and page.evaluate(dots) == "1"


def test_a_name_keeps_its_signs(app, window):
    # Every # and _ was taken for markup: "C basics", "parseargs", in the box to rename them too.
    page = window()
    say(page, "apples for a pie")
    until(lambda: listed(page), ["About apples for a pie"])
    page.locator(".ci-title").dblclick()
    page.wait_for_selector(".name-field:focus")
    page.keyboard.type("C# and parse_args")
    page.keyboard.press("Enter")
    until(lambda: listed(page), ["C# and parse_args"])
    until(lambda: app.session["title"], "C# and parse_args")
    assert page.inner_text("#conversationTitle") == "C# and parse_args"
    page.click("#conversationTitle")
    assert page.input_value(".name-field") == "C# and parse_args"
    page.keyboard.press("Escape")
    app.rename_chat(app.session["id"], "**Apples** for a `pie`")
    page.reload()
    until(lambda: listed(page), ["Apples for a pie"])


def test_a_menu_closes_when_its_row_scrolls_away(app, window):
    for n in range(40):
        chat = sessions.make("test", title=f"Chat {n}")
        chat["messages"] = [{"role": "user", "content": "hi"}]
        sessions.save(chat)
    page = window()
    until(lambda: len(listed(page)), 40)
    page.locator(".ci-menu-btn").nth(3).click(force=True)
    page.wait_for_selector("#ctxMenu .ctx-item:focus")
    page.mouse.move(120, 400)
    page.mouse.wheel(0, 200)
    page.wait_for_selector("#ctxMenu", state="hidden", timeout=3000)


def test_an_old_chat_among_hundreds_is_in_view_and_renamed(app, window):
    """Past two hundred chats the browser leaves out the rows nobody sees."""
    for n in range(230):
        chat = sessions.make("test", title=f"Chat {n}")
        chat["messages"] = [{"role": "user", "content": "hi"}]
        sessions.save(chat)
    page = window()
    until(lambda: page.locator("#sessionList.long .chat-item-j[data-id]").count(), 230)
    title = page.evaluate(
        "async () => { const c = state.chats[180]; await loadChat(c.id); return c.title; }"
    )
    row = page.locator(".chat-item-j.active")
    until(lambda: row.inner_text().strip(), title)
    assert row.evaluate(
        "row => { const a = row.getBoundingClientRect(),"
        " b = row.closest('#sessionList').getBoundingClientRect();"
        " return a.height > 20 && a.top >= b.top && a.bottom <= b.bottom; }"
    )
    row.locator(".ci-title").dblclick()
    page.wait_for_selector("#sessionList .name-field:focus")
    page.keyboard.type("Found again")
    page.keyboard.press("Enter")
    until(lambda: row.inner_text().strip(), "Found again")


def test_a_name_that_cannot_be_saved_goes_back_and_says_so(app, window):
    page = window()
    say(page, "apples for a pie")
    until(lambda: listed(page), ["About apples for a pie"])
    page.route("**/api/chats/rename", lambda route: route.abort())
    page.locator(".ci-title").dblclick()
    page.wait_for_selector(".name-field:focus")
    page.keyboard.type("Fruit")
    page.keyboard.press("Enter")
    page.wait_for_selector("#appToast.show:has-text('Couldn’t save the new name. Try again.')")
    assert listed(page) == ["About apples for a pie"]
    assert page.inner_text("#conversationTitle") == "About apples for a pie"


def test_a_project_is_renamed_where_its_name_stands(app, window):
    page = window()
    page.evaluate("api('/api/projects/create', {name: 'Trip'}).then(refreshChats)")
    page.wait_for_selector(".sess-project")
    page.locator(".sess-project .sg-menu").click(force=True)
    page.click("#ctxMenu [data-action='proj-rename']")
    page.wait_for_selector(".sess-project .name-field:focus")
    page.keyboard.type("Lisbon trip")
    page.keyboard.press("Enter")
    until(lambda: page.inner_text(".sess-project .sg-name"), "Lisbon trip")
    until(lambda: [p["name"] for p in projects.list_all()], ["Lisbon trip"])


def test_a_project_name_that_is_taken_is_said_in_the_window(app, window):
    page = window()
    app.create_project("Trips")
    time.sleep(1.1)  # the time is kept in seconds
    app.create_project("Thesis")
    page.reload()
    page.click("[aria-label='New chat in Trips']")
    say(page, "a weekend in Lisbon")
    page.click("#headerMenuBtn")
    page.click("#hmProject")
    # The one used last is on top, as in the sidebar, and the arrow keys go through them.
    row = lambda: page.evaluate("document.activeElement.querySelector('.proj-name').textContent")  # noqa: E731
    page.wait_for_selector(".proj-item-j:focus")
    went = [row()]
    for key in ("ArrowDown", "ArrowDown", "ArrowUp"):
        page.keyboard.press(key)
        went.append(row())
    assert went == ["Trips", "Thesis", "Trips", "Thesis"]

    # The window closed first, and what had been typed was gone with it.
    page.click("#projectModalNewBtn")
    page.wait_for_selector("#newProjectInput:focus")
    page.keyboard.type("thesis")
    page.keyboard.press("Enter")
    page.wait_for_selector("#newProjectWrong:has-text('already a project called “Thesis”')")
    assert page.evaluate("getSelection().toString()") == "thesis"
    page.keyboard.type("Garden")
    assert not page.is_visible("#newProjectWrong")
    page.keyboard.press("Enter")
    page.wait_for_selector("#newProjectModal", state="hidden")
    until(lambda: page.inner_text("#conversationProject"), "Garden")
    assert sorted(p["name"] for p in projects.list_all()) == ["Garden", "Thesis", "Trips"]
