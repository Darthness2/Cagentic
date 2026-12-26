"""Finding, copying and renaming in the page, in a real browser.

What is selected, what is marked and what a click lands on is known only to a browser: Python tests
can't see that a search opened the wrong message or that a copied table arrived as one long line.

Skipped unless Playwright is installed, like test_browser_smoke.py.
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

PORT = 18988
DAY = 86400
expect = sync_api.expect

PHOTOS = """Here is how to rename every **pho**to by its date.

- a photo in a list

| place | what |
|---|---|
| Porto | one photo of the river |

```python
# every photo
taken_on(photo)
```"""
LONG = "\n".join(f"line {i} of the log" for i in range(60)) + "\nthe needle is here"


class Client:
    """Answers "re: <question>"; a question with "slow" is answered over a second or two."""

    def list_models(self):
        return ["test-model"]

    def list_models_detailed(self):
        return [{"name": "test-model", "size": 5}]

    def loaded_models(self, **_k):
        return []

    def load(self, *_a, **_k):
        return None

    def chat(self, model=None, messages=(), **_k):
        return {"content": "A title"}

    def chat_stream(self, *_a, **_k):
        yield ""

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        text = "re: " + str(messages[-1]["content"])
        if "slow" in text:
            text = " ".join(f"photo{i}" for i in range(60))
            for word in text.split(" "):
                yield "delta", word + " "
                time.sleep(0.04)
        else:
            yield "delta", text
        yield "done", {"message": {"role": "assistant", "content": text}}


def save(title: str, *said: str, thinking: str = "", age: float = 0.0, project: str = "") -> dict:
    """A chat with these messages, asked and answered in turn."""
    chat = sessions.make("test-model", title=title, project_id=project)
    chat["messages"] = [
        {"role": ("user", "assistant")[i % 2], "content": text} for i, text in enumerate(said)
    ]
    if thinking:
        chat["messages"][-1]["thinking"] = thinking
    chat["updated_at"] = time.time() - age * DAY
    sessions.save(chat, touch=False)
    return chat


@pytest.fixture()
def window(tmp_path, monkeypatch):
    """Opens the page. `app` makes it think it is in the desktop app, whose functions are these."""
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, _provider: Client())
    trip = projects.create("Lisbon trip")["id"]
    save("Photos", "How do I rename a photo?", PHOTOS, thinking="A photo has a date.", age=0.1)
    save("A long log", LONG, "It has a needle in it.", age=1)
    save("Seven days in May", "Plan it", "Alfama on foot, then the tram 28.", age=9, project=trip)
    agent = Agent(Client(), "test-model", tmp_path, stream=True)
    gw = Gateway(agent, {"model": "test-model", "gateway": {"port": PORT}}, port=PORT)
    gw.engine.learning = False
    monkeypatch.setattr(gw, "_model_for_chat", lambda spec: spec)
    assert gw.start()
    errors: list[str] = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)

        def another(app: str = "", before: str = "", **options):
            options = {"viewport": {"width": 1280, "height": 840}, **options}
            pg = browser.new_context(**options).new_page()
            pg.on("pageerror", lambda e: errors.append(str(e)))
            if app:
                pg.add_init_script("window.pywebview = {api: {" + app + "}};")
            if before:
                pg.add_init_script(before)
            pg.goto(f"http://127.0.0.1:{PORT}/" + ("?shell=desktop" if app else ""))
            pg.wait_for_selector("#input:enabled")
            return pg

        yield another
        browser.close()
    gw.stop()
    assert not errors


def open_chat(page, title: str) -> None:
    page.locator(".chat-item-j .ci-title", has_text=title).click()
    expect(page.locator("#conversationTitle")).to_have_text(title)
    page.wait_for_selector("#log .msg-row")


# -- find in this chat -----------------------------------------------------------------------------
OLD_WEB_VIEW = "delete window.Highlight;"


def now_at(page) -> str:
    return page.evaluate("find.at < 0 ? '' : findRange(find.list[find.at]).toString()")


@pytest.mark.parametrize("before", ["", OLD_WEB_VIEW], ids=["marks", "frames"])
def test_find_walks_through_the_open_chat(window, before) -> None:
    page = window(before=before)
    open_chat(page, "Photos")
    page.fill("#input", "half a sentence")
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("Control+f")
    expect(page.locator("#findInput")).to_be_focused()
    page.keyboard.type("photo")
    # The question, the thoughts, a word that is half bold, a list, a table and two in the code.
    count = page.locator("#findCount")
    expect(count).to_have_text("1 of 7")
    seen = []
    thoughts = page.locator("#log details.think-box")
    for at in range(1, 8):
        expect(count).to_have_text(f"{at} of 7")
        assert now_at(page) == "photo"
        seen.append(
            page.evaluate("find.list[find.at][0].parentElement.closest(FIND_BLOCKS).tagName")
        )
        # Folded text opens for the match in it, and closes again when one goes on.
        assert thoughts.evaluate("d => d.open") is (at == 2)
        page.keyboard.press("Enter")
    assert {"LI", "TD", "PRE"} <= set(seen)
    expect(count).to_have_text("1 of 7")  # round again
    page.keyboard.press("Shift+Enter")
    expect(count).to_have_text("7 of 7")
    if before:
        frame = page.locator(".find-frames i")
        expect(frame).to_have_count(1)
        # The frame stands around the word, and goes along when the chat scrolls.
        away = """() => { const r = findRange(find.list[find.at]).getBoundingClientRect();
            const f = document.querySelector('.find-frames i').getBoundingClientRect();
            return [Math.round(f.left - r.left), Math.round(f.top - r.top)]; }"""
        assert page.evaluate(away) == [-2, -1]
        page.evaluate("() => { log.scrollTop -= 90; }")
        assert page.evaluate(away) == [-2, -1]
    else:
        assert page.evaluate("CSS.highlights.get('find').size") == 7
        assert page.evaluate("[...CSS.highlights.get('find-now')].join()") == "photo"
    page.keyboard.press("Escape")
    expect(page.locator("#findBar")).to_be_hidden()
    expect(page.locator("#input")).to_be_focused()
    assert page.evaluate("input.selectionStart") == len("half a sentence") - 1
    assert page.evaluate("!window.Highlight || CSS.highlights.size === 0")
    expect(page.locator(".find-frames")).to_have_count(0)


def test_find_opens_a_long_message_and_says_when_there_is_nothing(window) -> None:
    page = window()
    open_chat(page, "A long log")
    message = page.locator(".user-message-text")
    folded = "d => d.classList.contains('folded')"
    assert message.evaluate(folded)
    page.keyboard.press("Control+f")
    page.keyboard.type("needle")
    expect(page.locator("#findCount")).to_have_text("1 of 2")
    assert not message.evaluate(folded)
    page.keyboard.press("F3")
    expect(page.locator("#findCount")).to_have_text("2 of 2")
    assert message.evaluate(folded)
    page.fill("#findInput", "zebra")
    expect(page.locator("#findCount")).to_have_text("No matches")
    expect(page.locator("#findNext")).to_be_disabled()


def test_find_keeps_up_with_a_reply_and_leaves_with_the_chat(window) -> None:
    page = window()
    page.fill("#input", "a slow one")
    page.keyboard.press("Enter")
    expect(page.locator("#log")).to_contain_text("photo2")
    page.keyboard.press("Control+f")
    page.keyboard.type("photo")
    count = page.locator("#findCount")
    expect(count).to_have_text(re.compile(r"^1 of [12]\d$"))  # and up, with every word
    # Escape belongs to the bar before it stops the reply.
    page.keyboard.press("Escape")
    expect(page.locator("#findBar")).to_be_hidden()
    assert page.evaluate("state.busy")
    page.keyboard.press("Control+f")
    expect(page.locator("#findInput")).to_have_value("photo")
    expect(count).to_have_text("1 of 60", timeout=10000)
    open_chat(page, "Photos")
    expect(page.locator("#findBar")).to_be_hidden()


def test_without_a_chat_the_same_keys_search_everything(window) -> None:
    page = window()
    page.keyboard.press("Control+f")
    expect(page.locator("#paletteInput")).to_be_focused()


def test_the_shortcuts_work_with_every_keyboard_and_leave_a_macs_own_alone(window) -> None:
    """A Russian keyboard sends "л" for Ctrl+K, and none of the shortcuts did anything. On a Mac
    Ctrl+K, Ctrl+F and Ctrl+B edit the line being written, and Cmd+M is for the window."""
    page = window()
    press = """([key, code, more]) => document.activeElement.dispatchEvent(new KeyboardEvent('keydown',
      {key, code, bubbles: true, cancelable: true, ...more}))"""
    search, sidebar = page.locator("#paletteInput"), page.locator("#sessionsPanel")
    page.evaluate(press, ["л", "KeyK", {"ctrlKey": True}])
    expect(search).to_be_focused()
    page.evaluate(press, ["λ", "KeyK", {"ctrlKey": True}])
    expect(search).to_be_hidden()
    page.evaluate(press, ["б", "Comma", {"ctrlKey": True}])
    expect(page.locator("#settingsModal")).to_be_visible()
    page.keyboard.press("Escape")
    # What AltGr writes on such a keyboard is a letter, not a shortcut.
    page.evaluate(press, ["−", "KeyK", {"ctrlKey": True, "altKey": True}])
    expect(search).to_be_hidden()

    page.context.add_init_script(
        "Object.defineProperty(navigator, 'platform', {get: () => 'MacIntel'})"
    )
    page.reload()
    expect(page.locator("#micBtn")).to_have_attribute("title", "Voice input (⌃ M)")
    page.fill("#input", "a line")
    for key in ("k", "f", "b"):
        page.keyboard.press(f"Control+{key}")
        expect(page.locator("#input")).to_be_focused()
    assert page.evaluate(press, ["m", "KeyM", {"metaKey": True}]), "Cmd+M was taken from the window"
    expect(sidebar).not_to_have_attribute("inert", "")
    page.keyboard.press("Meta+b")
    expect(sidebar).to_have_attribute("inert", "")
    # To the beginning and the end of a chat, where a keyboard has no Home and no End.
    page.fill("#input", LONG)
    page.keyboard.press("Enter")
    expect(page.locator(".msg-row.assistant")).to_contain_text("needle is here")
    page.wait_for_timeout(300)
    page.keyboard.press("Meta+ArrowUp")
    page.wait_for_timeout(300)
    assert page.evaluate("log.scrollTop") == 0 and not page.query_selector(".edit-area")
    page.keyboard.press("Meta+ArrowDown")
    page.wait_for_timeout(600)
    assert page.evaluate("log.scrollHeight - log.clientHeight - log.scrollTop") < 40
    page.keyboard.press("Meta+k")
    expect(search).to_be_focused()


@pytest.mark.parametrize("how", ["isComposing: true", "keyCode: 229"])  # the second is Safari
def test_the_keys_that_put_a_word_together_do_nothing_else(window, how) -> None:
    """In Japanese, Enter takes the word on offer and the arrows go through the others. It opened
    the first result, and in the Mac app it sent half a message."""
    page = window()

    def press(where: str, key: str) -> None:
        page.evaluate(
            "([where, key]) => document.querySelector(where).dispatchEvent(new KeyboardEvent("
            "'keydown', {key, bubbles: true, cancelable: true, %s}))" % how,
            [where, key],
        )

    page.keyboard.press("Control+k")
    page.fill("#paletteInput", "settings")
    first = page.locator(".pal-item.active").inner_text()
    press("#paletteInput", "ArrowDown")
    assert page.locator(".pal-item.active").inner_text() == first
    press("#paletteInput", "Enter")
    press("#paletteInput", "Escape")
    page.wait_for_timeout(200)
    expect(page.locator("#paletteInput")).to_be_visible()
    page.keyboard.press("Escape")
    page.fill("#input", "にほん")
    press("#input", "Enter")
    page.wait_for_timeout(200)
    assert page.input_value("#input") == "にほん" and page.locator(".msg-row").count() == 0
    page.press("#input", "Enter")
    expect(page.locator(".msg-row.user")).to_have_count(1)


# -- the search over everything --------------------------------------------------------------------
def look_for(page, words: str) -> dict[str, list[str]]:
    """What the search has once the messages are searched too, group by group in their order."""
    if page.evaluate("$('#paletteModal').classList.contains('hidden')"):  # it may be fading out
        page.keyboard.press("Control+k")
    page.fill("#paletteInput", words)
    for _ in range(100):
        if not page.evaluate("pal.looking"):
            break
        page.wait_for_timeout(30)
    return page.evaluate(
        """() => { const all = {}; let group = '';
          for (const el of document.querySelectorAll('#paletteList > *')) {
            if (el.className === 'pal-group') all[group = el.textContent] = [];
            else if (el.matches('.pal-item')) all[group].push(el.querySelector('.pal-label').textContent);
          } return all; }"""
    )


def test_the_search_finds_what_a_person_can_see(window) -> None:
    save("New York in spring", "hi", "hello", age=3)
    page = window()
    first = {
        "new": ("Actions", "New chat"),
        "lisbon": ("Projects", "Lisbon trip"),
        "photos": ("Chats", "Photos"),
        "font": ("Settings", "Text size"),
        "bigger": ("Settings", "Text size"),
        "password": ("Settings", "OpenAI API key"),
        "voice": ("Settings", "Voice"),
        "delete": ("Settings", "Delete all chats"),
        "notif": ("Settings", "Notifications"),
        "settings": ("Actions", "Open settings"),
        "alfama": ("In messages", "Seven days in May"),
    }
    heights = set()
    for words, (group, name) in first.items():
        groups = look_for(page, words)
        assert list(groups.items())[0][0] == group, words
        assert groups[group][0] == name, words
        heights.add(page.locator(".pal-card").bounding_box()["height"])
    assert look_for(page, "lisbon")["Chats"] == ["Seven days in May"]  # by its project's name
    assert "Theme" in look_for(page, "dark")["Settings"]
    assert "New York in spring" in look_for(page, "new")["Chats"]
    assert look_for(page, "zebra") == {}
    heights.add(page.locator(".pal-card").bounding_box()["height"])
    assert len(heights) == 1  # the window doesn't jump while one types
    # Nothing is open, so there is nothing to rename. "new" and Enter makes a new chat.
    assert "Actions" not in look_for(page, "rename")
    open_first = look_for(page, "new york")
    assert list(open_first) == ["Chats"]
    page.keyboard.press("Enter")
    expect(page.locator("#conversationTitle")).to_have_text("New York in spring")
    look_for(page, "new")
    page.keyboard.press("Enter")
    expect(page.locator("#conversationTitle")).to_have_text("New chat")


def test_the_search_does_things_to_the_open_chat(window) -> None:
    page = window()
    open_chat(page, "Photos")
    assert look_for(page, "rename")["Actions"] == ["Rename this chat"]
    page.keyboard.press("Enter")
    expect(page.locator("#hdrTitle .name-field, .conversation-heading .name-field")).to_be_focused()
    page.keyboard.type("Pictures")  # the old name is selected, so typing replaces it
    page.keyboard.press("Enter")
    expect(page.locator("#conversationTitle")).to_have_text("Pictures")
    assert look_for(page, "add to a project")["Actions"] == ["Add this chat to a project"]
    page.keyboard.press("Enter")
    page.locator("#projectModal").get_by_text("Lisbon trip").click()
    expect(page.locator(".sess-in-project .ci-title", has_text="Pictures")).to_be_visible()
    look_for(page, "delete")
    page.keyboard.press("Enter")
    expect(page.locator("#confirmModal")).to_be_visible()  # asked, like everywhere else
    page.click("#confirmOk")
    expect(page.locator(".ci-title", has_text="Pictures")).to_have_count(0)


def test_a_setting_or_a_project_opens_where_it_is(window) -> None:
    page = window()
    look_for(page, "bigger")
    page.keyboard.press("Enter")
    expect(page.locator("#stPaneTitle")).to_have_text("Appearance")
    row = page.locator(".st-row", has=page.locator("#lblTextSize"))
    expect(row.locator('[aria-checked="true"]')).to_be_focused()
    expect(row).to_have_class("st-row found")
    expect(row).to_have_class("st-row")  # lit up for a moment only
    page.keyboard.press("Escape")
    look_for(page, "anthropic key")
    page.keyboard.press("Enter")
    expect(page.locator("#setAnthropicKey")).to_be_focused()
    page.keyboard.press("Escape")
    page.keyboard.press("Control+b")
    expect(page.locator("#sessionsPanel")).to_have_attribute("inert", "")
    look_for(page, "lisbon")
    page.keyboard.press("Enter")
    expect(page.locator(".sess-project .sg-disclosure")).to_be_focused()
    expect(page.locator(".sess-in-project .ci-title")).to_be_visible()


def test_a_slip_in_a_word_is_forgiven_when_nothing_else_is_found(window) -> None:
    save("A letter", "From the landlord", "The heating is replaced.", age=4)
    page = window()
    assert look_for(page, "apperance") == {"Close matches": ["Appearance"]}
    assert look_for(page, "phtoos") == {"Close matches": ["Photos"]}
    assert look_for(page, "landlrd") == {"Close matches": ["A letter"]}
    expect(page.locator("#paletteList .pal-sub mark")).to_have_text("landlord")
    page.keyboard.press("Enter")
    expect(page.locator(".found")).to_have_text("From the landlord")
    # A setting that is spelled that way is no reason to list chats that are only close to it.
    save("Choices", "Which choice?", "This one.", age=4)
    assert "Close matches" not in look_for(page, "voice")


def test_a_hit_opens_at_the_message_that_has_all_the_words(window) -> None:
    said = []
    for week in range(1, 25):
        said += [f"What about week {week}?", f"In week {week}, water the garden.\n\n12 cm apart."]
    save("Planning the garden", *said)
    page = window()
    look_for(page, "garden week 12")
    page.keyboard.press("Enter")
    place = page.locator(".found")
    expect(place).to_have_text("In week 12, water the garden.")
    expect(place).to_be_in_viewport()
    # Ctrl+F goes on from there.
    page.keyboard.press("Control+f")
    expect(page.locator("#findInput")).to_have_value("week 12")
    expect(page.locator("#findCount")).to_have_text("2 of 2")
