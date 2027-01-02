"""What a person does to a conversation in the page, in a real browser.

Sending, stopping, queueing, editing, regenerating, attaching and commands are held together by
state that lives only in the page: which chat is open, which reply is running, what is still in
the message box. Python tests can't see it go wrong. Each test here is a journey that lost a
message, sent one twice, or left a person without a way on.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.engine import QueryEngine  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaError  # noqa: E402

PORT = 18981


class EchoClient:
    """Answers "re: <last line>". A last line with "slow" streams for a while, "quiet" says
    nothing for a while first, and "fail" fails."""

    def __init__(self) -> None:
        self.requests: list[list[dict]] = []
        self.down = False
        self.wait = 0.0
        self.reply: str | None = None  # said instead, whatever was asked

    def list_models(self):
        return [{"name": "test-model"}]

    def _answer(self, messages) -> str:
        self.requests.append(list(messages))
        users = [str(m["content"]) for m in messages if m["role"] == "user"]
        asked = users[-1].strip().splitlines()[-1]
        time.sleep(self.wait)
        if self.down or "fail" in asked:
            raise OllamaError("model runner has unexpectedly stopped")
        return self.reply or f"re: {asked}"

    def chat(self, model=None, messages=(), **_k):
        if "short title" in str(messages[-1]["content"]):
            return {"role": "assistant", "content": "Echo"}
        return {"role": "assistant", "content": self._answer(messages)}

    def chat_stream(self, model=None, messages=(), **_k):
        yield self._answer(messages)

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        said = self._answer(messages)
        if "quiet" in said:
            time.sleep(1.5)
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
        "els => els.map(e => e.querySelector('.user-message-text, .msg-body, .edit-area').textContent.trim())",
    )


def saved(gw) -> list[str]:
    """What was said. A reply that failed before its first word is saved too, as its reason."""
    data = sessions.load(gw.session["id"]) or {}
    return [m["content"] for m in data.get("messages") or [] if m["content"]]


def act(pg, row: int, name: str) -> None:
    assert until(lambda: pg.evaluate("_glide.to === null"))  # the question has reached the top
    pg.locator(".msg-row").nth(row).locator(f'[data-act="{name}"]').click(force=True)


# -- editing and regenerating -------------------------------------------------


def test_regenerate_in_a_long_chat_replaces_only_that_reply(page, app):
    # After a new message the page keeps the last 240 rows. Regenerate sent the row's place among
    # those, which in the saved chat was a message 41 turns earlier: all of them were deleted.
    gw, _workspace = app
    turns = []
    for i in range(200):
        turns += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    chat = {"id": "long", "title": "Long", "model": gw._model_spec, "messages": turns}
    sessions.save(chat)
    page.evaluate("loadChat('long')")
    assert until(lambda: rows(page)[-1:] == ["a199"])
    say(page, "q200")
    assert len(rows(page)) < 400
    act(page, len(rows(page)) - 3, "regen")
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
    assert until(lambda: rows(page) == ["alpha fail", "bravo two", "re: bravo two"])
    assert until(lambda: saved(gw) == ["alpha fail", "bravo two", "re: bravo two"])


def test_an_edit_of_a_message_that_is_gone_shows_the_chat_as_it_is(page, app):
    # Another window took it out, and this one still shows it. It ended in "invalid message index
    # 6", and later in a note under a message that could never be sent, however often it was tried.
    gw, _workspace = app
    say(page, "one")
    say(page, "two")
    gw.engine.messages = [m for m in gw.engine.messages if m["content"] not in ("one", "re: one")]
    act(page, 0, "edit")
    page.fill(".edit-area", "one again")
    page.press(".edit-area", "Enter")
    assert until(lambda: page.query_selector(".note-row.err:has-text('changed in another window')"))
    assert rows(page) == ["two", "re: two"]
    assert page.input_value("#input") == "one again"


# -- queueing, stopping and drafts ----------------------------------------------


def start(pg, text: str) -> None:
    say(pg, text, wait=False)
    assert until(lambda: busy(pg))


def attach(pg, name: str, data: bytes) -> None:
    pg.set_input_files(
        "#fileInput", files=[{"name": name, "mimeType": "text/plain", "buffer": data}]
    )
    assert until(lambda: name in attached(pg) and not pg.query_selector(".attach-chip.pending"))


def attached(pg) -> str:
    return " ".join(pg.locator(".attach-chip").all_inner_texts())


def test_several_lines_have_the_width_of_the_box(page, app):
    """They ran in a column between the paper clip and the microphone. And Stop stood where Send had
    been, so a click on Send during a reply was a Stop."""

    def sides(selector: str) -> list[float]:
        return page.evaluate(
            "s => { const r = document.querySelector(s).getBoundingClientRect(); return [r.left, r.right]; }",
            selector,
        )

    page.fill("#input", "one line")
    beside, send, box = sides("#input"), sides("#send"), sides("#cmdBox")
    page.fill("#input", "a good deal more than one line " * 6)
    wide = sides("#input")
    assert wide[0] - box[0] < 20 and box[1] - wide[1] < 20
    assert wide[0] < beside[0] and beside[1] < wide[1]
    assert sides("#send") == send
    page.fill("#input", "one line")
    assert sides("#input") == beside

    start(page, "slow")
    page.fill("#input", "next")
    assert sides("#send") == send and sides("#stopBtn")[1] <= send[0]
    page.fill("#input", "")
    page.click("#stopBtn")
    assert until(lambda: not busy(page))


def test_everything_written_during_a_reply_is_sent(page, app):
    # A second message replaced the first one, and a file attached meanwhile was left behind.
    gw, _workspace = app
    start(page, "slow")
    attach(page, "one.txt", b"what the file says")
    say(page, "first thought", wait=False)
    say(page, "second thought", wait=False)
    # One reply for each, in the order they were written.
    assert until(lambda: len(saved(gw)) == 6 and not busy(page))
    _slow, reply, first, _re_first, second, _re_second = saved(gw)
    assert "re: slow" in reply
    assert first.startswith("first thought") and "what the file says" in first
    assert second == "second thought"


def test_a_waiting_message_never_goes_to_another_chat(page, app):
    # Opening another chat ended the reply, and the message waiting for it was sent there. The
    # reply goes on now, and the message waits for it in its own chat.
    say(page, "chat one")
    one = page.evaluate("state.currentId")
    page.evaluate("newChat()")
    assert until(lambda: not rows(page))
    say(page, "chat two")
    two = page.evaluate("state.currentId")
    start(page, "slow")
    say(page, "for chat two", wait=False)
    page.evaluate(f"loadChat('{one}')")
    assert until(lambda: rows(page) == ["chat one", "re: chat one"] and not busy(page))
    time.sleep(0.5)
    assert rows(page) == ["chat one", "re: chat one"]
    assert page.input_value("#input") == ""
    page.evaluate(f"loadChat('{two}')")
    assert until(lambda: rows(page)[-2:] == ["for chat two", "re: for chat two"])
    assert len(rows(page)) == 6 and page.input_value("#input") == ""


def test_what_was_not_sent_is_still_there_after_a_reload(page, app):
    gw, _workspace = app
    say(page, "hello")
    start(page, "slow")
    attach(page, "one.txt", b"what the file says")
    say(page, "waiting", wait=False)
    attach(page, "two.txt", b"for later")
    page.type("#input", "half a sentence")
    page.reload()
    page.wait_for_selector("#input:enabled")
    # The reply goes on, and so does the wait for it.
    assert until(lambda: busy(page) and page.locator(".queue-row").count() == 1)
    assert page.input_value("#input") == "half a sentence" and "two.txt" in attached(page)
    assert until(lambda: len(saved(gw)) == 6 and not busy(page))
    assert saved(gw)[4].startswith("waiting") and "what the file says" in saved(gw)[4]
    assert page.input_value("#input") == "half a sentence" and "two.txt" in attached(page)


def test_an_attached_file_stays_with_its_chat(page):
    # It stayed in the box and went out with the next message of whichever chat was opened.
    say(page, "chat one")
    one = page.evaluate("state.currentId")
    attach(page, "for-one.txt", b"1")
    page.evaluate("newChat()")
    assert until(lambda: not rows(page))
    assert attached(page) == ""
    page.evaluate(f"loadChat('{one}')")
    assert until(lambda: "for-one.txt" in attached(page))


def test_what_is_typed_during_the_first_reply_does_not_reach_the_next_new_chat(page):
    start(page, "slow")
    page.type("#input", "typed meanwhile")
    assert until(lambda: not busy(page))
    page.evaluate("newChat()")
    assert until(lambda: not rows(page))
    assert page.input_value("#input") == ""


def test_a_message_right_after_stop_is_sent(page, app):
    # A model that is still reading only notices Stop at its first word, and until then the next
    # message was refused with "Cagentic is still working on the previous message."
    gw, _workspace = app
    say(page, "hello")
    start(page, "quiet")
    page.click("#stopBtn")
    assert until(lambda: not busy(page))
    say(page, "next")
    assert rows(page)[-2:] == ["next", "re: next"]
    assert until(lambda: saved(gw)[-2:] == ["next", "re: next"])


def test_a_message_stopped_while_it_waited_stays_in_the_chat(page, app):
    gw, _workspace = app
    say(page, "hello")
    start(page, "quiet")
    page.click("#stopBtn")
    assert until(lambda: not busy(page))
    start(page, "slow after stop")
    page.click("#stopBtn")
    assert until(lambda: not busy(page))
    assert until(lambda: saved(gw)[2:4] == ["quiet", "slow after stop"])


@pytest.mark.parametrize("on_its_way", [False, True], ids=["reply-begun", "message-on-its-way"])
def test_stop_never_sends_the_waiting_message(page, on_its_way):
    # The page told the gateway first and let go of the reply after that. A reply that ended by
    # itself in between sent the waiting message, and Stop then cut off its answer. It still did
    # when Stop was pressed before the gateway had said that it has the message.
    say(page, "hello")
    page.evaluate(
        "hold => { const f = window.fetch; window.fetch = async (u, o) => {"
        " if (String(u).includes('/api/abort')) await new Promise(r => setTimeout(r, 2500));"
        " const got = await f(u, o);"
        " if (hold && u === '/api/chat') { hold = false;"
        " await new Promise(r => { window.letItIn = r; }); }"
        " return got; }; }",
        on_its_way,
    )
    start(page, "quiet")
    say(page, "waiting", wait=False)
    if on_its_way:
        assert until(lambda: page.evaluate("!!window.letItIn"))
    page.click("#stopBtn")
    if on_its_way:
        page.evaluate("letItIn()")
    assert until(lambda: not busy(page))
    time.sleep(0.5)
    assert page.input_value("#input") == "waiting"
    # The answer was done before the Stop got there: it is in the chat, and so it is shown.
    assert rows(page) == ["hello", "re: hello", "quiet", "re: quiet"]


def test_a_waiting_message_that_comes_back_brings_the_keyboard_along(page):
    # Esc put it back in the box, and the keyboard stayed on what had been clicked last: Enter
    # folded the model's thoughts again instead of sending it.
    say(page, "hello")
    clicked = "document.querySelector('.msg-row button').focus()"
    start(page, "quiet")
    say(page, "waiting", wait=False)
    page.evaluate(clicked)
    page.keyboard.press("Escape")
    assert until(lambda: page.input_value("#input") == "waiting")
    assert page.evaluate("document.activeElement.id") == "input"

    # Not from under somebody who types somewhere else.
    page.fill("#input", "")
    start(page, "quiet")
    say(page, "waiting", wait=False)
    page.click("#modelSwitch")
    page.evaluate("abortGeneration()")
    assert until(lambda: page.input_value("#input") == "waiting")
    assert page.evaluate("document.activeElement.id") == "mmSearch"


# -- attachments, long messages and double clicks ----------------------------------


def double_click(pg, selector: str) -> None:
    """With the mouse itself: the second click lands on whatever is there by then."""
    box = pg.locator(selector).last.bounding_box()
    pg.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def test_a_refused_file_says_why_and_does_not_hold_up_the_message(page, app):
    # Every refusal read "upload failed", and the chip stayed after the message was sent.
    gw, _workspace = app
    page.set_input_files(
        "#fileInput",
        files=[
            {"name": "old.doc", "mimeType": "application/msword", "buffer": b"\xd0\xcf\x11\xe0\0"}
        ],
    )
    assert until(lambda: "save it as .docx" in attached(page))
    say(page, "hello")
    assert attached(page) == ""
    assert saved(gw)[:2] == ["hello", "re: hello"]


def test_enter_sends_after_a_file_was_added(page):
    """The keyboard stayed on the paper clip, so Enter opened the file window once more and the
    message stayed where it was."""
    page.fill("#input", "look at this")
    with page.expect_file_chooser() as window:
        page.click("#attachBtn")
    window.value.set_files([{"name": "n.txt", "mimeType": "text/plain", "buffer": b"hello"}])
    assert until(lambda: "n.txt" in attached(page))
    assert until(lambda: not page.query_selector(".attach-chip.pending"))
    page.keyboard.press("Enter")
    assert until(lambda: len(rows(page)) == 2 and not busy(page)), rows(page)
    assert rows(page)[0].startswith("look at this")


def test_a_damaged_picture_is_called_damaged(page):
    # A small one was sent, for the model to trip over. One above 8 MB was "larger than 8 MB".
    for size in (2_000, 9 * 1024 * 1024):
        noise = {"name": f"{size}.jpg", "mimeType": "image/jpeg", "buffer": b"\xff\xd8" * size}
        page.set_input_files("#fileInput", files=[noise])
        assert until(lambda: "The file is damaged" in attached(page))
        page.click("#attachBar .ac-x")
        assert until(lambda: attached(page) == "")


PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def test_the_question_put_beside_a_file_makes_room_for_your_own(page):
    """ "Ask about a file" wrote "Summarize this file" with the cursor behind it, and the question
    that people then typed went out as "Summarize this fileWhen is the rent due?"."""
    for typed, sent in (
        ("When is the rent due?", "When is the rent due?"),
        ("", "Summarize this file"),
    ):
        page.evaluate("newChat()")
        with page.expect_file_chooser() as window:
            page.click("#starterPromptList .qcard:has-text('Ask about a file')")
        file = {"name": "contract.txt", "mimeType": "text/plain", "buffer": b"on the third"}
        window.value.set_files(files=[file])
        assert until(lambda: "contract.txt" in attached(page))
        assert until(lambda: not page.query_selector(".attach-chip.pending"))
        page.keyboard.type(typed)
        page.keyboard.press("Enter")
        page.wait_for_selector(".msg-row.user")
        assert page.locator(".user-message-text").all_inner_texts() == [sent]
        assert until(lambda: not busy(page))


def test_a_sent_picture_is_shown_now_and_after_a_reload(page, monkeypatch):
    monkeypatch.setattr(QueryEngine, "sees_pictures", lambda *_: False)
    page.set_input_files(
        "#fileInput",
        files=[{"name": "tatil fotoğrafı.png", "mimeType": "image/png", "buffer": PIXEL}],
    )
    assert until(lambda: "tatil fotoğrafı.png" in attached(page) and "adding" not in attached(page))
    say(page, "look")
    shown = ".user-picture img[alt='tatil fotoğrafı.png']"
    assert until(lambda: page.query_selector(shown))
    # That the model didn't see it, and the way out, were gone when the chat was opened again.
    why = "() => [...document.querySelectorAll('.note-row')].map(n => n.innerText.split('\\n'))"
    page.wait_for_selector(".note-row")
    told = page.evaluate(why)
    assert "can't see pictures" in told[0][0] and told[0][-1] == "Choose one that can"
    page.wait_for_selector("#stopBtn", state="hidden")
    page.reload()
    page.wait_for_selector("#input:enabled")
    assert until(lambda: page.query_selector(shown)) and page.evaluate(why) == told
    page.click(".note-act")
    page.wait_for_selector("#modelMenu:not(.hidden)")


def add_pictures(pg, **files: bytes) -> list[dict]:
    """Add files by hand and wait for them; `name_ext` is the file name.ext."""
    named = {name.replace("_", "."): data for name, data in files.items()}
    pg.set_input_files(
        "#fileInput",
        files=[{"name": n, "mimeType": "image/any", "buffer": data} for n, data in named.items()],
    )
    assert until(lambda: pg.evaluate("_attachments.length&&_attachments.every(a=>!a.pending)"), 30)
    return pg.evaluate("_attachments.map(({name,path,error})=>({name,path,error}))")


def test_a_photo_from_a_phone_is_made_smaller_and_stays_upright(page, app):
    """It was refused for its 8 MB. A phone keeps a photo lying on its side and says so in it."""
    _gw, workspace = app
    drawn = page.evaluate(
        """()=>{ const c=document.createElement('canvas'); c.width=3000; c.height=2000;
        const g=c.getContext('2d'), d=g.createImageData(3000,2000);
        for(let i=0;i<d.data.length;i+=4){ const left=i/4%3000<1500, n=Math.random()*120;
          d.data[i]=left?255:n; d.data[i+1]=n; d.data[i+2]=left?n:255; d.data[i+3]=255; }
        g.putImageData(d,0,0); return c.toDataURL('image/jpeg',1).split(',')[1]; }"""
    )
    photo = base64.b64decode(drawn)
    # "Turn me to the right": the red half, on the left as it is stored, belongs at the top.
    turned = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"
    photo = photo[:2] + b"\xff\xe1" + (len(turned) + 2).to_bytes(2, "big") + turned + photo[2:]
    assert len(photo) > 8 * 1024 * 1024
    [sent] = add_pictures(page, beach_JPG=photo)
    assert sent["name"] == "beach.jpg" and not sent["error"]
    data = (workspace / sent["path"]).read_bytes()
    assert len(data) < 4 * 1024 * 1024
    seen = page.evaluate(
        """async b=>{ const i=new Image(); i.src='data:image/jpeg;base64,'+b; await i.decode();
        const c=document.createElement('canvas'), g=c.getContext('2d'); c.width=1; c.height=2;
        g.drawImage(i,0,0,1,2); const [r,,b1,,r2,,b2]=g.getImageData(0,0,1,2).data;
        return {w:i.naturalWidth,h:i.naturalHeight,redAbove:r>b1,blueBelow:b2>r2}; }""",
        base64.b64encode(data).decode(),
    )
    assert seen == {"w": 1582, "h": 2372, "redAbove": True, "blueBelow": True}


def test_other_pictures_stay_as_they_are_or_become_one_a_model_knows(page, app):
    _gw, workspace = app
    # One white pixel, the way Paint keeps it.
    bmp = b"BM:\0\0\0\0\0\0\0" + b"6\0\0\0(\0\0\0\x01\0\0\0\x01\0\0\0\x01\0\x18\0"
    bmp += b"\0" * 24 + b"\xff\xff\xff\0"
    small, paint, iphone = add_pictures(
        page, lamp_png=PIXEL, paint_bmp=bmp, holiday_heic=b"\0\0\0\x18ftypheic" + b"\0" * 40
    )
    assert (workspace / small["path"]).read_bytes() == PIXEL
    assert (workspace / paint["path"]).read_bytes()[:3] == b"\xff\xd8\xff"
    assert paint["name"] == "paint.jpg"
    # Chrome can't read what an iPhone writes. Where the window can (a Mac), it goes along.
    assert "save it as a JPEG" in iphone["error"] and "holiday.heic" in attached(page)


def test_what_was_sent_can_be_opened_again(page):
    """A sent file was a grey label, and a sent picture stayed 320 pixels wide."""
    page.set_input_files(
        "#fileInput",
        files=[
            {"name": "prices.csv", "mimeType": "text/csv", "buffer": b"lamp,12"},
            {"name": "lamp.png", "mimeType": "image/png", "buffer": PIXEL},
        ],
    )
    assert until(lambda: page.evaluate("_attachments.length==2&&_attachments.every(a=>!a.pending)"))
    say(page, "look")
    # The picture first, and the file on a line of its own under it.
    lines = page.locator(".msg-row.user .user-attachments > div")
    assert until(lambda: lines.nth(0).locator("img[alt='lamp.png']").count() == 1)
    assert lines.nth(1).inner_text() == "prices.csv"

    asked: list[dict] = []
    page.route(
        "**/api/files/show",
        lambda route: (asked.append(route.request.post_data_json), route.fulfill(json={"ok": 1})),
    )
    page.click(".user-attachment")
    assert until(lambda: asked)
    assert Path(asked[0]["path"]).name.endswith("prices.csv") and asked[0]["how"] == "open"

    page.click(".user-picture")
    page.wait_for_selector("#pictureModal:not(.hidden) img[src^='blob:']")
    page.keyboard.press("Escape")
    assert page.evaluate("$('#pictureModal').classList.contains('hidden')")
    assert until(lambda: page.evaluate("document.activeElement.className") == "user-picture")


def test_the_files_of_a_message_are_there_when_it_is_edited(page, app):
    # They went along unseen, and there was no way to leave one out.
    gw, _workspace = app
    attach(page, "wrong.txt", b"the wrong one")
    attach(page, "right.txt", b"the right one")
    say(page, "read these")
    assert "the wrong one" in str(gw.engine.client.requests[-1][-1]["content"])

    page.hover(".msg-row.user")
    page.click('[data-act="edit"]')
    chips = page.locator(".msg-row.editing .attach-chip")
    assert until(lambda: chips.count() == 2)
    chips.filter(has_text="wrong.txt").get_by_role("button").click()
    assert page.evaluate("document.activeElement.className") == "edit-area"
    page.keyboard.type(" again")
    page.keyboard.press("Enter")
    assert until(lambda: len(gw.engine.client.requests) == 2 and not busy(page))

    assert rows(page)[0] == "read these again"
    said = str(gw.engine.client.requests[-1][-1]["content"])
    assert "the right one" in said and "the wrong one" not in said
    assert page.inner_text(".msg-row.user .user-attachments") == "right.txt"


def test_the_pencil_on_the_question_being_answered_stops_the_answer(page, app):
    # It said to wait for the reply to end. What it means is: stop, I want to ask it differently.
    gw, _workspace = app
    say(page, "slow", wait=False)
    assert until(lambda: "word3" in page.inner_text("#log"))
    page.hover(".msg-row.user")
    page.click('[data-act="edit"]')
    page.wait_for_selector(".edit-area:focus")
    assert not busy(page)
    page.keyboard.press("Control+a")
    page.keyboard.type("hello")
    page.keyboard.press("Enter")
    assert until(lambda: rows(page) == ["hello", "re: hello"] and not busy(page))


def test_a_message_too_long_for_the_model_is_asked_about_first(page, app):
    gw, _workspace = app
    paste = "a paragraph of text. " * 20000
    page.fill("#input", paste)
    page.press("#input", "Enter")
    assert until(lambda: page.is_visible("#confirmModal"))
    page.click("#confirmCancel")
    assert page.input_value("#input") == paste
    assert not busy(page) and saved(gw) == []


def test_a_double_click_on_the_pencil_opens_the_editor_and_sends_nothing(page, app):
    # Send appeared under the pointer, and the second click pressed it.
    gw, _workspace = app
    say(page, "hello")
    page.hover(".msg-row.user")
    double_click(page, '[data-act="edit"]')
    time.sleep(0.4)
    page.keyboard.type(" again")
    assert page.input_value(".edit-area") == "hello again"
    assert len(gw.engine.client.requests) == 1


def test_esc_goes_back_to_where_the_editor_was_opened_from(page):
    # After the arrow up it left the cursor on the pencil, and what was typed next went nowhere.
    say(page, "hello")
    page.press("#input", "ArrowUp")
    page.wait_for_selector(".edit-area:focus")
    page.keyboard.press("Escape")
    page.keyboard.type("next")
    assert page.input_value("#input") == "next"
    page.hover(".msg-row.user")
    page.click('[data-act="edit"]')
    page.wait_for_selector(".edit-area:focus")
    page.keyboard.press("Escape")
    assert page.evaluate("document.activeElement.dataset.act") == "edit"


def test_a_double_click_on_send_does_not_stop_the_reply(page):
    page.fill("#input", "quiet")
    double_click(page, "#send")
    assert until(lambda: rows(page)[-1:] == ["re: quiet"])
    assert not page.query_selector(".note-row:has-text('Stopped')")


# -- every version of a question and its reply --------------------------------------


def versions(pg) -> list[str]:
    """Which version each row shows, "" for a row that has only one."""
    return pg.eval_on_selector_all(
        ".msg-row", "els => els.map(e => e.querySelector('.versions')?.textContent || '')"
    )


def test_every_version_of_a_reply_is_one_click_away(page, app):
    # Regenerate threw the old reply away, and the new one is not always better.
    gw, _workspace = app
    say(page, "one")
    for n in (2, 3):
        gw.engine.client.reply = f"answer {n}"
        act(page, 1, "regen")
        assert until(lambda: versions(page) == ["", f"{n}/{n}"] and not busy(page))
    assert rows(page) == ["one", "answer 3"]
    page.click('.versions [aria-label="Earlier reply"]')
    assert until(lambda: rows(page) == ["one", "answer 2"])
    # The focus is on the arrow, so the next one is one key away.
    page.keyboard.press("Enter")
    assert until(lambda: rows(page) == ["one", "re: one"] and versions(page) == ["", "1/3"])
    assert page.is_disabled('.versions [aria-label="Earlier reply"]')
    page.reload()
    page.wait_for_selector("#input:enabled")
    assert until(lambda: versions(page) == ["", "1/3"])
    # The chat goes on from the one that is shown, and the others stay.
    gw.engine.client.reply = None
    say(page, "two")
    assert until(lambda: saved(gw) == ["one", "re: one", "two", "re: two"])
    page.click('.versions [aria-label="Later reply"]')
    assert until(lambda: rows(page) == ["one", "answer 2"])
    page.click('.versions [aria-label="Earlier reply"]')
    assert until(lambda: rows(page) == ["one", "re: one", "two", "re: two"])


@pytest.mark.parametrize("first", ["stopped", "failed", "stopped in its words", "only a thought"])
def test_the_way_back_from_a_reply_without_words(page, app, first):
    # The arrows stood under a reply's words. One that was stopped or failed before its first has
    # none, so going back to it was a dead end: the good second reply could not be reached any more.
    gw, _workspace = app
    client = gw.engine.client
    if first == "failed":
        client.down = True
        say(page, "one")
    elif first == "only a thought":
        answer = client.chat_stream_assembled

        def think(**asked):
            for n in range(60):
                yield ("thinking", f"Let me see {n}. ")
                time.sleep(0.05)
            yield from answer(**asked)

        client.chat_stream_assembled = think
        say(page, "one", wait=False)
        assert until(lambda: page.query_selector(".msg-row.assistant.tool-only"))
        page.click("#stopBtn")
        assert until(lambda: not busy(page))
        client.chat_stream_assembled = answer
    else:
        client.wait = 0.0 if "words" in first else 1.5
        say(page, "slow one" if "words" in first else "one", wait=False)
        if "words" in first:
            assert until(lambda: page.query_selector(".msg-body:has-text('word3')"))
        else:
            assert until(lambda: client.requests)
        page.click("#stopBtn")
    assert until(lambda: not busy(page) and page.query_selector(".note-row.ending"))
    client.down, client.wait, client.reply = False, 0.0, "the good one"
    if "words" in first:
        act(page, 1, "regen")
    else:
        page.click(".note-act:has-text('Try again')")
    arrows = "() => [...document.querySelectorAll('.versions')].map(e => e.textContent)"
    assert until(lambda: page.evaluate(arrows) == ["2/2"] and not busy(page))
    for _ in range(2):
        page.click('.versions [aria-label="Earlier reply"]')
        assert until(lambda: page.evaluate(arrows) == ["1/2"]), page.inner_text(".j-thread")
        assert page.query_selector(".note-row.ending"), "it still says how it ended"
        # In sight without pointing at anything, and one key leads on.
        shown = "() => getComputedStyle(document.querySelector('.versions').parentElement).opacity"
        assert until(lambda: page.evaluate(shown) == "1")
        assert page.evaluate("() => document.activeElement.ariaLabel") == "Later reply"
        page.click('.versions [aria-label="Later reply"]')
        assert until(lambda: page.evaluate(arrows) == ["2/2"])
        assert "the good one" in page.inner_text(".msg-row.assistant")
    # Asked again from there, and again without a word: the arrows come back with the old one.
    page.click('.versions [aria-label="Earlier reply"]')
    assert until(lambda: page.evaluate(arrows) == ["1/2"])
    if "words" not in first:
        client.down = True
        page.click(".note-act:has-text('Try again')")
        assert until(lambda: not busy(page) and page.evaluate(arrows) == ["1/2"])
        assert page.locator(".note-row.ending").count() == 1
        client.down = False
    page.reload()
    page.wait_for_selector("#input:enabled")
    page.click('.versions [aria-label="Later reply"]')
    assert until(lambda: "the good one" in page.inner_text(".j-thread"))


def test_editing_an_earlier_question_loses_nothing(page, app):
    # A window asked whether to remove what came after it, and nothing brought that back.
    gw, _workspace = app
    for text in ("one", "two", "three"):
        say(page, text)
    before = rows(page)
    act(page, 2, "edit")
    page.fill(".edit-area", "two, better")
    page.press(".edit-area", "Enter")
    page.wait_for_selector("#appToast.show:has-text('The message after it stays with')")
    after = ["one", "re: one", "two, better", "re: two, better"]
    assert until(lambda: rows(page) == after and versions(page) == ["", "", "2/2", ""])
    page.click('.versions [aria-label="Earlier version of this message"]')
    assert until(lambda: rows(page) == before)
    assert page.query_selector("#appToast.show") is None, "it is no news any more"
    assert until(lambda: saved(gw) == before)
    page.click('.versions [aria-label="Later version of this message"]')
    assert until(lambda: rows(page) == after)


def test_leafing_through_versions_leaves_the_question_where_it_is(page, app):
    gw, _workspace = app
    say(page, "before it")
    long = "\n\n".join(f"line {n}" for n in range(60))
    gw.engine.client.reply = long
    say(page, "one")
    gw.engine.client.reply = "a short one"
    act(page, 3, "regen")
    assert until(lambda: versions(page)[-1:] == ["2/2"] and not busy(page))
    question = "() => document.querySelectorAll('.msg-row.user')[1].getBoundingClientRect().top"
    top = page.evaluate(question)
    page.click('.versions [aria-label="Earlier reply"]')
    assert until(lambda: "line 59" in rows(page)[-1])
    assert abs(page.evaluate(question) - top) < 2
    # From the end of a long one, the other is shown from its beginning.
    page.evaluate("() => { log.scrollTop = log.scrollHeight; }")
    page.click('.versions [aria-label="Later reply"]')
    assert until(lambda: rows(page)[-1] == "a short one")
    assert abs(page.evaluate(question) - top) < 2


def test_regenerate_without_a_new_reply_keeps_the_old_one(page, app):
    # The reply was gone at once. Stop, or a model that fails, left the question alone there.
    gw, _workspace = app
    say(page, "one")
    client = gw.engine.client
    client.down = True
    act(page, 1, "regen")
    assert until(lambda: page.query_selector(".note-row.err:has-text('the old one is back')"))
    assert rows(page) == ["one", "re: one"]
    assert until(lambda: saved(gw) == ["one", "re: one"])
    client.down, client.wait = False, 1.5
    act(page, 1, "regen")
    assert until(lambda: busy(page) and rows(page) == ["one"])
    page.click("#stopBtn")
    assert until(lambda: not busy(page) and rows(page) == ["one", "re: one"])
    # At once again, while the stopped one is still winding down.
    client.wait, asked = 0.0, len(client.requests)
    act(page, 1, "regen")
    assert until(lambda: len(client.requests) > asked and not busy(page))
    assert rows(page) == ["one", "re: one"]
    assert until(lambda: saved(gw) == ["one", "re: one"])


def test_an_edit_that_fails_can_be_sent_again(page, app):
    gw, _workspace = app
    say(page, "one")
    gw.engine.client.down = True
    act(page, 0, "edit")
    page.fill(".edit-area", "one, better")
    page.press(".edit-area", "Enter")
    assert until(lambda: page.query_selector(".note-row.err") and not busy(page))
    assert page.input_value(".edit-area") == "one, better"
    gw.engine.client.down = False
    page.press(".edit-area", "Enter")
    assert until(lambda: rows(page) == ["one, better", "re: one, better"] and not busy(page))


# -- commands, keys, copying and dictation ----------------------------------------


def test_a_message_that_starts_with_a_path_is_a_message(page, app):
    # Both were answered with "Unknown command", and the text was gone.
    say(page, "/etc/hosts, what is it for?")
    say(page, "/home is full")
    assert rows(page)[1::2] == ["re: /etc/hosts, what is it for?", "re: /home is full"]


def test_a_command_that_fails_can_be_corrected_and_one_that_works_shows_everywhere(page):
    page.fill("#input", "/hlep")
    page.press("#input", "Enter")
    assert until(lambda: page.query_selector(".note-row.err:has-text('Unknown command')"))
    assert page.input_value("#input") == "/hlep"
    say(page, "/effort high")
    assert until(lambda: page.evaluate("state.settings.effort") == "high")
    page.fill("#input", "/help ")
    page.press("#input", "Enter")
    listed = page.locator(".note-text:has-text('Show every command')")
    assert until(lambda: listed.count() == 1)
    # One command a line. They ran together into one paragraph.
    assert listed.bounding_box()["height"] > 200


def test_a_folders_own_command_is_offered_and_sent_as_typed(page, app):
    # Only the terminal knew them: here "/summary" was an unknown command.
    own = app[1] / ".cagentic" / "commands"
    own.mkdir(parents=True)
    (own / "summary.md").write_text("Sum up $ARGUMENTS now", encoding="utf-8")
    page.click("#input")
    page.keyboard.type("/summ")
    page.wait_for_selector(".slash-item:has-text('/summary')")
    page.keyboard.press("Enter")
    assert page.input_value("#input") == "/summary "
    page.keyboard.type("notes.txt")
    page.keyboard.press("Enter")
    assert until(lambda: rows(page) == ["/summary notes.txt", "re: Sum up notes.txt now"])


def test_clear_asks_before_it_empties_the_chat(page, app):
    gw, _workspace = app
    say(page, "keep me")
    say(page, "/clear ", wait=False)
    page.click("#confirmCancel")
    assert rows(page) == ["keep me", "re: keep me"]
    say(page, "/clear ", wait=False)
    page.click("#confirmOk")
    assert until(lambda: rows(page) == [] and saved(gw) == [])


def test_keys_that_belong_to_an_input_method_do_nothing_else(page):
    # Enter picks the word it offers and Esc drops it. They sent the message, or stopped the reply.
    def composing(key: str, where: str) -> None:
        page.evaluate(
            "([key, where]) => document.querySelector(where).dispatchEvent(new KeyboardEvent("
            "'keydown', {key, isComposing: true, bubbles: true, cancelable: true}))",
            [key, where],
        )

    say(page, "one")
    act(page, 0, "edit")
    composing("Enter", ".edit-area")
    composing("Escape", ".edit-area")
    assert page.is_visible(".edit-area") and rows(page)[1] == "re: one"
    start(page, "slow")
    composing("Escape", "#input")
    assert busy(page)
    # The editor is what is on top, so Esc closes that and not the reply too.
    page.press(".edit-area", "Escape")
    assert not page.query_selector(".edit-area") and busy(page)


def test_copy_works_without_permission_and_takes_only_the_words(page):
    attach(page, "list.txt", b"a file")
    say(page, "what is in it?")
    page.evaluate(
        "() => { window.copied = []; navigator.clipboard.writeText = () => Promise.reject(new Error());"
        " document.addEventListener('copy', () => copied.push(document.activeElement.value)); }"
    )
    act(page, 0, "copy")
    assert until(lambda: page.evaluate("copied") == ["what is in it?"])


def test_dictation_follows_the_browser_language_and_ends_with_the_message(app):
    # It listened for English whatever was spoken, and words recognised after Send came back
    # into the empty box.
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_page(locale="tr-TR")
        page.add_init_script(
            "window.webkitSpeechRecognition = window.SpeechRecognition = class {"
            " constructor() { window.heard = this; }"
            " start() { this.on = true; this.onstart(); }"
            " abort() { this.on = false; this.onerror({error: 'aborted'}); this.onend(); }"
            " say(text) { if (!this.on) return; const r = [{transcript: text}]; r.isFinal = true;"
            " this.onresult({results: [r]}); } };"
        )
        page.goto(f"http://127.0.0.1:{app[0].port}/")
        page.wait_for_selector("#input:enabled")
        page.click("#micBtn")
        page.wait_for_selector("#micBtn.listening")
        page.evaluate("heard.say('merhaba')")
        assert page.input_value("#input") == "merhaba"
        assert page.evaluate("heard.lang") == "tr-TR"
        page.press("#input", "Enter")
        page.evaluate("heard.say('merhaba dünya')")
        assert until(lambda: rows(page) == ["merhaba", "re: merhaba"])
        assert page.input_value("#input") == ""
        # "Microphone access was denied." didn't say what to do about it.
        page.evaluate("heard.onerror({error: 'not-allowed'})")
        said = page.locator("#appToast.show")
        sync_api.expect(said).to_contain_text("You can allow it in your browser")
        browser.close()


def test_voice_input_that_fails_in_the_windows_app_shows_another_way(app):
    # "Voice input couldn't reach the speech service." came with every click there.
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_page()
        page.add_init_script(
            "Object.defineProperty(navigator, 'platform', {get: () => 'Win32'});"
            "window.webkitSpeechRecognition = window.SpeechRecognition = class {"
            " start() { this.onstart(); this.onerror({error: 'network'}); this.onend(); } };"
        )
        for shell, words in (("desktop", "the Windows key and H"), ("", "couldn’t reach")):
            page.goto(f"http://127.0.0.1:{app[0].port}/?shell={shell}")
            page.wait_for_selector("#input:enabled")
            page.click("#micBtn")
            sync_api.expect(page.locator("#appToast.show")).to_contain_text(words)
            if shell:  # that writes where the cursor is
                assert page.evaluate("document.activeElement.id") == "input"
        browser.close()


# -- when something is slow or gone -------------------------------------------------


def test_a_file_that_is_still_being_added_goes_with_its_chat(page):
    # Left before the file was in, the chat had lost it on the way back. A second file did not
    # even show until the first one was in.
    say(page, "chat one")
    one = page.evaluate("state.currentId")
    page.evaluate(
        "() => { const f = window.fetch; window.fetch = (u, o) => String(u).includes('/api/upload')"
        " ? new Promise(r => setTimeout(() => r(f(u, o)), 700)) : f(u, o); }"
    )
    names = ["removed.txt", "late.txt"]
    page.set_input_files(
        "#fileInput", files=[{"name": n, "mimeType": "text/plain", "buffer": b"x"} for n in names]
    )
    assert until(lambda: all(n in attached(page) for n in names), 0.5)
    page.locator(".attach-chip .ac-x").first.click()
    page.evaluate("newChat()")
    assert until(lambda: not rows(page))
    time.sleep(1.8)
    assert attached(page) == ""
    page.evaluate(f"loadChat('{one}')")
    assert until(lambda: "late.txt" in attached(page))
    assert "removed.txt" not in attached(page)


def test_after_a_restart_the_page_says_to_reload(page, app):
    # Every action failed with "(403)": the token is a new one each time the app starts.
    gw, _workspace = app
    say(page, "hello")
    # It didn't answer, and then it was there again: one of the two is said.
    page.route("**/api/bootstrap*", lambda route: route.abort())
    page.evaluate("reconcileCurrent()")
    page.wait_for_selector(".note-row.err:has-text('responding')")
    page.unroute("**/api/bootstrap*")
    gw.token = "made anew"
    page.evaluate("reconcileCurrent()")
    page.wait_for_selector(".note-row.err:has-text('was restarted')")
    assert page.locator(".note-row.err").count() == 1
    page.evaluate("setBootReady(true)")
    page.fill("#input", "still there?")
    page.press("#input", "Enter")
    with page.expect_navigation():
        page.click(".note-row.err button:has-text('Reload')")
    page.wait_for_selector("#input:enabled")
    # Kept with the chat it was written in.
    page.evaluate(f"loadChat('{gw.session['id']}')")
    assert until(lambda: "still there?" in page.evaluate("localStorage.getItem('cagentic_drafts')"))
    # Bare words, as 0.7.0 kept them: it showed "[object Object]" to whoever went back to it.
    assert page.evaluate("Object.values(_drafts())") == ["still there?"]


@pytest.mark.parametrize("known", [False, True])
def test_a_refused_message_is_not_lost_with_the_page(page, app, known):
    # Reload stood there before the message was back in the box, and took it along.
    gw, _workspace = app
    page.evaluate("newChat()")
    gw.token = "made anew"
    if known:
        # Something the page asks by itself was refused first. Sending then cleared the empty chat,
        # Reload with it, and it was never offered again.
        page.evaluate("fetch('/api/notices').then(() => {})")
        page.wait_for_selector(".note-row.err")
    # What came back is still being read.
    page.evaluate("() => { Response.prototype.json = () => new Promise(() => {}); }")
    page.fill("#input", "Is it still raining?")
    page.press("#input", "Enter")
    with page.expect_navigation():
        page.click(".note-row.err button:has-text('Reload')")
    page.wait_for_selector("#input:enabled")
    assert until(lambda: page.input_value("#input") == "Is it still raining?")


def test_a_message_that_a_hook_stopped_is_back_in_the_box(page, app):
    # It stood in the chat as if it had been sent, with "Try another model" under it, and was gone
    # after a reload.
    gw, _workspace = app
    say(page, "one")
    guard = (
        f'"{sys.executable}" -c "import sys; sys.stderr.write(\'No names, please\'); sys.exit(2)"'
    )
    gw.config["hooks"] = {"UserPromptSubmit": [{"command": guard}]}
    page.fill("#input", "Write to Ada")
    page.press("#input", "Enter")
    assert until(lambda: page.is_visible(".note-row.err"))
    said = "Couldn\u2019t send your message. Your hook stopped this message: No names, please. "
    assert page.inner_text(".note-row.err") == said + "What you wrote is back in the box."
    assert until(lambda: page.input_value("#input") == "Write to Ada")
    assert rows(page) == ["one", "re: one"]
    assert saved(gw) == ["one", "re: one"]


def test_a_link_from_another_program_lands_in_the_message(page) -> None:
    """Dropped beside the box, it opened in a new tab; a piece of text was gone."""
    from_outside = page.context.new_cdp_session(page)

    def drop(where: str, *kinds: str, text: str) -> None:
        box = page.locator(where).bounding_box()
        point = {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 3}
        data = {"items": [{"mimeType": k, "data": text} for k in kinds], "dragOperationsMask": 1}
        for step in ("dragEnter", "dragOver", "drop"):
            from_outside.send("Input.dispatchDragEvent", {"type": step, **point, "data": data})

    page.fill("#input", "What is on")
    drop("#log", "text/uri-list", "text/plain", text="https://news.test/lion")
    assert page.input_value("#input") == "What is on https://news.test/lion"
    page.keyboard.press("Control+z")
    assert page.input_value("#input") == "What is on"
    drop("#log", "text/plain", text="this page?")
    assert page.input_value("#input") == "What is on this page?"
    assert len(page.context.pages) == 1


PASTE = """([html, text, name]) => {
  const what = new DataTransfer();
  if (html) what.setData('text/html', html);
  if (text) what.setData('text/plain', text);
  what.items.add(new File([new Uint8Array([137, 80, 78, 71])], name, {type: 'image/png'}));
  const event = new ClipboardEvent('paste', {clipboardData: what, bubbles: true, cancelable: true});
  document.querySelector('#input').dispatchEvent(event);
  return event.defaultPrevented; // or else the browser puts the words in
}"""


def test_a_table_from_excel_is_pasted_as_its_words(page) -> None:
    """Excel and Word put a picture of what was copied beside its words. The picture was taken, which
    most models on a computer of one's own can't see."""
    cells = ["<table><tr><td>Rent</td><td>900</td></tr></table>", "Rent\t900", "image.png"]
    assert page.evaluate(PASTE, cells) is False
    assert page.query_selector(".attach-chip") is None
    # A picture copied from a page brings its address and no words, and a file its name.
    assert page.evaluate(PASTE, ['<img src="https://example.com/cat.png">', "", "image.png"])
    assert page.evaluate(PASTE, ["", "cat.png", "cat.png"])
    until(lambda: len(page.query_selector_all("#attachBar .attach-chip")) == 2)


def test_a_second_empty_reply_says_so_once(page, app):
    # Inkling 2 stopped without a word, twice: "the old one is back" stood under no reply at all.
    gw, _workspace = app
    gw.engine.client.reply = " "
    say(page, "one")
    failure = ".note-row.ending.err:has-text('without writing an answer')"
    assert until(lambda: len(page.query_selector_all(failure)) == 1 and not busy(page))
    asked = len(gw.engine.client.requests)
    page.click(".note-row.ending button:has-text('Try again')")
    assert until(lambda: len(gw.engine.client.requests) > asked and not busy(page))
    assert len(page.query_selector_all(".note-row")) == 1 and page.query_selector(failure)


def test_a_page_from_before_an_update_loads_itself_again(page, app, monkeypatch):
    # A phone's page outlives the update of the computer, and went on without what was new.
    gw, _workspace = app
    say(page, "one")
    page.evaluate("() => { window.before = true; }")
    page.fill("#input", "half a sentence")
    monkeypatch.setattr("cagentic.__version__", "99.0")
    page.evaluate("() => memPoll()")
    assert page.evaluate("() => window.before")
    page.fill("#input", "")
    page.evaluate("() => { document.activeElement.blur(); memPoll(); }")
    assert until(lambda: page.evaluate("() => !window.before && state.bootReady"))
    page.evaluate("() => { window.before = true; return memPoll(); }")
    assert page.evaluate("() => window.before") and rows(page)[0] == "one"
