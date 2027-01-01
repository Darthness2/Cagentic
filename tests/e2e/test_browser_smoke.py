"""The web UI, driven in a real browser against a fake model.

Every other test exercises the gateway's Python; none loaded the page. A
renamed element id, a script error or an SSE shape change could ship with a
green suite (Dec 2026 checklist audit, gap 11). This walks the paths a person
takes first: the page loads with no script errors, a message streams back, a
tool asks for approval and runs once approved, and a reply's remote image
waits for a click.

Skipped unless Playwright is installed (CI's e2e job installs it). Set
CAGENTIC_E2E_CHROMIUM to use a browser binary that's already on the machine.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import ModelMemoryError  # noqa: E402

PORT = 18984
# A model thinking about its own instructions, markup and all.
QUOTED_RULE = "Rule: <i>wrap</i> it in <think>...</think>, user sees dimmed. So I greet them."


class ScriptedClient:
    """Answers like a model would, from a fixed script keyed by what was asked."""

    def __init__(self) -> None:
        self.calls = 0
        # Seconds the chat-title request takes, to stand in for a large local model.
        self.title_delay = 0.0
        # Seconds before a reply starts streaming.
        self.reply_delay = 0.0
        # What a reply fails with, in place of an answer.
        self.fail: Exception | None = None

    def list_models(self):
        return [{"name": "test-model"}]

    def _reply(self, messages):
        last_user = next(
            (m.get("content") for m in reversed(messages) if m.get("role") == "user"), ""
        )
        tool_done = messages and messages[-1].get("role") == "tool"
        if "write the file" in str(last_user) and not tool_done:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "write_file",
                            "arguments": {"path": "hello.txt", "content": "hi from the browser\n"},
                        }
                    }
                ],
            }
        if "read the notes" in str(last_user) and not tool_done:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
                ],
            }
        if "reason" in str(last_user) and not tool_done:
            return {
                "role": "assistant",
                "content": "<think>Check the folder first.</think>",
                "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "."}}}],
            }
        if "quote the rules" in str(last_user):
            return {
                "role": "assistant",
                "thinking": QUOTED_RULE,
                "content": "Hello! <b>How</b> can I help?",
            }
        if "stop reading early" in str(last_user):
            before, after = QUOTED_RULE.split("</think>")
            return {"role": "assistant", "thinking": before, "content": f"{after}</think>Hello!"}
        if "reason" in str(last_user) and tool_done:
            return {"role": "assistant", "content": "The folder is empty."}
        if "draw" in str(last_user) and not tool_done:
            call = {"name": "create_image", "arguments": {"prompt": "A red fox in the snow"}}
            return {"role": "assistant", "content": "", "tool_calls": [{"function": call}]}
        if "draw" in str(last_user):
            return {"role": "assistant", "content": "Here is your fox."}
        if "picture" in str(last_user):
            return {
                "role": "assistant",
                "content": "Here: ![a cat](https://images.example/cat.png)",
            }
        if tool_done:
            return {"role": "assistant", "content": "Wrote hello.txt."}
        return {"role": "assistant", "content": "Hello from the fake model."}

    def chat(self, model=None, messages=(), **_k):
        self.calls += 1
        if messages and "short title" in str(messages[-1].get("content")):
            time.sleep(self.title_delay)
            return {"content": "Greeting the fake model"}
        return {"message": self._reply(messages), "content": self._reply(messages)["content"]}

    def chat_stream(self, model=None, messages=(), **_k):
        yield self._reply(messages)["content"]

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        self.calls += 1
        time.sleep(self.reply_delay)
        if self.fail:
            raise self.fail
        msg = self._reply(messages)
        if "ponder" in str(messages[-1].get("content")):
            for _ in range(80):  # nothing but thoughts, until somebody stops it
                yield "thinking", "Hm. "
                time.sleep(0.1)
        # Small pieces, so the page sees reasoning whose closing tag has not
        # arrived yet, the way a real model streams it.
        for kind, text in (("thinking", msg.get("thinking") or ""), ("delta", msg["content"])):
            for i in range(0, len(text), 7):
                yield (kind, text[i : i + 7])
        yield (
            "done",
            {"message": msg, "eval_count": 5, "prompt_eval_count": 5, "total_duration_ns": 1},
        )


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("one\ntwo\n")
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")  # not the one this computer may run
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    gw = Gateway(agent, {"gateway": {"port": PORT}}, port=PORT)
    assert gw.start()
    try:
        yield gw, workspace
    finally:
        gw.stop()


@pytest.fixture()
def page(app):
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        pg = browser.new_page()
        errors: list[str] = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto(f"http://127.0.0.1:{app[0].port}/")
        pg.wait_for_selector("#input:enabled")
        yield pg, errors
        browser.close()


def send(pg, text: str) -> None:
    pg.fill("#input", text)
    pg.press("#input", "Enter")


def until(check, seconds: float = 10.0) -> None:
    """Wait for `check()` (the page's policy blocks wait_for_function)."""
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.05)
    assert check()


def test_the_page_loads_and_a_reply_streams_back(page):
    pg, errors = page
    send(pg, "hi there")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    assert errors == []


def test_a_tool_asks_and_runs_once_approved(page, app):
    pg, errors = page
    _gw, workspace = app
    send(pg, "please write the file")
    # A click in its first moment was meant for what stood there before.
    box = pg.wait_for_selector(".perm-box:not(.fresh)", timeout=15000)
    box.query_selector("button:has-text('Approve')").click()
    pg.wait_for_selector(".msg-body:has-text('Wrote hello.txt.')", timeout=15000)
    assert (Path(workspace) / "hello.txt").read_text() == "hi from the browser\n"
    assert errors == []


def test_a_remote_image_waits_for_a_click(page):
    pg, errors = page
    requested: list[str] = []
    pg.on("request", lambda r: requested.append(r.url))
    send(pg, "show me a picture")
    gate = pg.wait_for_selector(".img-gate", timeout=15000)
    assert "images.example" in gate.inner_text()
    assert not any("images.example" in u for u in requested)
    gate.click()
    pg.wait_for_selector("img.md-img, .msg-body:has-text('a cat')", timeout=5000)
    assert errors == []


def test_a_finished_tool_reads_used_with_its_plain_name(page):
    # While streaming, the row showed "read_file" and the heading stayed on "Using 1 tool…".
    pg, errors = page
    send(pg, "please read the notes")
    pg.wait_for_selector(".msg-body:has-text('Wrote hello.txt.')", timeout=15000)
    pg.wait_for_selector(".tool-summary .tname:text-is('Read')", timeout=5000)
    names = pg.eval_on_selector_all(".tool-row .tname", "els => els.map(e => e.textContent)")
    assert names and "read_file" not in names
    assert errors == []


def test_stop_closes_an_open_approval_card(page):
    # The card kept live Approve buttons after Stop, for a request nobody was waiting on.
    pg, errors = page
    send(pg, "please write the file")
    pg.wait_for_selector(".perm-box .perm-btns", timeout=15000)
    pg.click("#stopBtn")
    # The card goes; its tool row says the call never ran.
    pg.wait_for_selector(".perm-box", state="detached", timeout=5000)
    pg.wait_for_selector(".tool-row.pending", state="detached", timeout=5000)
    assert errors == []


def test_reasoning_and_tools_fold_into_the_reply_they_belong_to(page):
    """Dec 20 chat review: streamed <think> text was painted into the answer
    until its closing tag arrived, the reasoning block landed outside the reply,
    live tool rows showed raw ids, and the header said "Using 1 tool…" under a
    finished answer."""
    pg, errors = page
    send(pg, "reason about it")
    pg.wait_for_selector(".msg-body:has-text('The folder is empty.')", timeout=15000)
    row = pg.query_selector(".msg-row.assistant:has-text('The folder is empty.')")
    assert row.query_selector(".assistant-content > .think-box") is not None
    assert row.query_selector(".think-label").inner_text().startswith("Thought")
    assert "Check the folder first." in row.query_selector(".think-body").text_content()
    assert "<think" not in row.inner_text()
    assert "list_dir" not in row.query_selector(".tname").text_content()
    assert row.query_selector(".tool-summary").text_content().startswith("Looked in ")
    assert errors == []


@pytest.mark.parametrize("ask", ["quote the rules", "stop reading early"])
def test_a_model_that_mentions_the_tags_does_not_think_out_loud(page, ask):
    """Mete, Dec 25: "why is the model thinking while its talking?" The reply began mid-sentence
    (", user sees dimmed"), kept reasoning, and showed a bare closing tag before the answer.
    In the second case the model's engine cut the reasoning at the quoted tag itself."""
    pg, errors = page
    send(pg, ask)
    pg.wait_for_selector(".msg-body:has-text('Hello!')", timeout=15000)
    pg.wait_for_selector("#stopBtn", state="hidden", timeout=15000)

    def check() -> None:
        row = pg.query_selector_all(".msg-row.assistant")[-1]
        said = row.query_selector(".msg-body").inner_text().strip()
        # The model writes "<b>How</b>", which is another tag and means bold.
        assert said == ("Hello! How can I help?" if ask == "quote the rules" else "Hello!")
        assert [b.inner_text() for b in row.query_selector_all(".msg-body b")] == (
            ["How"] if ask == "quote the rules" else []
        )
        # Thoughts are drawn like a reply, so the model's <i> is slanted there too.
        assert [i.text_content() for i in row.query_selector_all(".think-body i")] == ["wrap"]
        thought = row.query_selector(".think-body").text_content()
        # An engine that cut at the tag swallowed the tag; everything around it is there.
        rule = QUOTED_RULE.replace("<i>wrap</i>", "wrap")
        assert thought.replace("</think>", "") == rule.replace("</think>", "")
        assert row.query_selector(".think-label").inner_text() == "Thought for 1s"

    check()
    pg.reload()
    pg.wait_for_selector(".msg-body:has-text('Hello!')", timeout=15000)
    check()
    assert errors == []


def test_a_new_chat_is_named_first_and_frees_the_composer_when_the_reply_ends(page, app):
    """Dec 21: on a 30B local model the reply had ended, with its stats showing,
    but Stop stayed up and the next message stayed queued, because the gateway
    wrote the chat's title after the reply and before closing the stream. The
    title now comes first, and the reply's end is the end of the turn."""
    pg, errors = page
    gw, _workspace = app
    gw.engine.client.title_delay = 1.0
    gw.engine.client.reply_delay = 3.0
    send(pg, "say hello to me, please")
    # Listed under its title while the reply is still on its way.
    pg.wait_for_selector("#sessionList >> text=Greeting the fake model", timeout=10000)
    assert pg.query_selector(".msg-body:has-text('Hello from the fake model.')") is None
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    pg.wait_for_selector("#stopBtn.hidden", state="attached", timeout=3000)
    assert errors == []


def test_tuning_saves_each_dial_and_refuses_a_bad_one(page, app):
    pg, errors = page
    gw, _workspace = app
    pg.evaluate("openSettings('tuning')")
    pg.click("#tnMore > summary")
    pg.fill("#tn-top_k", "25")
    pg.press("#tn-top_k", "Tab")
    pg.wait_for_selector("#settingsStatus:has-text('Saved')", timeout=5000)
    assert gw.get_settings()["tuning"]["top_k"] == 25
    pg.fill("#tn-top_p", "3")
    pg.press("#tn-top_p", "Tab")
    pg.wait_for_selector(".st-field-error:has-text('from 0 to 1')", timeout=5000)
    assert gw.get_settings()["tuning"]["top_p"] is None
    # Emptying the box is how a dial goes back to automatic.
    pg.fill("#tn-top_k", "")
    pg.press("#tn-top_k", "Tab")
    deadline = time.monotonic() + 5
    while gw.get_settings()["tuning"]["top_k"] is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gw.get_settings()["tuning"]["top_k"] is None
    assert errors == []


def test_the_tuning_page_names_the_model_and_who_runs_it(page):
    # A model that Magnitude runs on this computer was called a cloud model there.
    pg, errors = page
    pg.evaluate("openSettings('tuning')")
    big = "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf"
    shown = pg.evaluate(
        """specs => specs.map(spec => { state.settings.model=spec;
          _tuneStatus={local:false, model:spec}; tnFill();
          return [$('#tnModel').textContent, $('#tnLoaded').textContent]; })""",
        [big, "openai:gpt-5.5", ""],
    )
    names = [name for name, _says in shown]
    assert names == ["Qwen4 35B A3B", "GPT-5.5", "Local model"]
    for (_name, says), start in zip(
        shown, ("Magnitude runs this", "This is a cloud", "No model is")
    ):
        assert says.startswith(start)
    assert errors == []


def test_a_notice_uses_the_width_of_a_narrow_window(page):
    # It got half of the window at most, so a sentence became a tall column over the composer.
    pg, errors = page
    pg.set_viewport_size({"width": 390, "height": 740})
    pg.evaluate(
        "toast('This page lost its connection. Reload it to go on, what you typed is kept.')"
    )
    box = pg.locator(".app-toast").bounding_box()
    assert box["width"] > 300
    assert box["x"] >= 0 and box["x"] + box["width"] <= 390
    assert errors == []


def test_every_settings_section_is_in_reach_in_a_small_window(page):
    # At the app's smallest window the sections became one row that was cut off after "Tools".
    pg, errors = page
    pg.evaluate("openSettings('general')")
    unseen = """() => { const box=document.querySelector('#settingsModal .st-card').getBoundingClientRect();
      return [...document.querySelectorAll('.st-tab')].filter(t => { const r=t.getBoundingClientRect();
        return r.right>box.right || r.bottom>box.bottom; }).map(t => t.dataset.pane) }"""
    for width, height in ((1280, 840), (760, 520)):
        pg.set_viewport_size({"width": width, "height": height})
        assert pg.evaluate(unseen) == [], (width, height)
    # On a phone it is a row you swipe, which follows the section that is open.
    pg.set_viewport_size({"width": 390, "height": 740})
    pg.evaluate("stSelectPane('about')")
    pg.wait_for_function(
        """() => { const r=document.querySelector('.st-tab.active').getBoundingClientRect();
          return r.left>=0 && r.right<=innerWidth }"""
    )
    assert errors == []


def test_the_page_works_as_narrow_as_chromes_side_panel(page):
    # The extension shows the whole app there. The chat's menu had fallen out of the top line, the
    # buttons under an edited question had no words, and a tab of the Models window was out of sight.
    pg, errors = page
    pg.set_viewport_size({"width": 360, "height": 740})
    send(pg, "hi")
    pg.wait_for_selector(".msg-row.assistant [data-act=regen]")

    def inside(inner, around: str) -> bool:
        # Both in one look: a window grows a little while it opens.
        return inner.evaluate(
            "(n, around) => { const a = n.getBoundingClientRect(),"
            " b = n.closest(around).getBoundingClientRect(); return a.width > 0 && b.left <= a.left"
            " && a.right <= b.right && b.top <= a.top && a.bottom <= b.bottom; }",
            around,
        )

    assert inside(pg.locator("#headerMenuBtn"), ".hud-header")
    # Also beside the longest of what can stand there, which a slow computer brought up by itself.
    for beside in ("", "Ollama isn’t answering"):
        whole = pg.evaluate(
            "said => { const at = document.querySelector('#msState'), n = document.querySelector("
            "'#msName'); at.textContent = said; at.classList.toggle('hidden', !said);"
            " return n.scrollWidth <= n.clientWidth; }",
            beside,
        )
        assert whole, "there is room for the whole name"
    pg.locator(".msg-row.user [data-act=edit]").click()
    for word in ("Cancel", "Send"):
        words = pg.locator(".msg-act-btn span", has_text=word)
        assert words.bounding_box()["width"] > 20
    pg.keyboard.press("Escape")
    pg.evaluate("() => openModels('installed')")
    # How much of the row its tabs need, with the number that comes with the list. They were a pixel
    # too wide without it, which showed only where letters stand on whole pixels.
    needs, has = pg.evaluate(
        "() => { const row = document.querySelector('.mb-tabs');"
        " document.querySelector('#mbInstalledCount').textContent = '12';"
        " for (const t of row.children) t.style.flex = 'none';"
        " return [[...row.children].at(-1).getBoundingClientRect().right"
        " - row.firstElementChild.getBoundingClientRect().left, row.clientWidth - 6]; }"
    )
    assert needs + 8 < has
    assert errors == []


def test_a_cloud_key_leads_to_a_model_or_says_what_is_wrong_with_it(page, app, monkeypatch):
    # A refused key said "Check the…" in small gray letters, cut off, and after a good one the
    # person was left in Settings with no model chosen.
    from cagentic import providers

    pg, errors = page
    gw, _workspace = app
    gw._select_no_model()
    listed: list[str] = []
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(
        providers,
        "_ask_cloud",
        lambda *_a: (
            providers.Cloud("works", models=tuple(listed))
            if listed
            else providers._refused("OpenAI", "openai", "sk-half-a-k")
        ),
    )
    pg.reload()
    pg.click(".qcard:has-text('Use ChatGPT or Claude')")
    pg.wait_for_selector("#setOpenaiKey:focus")
    # The same words on the start screen lead here too, once (see DesktopApp.skip_setup). The page
    # asked for Ollama again, and had this as its last line.
    pg.goto(pg.url.split("?")[0] + "?shell=desktop&open=keys")
    pg.wait_for_selector("#setOpenaiKey:focus")
    assert pg.url.endswith("?shell=desktop")
    pg.keyboard.type("sk-half-a-k")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("[data-provider=openai] .st-problem:has-text('Copy it again, all of it')")
    assert pg.evaluate("document.activeElement.id") == "setOpenaiKey"

    listed.append("openai:gpt-5.5")
    pg.keyboard.type("sk-the-whole-key")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("#settingsModal", state="hidden")
    pg.click("#modelMenu:not(.hidden) [role=option]:has-text('GPT-5.5')")
    pg.wait_for_selector("#msName:has-text('GPT-5.5')")  # at the click, and then the gateway hears
    until(lambda: gw.get_settings()["model"] == "openai:gpt-5.5")
    pg.wait_for_selector(".j-empty-title:has-text('What should we work on')")
    assert errors == []


def test_a_failed_reply_is_put_right_where_it_failed(page, app):
    """It said what to do (lower the context length, unload something, send it again) and left the
    finding of each to you. The buttons are there after a restart too, and only under the last
    message: they act on that one."""
    pg, errors = page
    client = app[0].engine.client
    client.fail = ModelMemoryError(
        "This model ran out of memory: it needs 24.1 GB and 11.2 GB is free. Unload other models, "
        "lower the context length in Settings > Tuning, or use a smaller model."
    )
    buttons = ".ending .note-act:visible"
    ways = ["Get another model", "Lower the context length", "Try again"]  # the only one here
    send(pg, "hello there")
    pg.wait_for_selector(buttons, timeout=15000)
    said = "This model ran out of memory: it needs 24.1 GB and 11.2 GB is free."
    assert pg.inner_text(".ending .note-text") == said
    assert pg.locator(buttons).all_inner_texts() == ways
    pg.reload()
    pg.wait_for_selector(buttons, timeout=15000)
    assert pg.inner_text(".ending .note-text") == said
    assert pg.locator(buttons).all_inner_texts() == ways

    pg.click(f"{buttons} >> text=Lower the context length")
    pg.wait_for_function("document.activeElement.id==='tn-num_ctx'", timeout=5000)
    pg.keyboard.press("Escape")
    pg.wait_for_selector("#settingsModal", state="hidden", timeout=5000)

    client.fail = None
    pg.click(f"{buttons} >> text=Try again")
    pg.wait_for_selector(".msg-row.assistant:has-text('Hello from the fake model')", timeout=15000)
    assert pg.locator(".ending").count() == 0
    assert pg.locator(".msg-row.user").count() == 1, "the message was not sent a second time"
    assert errors == []


def test_a_model_magnitude_runs_is_not_sent_to_a_setting_that_does_nothing(page):
    # Magnitude chooses the context length itself; the one in Tuning is Ollama's.
    pg, errors = page
    ways = pg.evaluate(
        """specs => specs.map(spec => { state.settings.model=spec;
          return waysOut({how:'failed',code:'no_memory',text:'This model ran out of memory.'})
            .map(w => w[0]); })""",
        ["magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf", "qwen4:35b"],
    )
    assert ways == [
        ["Try another model", "Try again"],
        ["Try another model", "Lower the context length", "Try again"],
    ]
    assert errors == []


def test_a_reply_stopped_while_it_only_thought_can_be_tried_again(page):
    # It ended in "This reply was stopped." and nothing to press: Regenerate was hidden until the
    # pointer found it, beside a thought and no answer.
    pg, errors = page
    send(pg, "ponder this")
    pg.wait_for_selector(".think-box", timeout=15000)
    pg.click("#stopBtn")
    again = pg.locator(".ending .note-act:visible")
    sync_api.expect(again).to_have_text("Try again")
    assert not pg.is_visible(".msg-row.assistant .msg-actions")
    assert errors == []


def test_the_context_meter_stays_after_the_reply_and_explains_itself(page, app):
    # It showed only while a reply streamed, then turned into "↓5 ↑5" and vanished.
    pg, errors = page
    gw, _workspace = app
    assert not pg.is_visible("#tokenStats")
    send(pg, "please read the notes")
    pg.wait_for_selector(".msg-body:has-text('Wrote hello.txt.')", timeout=15000)
    pg.wait_for_selector("#stopBtn", state="hidden")
    pg.wait_for_selector("#tokenStats:has-text('Context')")
    # "Context 23%" after one short question read like a warning: a ring until half is used.
    pg.evaluate("showContextMeter({..._ctxUsage, used: 23, limit: 100})")
    assert not pg.is_visible("#ctxText")
    pg.hover("#tokenStats")
    assert pg.is_visible("#ctxText")
    pg.mouse.move(0, 0)
    pg.evaluate("showContextMeter({..._ctxUsage, used: 60, limit: 100})")
    assert pg.is_visible("#ctxText")
    pg.evaluate("refreshContextMeter()")

    pg.click("#tokenStats")
    rows = pg.inner_text("#ctxRows")
    for label in ("Instructions", "Tool definitions", "Conversation", "Files and tool results"):
        assert label in rows
    pg.keyboard.press("Escape")
    assert not pg.is_visible("#ctxPanel")
    assert pg.evaluate("document.activeElement.id") == "tokenStats"

    # Reopening a saved chat shows it too; a new, empty chat has nothing to measure.
    first = gw.session["id"]
    pg.evaluate("newChat()")
    pg.wait_for_selector("#tokenStats", state="hidden")
    pg.evaluate("id => loadChat(id)", first)
    pg.wait_for_selector("#tokenStats:has-text('Context')")
    assert errors == []


def test_the_chat_lines_up_with_the_box_it_is_typed_in(page):
    # The chat was narrower than the box in a big window and wider in a small one, and the box
    # moved up when the first reply had ended.
    pg, errors = page
    edges = """s => { const r=document.querySelector(s).getBoundingClientRect();
      return [r.left, r.right, r.top].map(Math.round) }"""
    pg.emulate_media(reduced_motion="reduce")  # the sidebar slides otherwise
    pg.set_viewport_size({"width": 760, "height": 520})
    send(pg, "hello")
    pg.wait_for_selector(".msg-row.user")
    before = pg.evaluate(edges, ".cmd-box")
    pg.wait_for_selector("#stopBtn", state="hidden")
    pg.wait_for_selector("#tokenStats:not(.hidden)")
    assert pg.evaluate(edges, ".cmd-box") == before
    for width, height in ((1280, 840), (760, 520), (390, 740)):
        pg.set_viewport_size({"width": width, "height": height})
        left, right, _top = pg.evaluate(edges, ".cmd-box")
        assert pg.evaluate(edges, ".msg-row.user .bubble")[1] == right, width
        assert pg.evaluate(edges, ".msg-row.assistant")[0] == left, width
    assert errors == []


def test_a_failed_download_explains_itself_and_a_pasted_command_is_understood(app, page):
    # Mete, Dec 2026: the row showed "http: no Location header in response" and nothing else.
    from cagentic import model_hub

    errors_to_come = ["pull model manifest: 520: error code: 520"]
    again = threading.Event()

    class _Fails:
        def pull_stream(self, model):
            if not errors_to_come:
                again.wait(10)
            yield {"error": (errors_to_come or ["http: no Location header in response"]).pop()}

    gw, _ = app
    gw.pulls = model_hub.PullManager(_Fails, retry_delays=())
    pg, errors = page
    pg.click("#sidebarModelsBtn")
    pg.click('.mb-tab[data-tab="library"]')
    pg.fill("#mbSearch", "ollama run hf.co/a/B-GGUF:Q4_K_M")
    pg.wait_for_selector(".mb-direct code")
    assert pg.inner_text(".mb-direct code") == "hf.co/a/B-GGUF:Q4_K_M"
    pg.click(".mb-direct [data-pull]")
    # A server with problems is waited out, because ending here would delete what has arrived.
    pg.wait_for_selector(".mb-dl-running .mb-dl-meta:has-text('having problems')")
    assert pg.is_visible(".mb-dl [data-cancel]")
    assert pg.inner_text(".mb-dl [data-pull]") == "Try now"
    again.set()
    pg.wait_for_selector(".mb-dl-error")
    assert "in a way Ollama doesn't accept" in pg.inner_text(".mb-dl-error .mb-dl-meta")
    assert not pg.is_visible(".mb-dl-raw code")
    pg.click(".mb-dl-raw summary")
    assert "no Location header" in pg.inner_text(".mb-dl-raw code")
    if os.environ.get("CAGENTIC_E2E_SHOT"):
        pg.screenshot(path=os.environ["CAGENTIC_E2E_SHOT"])
    assert errors == []


def test_the_page_says_what_a_message_waits_for(app, page, monkeypatch) -> None:
    """A 36 GB model takes minutes to load, and the page called that "Thinking 185s". What it waits
    for before that isn't loading, and is no part of how long the model takes the next time."""
    gw, _ = app
    pg, errors = page
    steps = {name: threading.Event() for name in ("program", "engine", "loading", "loaded")}
    model = {"model": "qwen3:8b", "name": "qwen3:8b", "size": 5_200_000_000}

    def bring_in(_engine, emit, _call) -> int:
        emit("model", {"state": "loading", "waits_for": "program", **model, "size": 0})
        steps["program"].wait(10)
        emit("model", {"state": "loading", "waits_for": "engine", **model, "size": 0})
        steps["engine"].wait(10)
        emit("model", {"state": "loading", "waits_for": "", **model})
        steps["loading"].wait(10)
        emit("model", {"state": "ready", "waits_for": "", **model})
        steps["loaded"].wait(10)
        return 0  # milliseconds of loading

    monkeypatch.setattr(gw, "_bring_in_model", bring_in)
    send(pg, "hi there")
    label = pg.locator(".thinking-label")
    sync_api.expect(label).to_have_text("Waiting for another program’s answer to finish")
    pg.wait_for_timeout(2300)  # a load of less than two seconds isn't noted
    steps["program"].set()
    sync_api.expect(label).to_have_text("Loading Qwen3 8B into memory")  # Ollama starts, or is off
    steps["engine"].set()
    sync_api.expect(label).to_have_text("Loading Qwen3 8B into memory (5.2 GB)")
    steps["loading"].set()
    sync_api.expect(label).not_to_contain_text("Loading")
    assert (
        pg.evaluate("loadTimes()") == {}
    )  # "1s of about 2m 6s" was said of every load from then on
    steps["loaded"].set()
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=10000)
    assert errors == []


def test_the_page_says_when_ollama_is_off_and_when_it_is_starting(app, page, monkeypatch) -> None:
    """The button beside "Ollama isn't running" had no route, a starting Ollama was called off,
    and one that can't be started from here was offered to be started."""
    from cagentic import desktop
    from cagentic.ollama_client import OllamaUnreachableError

    gw, _ = app
    pg, errors = page
    up, began, installed = threading.Event(), threading.Event(), ["ollama", "serve"]

    class Ollama:
        host = "http://localhost:11434"

        def loaded_models(self, strict=False, timeout=5):
            if not up.is_set():
                raise OllamaUnreachableError("nothing is listening")
            return []

    def wake(client) -> str:
        began.set()
        up.wait(10)
        began.clear()
        return ""

    monkeypatch.setattr(gw.model_memory, "_client", Ollama)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: installed)
    monkeypatch.setattr(desktop, "ollama_is_starting", lambda host: began.is_set())
    monkeypatch.setattr(desktop, "wake_ollama", wake)
    header, strip = pg.locator("#msState"), pg.locator("#modelMenu [data-ollama-off]")
    pg.click("#modelSwitch")
    sync_api.expect(strip).to_contain_text("Ollama isn’t running")
    sync_api.expect(header).to_have_text("Ollama is off")
    strip.locator("button").click()
    sync_api.expect(strip).to_contain_text("Ollama is starting…")
    sync_api.expect(strip.locator("button")).to_be_hidden()
    sync_api.expect(header).to_have_text("Starting Ollama…")
    up.set()
    sync_api.expect(strip).to_be_hidden()
    sync_api.expect(header).to_be_hidden()

    up.clear()
    installed = None
    pg.evaluate("memPoll()")
    sync_api.expect(strip.locator("span")).to_have_text("Ollama isn't installed on this computer.")
    sync_api.expect(strip.locator("button:visible")).to_have_text("Get Ollama")
    sync_api.expect(header).to_have_text("Ollama is off")
    assert errors == []


def test_a_model_is_loaded_and_unloaded_from_the_menu(app, page, monkeypatch) -> None:
    """The Load button and its in-between state, against a pretend Ollama."""
    gw, _ = app
    pg, errors = page
    inside: dict[str, dict] = {}

    class Memory:
        def load(self, model, call=None):
            time.sleep(0.5)
            inside[model] = {"name": model, "size": 6_000_000_000, "size_vram": 6_000_000_000}

        def unload(self, model, timeout=5):
            inside.pop(model, None)
            return True

        def list_models_detailed(self):
            return []

        def loads_again(self, m):
            return False

        def loaded_models(self, strict=False, timeout=5):
            return list(inside.values())

    monkeypatch.setattr(gw.model_memory, "_client", Memory)
    pg.click("#modelSwitch")
    button = pg.locator('#mmList [data-mem="test-model"]')
    sync_api.expect(button).to_have_text("Load")
    button.click()
    sync_api.expect(button).to_have_text("Cancel")
    sync_api.expect(button).to_have_text("Unload")
    sync_api.expect(pg.locator("#mmList .mem-detail").first).to_contain_text("Loaded, using 6 GB")
    # Pressing Load is not choosing the model: the menu stays open.
    sync_api.expect(pg.locator("#modelMenu")).to_be_visible()
    # One model in memory has its own Unload; "Unload all" is for two or more.
    sync_api.expect(pg.locator("#modelMenu [data-mem-all]")).to_be_hidden()
    button.click()
    sync_api.expect(button).to_have_text("Load")
    assert not inside and not errors


def test_a_model_bigger_than_the_card_works_like_any_other(app, page, monkeypatch):
    # Mete, Dec 2026: Magnitude's models had their own tab, list, buttons and menu group.
    from cagentic import hardware, local_models, magnitude
    from cagentic.model_memory import Answer

    gw, _ = app
    pg, errors = page
    big = "hf:unsloth/Big-<b>70B-A3B-GGUF/Big-Q4_K_M.gguf"
    shown: list[dict] = []
    here = {"program": False}

    def row(state, **over):
        base = {**magnitude.simplify({"modelId": big}), "name": "Big", "size": 22 * 1024**3}
        return {**base, "state": state, "fit": "yes", "gpu": 9, "ram": 1, **over}

    def act(action, _model, _wanted=None):
        if action == "pull":
            shown[:] = [row("downloading", stage="downloading", completed=1, total=2)]
        elif action in ("load", "stop"):
            shown[:] = [row("loaded" if action == "load" else "installed", memory=6 * 10**9)]

    engine = magnitude.engine
    monkeypatch.setattr(local_models.Downloads, "LOOK_EVERY", 0.1)
    monkeypatch.setattr(magnitude, "executable", lambda: "x" if here["program"] else None)
    monkeypatch.setattr(magnitude, "alive", lambda _url: here["program"])
    monkeypatch.setattr(
        hardware, "detect", lambda refresh=False: hardware.Hardware(32 * 1024**3, "Card", 8 << 30)
    )
    monkeypatch.setattr(engine, "install", lambda _wanted: here.update(program=True))
    monkeypatch.setattr(engine, "ensure", lambda: True)
    monkeypatch.setattr(engine, "rows", lambda: list(shown))
    monkeypatch.setattr(engine, "look", lambda _patience: Answer(1, list(shown), None))
    monkeypatch.setattr(engine, "follow", lambda _model: shown[0])
    monkeypatch.setattr(engine, "act", act)
    monkeypatch.setattr(engine, "delete", lambda _model: shown.clear())
    monkeypatch.setattr(engine, "discard", lambda _model: True)
    pick = {"id": big, "name": "Big <b>model</b>", "size": 22 * 1024**3, "desc": "Quick."}
    monkeypatch.setattr(engine, "picks", lambda: [pick])

    pg.click("#sidebarModelsBtn")
    card = pg.locator(".mb-pick", has_text="Big <b>70B A3B")
    sync_api.expect(card).to_contain_text("Quick.")
    assert pg.locator(".mb-tab").count() == 5
    # The first one brings the program that runs it, and says so before installing anything.
    card.get_by_role("button", name="Download").click()
    sync_api.expect(pg.locator("#confirmMsg")).to_contain_text("Magnitude")
    assert not here["program"]
    pg.click("#confirmOk")
    sync_api.expect(card.locator(".mb-inline-progress")).to_have_text("50%")
    sync_api.expect(pg.locator("#mbDownloads [data-cancel]")).to_be_visible()
    shown[:] = [row("installed")]
    sync_api.expect(card.locator("[data-use]")).to_be_visible()

    pg.click("#mbTabInstalled")
    listed = pg.locator(".mb-installed", has_text="Big <b>70B A3B")
    until(lambda: pg.evaluate("mem.big"))  # the page has heard of the new program
    listed.locator("[data-dots]").click()
    pg.click("#ctxMenu >> text=Load into memory")
    sync_api.expect(listed.locator("[data-mem]")).to_have_text("Unload")
    sync_api.expect(listed).to_contain_text("Loaded, using 6 GB")
    listed.locator("[data-mem]").click()
    sync_api.expect(listed.locator("[data-mem]")).to_be_hidden()
    listed.locator("[data-dots]").click()
    pg.click("#ctxMenu [data-do=delete]")
    pg.click("#confirmOk")
    sync_api.expect(listed).to_have_count(0)
    assert errors == [] and gw.is_busy() is False


def test_a_model_ollama_cannot_run_says_so_before_and_after_the_download(app, page, monkeypatch):
    # Mete, Dec 2026: 7.7 GB of Dory2.0 arrived first, and Installed still offered Load and Use.
    from cagentic import model_hub
    from cagentic.ollama_client import explain_unknown_architecture

    gw, _ = app
    pg, errors = page
    why = explain_unknown_architecture("dory2")
    name = "hf.co/nvidia/Dory-4B-GGUF:BF16"
    pulled: list[str] = []

    class _Client:
        def pull_stream(self, model):
            pulled.append(model)
            yield {"status": "success"}

    installed = {
        "available": True,
        "models": [
            {
                "name": name,
                "size": 7_700_000_000,
                "family": "dory2",
                "params": "4.12B",
                "quant": "BF16",
                "source": "huggingface",
                "unsupported": why,
            }
        ],
    }
    files = {
        "repo": "nvidia/Dory-4B-GGUF",
        "recommended": "hf.co/nvidia/Dory-4B-GGUF:Q8_0",
        "unsupported": why,
        "quants": [
            {"label": "Q8_0", "model": "hf.co/nvidia/Dory-4B-GGUF:Q8_0", "size": 4_400_000_000}
            | {"files": ["a.gguf"], "split": False, "downloadable": True, "fit": "good"}
        ],
    }
    row = {"id": "nvidia/Dory-4B-GGUF", "name": "Dory-4B-GGUF", "author": "nvidia"}
    monkeypatch.setattr(gw, "installed_models", lambda: installed)
    monkeypatch.setattr(gw, "hub_search", lambda *_a: {"results": [row]})
    monkeypatch.setattr(gw, "hub_files", lambda _repo: files)
    gw.pulls = model_hub.PullManager(_Client, check=lambda _name: why)

    pg.click("#sidebarModelsBtn")
    pg.click('.mb-tab[data-tab="hf"]')
    pg.click("#mbList .mb-row")
    pg.wait_for_selector("#mbQuants .mb-callout:has-text('dory2')")
    assert "Recommended" not in pg.inner_text("#mbQuants")
    assert not pg.is_visible("#mbQuants .mb-fit")
    _shot(pg, "before")
    pg.click("#mbQuants [data-pull]")
    pg.wait_for_selector("#confirmModal:not(.hidden) >> text=anyway?")
    pg.keyboard.press("Escape")
    assert pulled == []

    pg.click('.mb-tab[data-tab="library"]')
    pg.fill("#mbSearch", "hf.co/nvidia/Dory-4B-GGUF:Q8_0")
    pg.click(".mb-direct [data-pull]")
    pg.wait_for_selector(".mb-dl-error:has-text('Download anyway')")
    assert pulled == []

    pg.click('.mb-tab[data-tab="installed"]')
    pg.wait_for_selector(".mb-installed:has-text('Can’t run')")
    assert not pg.is_visible(".mb-installed [data-use]")
    assert not pg.is_visible(".mb-installed [data-mem]")
    pg.click(".mb-installed [data-dots]")
    assert pg.locator("#ctxMenu [role=menuitem]").all_inner_texts() == [
        "Model page",
        "Copy its exact name",
        "Delete",
    ]
    _shot(pg, "after")
    assert errors == []


def test_the_selected_model_can_be_deleted_while_idle(page, app, monkeypatch):
    from cagentic import providers
    from cagentic.ollama_client import OllamaClient

    pg, errors = page
    names = ["test-model", "qwen3:8b"]
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        OllamaClient, "list_models_detailed", lambda _s: [{"name": n, "size": 5} for n in names]
    )
    monkeypatch.setattr(OllamaClient, "list_models", lambda _s: list(names))
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _s, **_k: [])
    monkeypatch.setattr(OllamaClient, "delete_model", lambda _s, n: names.remove(n))

    pg.click("#sidebarModelsBtn")
    pg.click('.mb-tab[data-tab="installed"]')
    for gone, badge in (("Test Model", "Qwen3 8B"), ("Qwen3 8B", "Choose a model")):
        pg.wait_for_selector(".mb-installed.active:has-text('Selected')")
        pg.click(".mb-installed.active [data-dots]")
        pg.click("#ctxMenu [data-do=delete]")
        pg.wait_for_selector("#confirmModal:not(.hidden) >> text=the selected model")
        _shot(pg, f"delete-{len(names)}")
        pg.click("#confirmOk")
        pg.wait_for_selector(f"#msName:has-text('{badge}')")
        pg.wait_for_selector(f"#mbToast:has-text('Deleted {gone}.')")
        _shot(pg, f"deleted-{len(names)}")
    pg.click("#modelsModal [id$=Close]")
    pg.fill("#input", "hello")
    pg.keyboard.press("Enter")
    # Sending without a model leads to the one suggested above, and the message waits for it.
    pg.wait_for_selector("#firstModel [data-pull]:focus")
    assert pg.inner_text("#queueBox").split("\n\n") == ["Sent when you have a model", "hello"]
    _shot(pg, "no-model")
    pg.click("#modelSwitch")
    pg.wait_for_selector("#modelMenu:not(.hidden) >> text=No models yet")
    assert errors == []


def _shot(pg, name):
    if os.environ.get("CAGENTIC_E2E_SHOTS"):
        pg.screenshot(path=f"{os.environ['CAGENTIC_E2E_SHOTS']}/{name}.png")


def test_the_question_before_a_quit_is_one_of_the_pages_own_dialogs(page):
    """The desktop shell puts it into the page (desktop_assets/update.js), because Windows' own box
    only knows "OK" and "Cancel"."""
    pg, errors = page
    script = Path(gateway_module.__file__).parent / "desktop_assets" / "update.js"
    pg.evaluate(
        "() => { window.said = []; window.stopped = 0; const own = abortGeneration;"
        " window.abortGeneration = () => { window.stopped++; own(); };"
        " window.pywebview = {api: {answer_quit: yes => said.push(yes)}}; }"
    )
    pg.evaluate(script.read_text(encoding="utf-8"))

    def ask(percent: int) -> bool:
        return pg.evaluate(
            "p => cagenticUpdate.ask({title: 'Quit Cagentic?', yes: 'Quit anyway',"
            " no: 'Keep downloading', message: `Qwen3 8B is still downloading: ${p}%.`})",
            percent,
        )

    question = pg.locator("#cagentic-quit")
    pg.evaluate("() => { state.busy = true; }")  # where Escape alone would stop the reply
    assert ask(43) is True
    sync_api.expect(pg.locator("#cagentic-quit-no")).to_be_focused()
    assert ask(51) is True
    sync_api.expect(question).to_contain_text("51%")
    assert question.count() == 1
    pg.keyboard.press("Escape")
    sync_api.expect(question).to_have_count(0)
    assert pg.evaluate("() => [said, stopped]") == [[False], 0]
    ask(60)
    pg.click("#cagentic-quit-yes")
    ask(70)
    assert pg.evaluate("() => cagenticUpdate.ask(null)") is True, "nothing is lost any more"
    sync_api.expect(question).to_have_count(0)
    assert pg.evaluate("() => said") == [False, True]
    pg.evaluate("() => { state.busy = false; }")


def test_a_long_chat_shows_once_where_the_models_summary_begins(app, page):
    # "Older messages condensed, 35 tokens freed" stood above every reply from the fourth on, and
    # after a real one the condensed messages were gone when the chat was opened again.
    pg, errors = page
    gw, _workspace = app
    chat = []
    for i in range(12):
        chat += [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i} " + "word " * 1200},
        ]
    gw.engine.load_messages(chat)
    gw._save_current()
    pg.reload()
    pg.wait_for_selector(".msg-row.user:has-text('question 11')")
    assert pg.query_selector(".compact-mark") is None

    # Which message the line stands above, and whether it is the only one.
    below = """() => [...document.querySelectorAll('.compact-mark')]
        .map(mark => mark.nextElementSibling.querySelector('.user-message-text').textContent)"""
    send(pg, "hi there")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    pg.wait_for_selector("#stopBtn", state="hidden")
    live = pg.evaluate(below)
    assert len(live) == 1 and live[0].startswith("question ")
    send(pg, "hi again")
    pg.wait_for_selector(".msg-row.user:has-text('hi again')")
    pg.wait_for_selector("#stopBtn", state="hidden")
    assert pg.evaluate(below) == live

    pg.reload()
    pg.wait_for_selector(".msg-row.user:has-text('hi again')")
    assert pg.evaluate(below) == live
    assert pg.locator(".msg-row.user").count() == 14
    assert errors == []
