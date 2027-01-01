"""The model button, its menu and the settings about models, in a real browser.

Dec 2026, Mete: "the 20 bugs and annoyances you encounter when just trying to use a model". Most
of them were the page believing something that was no longer true: a header naming one model while
another answered, a green dot with Ollama off, "Saved" for what wasn't. So these tests change
things behind the page's back, answer late or not at all, and click the way people do.

The engine is pretended (`Ollama` below); the gateway and the page are the real ones.
"""

from __future__ import annotations

import base64
import os
import re
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import providers, sessions  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import (  # noqa: E402
    ModelLoadError,
    ModelMemoryError,
    ModelMissingError,
    OllamaClient,
    OllamaError,
    OllamaUnreachableError,
)

from .test_browser_smoke import ScriptedClient  # noqa: E402

expect = sync_api.expect
QWEN = "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
LLAMA = "llama3.2:3b"
GEMMA = "gemma3:4b"


class Ollama:
    """What this computer's Ollama has and does. Tests change it while the page is open."""

    def __init__(self) -> None:
        self.names = [QWEN, LLAMA, GEMMA]
        self.quants: dict[str, str] = {}
        self.cloud: set[str] = set()  # names that run on Ollama's own servers
        self.sees: set[str] | None = None  # which of them see pictures. None: it doesn't say
        self.inside: dict[str, dict] = {}
        self.up = True
        self.loading = 0.0  # seconds a load takes
        self.refuses = ""  # why a load fails
        self.script = ScriptedClient()  # what it answers in a chat
        self.read: list[list[dict]] = []  # what it read before there was a message

    def _answers(self) -> None:
        if not self.up:
            raise OllamaUnreachableError("Ollama isn't running. Start it, then try again.")

    def list_models_detailed(self, *_a) -> list[dict]:
        self._answers()
        return [
            {
                "name": n,
                "size": 4_000_000_000,
                **({"remote_host": "https://ollama.com:443"} if n in self.cloud else {}),
                **({} if self.sees is None else {"capabilities": self.able(n)}),
                "details": {
                    "parameter_size": "4B",
                    "quantization_level": self.quants.get(n, "Q4_K_M"),
                    "family": "qwen3",
                },
            }
            for n in self.names
        ]

    def able(self, model: str) -> list[str]:
        return ["completion", "tools", *(["vision"] if model in (self.sees or ()) else [])]

    def limits(self, model: str) -> dict:
        return {} if self.sees is None else {"vision": model in self.sees}

    def loaded_models(self, *_a, strict=False, **_k) -> list[dict]:
        if not self.up and not strict:
            return []
        self._answers()
        return list(self.inside.values())

    def load(self, model: str, *_a, **_k) -> None:
        self._answers()
        time.sleep(self.loading)
        if self.refuses:
            raise OllamaUnreachableError(self.refuses)
        self.inside[model] = {"name": model, "size": 6_000_000_000, "size_vram": 6_000_000_000}

    def unload(self, model: str, *_a, **_k) -> bool:
        self.inside.pop(model, None)
        return True

    def loads_again(self, _m: dict) -> bool:
        return False


@pytest.fixture()
def ollama(monkeypatch) -> Ollama:
    pretend = Ollama()
    for name in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(OllamaClient, name, lambda _s, _n=name, **k: getattr(pretend, _n)(**k))
    monkeypatch.setattr(
        OllamaClient, "list_models", lambda _s: [m["name"] for m in pretend.list_models_detailed()]
    )
    monkeypatch.setattr(OllamaClient, "model_limits", lambda _s, m: pretend.limits(m))
    monkeypatch.setattr(OllamaClient, "delete_model", lambda _s, m: pretend.names.remove(m))
    monkeypatch.setattr(OllamaClient, "model_vram_status", lambda _s, m: pretend.inside.get(m))
    monkeypatch.setattr(
        OllamaClient, "read_ahead", lambda _s, messages, **_k: pretend.read.append(messages)
    )
    script = pretend.script
    for name in ("chat", "chat_stream", "chat_stream_assembled"):
        monkeypatch.setattr(
            OllamaClient, name, lambda _s, *a, _n=name, **k: getattr(script, _n)(*a, **k)
        )
    return pretend


@pytest.fixture()
def gw(tmp_path, monkeypatch, ollama):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        providers, "_OLLAMA_LIST", ("", None)
    )  # nor the last list for the next file
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    with socket.socket() as probe:  # A free port, so nothing else on this machine is in the way.
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    agent = Agent(OllamaClient("http://127.0.0.1:1"), QWEN, workspace, stream=True)
    gateway = Gateway(agent, {}, port=port)
    monkeypatch.setattr(gateway.model_memory, "_client", lambda: ollama)
    assert gateway.start()
    try:
        yield gateway
    finally:
        gateway.stop()


@pytest.fixture()
def pg(gw):
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        page = browser.new_page()
        page.set_default_timeout(8000)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{gw.port}/")
        page.wait_for_selector("#modelSwitch:enabled")
        yield page
        browser.close()
        assert errors == []


def ticked(pg) -> list[str]:
    return pg.eval_on_selector_all(
        "#mmList [aria-selected=true]", "rows => rows.map(r => r.dataset.m)"
    )


def marked(pg) -> str:
    return pg.evaluate("document.querySelector('#mmList .mm-item.is-marked').dataset.m")


def where(pg, selector: str) -> dict:
    """Its place on the screen. A list that is being drawn again has none for a moment."""
    for _ in range(100):
        if box := pg.locator(selector).bounding_box():
            return box
        pg.wait_for_timeout(20)
    raise AssertionError(f"nowhere on the screen: {selector}")


def double_click(pg, selector: str) -> None:
    """With the mouse, where the thing is. A locator would scroll the page to it first."""
    box = where(pg, selector)
    pg.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, delay=20)


def until(pg, condition: str, seconds: float = 5.0) -> None:
    """Wait for a JavaScript expression. `wait_for_function` needs eval, which the page forbids."""
    deadline = time.monotonic() + seconds
    while not pg.evaluate(condition):
        assert time.monotonic() < deadline, f"never true: {condition}"
        pg.wait_for_timeout(30)


def slowly(pg, path: str, seconds: float, times: int = 1) -> None:
    """The first *times* answers of *path* arrive late; the gateway acts on them at once."""
    left = [times]

    def handle(route):
        late = left[0] > 0
        left[0] -= 1
        answer = route.fetch()
        if late:
            pg.wait_for_timeout(seconds * 1000)
        route.fulfill(response=answer)

    pg.route(path, handle)


def held(pg, path: str) -> Callable[[], None]:
    """Answers of *path* wait for the returned function; the gateway acts on them at once."""
    go: list[bool] = []

    def handle(route):
        answer = route.fetch()
        while not go:
            pg.wait_for_timeout(20)
        route.fulfill(response=answer)

    pg.route(path, handle)
    return lambda: go.append(True)


# -- the header says which model answers -------------------------------------------------------


def test_a_model_has_its_short_name_from_the_first_moment(gw, pg) -> None:
    # The header read "unsloth/Qwen3-0.6B-GGUF:Q4_K_M" until the menu had been opened once.
    pg.route("**/api/models/catalog", lambda route: route.abort())
    pg.reload()
    pg.wait_for_selector("#modelSwitch:enabled")

    assert pg.inner_text("#msName") == "Qwen3 0.6B"


def test_two_files_of_one_model_can_be_told_apart_everywhere(gw, pg, ollama) -> None:
    # Both were called "Qwen3-0.6B" in the header, and nothing there said which one answered.
    big, other = QWEN.replace("Q4_K_M", "Q8_0"), QWEN.replace("unsloth", "bartowski")
    ollama.names = [QWEN, big, other]
    ollama.quants = {big: "Q8_0"}
    pg.reload()
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{big}"]')

    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B (Q8_0)")
    pg.evaluate("openSettings('models')")
    names = pg.locator("#setModel option")
    expect(names).to_have_count(3)
    assert sorted(names.all_text_contents()) == [
        "Qwen3 0.6B (Q4_K_M, bartowski)",
        "Qwen3 0.6B (Q4_K_M, unsloth)",
        "Qwen3 0.6B (Q8_0)",
    ]


def test_the_last_of_two_quick_choices_is_the_one_in_use(gw, pg) -> None:
    # The first answer came late and put its own model in the header, while the second answered.
    slowly(pg, "**/api/model", 0.6)
    pg.evaluate(
        "([a, b]) => { switchModel(a); setTimeout(() => switchModel(b), 100); }", [LLAMA, GEMMA]
    )

    # Shown at once, not when the gateway is done.
    expect(pg.locator("#msName")).to_have_text("Gemma 3 4B", timeout=500)
    # Both answers are in, however long a busy machine takes over them.
    until(pg, "!mm.switching")

    assert gw._model_spec == GEMMA
    assert pg.inner_text("#msName") == "Gemma 3 4B"
    assert pg.evaluate("state.settings.model") == GEMMA


def test_the_new_name_never_stands_beside_the_old_models_state(gw, pg, ollama) -> None:
    # Until the gateway had answered, the header showed the model just chosen with what the one before
    # it was doing: a green dot, "ready", for a model that wasn't in memory.
    ollama.load(QWEN)
    pg.evaluate("memPoll()")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    slowly(pg, "**/api/model", 0.6)
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    assert "ready" not in pg.get_attribute("#msDot", "class")
    assert "Llama 3.2 3B" in pg.get_attribute("#modelSwitch", "title")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    assert LLAMA in ollama.inside


def test_the_header_keeps_the_new_name_while_the_list_arrives(gw, pg) -> None:
    # The menu asks for its list as it opens. With a slow Ollama that came while the gateway was still
    # taking the choice, and the header named the model before it again for that long.
    slowly(pg, "**/api/model", 0.8)
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    assert pg.evaluate("loadModelCatalog().then(() => [mm.switching, msName.textContent])") == [
        True,
        "Llama 3.2 3B",
    ]
    until(pg, "!mm.switching")
    assert pg.inner_text("#msName") == "Llama 3.2 3B"


def test_typing_right_after_a_choice_leaves_the_model_before_it_out_of_memory(
    gw, pg, ollama
) -> None:
    # The first letter loads the model that answers. While the gateway took the choice, that was still
    # the one before: 36 GB came in from the disk, and the model just chosen waited for them.
    asked: list[str] = []
    pg.on("request", lambda r: asked.append(r.post_data) if r.url.endswith("/load") else None)
    slowly(pg, "**/api/model", 0.6)
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.keyboard.type("Hello there", delay=20)
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    assert pg.input_value("#input") == "Hello there"
    assert QWEN not in ollama.inside and LLAMA in ollama.inside
    assert len(asked) == 1 and LLAMA in asked[0]


def answering(monkeypatch, ollama) -> list[str]:
    """The models that are asked for a reply, in order."""
    asked: list[str] = []
    reply = ollama.script.chat_stream_assembled

    def stream(model, *a, **k):
        asked.append(model)
        return reply(model, *a, **k)

    monkeypatch.setattr(ollama.script, "chat_stream_assembled", stream)
    return asked


def test_the_model_reads_the_chat_while_you_write(gw, pg, ollama) -> None:
    """It began with Send: on a slow computer the first word came a minute later."""
    read = ollama.read

    def has_read(times: int) -> bool:
        for _ in range(100):
            if len(read) >= times:
                break
            pg.wait_for_timeout(20)
        pg.wait_for_timeout(200)  # and no more often than that
        return len(read) == times

    pg.type("#input", "Hel")  # which loads the model, and then there is something to read
    assert has_read(1)
    pg.type("#input", "lo")
    assert has_read(1)
    pg.keyboard.press("Enter")
    expect(pg.locator(".msg-row.assistant .msg-actions")).to_have_count(1)
    pg.type("#input", "And now?")
    assert has_read(2)
    assert [m["role"] for m in read[1]] == ["system", "user", "assistant", "user"]
    # A chat it may not have read yet, also when a message was begun in the other one.
    pg.evaluate("newChat()")
    until(pg, "!document.querySelector('.msg-row')&&!state.creatingChat")
    pg.type("#input", "Something else")
    assert has_read(3)
    assert [m["role"] for m in read[2]] == ["system", "user"]


def test_what_is_typed_before_a_reply_has_ended_is_read_ahead_of_as_well(
    gw, pg, ollama, monkeypatch
) -> None:
    # Only a key began it, and not while the reply was still being put away. On a slow computer that
    # takes a moment, and then the message was written and nobody pressed a key any more.
    end = Gateway._end_reply
    monkeypatch.setattr(Gateway, "_end_reply", lambda *a: time.sleep(0.5) or end(*a))
    ollama.load(QWEN)
    pg.evaluate("memPoll()")
    pg.fill("#input", "Hello")
    pg.keyboard.press("Enter")
    expect(pg.locator(".msg-row.assistant .msg-actions")).to_have_count(1)
    before = len(ollama.read)
    pg.type("#input", "And now?")
    assert pg.evaluate("state.busy")
    until(pg, "!state.busy")
    deadline = time.monotonic() + 5  # it was looked at after 0.4 s, and a busy computer took longer
    while len(ollama.read) == before and time.monotonic() < deadline:
        pg.wait_for_timeout(30)
    pg.wait_for_timeout(200)  # and no more often than that
    assert len(ollama.read) == before + 1
    assert [m["role"] for m in ollama.read[-1]] == ["system", "user", "assistant", "user"]


def test_a_message_sent_right_after_a_choice_is_for_the_model_just_chosen(
    gw, pg, ollama, monkeypatch
) -> None:
    # The text was there already: a click on the model, and Enter. The gateway hadn't taken the choice
    # yet, so the model before it answered, and a notice said the new one would "next".
    asked, taken, look = answering(monkeypatch, ollama), threading.Event(), gw._why_not
    monkeypatch.setattr(gw, "_why_not", lambda spec: taken.wait(10) and look(spec))
    ollama.load(QWEN)
    pg.evaluate("memPoll()")
    pg.fill("#input", "Who are you?")
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.keyboard.press("Enter")
    expect(pg.locator(".msg-row.user")).to_contain_text("Who are you?")  # shown at once
    pg.wait_for_timeout(200)
    assert asked == []
    taken.set()
    expect(pg.locator(".msg-body").last).to_contain_text("Hello from the fake model")
    assert asked == [LLAMA]
    assert not pg.locator("#appToast.show").count()


def test_a_chat_says_before_it_leaves_this_computer(gw, pg, ollama, monkeypatch) -> None:
    # Every message goes with all those before it, so the first one to a cloud model sends the whole
    # chat away. "Cloud" beside the new name was all there was to tell.
    build = gateway_module._build_client
    monkeypatch.setattr(
        gateway_module,
        "_build_client",
        lambda cfg, provider: ollama.script if provider == "anthropic" else build(cfg, provider),
    )
    note, claude = pg.locator("#cloudNote"), "switchModel('anthropic:claude-opus-4-8')"
    says = "With your next message, all of this chat goes to Anthropic. Stay with Qwen3 0.6B"

    def say(text: str, replies: int) -> None:
        pg.fill("#input", text)
        pg.keyboard.press("Enter")
        expect(note).to_be_hidden()  # it was said, and is on its way now
        expect(pg.locator(".msg-row.assistant .done-stats")).to_have_count(replies)

    say("Something private", 1)
    pg.evaluate(claude)
    expect(note).to_have_text(says)
    pg.click("#cloudNote button")
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")
    expect(note).to_be_hidden()

    pg.evaluate(claude)
    expect(note).to_have_text(says)
    until(
        pg, "!mm.switching"
    )  # a page that goes before the app has heard of a choice takes it along
    pg.reload()  # nothing has been sent yet
    expect(note).to_have_text(says)
    say("Go on", 2)
    expect(note).to_be_hidden()
    pg.reload()
    expect(pg.locator(".msg-row.assistant")).to_have_count(2)
    expect(note).to_be_hidden()  # Anthropic has it, so there is nothing left to say

    pg.evaluate(f"switchModel('{QWEN}')")
    say("Between us", 3)
    pg.evaluate(claude)
    expect(note).to_have_text(says)
    pg.click("#sidebarNewChatBtn")
    expect(pg.locator(".j-empty")).to_be_visible()
    expect(note).to_be_hidden()


def test_a_message_for_a_model_that_cant_be_had_goes_to_no_other(
    gw, pg, ollama, monkeypatch
) -> None:
    # Whoever goes from a company's model to one of their own has a reason, so what they wrote doesn't
    # go to the first one because the second is gone.
    asked, taken = answering(monkeypatch, ollama), threading.Event()
    monkeypatch.setattr(gw, "_why_not", lambda _spec: taken.wait(10) and "It isn't there any more.")
    pg.fill("#input", "This is private")
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.keyboard.press("Enter")
    expect(pg.locator(".msg-row.user")).to_have_count(1)
    taken.set()
    expect(pg.locator("#appToast.show")).to_contain_text("isn't there any more")
    expect(pg.locator("#input")).to_have_value("This is private")
    expect(pg.locator(".msg-row.user")).to_have_count(0)
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")
    assert asked == []


def test_another_model_chosen_while_a_message_waits_answers_that_message(
    gw, pg, ollama, monkeypatch
) -> None:
    # "Llama 3.2 will answer your next message" stood over the message it was about to answer.
    asked, load = answering(monkeypatch, ollama), ollama.load
    ready = {QWEN: threading.Event(), LLAMA: threading.Event()}
    monkeypatch.setattr(ollama, "load", lambda m, *a, **k: ready[m].wait(10) and load(m, *a, **k))
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    expect(pg.locator(".thinking-label")).to_contain_text("Loading Qwen3")
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    expect(pg.locator(".thinking-label")).to_contain_text("Loading Llama 3.2")
    assert not pg.locator("#appToast.show").count()
    ready[LLAMA].set()
    expect(pg.locator(".msg-body").last).to_contain_text("Hello from the fake model")
    ready[QWEN].set()
    assert asked == [LLAMA]


def test_a_model_that_answers_again_at_once_is_not_said_to_wait(gw, pg) -> None:
    # "Choose one that can", under a picture the model couldn't see, has the message answered again.
    # "SmolVLM will answer your next message" stood over it while that was already going on.
    pg.evaluate("""() => { state.busy=true; loadModel=()=>{}; chooseModel=async()=>({later:true});
      mm.then=()=>{ window._again=true; }; }""")
    pg.evaluate("m => switchModel(m)", LLAMA)
    assert pg.evaluate("window._again") is True
    assert not pg.locator("#appToast.show").count()
    pg.evaluate("m => switchModel(m)", LLAMA)  # chosen in the menu, for what is asked next
    expect(pg.locator("#appToast.show")).to_contain_text("will answer your next message")


def test_the_header_and_the_chat_count_the_same_seconds(gw, pg, ollama) -> None:
    # One load, two clocks: "Loading 7s" at the top and "8s" beside the message that waited for it.
    ollama.loading = 3.5
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    until(pg, "/ [1-9]s/.test(msState.textContent)")
    seen = pg.evaluate(
        """async () => { const seen = [];
          for (let i = 0; i < 40; i++) { const line = document.querySelector('.thinking-timer');
            const top = /(\\d+)s/.exec(msState.textContent), here = line && /^(\\d+)s/.exec(line.textContent);
            if (top && here) seen.push([top[1], here[1]]);
            await new Promise(r => setTimeout(r, 40)); }
          return seen; }"""
    )
    assert len(seen) > 10
    assert [pair for pair in seen if pair[0] != pair[1]] == []


def test_the_header_stops_counting_when_the_load_is_stopped(gw, pg, ollama) -> None:
    # "This reply was stopped." stood in the chat, and "Loading 2s" above it for up to a second more.
    ollama.loading = 3
    pg.evaluate("() => { warmModel = () => {}; }")  # the message begins the load, not the typing
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    until(pg, "/^Loading/.test(msState.textContent)")
    pg.evaluate("() => { memEvery = () => 60000; clearTimeout(mem.timer); }")  # no look by itself
    pg.click("#stopBtn")

    until(pg, "!/^Loading/.test(msState.textContent)")
    expect(pg.locator("#log")).to_contain_text("This reply was stopped.")


def test_a_choice_that_fails_goes_back_and_says_why(gw, pg, monkeypatch) -> None:
    pg.evaluate("switchModel('openai:gpt-5')")  # no key

    expect(pg.locator("#appToast.show")).to_contain_text("OpenAI")
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")
    assert gw._model_spec == QWEN


def test_the_page_follows_a_switch_made_somewhere_else(gw, pg) -> None:
    # Another window, a paired device, or the terminal of the same app. Header and tick kept the
    # old model, and choosing the shown one did nothing, because the page thought it had it.
    gw.set_model(LLAMA)
    pg.click("#modelSwitch")

    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    assert ticked(pg) == [LLAMA]
    assert marked(pg) == LLAMA  # what Enter would choose
    pg.click(f'#mmList [data-m="{QWEN}"]')
    until(pg, f"state.settings.model === '{QWEN}'")  # the header says it before the gateway does
    assert gw._model_spec == QWEN
    assert pg.inner_text("#msName") == "Qwen3 0.6B"

    gw.set_model(GEMMA)
    pg.fill("#input", "hi there")
    pg.press("#input", "Enter")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')")
    expect(pg.locator("#msName")).to_have_text("Gemma 3 4B")


def test_two_windows_on_two_chats_keep_the_models_of_their_chats(gw, pg) -> None:
    # A choice went to the chat that some window had opened last. The header here named the new
    # model, the old one answered, and any look at the list brought the other chat's name up here.
    def say(page) -> None:
        page.fill("#input", "hi there")
        page.press("#input", "Enter")
        page.wait_for_selector(".msg-body:has-text('Hello from the fake model.')")

    say(pg)
    other = pg.context.browser.new_page()
    other.goto(pg.url)
    other.wait_for_selector("#modelSwitch:enabled")
    other.click("#sidebarNewChatBtn")
    until(other, "!document.querySelector('.msg-row')")
    say(other)
    here, there = (page.evaluate("state.currentId") for page in (pg, other))
    assert here != there

    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    until(pg, "!mm.switching")
    assert gw.shown_chat(here).spec == LLAMA
    assert gw.shown_chat(there).spec == QWEN

    for page, name in ((other, "Qwen3 0.6B"), (pg, "Llama 3.2 3B"), (other, "Qwen3 0.6B")):
        page.evaluate("loadModelCatalog().then(mbRefreshSettings)")
        assert page.inner_text("#msName") == name
        with page.expect_response("**/api/chats/shown"):
            page.evaluate("dispatchEvent(new Event('focus'))")  # somebody goes on in this window
        until(page, "!_asking.size")
        assert page.inner_text("#msName") == name
        assert gw._model_spec == page.evaluate("state.settings.model")


def two_chats(pg) -> list[str]:
    """Two chats with a message each, the second one open."""
    chats = []
    for _ in range(2):
        pg.click("#sidebarNewChatBtn")
        until(pg, "!document.querySelector('.msg-row')&&!state.creatingChat")
        pg.fill("#input", "hi there")
        pg.press("#input", "Enter")
        pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')")
        # The text is there a moment before the reply has ended. Until then a click on the open chat
        # reads nothing, and a test that waits for that waited forever, now and then, on a slow machine.
        until(pg, "!state.busy")
        chats.append(pg.evaluate("state.currentId"))
    return chats


def test_a_choice_stays_with_its_chat_when_another_one_is_opened_at_once(gw, pg, ollama) -> None:
    # The chat opened meanwhile got the name of the choice in its header and its own model as the
    # one that answers, and that one was put into memory as if it had been chosen.
    one, two = two_chats(pg)
    ollama.inside.clear()
    pg.evaluate("memPoll()")
    taken = held(pg, "**/api/model")

    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.click(f'.chat-item-j[data-id="{one}"] .ci-title')
    until(pg, f"state.currentId === '{one}'")
    assert pg.inner_text("#msName") == "Qwen3 0.6B"
    taken()
    until(pg, "!mm.switching")
    pg.wait_for_timeout(100)
    assert pg.inner_text("#msName") == "Qwen3 0.6B"
    assert (gw.shown_chat(one).spec, gw.shown_chat(two).spec) == (QWEN, LLAMA)
    assert QWEN not in ollama.inside


@pytest.mark.parametrize("opened", ["another chat", "a new chat"])
def test_a_choice_right_after_a_click_on_another_chat_is_for_that_one(gw, pg, opened) -> None:
    one, two = two_chats(pg)
    arrives = held(pg, "**/api/chats/load" if opened == "another chat" else "**/api/chats/new")
    if opened == "another chat":
        pg.click(f'.chat-item-j[data-id="{one}"] .ci-title')
    else:
        pg.click("#sidebarNewChatBtn")
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    assert pg.inner_text("#msName") == "Llama 3.2 3B"
    assert pg.evaluate("state.currentId") == two  # the other one isn't there yet
    arrives()

    until(pg, "!mm.switching")
    now = pg.evaluate("state.currentId")
    assert now == one if opened == "another chat" else now not in (one, two)
    assert pg.inner_text("#msName") == "Llama 3.2 3B"
    assert (gw._model_spec, gw.shown_chat(two).spec) == (LLAMA, QWEN)


def test_a_choice_goes_to_the_chat_it_was_made_for_when_somebody_clicks_on(gw, pg) -> None:
    # It waits for its chat to arrive, and went to the one that was clicked after that.
    one, two = two_chats(pg)
    arrives = held(pg, "**/api/chats/load")
    pg.click(f'.chat-item-j[data-id="{one}"] .ci-title')
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.click(f'.chat-item-j[data-id="{two}"] .ci-title')
    arrives()

    until(pg, "!mm.switching&&!_openingId")
    assert pg.evaluate("state.currentId") == two
    assert pg.inner_text("#msName") == "Qwen3 0.6B"
    assert (gw.shown_chat(one).spec, gw.shown_chat(two).spec) == (LLAMA, QWEN)
    deadline = time.monotonic() + 5
    while gw.current_chat()["id"] != two:  # what a new window would open with
        assert time.monotonic() < deadline
        pg.wait_for_timeout(30)


def test_two_choices_for_two_chats_that_are_both_still_opening_both_stand(gw, pg) -> None:
    # Only the last one was sent, and the first chat kept the model it had.
    one, two = two_chats(pg)
    arrives = held(pg, "**/api/chats/load")
    for chat, model in ((one, LLAMA), (two, GEMMA)):
        pg.click(f'.chat-item-j[data-id="{chat}"] .ci-title')
        pg.click("#modelSwitch")
        pg.click(f'#mmList [data-m="{model}"]')
    arrives()

    until(pg, "!mm.switching&&!_openingId")
    assert pg.evaluate("state.currentId") == two
    assert (gw.shown_chat(one).spec, gw.shown_chat(two).spec) == (LLAMA, GEMMA)


def test_the_second_of_two_quick_choices_stays_with_its_chat_too(gw, pg) -> None:
    # It is sent when the first one has been answered, and by then another chat was on the screen.
    one, two = two_chats(pg)
    taken = held(pg, "**/api/model")
    for model in (LLAMA, GEMMA):
        pg.click("#modelSwitch")
        pg.click(f'#mmList [data-m="{model}"]')
    pg.click(f'.chat-item-j[data-id="{one}"] .ci-title')
    until(pg, f"state.currentId === '{one}'")
    taken()

    until(pg, "!mm.switching")
    assert pg.inner_text("#msName") == "Qwen3 0.6B"
    assert (gw.shown_chat(one).spec, gw.shown_chat(two).spec) == (QWEN, GEMMA)


def test_a_click_on_the_open_chat_right_after_a_choice_doesnt_bring_the_old_name_back(
    gw, pg
) -> None:
    # The chat was read before the gateway had taken the choice, and its answer came after that. The
    # header went back to the old name while the new model answered, and choosing the old one again
    # did nothing: it looked chosen.
    _one, two = two_chats(pg)
    read: list[bool] = []

    def choose(route):
        while not read:
            pg.wait_for_timeout(20)
        route.fulfill(response=route.fetch())

    def load(route):
        answer = route.fetch()
        read.append(True)
        until(pg, "!mm.switching")
        route.fulfill(response=answer)

    pg.route("**/api/model", choose)
    pg.route("**/api/chats/load", load)
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    pg.click(f'.chat-item-j[data-id="{two}"] .ci-title')

    until(pg, "!mm.switching&&!_openingId")
    assert gw.shown_chat(two).spec == LLAMA
    assert pg.inner_text("#msName") == "Llama 3.2 3B"


@pytest.mark.parametrize("opened", ["another chat", "a new chat"])
def test_a_chat_that_arrives_late_leaves_the_open_menu_alone(gw, pg, opened) -> None:
    # The composer took the keyboard when the chat was there. That closed the menu under the pointer,
    # the click meant for a model hit the chat behind it, and the rest of the word went in there.
    one, _two = two_chats(pg)
    arrives = held(pg, "**/api/chats/load" if opened == "another chat" else "**/api/chats/new")
    if opened == "another chat":
        pg.click(f'.chat-item-j[data-id="{one}"] .ci-title')
    else:
        pg.click("#sidebarNewChatBtn")
    pg.click("#modelSwitch")
    pg.keyboard.type("lla")
    before = pg.evaluate("state.currentId")
    arrives()
    until(pg, f"state.currentId !== '{before}'")
    pg.wait_for_timeout(150)
    pg.keyboard.type("ma")
    assert pg.evaluate("[modelMenuOpen(),$('#mmSearch').value,input.value]") == [True, "llama", ""]
    pg.keyboard.press("Enter")
    until(pg, "!mm.switching")
    assert gw._model_spec == LLAMA
    assert pg.evaluate("document.activeElement.id") == "input"


def test_deleting_the_open_chat_leaves_an_empty_one_with_its_model(gw, pg) -> None:
    # Another chat opened by itself, with a model of its own, and the next message went there.
    ids = []
    for model in (LLAMA, QWEN):
        chat = sessions.make(model, title=f"with {model}")
        chat["messages"] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ho"},
        ]
        sessions.save(chat)
        ids.append(chat["id"])
    pg.evaluate("id => loadChat(id)", ids[1])
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")

    pg.evaluate("id => deleteChat(id)", ids[1])

    expect(pg.get_by_role("heading", name="What should we work on?")).to_be_visible()
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")
    assert gw.session["id"] not in ids and gw._model_spec == QWEN


def test_the_settings_choose_a_model_like_the_menu_does(gw, pg, monkeypatch) -> None:
    pg.evaluate("openSettings('models')")
    expect(pg.locator("#setModel option")).to_have_count(3)
    pg.select_option("#setModel", LLAMA)
    expect(pg.locator("#settingsStatus")).to_have_text("Saved")
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    assert gw._model_spec == LLAMA

    # A list that has the focus kept showing the model that was refused.
    monkeypatch.setattr(gw, "set_model", lambda _m: {"error": "That model is gone."})
    pg.select_option("#setModel", GEMMA)
    expect(pg.locator("#settingsStatus.error")).to_have_text("That model is gone.")
    expect(pg.locator("#setModel")).to_have_value(LLAMA)
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")


def test_the_default_model_leaves_the_open_chat_alone(gw, pg) -> None:
    # It showed the open chat's model, and a change there switched that chat in the middle.
    chat = sessions.make(LLAMA, title="with Llama")
    chat["messages"] = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]
    sessions.save(chat)
    pg.evaluate("id => loadChat(id)", chat["id"])
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    pg.evaluate("openSettings('models')")
    expect(pg.locator("#setModel")).to_have_value(QWEN)

    pg.select_option("#setModel", GEMMA)
    expect(pg.locator("#settingsStatus")).to_have_text("Saved")
    expect(pg.locator("#setModel")).to_have_value(GEMMA)
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")

    pg.keyboard.press("Escape")
    pg.evaluate("newChat()")
    expect(pg.locator("#msName")).to_have_text("Gemma 3 4B")


def test_a_chat_that_cant_be_opened_says_why(gw, pg, monkeypatch) -> None:
    # Any reason ended in "Cagentic isn't responding", a red dot and "Try again", also where the
    # gateway had just answered and trying again couldn't help.
    monkeypatch.setattr(gw, "load_chat", lambda *_: {"error": "Add an OpenAI key first."})
    pg.evaluate("loadChat('abc')")
    expect(pg.locator("#log")).to_contain_text("Couldn’t open the chat. Add an OpenAI key first.")
    expect(pg.locator("#gatewayStatusText")).to_have_text("")

    pg.route("**/api/chats/**", lambda route: route.abort())
    for action in ("loadChat('abc')", "deleteChat('abc')"):
        pg.evaluate(action)
        expect(pg.locator("#gatewayStatusText")).to_have_text("Cagentic isn’t responding")
        assert "Failed to fetch" not in pg.inner_text("#log")
        pg.evaluate("refreshChats()")
        expect(pg.locator("#gatewayStatusText")).to_have_text("")


# -- the menu stays put under somebody's hands -------------------------------------------------


def test_the_list_arriving_late_leaves_the_marked_row_alone(gw, pg, ollama) -> None:
    # With a slow Ollama the menu opens from the last known list. The new one put the mark back
    # on the model in use, so arrow down, arrow down, Enter chose the wrong model.
    pg.click("#modelSwitch")
    until(pg, "document.querySelectorAll('#mmList .mm-item').length === 3")
    pg.keyboard.press("Escape")
    ollama.names = [QWEN, "aaa:1b", LLAMA, GEMMA]
    slowly(pg, "**/api/models/catalog", 0.5)
    pg.click("#modelSwitch")
    pg.wait_for_timeout(100)
    pg.keyboard.press("ArrowDown")
    before = marked(pg)

    until(pg, "document.querySelectorAll('#mmList .mm-item').length === 4")

    assert before != QWEN and marked(pg) == before
    pg.keyboard.press("Enter")
    until(pg, "!mm.switching && document.querySelector('#modelMenu').classList.contains('hidden')")
    assert gw._model_spec == before


def test_a_model_that_arrives_pushes_no_row_from_under_the_pointer(gw, pg, ollama) -> None:
    # The newest comes right after the one in use. A download that ended while the menu was open moved
    # all the others down, and the click meant for the first of them chose the new one.
    pg.click("#modelSwitch")
    pg.hover(f'#mmList [data-m="{LLAMA}"]')
    # Where it is in the list: the menu itself still slides into place for a moment.
    here = """(() => { const row = document.querySelector('#mmList .mm-item:hover'), y = el => el.getBoundingClientRect().y;
      return [row.dataset.m, Math.round(y(row) - y(mmList))]; })()"""
    before = pg.evaluate(here)
    ollama.names.insert(0, "mistral:7b")
    pg.evaluate("loadModelCatalog()")
    until(pg, "!!document.querySelector('#mmList [data-m=\"mistral:7b\"]')")
    assert before[0] == LLAMA and pg.evaluate(here) == before
    # Opened again, it is where it belongs.
    pg.keyboard.press("Escape")
    pg.click("#modelSwitch")
    names = pg.eval_on_selector_all("#mmList .mm-item", "rows => rows.map(r => r.dataset.m)")
    assert names == [QWEN, "mistral:7b", LLAMA, GEMMA]


def test_a_long_menu_goes_by_the_page(gw, pg, ollama) -> None:
    # Page Down did nothing, with forty models of which nine are on screen.
    ollama.names = [QWEN, *(f"mistral:{n}b" for n in range(1, 31))]
    pg.evaluate("loadModelCatalog()")
    pg.click("#modelSwitch")
    until(pg, "document.querySelectorAll('#mmList .mm-item').length === 31")

    def at(key: str) -> str:
        pg.keyboard.press(key)
        return marked(pg)

    assert at("PageDown") == "mistral:7b"
    assert at("PageDown") == "mistral:14b"
    assert at("PageUp") == "mistral:7b"
    assert at("End") == "mistral:30b"
    assert at("PageDown") == "mistral:30b"
    assert at("Home") == QWEN


def test_a_double_click_does_only_what_one_click_does(gw, pg, ollama) -> None:
    # On Load the second click hit "Cancel", the button's next word: loading stopped again at once.
    ollama.loading = 0.4
    pg.click("#modelSwitch")
    button = pg.locator(f'#mmList [data-mem="{QWEN}"]')
    expect(button).to_have_text("Load")
    double_click(pg, f'#mmList [data-mem="{QWEN}"]')
    expect(button).to_have_text("Unload")
    assert list(ollama.inside) == [QWEN]
    # Later clicks count, also quick ones by keyboard.
    button.press("Enter")
    expect(button).to_have_text("Load")

    # On a model the menu was gone after the first click, and the second one pressed what lay
    # under it: "Try asking: Review this workspace" wrote itself into the message box.
    box = where(pg, f'#mmList [data-m="{LLAMA}"]')
    pg.evaluate(
        """box => { const b = document.createElement('button'); b.id = 'under'; b.textContent = 'x';
        b.style.cssText = `position:fixed;left:${box.x}px;top:${box.y}px;width:${box.width}px;height:${box.height}px`;
        b.onclick = () => { b.textContent = 'pressed'; }; document.body.appendChild(b); }""",
        box,
    )
    double_click(pg, f'#mmList [data-m="{LLAMA}"]')
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    assert pg.inner_text("#under") == "x"
    assert pg.evaluate("document.activeElement.id") == "input"
    pg.wait_for_timeout(600)
    pg.click("#under")
    assert pg.inner_text("#under") == "pressed"


def test_the_menu_closes_when_the_focus_goes_elsewhere(gw, pg) -> None:
    # Tab past its last button, or Ctrl+Shift+O for a new chat, and it stayed open over the page.
    pg.click("#modelSwitch")
    pg.focus("#mmProviders")
    expect(pg.locator("#modelMenu")).to_be_visible()
    pg.keyboard.press("Tab")
    expect(pg.locator("#modelMenu")).to_be_hidden()

    pg.click("#modelSwitch")
    pg.wait_for_timeout(100)
    pg.keyboard.press("Control+Shift+O")
    expect(pg.locator("#modelMenu")).to_be_hidden()


def test_a_reply_that_ends_leaves_the_open_menu_alone(gw, pg, ollama) -> None:
    # It put the cursor in the message box, so what was meant for the search went into a message.
    ollama.script.reply_delay = 0.6
    pg.fill("#input", "hi there")
    pg.press("#input", "Enter")
    pg.click("#modelSwitch")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')")
    pg.wait_for_selector("#stopBtn", state="hidden")
    pg.wait_for_timeout(150)

    pg.keyboard.type("gemma")

    expect(pg.locator("#mmSearch")).to_have_value("gemma")
    assert pg.input_value("#input") == ""


def test_another_model_answers_after_a_stop_and_both_replies_stay_in_reach(gw, pg, ollama) -> None:
    # Stopped before its first word, asked again of another model: from "1/2" no arrow led back.
    ollama.script.reply_delay = 2.0
    pg.fill("#input", "hi there")
    pg.press("#input", "Enter")
    until(pg, "state.busy && modelState(state.settings.model).kind !== 'loading'")
    pg.click("#stopBtn")
    until(pg, "!state.busy && !!document.querySelector('.note-row.ending')")
    ollama.script.reply_delay = 0.0
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    until(pg, f"state.settings.model === '{LLAMA}'")
    pg.click(".note-row.ending .note-act >> nth=0")
    arrows = pg.locator(".versions")
    expect(arrows).to_have_text("2/2")
    pg.click('.versions [aria-label="Earlier reply"]')
    expect(arrows).to_have_text("1/2")
    pg.click('.versions [aria-label="Later reply"]')
    expect(arrows).to_have_text("2/2")
    expect(pg.locator("#log")).to_contain_text("Hello from the fake model.")


def test_a_model_picked_in_a_new_chat_leaves_the_question_of_another_alone(gw, pg, ollama) -> None:
    # The page called off the load of the model it turned away from, also when a message in another
    # chat was waiting for it. That one read "Loading Qwen3 0.6B was cancelled, so there is no
    # answer.", and nobody had cancelled anything.
    ollama.loading = 1.5
    pg.fill("#input", "hi there")
    pg.press("#input", "Enter")
    until(pg, "modelState(state.settings.model).kind === 'loading'")
    pg.evaluate("newChat()")

    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    until(pg, f"state.settings.model === '{LLAMA}'")
    pg.click("#sessionList .ci-title:has-text('hi there')")

    expect(pg.locator("#log")).to_contain_text("Hello from the fake model.")
    assert "cancelled" not in pg.inner_text("#log")


@pytest.mark.parametrize("opens", ["openModels()", "toggleModelMenu(true)"])
def test_a_second_esc_after_a_window_does_not_stop_the_reply(gw, pg, ollama, opens) -> None:
    # Closed with a double Esc, or with one more because the window was still fading away: the answer
    # that somebody had waited for was gone.
    ollama.script.reply_delay = 2.5
    pg.fill("#input", "hi there")
    pg.press("#input", "Enter")
    until(pg, "state.busy")
    pg.evaluate(opens)

    pg.keyboard.press("Escape")
    until(pg, "!_visibleDialog() && !menuOpen()")
    pg.wait_for_timeout(100)
    pg.keyboard.press("Escape")

    expect(pg.locator("#log")).to_contain_text("Hello from the fake model.")
    assert "stopped" not in pg.inner_text("#log")

    # Alone, and a moment later, it does.
    pg.fill("#input", "once more")
    pg.press("#input", "Enter")
    until(pg, "state.busy")
    pg.evaluate(opens)
    pg.keyboard.press("Escape")
    pg.wait_for_timeout(800)
    pg.keyboard.press("Escape")
    expect(pg.locator("#log")).to_contain_text("This reply was stopped.")


def test_change_length_puts_the_keyboard_into_the_length(gw, pg) -> None:
    # It opened the page of settings with the keyboard on a tab: a length that was typed went nowhere.
    pg.evaluate("toggleContextPanel()")
    pg.locator("#ctxLength").click()
    expect(pg.locator("#tn-num_ctx")).to_be_focused()


def test_what_is_typed_in_the_open_menu_looks_for_a_model(gw, pg, ollama) -> None:
    # After a click on Unload the keyboard was on that button: the words of a sentence went nowhere,
    # and each space in it pressed the button, which by then said Load, then Cancel, then Load.
    ollama.load(QWEN)
    pg.click("#modelSwitch")
    button = pg.locator(f'#mmList [data-mem="{QWEN}"]')
    expect(button).to_have_text("Unload")
    button.click()
    expect(button).to_have_text("Load")

    pg.keyboard.type("gemma 3 4b")

    expect(pg.locator("#mmSearch")).to_have_value("gemma 3 4b")
    assert marked(pg) == GEMMA
    assert not ollama.inside


def test_enter_held_in_the_menu_sends_no_message(gw, pg) -> None:
    # The menu was gone after the first Enter and the cursor in the message box, so the key that was
    # still down sent what stood there, half written.
    pg.fill("#input", "Write a poem about")
    pg.click("#modelSwitch")
    until(pg, "document.querySelectorAll('#mmList .mm-item').length === 3")
    pg.keyboard.press("ArrowDown")
    chosen = marked(pg)
    for _ in range(4):
        pg.keyboard.down("Enter")
    pg.keyboard.up("Enter")

    until(pg, f"!mm.switching && state.settings.model === {chosen!r}")
    assert pg.input_value("#input") == "Write a poem about"
    assert pg.locator(".msg-row.user").count() == 0
    pg.keyboard.type(" Berlin")
    pg.keyboard.press("Enter")
    expect(pg.locator(".user-message-text")).to_have_text("Write a poem about Berlin")


def test_with_no_other_model_here_the_way_out_is_to_get_one(pg, ollama) -> None:
    """ "Try another model" opened a menu that held the model that had just failed, and nothing else."""
    ollama.names[:] = [QWEN]
    pg.evaluate("loadModelCatalog()")
    until(pg, "readyModels().length === 1")
    ollama.script.fail = ModelMemoryError("This model ran out of memory.")
    pg.fill("#input", "hello there")
    pg.press("#input", "Enter")
    ways = pg.locator(".ending .note-act")
    expect(ways.first).to_have_text("Get another model", timeout=15000)
    ways.first.click()
    expect(pg.locator("#modelsModal")).to_be_visible()


def test_a_missing_model_is_replaced_or_fetched_from_the_reply_that_missed_it(gw, pg, ollama):
    """A model can be deleted in a terminal. The chat said "Download it under Models" and the rest,
    finding it there and sending the message again, was up to you."""
    pg.evaluate("m => switchModel(m)", LLAMA)
    pg.wait_for_function("m => state.settings.model === m", arg=LLAMA)
    ollama.names.remove(LLAMA)
    ollama.script.fail = ModelMissingError(f'"{LLAMA}" isn\'t installed. Download it under Models.')
    ways = pg.locator(".ending .note-act")
    pg.fill("#input", "hello there")
    pg.press("#input", "Enter")
    expect(ways).to_have_text(["Try another model", "Download it"], timeout=15000)
    expect(pg.locator(".ending .note-text")).to_have_text("Llama 3.2 3B isn't installed.")

    # The very same build is offered, not a search to go through.
    ways.nth(1).click()
    expect(pg.locator("#mbList .mb-direct code")).to_have_text(LLAMA)
    expect(pg.locator("#mbQuants .mb-quant-text").first).to_contain_text("The one you asked for")
    # Once it is back, however it got there, what is left is to ask again.
    ollama.names.append(LLAMA)
    pg.evaluate("mbRefreshInstalled()")
    expect(ways).to_have_text(["Try again", "Try another model"])
    expect(pg.locator("#msState")).not_to_have_text("Not installed")
    pg.keyboard.press("Escape")

    # Another model answers the same question.
    ollama.script.fail = None
    ways.nth(1).click()
    pg.click("#mmList .mm-item:has-text('Gemma 3 4B')")
    pg.wait_for_selector(".msg-row.assistant:has-text('Hello from the fake model')")
    expect(pg.locator(".msg-row.user")).to_have_count(1)
    expect(pg.locator(".ending")).to_have_count(0)
    assert gw._model_spec == GEMMA


def test_a_way_out_pressed_before_the_reply_is_quite_over_still_works(gw, pg, ollama):
    """The line with the buttons stands there a moment before the page counts the reply as over. A
    press in that moment did nothing at all (seen once on GitHub's machines, Jan 2027)."""
    pg.evaluate("m => switchModel(m)", LLAMA)
    pg.wait_for_function("m => state.settings.model === m", arg=LLAMA)
    ollama.names.remove(LLAMA)
    ollama.script.fail = ModelMissingError(f'"{LLAMA}" isn\'t installed. Download it under Models.')
    pg.fill("#input", "hello there")
    pg.press("#input", "Enter")
    way = pg.locator(".ending .note-act:has-text('Download it')")
    expect(way).to_be_visible(timeout=15000)
    expect(pg.locator("#input")).to_be_enabled()
    pg.wait_for_timeout(300)
    pg.evaluate("state.busy = true; setTimeout(() => { state.busy = false; }, 400)")
    way.click()
    expect(pg.locator("#mbList .mb-direct code")).to_be_visible()


def test_a_model_typed_as_a_command_is_looked_up_in_the_menu(gw, pg, ollama) -> None:
    # "/model" had a list of its own, answered with tags ("model → hf.co/unsloth/…") and left the
    # model it chose to be loaded by the first message.
    ollama.names = [QWEN, LLAMA, "llama3.2:1b", GEMMA]
    pg.reload()
    box, menu = pg.locator("#input"), pg.locator("#modelMenu")
    box.fill("/model gemma")
    box.press("Enter")
    expect(pg.locator("#msName")).to_have_text("Gemma 3 4B")
    expect(menu).to_be_hidden()
    deadline = time.monotonic() + 5
    while GEMMA not in ollama.inside:  # like a click: it doesn't wait for the first message
        assert time.monotonic() < deadline
        pg.wait_for_timeout(50)

    box.fill("/model llama")
    box.press("Enter")
    expect(pg.locator("#mmSearch")).to_have_value("llama")
    expect(pg.locator(".mm-item")).to_have_count(2)
    pg.locator("#mmSearch").press("Enter")
    expect(pg.locator("#msName")).to_contain_text("Llama 3.2")
    until(
        pg, "!mm.switching"
    )  # the name is there from the first moment, the gateway's word follows
    assert gw._model_spec in (LLAMA, "llama3.2:1b")
    expect(pg.locator(".j-thread")).not_to_contain_text("model →")


def test_the_open_menu_stays_where_it_was_scrolled_to(gw, pg, ollama) -> None:
    """The list is asked for again whenever the menu opens, and its answer threw whoever had scrolled
    by touch or with the scrollbar back to the top."""
    ollama.names += [f"family{i}:1b" for i in range(40)]
    pg.evaluate("loadModelCatalog()")
    pg.click("#modelSwitch")
    expect(pg.locator("#mmList .mm-item")).to_have_count(43)
    pg.mouse.move(5, 5)
    pg.evaluate("$('#mmList').scrollTop=600")
    ollama.names.append("family40:1b")
    # More than once: the first answer can be to a question from just before that.
    drawn = """async () => { await loadModelCatalog();
        return document.querySelectorAll('#mmList .mm-item').length === 44; }"""
    pg.wait_for_function(drawn)
    assert pg.evaluate("$('#mmList').scrollTop") == 600


def test_a_model_that_cant_run_here_says_so_in_the_menu(gw, pg) -> None:
    """The Installed tab said "Can't run" and the menu "Runs well". Choosing it there was refused
    after the menu had closed, and the header showed its name for a moment."""
    why = 'Ollama can\'t run this model yet: it is built in a new way ("dory9").'
    asked = []
    pg.on("request", lambda r: asked.append(r.url) if r.url.endswith("/api/model") else None)

    def cant(route):
        answer = route.fetch()
        catalog = answer.json()
        for m in catalog["groups"][0]["models"]:
            if m["spec"] == GEMMA:
                m["unsupported"] = why
        route.fulfill(response=answer, json=catalog)

    pg.route("**/api/models/catalog", cant)
    pg.click("#modelSwitch")
    row = pg.locator(f'#mmList [data-m="{GEMMA}"]')
    expect(row.locator(".mm-facts")).to_contain_text("Can\u2019t run")
    assert "Runs" not in row.inner_text()

    row.click()

    expect(row.locator(".mm-facts")).to_have_text(why)
    expect(pg.locator("#msName")).to_have_text("Qwen3 0.6B")
    assert asked == []
    # The row was drawn anew under the mouse, and the keyboard is still in the menu.
    expect(pg.locator("#mmSearch")).to_be_focused()
    pg.keyboard.press("Escape")
    expect(pg.locator("#modelMenu")).to_be_hidden()

    # Nor is it offered where there is no room for the reason.
    pg.keyboard.press("Control+k")
    pg.keyboard.type("Gemma 3 4B")
    expect(pg.locator("#paletteList .pal-item:has-text('Use Gemma')")).to_have_count(0)
    pg.keyboard.press("Escape")
    pg.evaluate("openSettings('models')")
    expect(pg.locator("#setModel option")).to_have_text(["Qwen3 0.6B", "Llama 3.2 3B"])
    # Also before the list has come: Ctrl+K is quicker than Ollama.
    offered = """() => { mm.catalog = null; state.settings.models = ['qwen3:0.6b', 'llama3.2:3b'];
        return paletteActions().filter(a => a.group === 'Models').length; }"""
    assert pg.evaluate(offered) == 2


TOO_BIG = "This model ran out of memory. Lower the context length in Settings > Tuning, or use a smaller model."
DAMAGED = (
    "Ollama can't open this model, because its file isn't complete. Delete the model and "
    "download it again, or pick another file of it."
)


@pytest.mark.parametrize(
    ("error", "help_with_it"),
    [
        (ModelMemoryError(TOO_BIG), "Lower the context length"),
        (ModelLoadError(DAMAGED), "Download it again"),
        (ModelLoadError("Ollama can't run this model yet: it is too new."), ""),
        (ModelMissingError(f'"{QWEN}" isn\'t installed.'), "Download it"),
        (OllamaError("Ollama ran into a problem (nope)."), "Try again"),
    ],
)
def test_a_model_that_couldnt_be_loaded_comes_with_the_step_that_helps(
    gw, pg, ollama, monkeypatch, error, help_with_it
) -> None:
    """Beside every reason stood "Try again", also beside a file that can't be read. What does help
    was a sentence about another window."""

    def load(*_a, **_k):
        raise error

    monkeypatch.setattr(ollama, "load", load)
    # This Ollama goes on listing the model that isn't installed. On a busy machine a list that was
    # asked for after the load came before the click below, and took "isn't installed" away with it.
    monkeypatch.setattr(gw.model_memory, "are_here", lambda *_a: None)
    pg.evaluate("m => loadModel(m)", QWEN)
    notice = pg.locator("#appToast.show")
    said = str(error).replace(f'"{QWEN}"', "Qwen3 0.6B")  # by the name it has everywhere
    named = said.startswith("Qwen3 0.6B")  # "Qwen3 couldn't be loaded. Qwen3 isn't installed."
    whole = said if named else f"Qwen3 0.6B couldn\u2019t be loaded. {said}"
    expect(notice).to_have_text(re.compile("^" + re.escape(whole)))
    expect(notice.locator(".toast-act")).to_have_text([help_with_it] if help_with_it else [])

    pg.click("#modelSwitch")
    row = pg.locator("#mmList .mm-row", has=pg.locator(".mm-item.active"))
    expect(row.locator(".mem-detail")).to_have_text(said)
    button = row.locator("[data-mem]")
    if help_with_it:
        expect(button).to_have_text(help_with_it)
    else:
        expect(button).to_be_hidden()
    if help_with_it.startswith("Lower"):
        button.click()
        expect(pg.locator("#stPane-tuning")).to_be_visible()
        expect(pg.locator("#tn-num_ctx")).to_be_focused()


def test_a_load_that_fails_under_a_message_is_told_once(gw, pg, ollama, monkeypatch) -> None:
    """The chat gave the reason with its buttons, and a second later a notice with the same words and
    the same button came up over it."""
    go = threading.Event()

    def load(*_a, **_k):
        go.wait(10)
        raise ModelMemoryError("This model ran out of memory.")

    monkeypatch.setattr(ollama, "load", load)
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    until(pg, "(memRow(state.settings.model)||{}).state==='loading'")
    pg.evaluate("clearTimeout(mem.timer)")  # the next look comes after the end of the reply
    go.set()
    expect(pg.locator(".ending .note-text")).to_have_text("This model ran out of memory.")
    pg.evaluate("memPoll()")
    expect(pg.locator("#msState")).to_have_text("Couldn\u2019t load")
    expect(pg.locator("#appToast.show")).to_have_count(0)


def test_the_notice_about_a_failed_load_makes_way_for_the_next_message(
    pg, ollama, monkeypatch
) -> None:
    """It stayed for its eight seconds, over the question that was asked meanwhile, and said word for
    word what the line under that question said."""

    def load(*_a, **_k):
        raise ModelMemoryError("This model ran out of memory.")

    monkeypatch.setattr(ollama, "load", load)
    notice = pg.locator("#appToast.show")
    pg.evaluate("m => loadModel(m)", QWEN)
    expect(notice).to_contain_text("This model ran out of memory.")
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    expect(notice).to_have_count(0, timeout=1000)
    expect(pg.locator(".ending .note-text")).to_have_text("This model ran out of memory.")
    expect(notice).to_have_count(0)


def test_a_second_try_to_load_takes_back_what_was_said_of_the_first(
    gw, pg, ollama, monkeypatch
) -> None:
    # "Couldn't load" in the header and in a notice, over a message that said "Loading Qwen3".
    tries, ready = [], threading.Event()

    def load(model, *_a, **_k):
        tries.append(model)
        if len(tries) == 1:
            raise ModelMemoryError("This model ran out of memory.")
        ready.wait(10)
        ollama.inside[model] = {"name": model, "size": 1, "size_vram": 1}

    monkeypatch.setattr(ollama, "load", load)
    pg.evaluate("m => loadModel(m)", QWEN)
    expect(pg.locator("#appToast.show")).to_contain_text("couldn\u2019t be loaded")
    expect(pg.locator("#msState")).to_have_text("Couldn\u2019t load")
    pg.fill("#input", "hi")
    pg.press("#input", "Enter")
    expect(pg.locator(".thinking-label")).to_contain_text("Loading Qwen3")
    assert "Loading" in pg.inner_text("#msState")
    expect(pg.locator("#appToast.show")).to_have_count(0)  # by itself it would stay for 8 s
    ready.set()
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")


def test_a_model_that_doesnt_fit_beside_the_others_can_have_the_room(
    gw, pg, ollama, monkeypatch
) -> None:
    really = ollama.load

    def load(model, *_a, **_k):
        if ollama.inside:
            raise ModelMemoryError(
                "This model ran out of memory. Unload other models, lower the context length in "
                "Settings > Tuning, or use a smaller model."
            )
        really(model)

    monkeypatch.setattr(ollama, "load", load)
    really(GEMMA)
    pg.fill("#input", "hello there")
    pg.press("#input", "Enter")
    ways = pg.locator(".ending .note-act")
    expect(ways.first).to_have_text("Unload the others", timeout=15000)
    expect(pg.locator(".ending .note-text")).to_have_text("This model ran out of memory.")

    ways.first.click()

    pg.wait_for_selector(".msg-row.assistant:has-text('Hello from the fake model')")
    expect(pg.locator(".msg-row.user")).to_have_count(1)
    assert list(ollama.inside) == [QWEN]


def test_a_damaged_model_is_downloaded_again_in_one_go(gw, pg, ollama, monkeypatch) -> None:
    """Ollama leaves a file alone that is there, also a damaged one, so it has to go first."""
    pulled = []
    monkeypatch.setattr(
        gw.pulls, "start", lambda model, *_a, **_k: pulled.append((model, list(ollama.names)))
    )
    monkeypatch.setattr(
        ollama, "load", lambda *_a, **_k: (_ for _ in ()).throw(ModelLoadError(DAMAGED))
    )
    pg.fill("#input", "hello there")
    pg.press("#input", "Enter")
    ways = pg.locator(".ending .note-act")
    expect(ways).to_have_text(["Download it again", "Try another model"], timeout=15000)
    expect(pg.locator(".ending .note-text")).to_have_text(DAMAGED.split(" Delete")[0])

    ways.first.click()
    pg.get_by_role("button", name="Download again", exact=True).click()

    deadline = time.monotonic() + 5
    while not pulled and time.monotonic() < deadline:
        pg.wait_for_timeout(50)
    assert pulled == [(QWEN, [LLAMA, GEMMA])]


def test_a_model_that_runs_on_ollamas_servers_is_not_on_this_computer(gw, pg, ollama) -> None:
    """Ollama lists its cloud models with the downloaded ones, so the menu did too, and its button
    said that it "isn't in memory yet"."""
    ollama.names.append("gpt-oss:120b-cloud")
    ollama.cloud.add("gpt-oss:120b-cloud")
    pg.evaluate("loadModelCatalog()")
    pg.click("#modelSwitch")
    expect(pg.locator("#mmList .mm-group")).to_have_text(["On this computer", "Ollama cloud"])
    pg.click("#mmList .mm-item:has-text('GPT-OSS 120B')")
    expect(pg.locator("#msState")).to_have_text("Cloud")
    assert "Ollama\u2019s servers" in (pg.get_attribute("#modelSwitch", "title") or "")


@pytest.mark.parametrize("names", [[LLAMA, QWEN, GEMMA], [QWEN, "nomic-embed-text", GEMMA], [QWEN]])
def test_the_question_before_a_delete_names_the_model_that_answers_next(
    gw, pg, ollama, names: list[str]
) -> None:
    """ "Cagentic switches to another one on this computer": to which one, the page knew and didn't
    say. The sentence is the page's own, so this deletes the model and compares."""
    ollama.names = list(names)
    pg.evaluate("openModels('installed')")
    expect(pg.locator("#mbList [data-dots]")).to_have_count(len(names))
    pg.click(f'#mbList [data-dots="{QWEN}"]')
    pg.click("#ctxMenu [data-do=delete]")
    asked = pg.inner_text("#confirmMsg")
    pg.click("#confirmOk")
    until(pg, f"state.settings.model !== '{QWEN}'")
    now = pg.evaluate("state.settings.model && modelTitle(state.settings.model)")
    assert gw._model_spec == {3: names[0] if names[0] != QWEN else GEMMA, 1: ""}[len(names)]
    if now:
        assert f"goes on with {now}." in asked
    else:
        assert "only one here" in asked


def test_the_model_named_before_a_delete_is_the_one_that_answers(gw, pg, ollama) -> None:
    """The page had a rule of its own for that name, and the gateway another one."""
    ollama.load(GEMMA)  # in memory, so it goes on at once, where the list begins with Llama
    pg.evaluate("openModels('installed')")
    pg.click(f'#mbList [data-dots="{QWEN}"]')
    pg.click("#ctxMenu [data-do=delete]")
    expect(pg.locator("#confirmMsg")).to_contain_text("goes on with Gemma 3 4B.")
    ollama.unload(GEMMA)
    ollama.load(LLAMA)  # another window did that, while the question stood there
    pg.click("#confirmOk")
    until(pg, f"state.settings.model === '{GEMMA}'")
    assert gw._model_spec == GEMMA

    # What is deleted now is only what new chats would have begun with.
    pg.keyboard.press("Escape")
    gw._activate_model(LLAMA)  # an old chat is open
    pg.reload()
    pg.wait_for_selector("#modelSwitch:enabled")
    pg.evaluate("openModels('installed')")
    pg.click(f'#mbList [data-dots="{GEMMA}"]')
    pg.click("#ctxMenu [data-do=delete]")
    assert "selected" not in pg.inner_text("#confirmMsg")
    pg.click("#confirmOk")
    expect(pg.locator("#mbToast")).to_contain_text("New chats begin with Llama 3.2 3B now.")
    assert gw.default_model == LLAMA


def test_a_chat_with_a_model_that_is_gone_says_who_answers_instead(gw, pg, ollama) -> None:
    """It opened with whatever was selected, and nothing in it said that its own model was gone."""
    chats = {}
    for model in ("gone:7b", "openai:gpt-5.6", LLAMA):
        chat = {**sessions.make(model), "title": model}
        chat["messages"] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
        sessions.save(chat)
        chats[model] = chat["id"]
    note = pg.locator(".note-row")
    for model, says, ways in (
        ("gone:7b", "Gone 7B, which isn\u2019t on this computer any more", "Download it"),
        ("openai:gpt-5.6", "GPT-5.6, which needs a key from OpenAI", "Add the key"),
    ):
        pg.evaluate("id => loadChat(id)", chats[model])
        expect(note).to_have_count(1)
        expect(note).to_contain_text(f"This chat was with {says}. Qwen3 0.6B answers from here on.")
        expect(note.locator("button")).to_have_text([ways, "Another model"])
    pg.reload()  # it is the open chat, so it says so again
    expect(note).to_have_count(1)
    note.locator("button").first.click()
    expect(pg.locator("#setOpenaiKey")).to_be_focused()
    pg.keyboard.press("Escape")
    pg.evaluate("id => loadChat(id)", chats[LLAMA])
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    expect(note).to_have_count(0)


def test_the_note_about_a_stand_in_goes_with_the_next_choice(gw, pg, ollama) -> None:
    """The chat's own model was downloaded again and chosen, and above its answer it still said that
    it "isn't on this computer any more" and that another one answers from here on."""
    chat = {**sessions.make("gone:7b"), "title": "gone"}
    chat["messages"] = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    sessions.save(chat)
    pg.evaluate("id => loadChat(id)", chat["id"])
    note = pg.locator(".note-row")
    expect(note).to_contain_text("Qwen3 0.6B answers from here on.")
    pg.evaluate("chooseModel('nowhere:1b')")  # refused, so the other one still answers
    expect(note).to_have_count(1)
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{LLAMA}"]')
    expect(pg.locator("#msName")).to_have_text("Llama 3.2 3B")
    expect(note).to_have_count(0)


# -- when the app itself doesn't answer -------------------------------------------------------


def test_an_app_that_is_gone_says_nothing_about_the_model(gw, pg, ollama) -> None:
    """With the app gone the header went on saying "in memory and ready" with a green dot, and of a
    model that wasn't loaded "Ollama is off". Unload stayed at "Unloading" for ever."""
    ollama.load(QWEN)
    pg.reload()
    pg.click("#modelSwitch")
    button = pg.locator(f'#mmList [data-mem="{QWEN}"]')
    expect(button).to_have_text("Unload")
    pg.route("**/api/models/unload", lambda route: route.abort())
    button.click()
    # Not even asked, so it is still there and can be pressed again.
    expect(pg.locator("#appToast.show")).to_contain_text("isn\u2019t responding")
    expect(button).to_have_text("Unload")

    pg.route("**/api/**", lambda route: route.abort())
    pg.evaluate("memPoll()")
    # One request that got lost (a computer that just woke up) is no reason to say anything.
    assert pg.inner_text("#gatewayStatusText") == ""
    expect(pg.locator("#gatewayStatusText")).to_have_text("Cagentic isn\u2019t responding")
    assert pg.get_attribute("#modelSwitch", "title").startswith("Cagentic isn\u2019t responding")
    assert "ready" not in pg.get_attribute("#msDot", "class")
    expect(button).to_be_hidden()
    assert "Loaded" not in pg.inner_text("#mmList")
    assert "Ollama" not in pg.inner_text("#modelMenu")

    pg.unroute("**/api/**")
    pg.unroute("**/api/models/unload")
    # It notices by itself when the app is back.
    expect(pg.locator("#gatewayStatusText")).to_have_text("")
    expect(button).to_have_text("Unload")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")


def words_then(pg, monkeypatch, end) -> threading.Event:
    """The next reply writes a few words, waits for the event returned here, and ends in *end*()."""
    held = threading.Event()

    def stream(_self, *_a, **_k):
        yield "delta", "Once upon a time "
        held.wait(20)
        yield end()

    monkeypatch.setattr(OllamaClient, "chat_stream_assembled", stream)
    pg.fill("#input", "tell me a story")
    pg.press("#input", "Enter")
    pg.wait_for_selector(".msg-body:has-text('Once upon a time')")
    return held


def test_a_reply_that_breaks_off_shows_in_the_header_at_once(gw, pg, ollama, monkeypatch) -> None:
    """Ollama died in the middle of a reply, and the dot beside the model stayed green for up to
    20 seconds: the page waited for its regular look at the engine."""
    ollama.load(QWEN)
    pg.evaluate("memPoll()")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")

    def dies():
        ollama.up = False
        raise OllamaError(
            "The connection to Ollama was lost in the middle of the reply. "
            'Say "continue" to get the rest.',
            retry=False,
        )

    held = words_then(pg, monkeypatch, dies)
    pg.wait_for_timeout(1300)  # the look that was due after the wait for the first word
    held.set()

    expect(pg.locator(".ending .note-text")).to_contain_text("in the middle of the reply")
    expect(pg.locator("#msState")).to_have_text("Ollama is off", timeout=3000)


def test_the_header_knows_soon_that_ollama_is_back(gw, pg, ollama) -> None:
    """Somebody who reads "Ollama is off" starts it, and it went on saying so for 20 seconds."""
    ollama.up = False
    pg.evaluate("memPoll()")
    expect(pg.locator("#msState")).to_have_text("Ollama is off")
    ollama.up = True
    expect(pg.locator("#msState")).to_have_text("", timeout=6000)
    # A cloud model doesn't need Ollama, so nothing is asked every few seconds for it.
    pg.evaluate("mem.ollama='stopped'; mem.available=false; state.settings.model='openai:gpt-5'")
    assert pg.evaluate("memEvery()") == 20000


def test_a_model_that_ollama_was_not_there_for_is_not_called_broken(gw, pg, ollama) -> None:
    """The header said "Ollama is off", and after the next message "Couldn't load", in red beside
    the model's name, as if something were wrong with the model."""
    ollama.up = False
    pg.fill("#input", "hello")
    pg.press("#input", "Enter")
    expect(pg.locator(".ending .note-text")).to_contain_text("Ollama isn")
    expect(pg.locator("#msState")).to_have_text("Ollama is off")
    assert pg.evaluate(f"memRow('{QWEN}').state") == "error"
    ollama.up = True
    expect(pg.locator("#msState")).to_have_text("", timeout=6000)


def test_a_model_whose_time_is_up_is_gone_from_the_header_at_once(gw, pg, ollama) -> None:
    """It was "in memory and ready", with a green dot, for up to 20 seconds after it had gone."""
    ollama.load(QWEN)
    goes = datetime.now(timezone.utc) + timedelta(seconds=3)
    ollama.inside[QWEN]["expires_at"] = goes.isoformat()
    pg.evaluate("memPoll()")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    pg.wait_for_timeout(2000)
    ollama.unload(QWEN)
    expect(pg.locator("#msDot")).to_have_class("ms-dot idle", timeout=5000)


def test_an_answer_being_written_proves_that_its_model_is_there(
    gw, pg, ollama, monkeypatch
) -> None:
    """On a busy computer Ollama takes seconds to say what is loaded, and the gateway tells what it
    knew before. "Ollama is off" stood over an answer that was being written."""
    ollama.up = False
    pg.evaluate("memPoll()")
    expect(pg.locator("#msState")).to_have_text("Ollama is off")
    before = pg.evaluate("api('/api/models/loaded')")
    ollama.up = True
    pg.route("**/api/models/loaded", lambda route: route.fulfill(json=before))

    held = words_then(pg, monkeypatch, lambda: ("done", {"message": {"content": "."}}))

    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    pg.evaluate("memPoll()")  # the same old answer again
    pg.wait_for_timeout(300)
    expect(pg.locator("#msState")).to_have_text("")
    held.set()
    pg.unroute("**/api/models/loaded")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")


def test_an_ollama_that_stopped_answering_is_not_called_ready(gw, pg, ollama) -> None:
    """Frozen, it went on being "in memory and ready", for as long as the page was open."""
    ollama.load(QWEN)
    pg.evaluate("memPoll()")
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")
    last = pg.evaluate("api('/api/models/loaded')")
    pg.route("**/api/models/loaded", lambda route: route.fulfill(json={**last, "ollama": "slow"}))
    pg.evaluate("memPoll()")
    pg.wait_for_timeout(200)
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready")  # one slow answer says nothing
    pg.evaluate("mem.slowSince-=9000; memPoll()")
    expect(pg.locator("#msState")).to_have_text("Ollama isn\u2019t answering")
    pg.unroute("**/api/models/loaded")
    expect(pg.locator("#msState")).to_have_text("", timeout=6000)  # and notices when it is back


def test_an_answer_that_never_comes_does_not_stop_the_asking(gw, pg, ollama) -> None:
    """A connection that died without a word (a computer that slept) held the one question there
    is for ever, so nothing on the page noticed anything any more."""
    pg.evaluate("mem.patience=400")
    held = []
    pg.route(
        "**/api/models/loaded",
        lambda route: route.continue_() if held else held.append(route),
    )
    pg.evaluate("void memPoll()")
    pg.wait_for_timeout(200)
    ollama.load(QWEN)
    expect(pg.locator("#msDot")).to_have_class("ms-dot ready", timeout=4000)
    held[0].abort()


def test_a_page_from_before_a_restart_offers_to_load_itself_again(gw, pg) -> None:
    """Every start of the app hands out a new key. The page only said so to somebody who pressed
    something, and went on showing the model as it was hours ago."""
    pg.fill("#input", "half a question")
    pg.wait_for_timeout(500)  # typed text is kept once the typing pauses
    old, gw.token = gw.token, "another-key"
    pg.evaluate("memPoll()")
    expect(pg.locator("#gatewayStatusText")).to_have_text("Reload this page")
    assert "ready" not in pg.get_attribute("#msDot", "class")
    pg.get_by_role("button", name="Reload", exact=True).click()
    pg.wait_for_selector("#modelSwitch:enabled")
    expect(pg.locator("#gatewayStatusText")).to_have_text("")
    assert pg.input_value("#input") == "half a question"
    assert old != gw.token


# -- a picture for a model that can't see it ---------------------------------------------------

PHOTO = {
    "name": "evening.png",
    "mimeType": "image/png",
    "buffer": base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    ),
}


def offered(pg) -> list[str]:
    return pg.eval_on_selector_all("#mmList [data-m]", "rows => rows.map(r => r.dataset.m)")


def test_a_model_that_was_said_not_to_see_a_picture_isnt_offered_for_it(gw, pg) -> None:
    # Its row in the list didn't say either way; only the answer to the upload did.
    pg.set_input_files("#fileInput", files=[PHOTO])
    until(pg, "_attachments.length === 1 && !_attachments[0].pending")
    pg.evaluate("_attachments[0].unseenBy = state.settings.model; renderAttachments()")
    note = pg.locator("#attachNote")
    expect(note).to_contain_text("Qwen3 0.6B can’t see pictures.")
    note.get_by_role("button").click()
    expect(pg.locator("#mmOnly")).to_be_visible()
    assert sorted(offered(pg)) == sorted([LLAMA, GEMMA])


def test_get_one_that_can_see_pictures_leads_to_those_that_can(gw, pg, ollama) -> None:
    # It opened the recommendations, where nothing said which of them do.
    ollama.sees = set()
    pg.reload()
    pg.wait_for_selector("#modelSwitch:enabled")
    pg.set_input_files("#fileInput", files=[PHOTO])
    pg.locator("#attachNote").get_by_role("button").click()
    pg.click("#mmList [data-mm-first]")
    pg.wait_for_selector("#mbList .mb-row")
    rows = pg.locator("#mbList .mb-row").all_inner_texts()
    assert rows and all("Sees pictures" in row for row in rows)


def test_a_picture_for_a_model_that_cant_see_it_says_so_before_it_is_sent(gw, pg, ollama) -> None:
    # It went out, and the reply was about a picture the model had never seen.
    ollama.sees = {GEMMA}
    pg.reload()
    pg.wait_for_selector("#modelSwitch:enabled")
    pg.set_input_files("#fileInput", files=[PHOTO])
    note = pg.locator("#attachNote")
    expect(note).to_contain_text("Qwen3 0.6B can’t see pictures.")

    note.get_by_role("button").click()  # the menu, with those that can
    expect(pg.locator("#mmOnly")).to_be_visible()
    assert offered(pg) == [GEMMA]
    expect(pg.locator("#mmList .mm-facts")).to_contain_text("Sees pictures")
    pg.fill("#mmSearch", "llama")
    expect(pg.locator("#mmList")).to_contain_text("None of these can see pictures")
    pg.click("#mmList [data-mm-all]")
    assert offered(pg) == [LLAMA]
    pg.fill("#mmSearch", "gemma")
    pg.click(f'#mmList [data-m="{GEMMA}"]')

    expect(note).to_be_hidden()
    pg.click("#modelSwitch")  # opened by hand it has all of them
    assert sorted(offered(pg)) == sorted([QWEN, LLAMA, GEMMA])


def test_a_picture_that_wasnt_seen_is_asked_about_again_with_a_model_that_sees_it(
    gw, pg, ollama
) -> None:
    ollama.sees = {GEMMA}
    pg.set_input_files("#fileInput", files=[PHOTO])
    expect(pg.locator("#attachBar")).to_contain_text("evening.png")
    until(pg, "_attachments.every(a => !a.pending)")
    pg.fill("#input", "what is this?")
    pg.press("#input", "Enter")
    note = pg.locator(".note-row", has_text="only got the name of evening.png")
    expect(note).to_be_visible()
    until(pg, "!state.busy")

    note.get_by_role("button").click()
    expect(pg.locator("#mmOnly")).to_be_visible()
    pg.keyboard.press("Escape")  # not yet. The way out stays
    note.get_by_role("button").click()
    expect(pg.locator("#mmOnly")).to_be_visible()
    assert offered(pg) == [GEMMA]
    pg.click(f'#mmList [data-m="{GEMMA}"]')

    expect(pg.locator(".msg-row.assistant")).to_contain_text("Gemma 3 4B")
    until(pg, "!state.busy")
    expect(note).to_have_count(0)
    asked = [m for m in gw.session["messages"] if m["role"] == "user"]
    assert len(asked) == 1 and "what is this?" in asked[0]["content"]


# -- two answers that cross --------------------------------------------------------------------


def test_the_last_effort_pressed_is_the_one_that_stands(gw, pg) -> None:
    # High, then Low a moment later: the answer to the first came last, and the page said High from
    # then on while Low was what the next message got.
    slowly(pg, "**/api/effort", 0.5)
    pg.click("#modelSwitch")
    pg.click("#mmEffort [data-effort=high]")
    pg.click("#mmEffort [data-effort=low]")
    pg.wait_for_timeout(1000)

    chosen = pg.locator("#mmEffort [aria-checked=true]")
    assert gw.agent.state.effort == "low"
    assert pg.evaluate("state.settings.effort") == "low"
    expect(chosen).to_have_text("Low")
    pg.keyboard.press("Escape")
    slowly(pg, "**/api/models/catalog", 0.5)
    pg.click("#modelSwitch")
    expect(chosen).to_have_text("Low", timeout=200)  # drawn before the new list is there


def test_a_list_asked_for_before_a_choice_does_not_undo_it(gw, pg) -> None:
    # The menu asks for its list when it opens. Pressed before that came, High went back to Medium
    # on the screen, for as long as the menu stayed open.
    slowly(pg, "**/api/models/catalog", 0.7)
    pg.click("#modelSwitch")
    pg.click("#mmEffort [data-effort=high]")
    pg.wait_for_timeout(1200)

    assert gw.agent.state.effort == "high"
    expect(pg.locator("#mmEffort [aria-checked=true]")).to_have_text("High", timeout=100)

    # The same for the settings, asked for when Settings opens or a download ends.
    slowly(pg, "**/api/settings", 0.7)
    pg.evaluate("mbRefreshSettings()")
    pg.click("#mmEffort [data-effort=low]")
    pg.wait_for_timeout(1200)
    assert pg.evaluate("state.settings.effort") == "low"


def test_an_effort_that_was_refused_goes_back(gw, pg) -> None:
    pg.route("**/api/effort", lambda route: route.fulfill(status=500, json={"error": "Not now."}))
    pg.click("#modelSwitch")
    pg.click("#mmEffort [data-effort=high]")

    expect(pg.locator("#appToast.show")).to_contain_text("Not now.")
    expect(pg.locator("#mmEffort [aria-checked=true]")).to_have_text("Medium")


# -- notices ------------------------------------------------------------------------------------

LOADS = """([model, seconds]) => {
  const told = state => memApply({available: true, ollama: 'running',
    models: [{name: model.replace('ollama:', ''), state, size: 6e9, since: seconds}]});
  told('loading'); told('loaded');
}"""


def test_ready_is_said_after_a_long_wait_and_not_over_what_you_write(gw, pg) -> None:
    """ "Gemma 3 12B is ready" came up after every few seconds that a model needs once you write,
    and stood over the question while its answer was already coming."""
    notice = pg.locator("#appToast.show")
    pg.evaluate(LOADS, [QWEN, 4])
    assert notice.count() == 0
    pg.fill("#input", "hello there")
    pg.evaluate(LOADS, [QWEN, 90])
    assert notice.count() == 0

    pg.fill("#input", "")
    pg.evaluate(LOADS, [QWEN, 90])
    expect(notice).to_contain_text("is ready")


def test_the_header_does_not_ask_for_a_model_before_it_knows_of_one(gw, pg) -> None:
    """With a model chosen it said "Choose a model" for as long as the page took to start."""
    pg.add_init_script("""window._names = [];
      new MutationObserver(() => { const n = document.querySelector('#msName');
        if (n && _names[_names.length - 1] !== n.textContent) _names.push(n.textContent); })
        .observe(document, {childList: true, subtree: true, characterData: true});""")
    slowly(pg, "**/api/boot*", 0.6)
    pg.reload()
    expect(pg.locator("#msName")).to_contain_text("Qwen")
    assert "Choose a model" not in pg.evaluate("_names")


def test_a_model_is_loaded_under_each_of_its_names(gw, pg) -> None:
    """Ollama has "gemma4" and "gemma4:12b" in memory once, under one name. The other one "isn't in
    memory yet" and had a Load button, while it was writing the answer."""
    row = {"name": "twin:1b", "also": [QWEN.replace("ollama:", "")], "state": "loaded", "size": 6e9}
    # Answered to the page itself, which asks again whenever it likes, as it does when the menu opens.
    said = {**pg.evaluate("api('/api/models/loaded')"), "ollama": "running", "available": True}
    pg.route(
        "**/api/models/loaded", lambda r: r.fulfill(json={**said, "models": [row], "total": 6e9})
    )
    pg.click("#modelSwitch")
    ours = pg.locator(f'#mmList [data-mem="{QWEN}"]')
    expect(ours).to_have_text("Unload")
    look = "s => [modelState(s).kind, memOthers(s).length, memOthers('third:1b').length]"
    assert pg.evaluate(look, QWEN) == pg.evaluate(look, "twin:1b") == ["loaded", 0, 1]
    pg.route("**/api/models/unload", lambda route: None)  # no answer yet
    ours.click()
    expect(ours).to_have_text("Unloading")


def test_what_a_model_waits_for_has_a_name(gw, pg) -> None:
    """ "Waiting for another model to finish loading 30s": which one, and what for? It was the one
    that the question in the other chat needed. And under a model of 279 MB that waited like this
    stood "Large models can take a few minutes"."""
    ours, theirs = QWEN.replace("ollama:", ""), "gemma3:12b"
    rows = [
        {"name": theirs, "state": "loading", "since": 9, "waits_for": ""},
        {"name": ours, "state": "loading", "since": 3, "waits_for": "load"},
    ]
    said = {**pg.evaluate("api('/api/models/loaded')"), "ollama": "running", "available": True}
    pg.route("**/api/models/loaded", lambda r: r.fulfill(json={**said, "models": rows}))
    pg.click("#modelSwitch")
    expect(pg.locator("#mmList")).to_contain_text("Waiting for Gemma 3 12B to load")

    line = """([spec,why,size,seconds])=>{ const was={...wait};
      Object.assign(wait,{phase:'loading',spec,waitsFor:why,size}); const says=[waitLabel(),waitHint(seconds)];
      Object.assign(wait,was); return says; }"""
    one, by_one = "Waiting for Gemma 3 12B to load", "Models are loaded one after the other."
    assert pg.evaluate(line, [QWEN, "load", 279e6, 90]) == [one, by_one]
    large = "Large models can take a few minutes."
    assert pg.evaluate(line, [QWEN, "", 279e6, 90])[1] != large
    assert pg.evaluate(line, [QWEN, "", 36e9, 90])[1] == large
    assert pg.evaluate(line, [QWEN, "", 0, 90])[1] == large  # nobody has said how big it is

    # The other thing a load waits for is a reply. It is named where it can only be the one.
    busy = "chats=>{ state.chats=chats; return loadWaits('x:1b','reply'); }"
    france = {"id": "f", "title": "France's capital", "mark": "answering"}
    quiet = {"id": "q", "title": "Hello", "mark": "new"}
    assert pg.evaluate(busy, [france, quiet]).endswith("the reply in \u201cFrance's capital\u201d")
    assert pg.evaluate(busy, [france, {**france, "id": "g"}]) == "Waiting for an answer to finish"
    assert pg.evaluate(busy, [quiet]) == "Waiting for an answer to finish"


def test_a_model_that_leaves_after_the_reply_says_so(gw, pg) -> None:
    """Unload, pressed during a reply, said "Unloading\u2026" for the twenty seconds that the reply took,
    as if freeing the memory were that much work."""
    says = """([spec,why])=>{ memApply({available:true,ollama:'running',
        models:[{name:spec.replace('ollama:',''),state:'unloading',since:1,waits_for:why}]});
      return [describeModel(spec).text, memDetail(memRow(spec))]; }"""
    assert pg.evaluate(says, [QWEN, "reply"]) == ["Unloads after the reply"] * 2
    assert pg.evaluate(says, [QWEN, ""]) == ["Unloading\u2026"] * 2


COVERED = """() => {
  const over = document.querySelector('#appToast.show').getBoundingClientRect();
  const under = n => { const r = n.getBoundingClientRect();
    return r.width && r.left < over.right && r.right > over.left && r.top < over.bottom && r.bottom > over.top; };
  const dialog = document.querySelector('.modal:not(.hidden)');
  return [...(dialog || document).querySelectorAll('button, h2, input, .msg-row.user .bubble')]
    .filter(n => n.id !== 'appToast' && !n.closest('#appToast, .conversation-heading') && under(n))
    .map(n => n.id || n.textContent.trim());
}"""


@pytest.mark.parametrize("width", [1280, 760])
def test_a_notice_covers_neither_the_question_nor_a_button(gw, pg, width) -> None:
    # It stood under the top line, where the question is while it is being answered, and in a
    # dialog across the line below the title.
    pg.set_viewport_size({"width": width, "height": 600})
    pg.fill("#input", "a question that is long enough to reach across half of the window " * 3)
    pg.press("#input", "Enter")
    pg.wait_for_selector(".msg-row.assistant:has-text('Hello from the fake model')")
    until(pg, "!state.busy")
    for where in ("0", "openSettings()", "openModels('installed')"):
        pg.keyboard.press("Escape")
        pg.evaluate(f"() => {{ {where}; toast('Deleted Gemma 3 4B.'); }}")
        pg.wait_for_timeout(300)
        assert pg.evaluate(COVERED) == [], where
    # The number on the Installed tab comes with the list, after a notice that stands beside the tabs.
    pg.evaluate("() => { $('#mbInstalledCount').textContent = ''; toast('Deleted Gemma 3 4B.'); }")
    pg.wait_for_timeout(100)
    pg.evaluate("() => { $('#mbInstalledCount').textContent = '128'; }")
    pg.wait_for_timeout(100)
    assert pg.evaluate(COVERED) == []
    # What doesn't fit there stands below the line, inside the window.
    pg.evaluate(
        "() => toast('It needs 21 GB, and 9 GB are free. ' + 'Unload the others. '.repeat(9), true)"
    )
    box = pg.locator("#appToast.show").bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["y"] > 0


def test_the_smallest_window_at_a_high_zoom_still_shows_models(gw, pg) -> None:
    # What is pinned around the two lists took all of their room: the menu of models had none in it.
    pg.set_viewport_size({"width": 434, "height": 297})  # 760 x 520 at 175 %
    seen = """box => { const list = document.querySelector(box).getBoundingClientRect();
      return Math.min(list.bottom, innerHeight - 12) - list.top; }"""
    pg.click("#modelSwitch")
    assert pg.evaluate(seen, "#mmList") >= 100
    pg.click("#mmBrowse")
    pg.evaluate("mbSelectTab('installed')")
    pg.wait_for_selector("#mbList .mb-row")
    assert pg.evaluate(seen, "#mbList") >= 100


def test_a_notice_makes_way_for_a_window_that_opens_under_it(gw, pg) -> None:
    # It stood in the line of the chat, which is where the tabs of the Models window come: a click on
    # "Hugging Face" closed "Qwen3 14B didn't finish downloading" and opened nothing.
    pg.set_viewport_size({"width": 1280, "height": 820})
    words = "Qwen3 14B didn’t finish downloading, because Cagentic was closed."
    pg.evaluate("text => toast(text, true, {label: 'Try again', run() {}})", words)
    assert pg.evaluate(COVERED) == []
    pg.evaluate("openModels('installed')")
    pg.wait_for_timeout(300)
    assert pg.evaluate(COVERED) == []
    pg.evaluate("closeModels()")  # and back into the line of the chat
    pg.wait_for_timeout(300)
    box, line = (pg.locator(at).bounding_box() for at in ("#appToast.show", ".hud-header"))
    assert box["y"] < line["y"] + line["height"]


def test_a_shortcut_goes_by_shift_and_not_by_the_case_of_its_letter(gw, pg) -> None:
    # With Caps Lock on, Ctrl+Shift+M listened to the microphone and Ctrl+M opened nothing.
    pg.evaluate("() => { window.heard = 0; toggleMic = () => { heard++; }; }")
    menu = pg.locator("#modelMenu")
    pg.keyboard.press("Control+Shift+m")  # what Caps Lock makes of the M
    expect(menu).to_be_visible()
    pg.keyboard.press("Control+Shift+M")
    expect(menu).to_be_hidden()
    pg.keyboard.press("Control+M")
    pg.keyboard.press("Control+m")
    expect(menu).to_be_hidden()
    assert pg.evaluate("heard") == 2
