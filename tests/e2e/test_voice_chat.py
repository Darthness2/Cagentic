"""A conversation by voice on the page, with a microphone that the browser makes up and ears that
hear what the test says. The real ones need 830 MB; `tests/real/voice.py` has those."""

from __future__ import annotations

import array
import os
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import voice, voice_files  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

PORT = 18987
LONG = "This is the first sentence of it. " + "And here is one more that goes on for a while. " * 6


class Model:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def list_models(self):
        return [{"name": "test-model"}]

    def chat(self, model=None, messages=(), **_k):
        return {"message": {"role": "assistant", "content": "A name"}, "content": "A name"}

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        last = messages[-1]
        asked = str(last["content"]).split("\n\n[Said")[0]
        said, calls = f"You said {asked}", []
        if last["role"] == "tool":
            said = "All done now."
        elif "long" in asked:
            said = LONG
        elif "code" in asked:
            said = "Here it is:\n```py\nprint('hello')\n```\nThat prints a word."
        elif "write" in asked:
            call = {"name": "write_file", "arguments": {"path": "a.txt", "content": "hi\n"}}
            said, calls = "", [{"function": call}]
        elif "ask me" in asked:
            call = {
                "name": "ask_user_question",
                "arguments": {"question": "Which colour?", "options": ["Red", "Blue"]},
            }
            said, calls = "", [{"function": call}]
        if last["role"] == "user":
            self.asked.append(asked)
        for word in said.split(" "):
            yield "delta", word + " "
            time.sleep(0.005)
        message = {"role": "assistant", "content": said, **({"tool_calls": calls} if calls else {})}
        yield (
            "done",
            {"message": message, "eval_count": 1, "prompt_eval_count": 1, "total_duration_ns": 1},
        )


class Worker:
    heard: list[tuple[bool, list[str]]] = []
    spoken: list[str] = []
    seconds = 0.3

    def __init__(self, job: str) -> None:
        self.job = job

    def ask(self, asked, _samples=b""):
        if self.job == "mouth":
            self.spoken.append(asked["text"])
            return {"rate": 16000}, array.array("f", [0.1] * int(16000 * self.seconds)).tobytes()
        talking, said = self.heard.pop(0) if self.heard else (False, [])
        return {"talking": talking, "said": said}, b""

    def close(self) -> None:
        pass


def until(check, seconds: float = 8.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.03)
    return False


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr(voice, "Worker", Worker)
    monkeypatch.setattr(voice_files, "installed", lambda: True)
    for name, fresh in (("heard", []), ("spoken", []), ("seconds", 0.3)):
        monkeypatch.setattr(Worker, name, fresh)
    gw = Gateway(
        Agent(Model(), "test-model", tmp_path, stream=True), {"gateway": {"port": PORT}}, port=PORT
    )
    gw.engine.learning = False
    assert gw.start()
    yield gw
    gw.stop()


@pytest.fixture
def page(app):
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None,
            args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"],
        )
        pg = browser.new_page()
        pg.set_default_timeout(8000)
        errors: list[str] = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto(f"http://127.0.0.1:{app.port}/")
        pg.wait_for_selector("#input:enabled")
        yield pg
        browser.close()
    assert errors == []


def phase(pg) -> str:
    return pg.evaluate("vc.on ? document.querySelector('#voiceBar').dataset.phase : 'off'")


def begin(pg) -> None:
    pg.click("#voiceBtn")
    assert until(lambda: phase(pg) == "listening")


def speak(*words: str) -> None:
    Worker.heard.extend([(True, [])] * 4 + [(False, list(words))])


def model(gw) -> Model:
    return gw.engine.client


def test_a_conversation_without_touching_anything(app, page):
    begin(page)
    assert page.is_hidden("#cmdBox")
    speak("Hello there.")
    assert until(lambda: "You said Hello there." in Worker.spoken)
    assert until(lambda: phase(page) == "listening")
    speak("How are you?")
    assert until(lambda: "You said How are you?" in Worker.spoken)
    assert model(app).asked == ["Hello there.", "How are you?"]
    assert "Said aloud" not in page.inner_text("#chatLog, .j-thread")
    page.click("#voiceEnd")
    assert page.is_visible("#cmdBox") and not app.voice.status()["on"]


def test_it_stops_when_somebody_speaks_and_goes_on_after_a_cough(app, page):
    Worker.seconds = 1.5
    begin(page)
    speak("Tell me a long story.")
    assert until(lambda: phase(page) == "speaking" and page.evaluate("vc.playing.size"))
    Worker.heard.extend([(True, [])] * 8 + [(False, ["Hmm."])])
    assert until(lambda: page.evaluate("vc.held"))
    assert until(lambda: not page.evaluate("vc.held"))
    assert phase(page) == "speaking" and len(model(app).asked) == 1
    speak("No, something else.")
    assert until(lambda: model(app).asked[-1] == "No, something else.")
    answer = "You said No, something else."
    assert until(lambda: answer in Worker.spoken)
    assert Worker.spoken.index(answer) < 6  # the story was not read to its end first


def test_stop_only_stops(app, page):
    Worker.seconds = 1.5
    begin(page)
    speak("Tell me a long story.")
    assert until(lambda: page.evaluate("vc.playing.size"))
    speak("Stop.")
    assert until(lambda: phase(page) == "listening")
    assert len(model(app).asked) == 1
    page.keyboard.press("Escape")
    assert until(lambda: phase(page) == "off")


def test_its_own_voice_is_not_an_answer(app, page):
    Worker.seconds = 1.5
    begin(page)
    speak("Tell me a long story.")
    assert until(lambda: page.evaluate("vc.playing.size"))
    speak("the first sentence of it")
    time.sleep(1.5)
    assert len(model(app).asked) == 1 and phase(page) == "speaking"


def test_code_is_for_the_eyes(app, page):
    begin(page)
    speak("Show me the code.")
    assert until(lambda: "That prints a word." in Worker.spoken)
    assert Worker.spoken == ["Here it is:", "It’s on the screen.", "That prints a word."]


def test_a_yes_is_only_given_on_the_screen(app, page, tmp_path):
    begin(page)
    speak("Please write the file.")
    assert until(lambda: "I need your OK on the screen." in Worker.spoken)
    speak("Yes.")
    assert until(lambda: "I need your answer on the screen." in Worker.spoken)
    assert not (tmp_path / "a.txt").exists() and len(model(app).asked) == 1
    page.click(".perm-box button.yes")
    assert until(lambda: "All done now." in Worker.spoken)
    assert (tmp_path / "a.txt").exists()


def test_a_question_is_read_out_and_answered_aloud(app, page):
    begin(page)
    speak("Please ask me something.")
    assert until(lambda: "Which colour? Red. Blue." in Worker.spoken)
    speak("Blue.")
    assert until(lambda: "All done now." in Worker.spoken)
    assert page.inner_text(".ask-said") == "Blue."


def test_with_the_microphone_off_nothing_is_heard_and_the_voice_goes_on(app, page):
    begin(page)
    page.click("#voiceMute")
    assert phase(page) == "muted"
    assert page.evaluate("vc.sound.stream.getAudioTracks().every(t => !t.enabled)")
    page.click("#voiceMute")
    assert phase(page) == "listening"


def test_dictation_writes_into_the_box_and_sends_nothing(app, page):
    page.fill("#input", "Dear Ann,")
    page.click("#micBtn")
    assert until(lambda: page.evaluate("vc.dictating && !vc.starting"))
    speak("How are you?")
    assert until(lambda: page.input_value("#input") == "Dear Ann, How are you?")
    page.click("#micBtn")
    assert until(lambda: not app.voice.status()["on"])
    assert not model(app).asked


def test_the_first_time_it_says_what_it_needs(app, page, monkeypatch):
    there = {"installed": False, "downloading": False, "completed": 0}
    monkeypatch.setattr(voice_files, "installed", lambda: there["installed"])
    monkeypatch.setattr(
        app.voice.files,
        "status",
        lambda: {"supported": True, "total": 800_000_000, "waiting": False, "problem": "", **there},
    )
    monkeypatch.setattr(app.voice.files, "start", lambda: there.update(downloading=True))
    page.click("#voiceBtn")
    page.wait_for_selector("#voiceModal:not(.hidden)")
    page.click("#vmGo")
    there["completed"] = 400_000_000
    sync_api.expect(page.locator("#vmLine")).to_have_text("Downloading… 50%")
    there.update(installed=True, downloading=False)
    sync_api.expect(page.locator("#vmGo")).to_have_text("Start talking")
    page.click("#vmGo")
    assert until(lambda: phase(page) == "listening")


def test_settings_has_the_voices_and_takes_it_off_again(app, page, monkeypatch):
    gone = []
    monkeypatch.setattr(app.voice, "remove", lambda: gone.append(True))
    page.evaluate("openSettings('voice')")
    sync_api.expect(page.locator("#setChatVoice option")).to_have_count(10)
    page.select_option("#setChatVoice", "Felix")
    assert page.evaluate("prefs.chatVoice") == "Felix"
    page.click("#stVcPlay")
    assert until(lambda: any("Felix" in s for s in Worker.spoken))
    page.click("#stVcBtn")
    page.click("#confirmOk")
    assert until(lambda: gone)
