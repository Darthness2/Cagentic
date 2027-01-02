"""Talking with Cagentic: when a turn is over, what the model is sent, and the download."""

from __future__ import annotations

import array
import ctypes
import hashlib
import io
import struct
import time
import zipfile

import pytest
import requests

from cagentic import fetch, voice, voice_files, voice_worker
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway

PORT = 19533
TENTH = bytes(4 * voice_worker.RATE // 10)  # a tenth of a second


def until(check, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.01)
    return False


# -- whose turn it is -------------------------------------------------------------------------


class Ears:
    """Says what it is told to have heard, one answer for each piece of sound."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.fresh: list[bool] = []

    def ask(self, asked, _samples):
        self.fresh.append(asked["afresh"])
        talking, said = self.answers.pop(0) if self.answers else (False, [])
        return {"talking": talking, "said": said}, b""


def turn(*answers, pieces: int = 30) -> tuple[str | None, float]:
    """What was said, and after how many seconds of silence it counted as said."""
    listener = voice.Listener(Ears(*answers))
    for _ in answers:
        out = listener.hear(TENTH)
    for n in range(pieces):
        if "said" in out:
            return out["said"], round(n * 0.1, 1)
        out = listener.hear(TENTH)
    return None, 0.0


def test_a_sentence_that_ended_is_answered_at_once_and_one_that_did_not_gets_time() -> None:
    done, soon = turn((True, []), (False, ["What is the weather like?"]))
    assert done == "What is the weather like?"
    _, later = turn((True, []), (False, ["what about tomorrow"]))
    _, latest = turn((True, []), (False, ["Remind me to buy milk and"]))
    assert soon < 0.3 < later < 1.1 < latest < 2


def test_a_pause_in_the_middle_makes_one_message() -> None:
    said, _ = turn(
        (False, ["Remind me to call"]), (False, []), (True, []), (False, ["my mother at five."])
    )
    assert said == "Remind me to call my mother at five."


@pytest.mark.parametrize("sound", ["Mm-hmm.", "Uh-huh.", "Hmm.", "Um,", "", "Ah."])
def test_a_sound_is_no_message_but_ends_the_waiting(sound) -> None:
    listener = voice.Listener(Ears((False, [sound])))
    assert listener.hear(TENTH) == {"talking": False, "sounds": True}
    assert all("said" not in listener.hear(TENTH) for _ in range(20))


@pytest.mark.parametrize("word", ["Yes.", "No.", "Stop.", "Oh no.", "Hm, why?", "Ha."])
def test_a_short_word_is_a_message(word) -> None:
    assert turn((False, [word]))[0] == word


def test_only_the_first_piece_begins_afresh() -> None:
    ears = Ears()
    listener = voice.Listener(ears)
    listener.hear(TENTH)
    listener.hear(TENTH)
    listener.forget()
    listener.hear(TENTH)
    assert ears.fresh == [True, False, True]


def test_what_goes_to_the_worker_comes_out_as_it_was() -> None:
    pipe = io.BytesIO()
    voice_worker.send(pipe, {"text": "grüß dich"}, TENTH)
    voice_worker.send(pipe, {"talking": False})
    pipe.seek(0)
    assert voice_worker.receive(pipe) == ({"text": "grüß dich"}, TENTH)
    assert voice_worker.receive(pipe) == ({"talking": False}, b"")
    with pytest.raises(EOFError):
        voice_worker.receive(pipe)


# -- one conversation at a time ---------------------------------------------------------------


class FakeWorker:
    running: list[FakeWorker] = []
    fails = False

    def __init__(self, job: str) -> None:
        if self.fails:
            raise voice.VoiceError("no")
        self.job = job
        self.asked: list[dict] = []
        self.running.append(self)

    def ask(self, asked, samples=b""):
        self.asked.append(asked)
        if self.job == "ears":
            return {"talking": False, "said": ["Hello there."] if any(samples) else []}, b""
        return {"rate": 44100}, struct.pack("<2f", 0.5, -0.5)

    def close(self) -> None:
        if self in self.running:
            self.running.remove(self)


@pytest.fixture
def workers(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(voice, "Worker", FakeWorker)
    monkeypatch.setattr(voice_files, "installed", lambda: True)
    monkeypatch.setattr(FakeWorker, "running", [])
    return FakeWorker


def test_the_models_are_in_memory_only_while_somebody_talks(workers) -> None:
    talk = voice.Voice()
    talk.start("one")
    assert sorted(w.job for w in workers.running) == ["ears", "mouth"]
    talk.stop("another")  # a window that closes ends only its own
    assert talk.status()["on"]
    talk.stop("one")
    assert not workers.running
    assert talk.hear("one", TENTH) == {"over": True}


def test_dictation_loads_no_voice(workers) -> None:
    talk = voice.Voice()
    talk.start("one", speaks=False)
    assert [w.job for w in workers.running] == ["ears"]
    with pytest.raises(voice.VoiceError):
        talk.say("Hi.")
    talk.close()


def test_a_second_window_takes_over(workers) -> None:
    talk = voice.Voice()
    talk.start("one")
    talk.start("two")
    assert len(workers.running) == 2
    assert talk.hear("one", TENTH) == {"over": True}
    assert talk.hear("two", TENTH)["talking"] is False
    talk.close()
    assert not workers.running
    with pytest.raises(voice.VoiceError, match="closing"):
        talk.start("three")


def test_a_page_that_is_gone_frees_the_memory(workers, monkeypatch) -> None:
    monkeypatch.setattr(voice, "ABANDONED", -1.0)
    talk = voice.Voice()
    talk.start("one")
    assert until(lambda: not workers.running)


def test_one_that_does_not_start_leaves_nothing_running(workers, monkeypatch) -> None:
    monkeypatch.setattr(workers, "fails", True)
    talk = voice.Voice()
    with pytest.raises(voice.VoiceError, match="download it again"):
        talk.start("one")
    assert not talk.status()["on"]


def test_what_is_read_out_keeps_to_what_there_is(workers) -> None:
    talk = voice.Voice()
    talk.start("one")
    assert talk.say("Hallo.", "Felix", 9.0, "de")[0] == 44100
    talk.say("你好", "nobody", 1.0, "zh")
    mouth = next(w for w in workers.running if w.job == "mouth")
    first, second = mouth.asked
    assert (first["voice"], first["speed"], first["lang"]) == (5, 2.0, "de")
    assert (second["voice"], second["lang"]) == (0, "en")
    talk.close()


def test_a_real_worker_without_its_files_says_so(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    voice_files.folder().mkdir(parents=True)
    with pytest.raises(voice.VoiceError, match="has stopped"):
        voice.Worker("ears")


# -- the download -----------------------------------------------------------------------------


def _wheel() -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        for name in voice_files.library_names():
            z.writestr(f"sherpa_onnx/lib/{name}", f"this is {name}")
        z.writestr("sherpa_onnx/lib/other.h", "not needed")
    return packed.getvalue()


class Shop:
    """The servers, as `requests` sees them. `breaks` cuts the next answers off half way."""

    def __init__(self) -> None:
        self.files = {"https://x/library.whl": _wheel(), "https://x/ears.onnx": b"ears" * 5000}
        self.breaks = 0
        self.waits = 0.0
        self.ranges: list[str] = []

    def get(self, _session, url, headers=None, **_kw):
        whole = self.files[url]
        start = 0
        if asked := (headers or {}).get("Range"):
            self.ranges.append(asked)
            start = int(asked.removeprefix("bytes=").removesuffix("-"))
        shop = self

        class Answer:
            status_code = 206 if start else 200
            raw = io.BytesIO(whole[start:])

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def iter_content(self, _size):
                data = whole[start:]
                if shop.breaks:
                    shop.breaks -= 1
                    yield data[: len(data) // 2]
                    raise requests.ConnectionError("gone")
                for at in range(0, len(data), 1000):
                    time.sleep(shop.waits)
                    yield data[at : at + 1000]

        return Answer()


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    there = Shop()
    wanted = [
        voice_files.Piece(u.rsplit("/", 1)[1], len(b), hashlib.sha256(b).hexdigest(), u)
        for u, b in there.files.items()
    ]
    monkeypatch.setattr(voice_files, "pieces", lambda: wanted)
    monkeypatch.setattr(fetch, "_PAUSES", (0.01,))
    monkeypatch.setattr(requests.Session, "get", lambda s, url, **kw: there.get(s, url, **kw))
    return there


def _fetched(installer) -> dict:
    installer.start()
    assert until(lambda: not installer.running())
    return installer.status()


def _nothing_left() -> bool:
    return not voice_files.folder().exists() and not voice_files._waiting_room().exists()


def test_a_download_goes_on_where_the_connection_broke(shop) -> None:
    shop.breaks = 3
    status = _fetched(voice_files.Installer())
    assert status["installed"] and not status["problem"]
    assert len(shop.ranges) == 3
    there = sorted(p.name for p in voice_files.folder().iterdir())
    assert there == sorted(["complete", "ears.onnx", *voice_files.library_names()])
    assert not voice_files._waiting_room().exists()


def test_a_file_that_is_not_the_right_one_is_not_kept(shop) -> None:
    shop.files["https://x/ears.onnx"] = b"EARS" * 5000
    status = _fetched(voice_files.Installer())
    assert not status["installed"]
    assert "isn’t the file it should be" in status["problem"]
    assert _nothing_left()


def test_a_stopped_download_leaves_nothing_and_is_no_error(shop) -> None:
    shop.waits = 0.05
    installer = voice_files.Installer()
    installer.start()
    assert until(lambda: installer.status()["completed"] > 0)
    installer.cancel()
    assert until(lambda: not installer.running())
    assert installer.status()["problem"] == ""
    assert _nothing_left()


def test_what_a_crash_left_is_cleared_away_and_a_removal_is_whole(shop) -> None:
    voice_files._waiting_room().mkdir(parents=True)
    (voice_files._waiting_room() / "half").write_text("x")
    installer = voice_files.Installer()
    installer.clean_up()
    assert _nothing_left()
    assert _fetched(installer)["installed"]
    installer.remove()
    assert _nothing_left()
    assert not installer.status()["installed"]


def test_a_full_disk_is_told_before_the_download(shop, monkeypatch) -> None:
    monkeypatch.setattr(
        voice_files.shutil, "disk_usage", lambda _p: type("Use", (), {"free": 1000})()
    )
    assert "enough space" in _fetched(voice_files.Installer())["problem"]


def test_every_file_is_named_by_its_contents() -> None:
    for piece in voice_files._MODELS:
        assert len(piece.sha256) == 64 and piece.size > 0
        assert piece.url.startswith("https://") and "/main/" not in piece.url
    for _path, size, sha in voice_files._LIBRARIES.values():
        assert len(sha) == 64 and size > 1_000_000


# -- over the gateway -------------------------------------------------------------------------


class Model:
    def __init__(self) -> None:
        self.asked: list[tuple[str, object]] = []

    def list_models(self):
        return [{"name": "test-model"}]

    def chat(self, model=None, messages=(), **_kw):
        return {"message": {"role": "assistant", "content": "A name"}, "content": "A name"}

    def chat_stream_assembled(self, model=None, messages=(), options=None, **_kw):
        self.asked.append((messages[-1]["content"], (options or {}).get("think")))
        said = {"role": "assistant", "content": "It is sunny."}
        yield "delta", "It is sunny."
        yield (
            "done",
            {"message": said, "eval_count": 1, "prompt_eval_count": 1, "total_duration_ns": 1},
        )


@pytest.fixture
def app(workers, tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    model = Model()
    gw = Gateway(
        Agent(model, "test-model", tmp_path, stream=True), {"gateway": {"port": PORT}}, port=PORT
    )
    gw.engine.learning = False
    assert gw.start()
    try:
        yield gw, model
    finally:
        gw.stop()


def _post(gw, path, **kw):
    return requests.post(
        f"http://127.0.0.1:{gw.port}{path}",
        headers={"X-Cagentic-Token": gw.token, **kw.pop("headers", {})},
        timeout=10,
        **kw,
    )


def test_sound_goes_in_and_words_come_out(app, workers) -> None:
    gw, _ = app
    assert _post(gw, "/api/voice/start", json={"page": "p"}).json()["on"]
    loud = struct.pack("<1600f", *[0.5] * 1600)
    heard = [_post(gw, "/api/voice/hear?page=p", data=d).json() for d in (loud, *[TENTH] * 4)]
    assert "Hello there." in [h.get("said") for h in heard]
    spoken = _post(gw, "/api/voice/say", json={"text": "Hi."})
    assert spoken.headers["X-Rate"] == "44100" and len(spoken.content) == 8
    assert _post(gw, "/api/voice/hear?page=p", data=b"abc").status_code == 409
    _post(gw, "/api/voice/stop", json={"page": "p"})
    assert not workers.running
    refused = _post(gw, "/api/voice/say", json={"text": "Hi."})
    assert refused.status_code == 409 and refused.json()["error"]


def test_nobody_listens_in_without_the_key(app) -> None:
    gw, _ = app
    for path in ("start", "hear?page=p", "say", "download"):
        answer = requests.post(f"http://127.0.0.1:{gw.port}/api/voice/{path}", data=b"", timeout=5)
        assert answer.status_code == 403


def test_a_spoken_message_is_answered_briefly_and_reads_like_a_typed_one(app) -> None:
    gw, model = app
    _post(gw, "/api/chat", json={"message": "What is the weather?", "spoken": True}).close()
    assert until(lambda: not gw.is_busy())
    asked, think = model.asked[0]
    assert asked.startswith("What is the weather?") and voice.SPOKEN in asked
    assert think is False
    page = requests.get(
        f"http://127.0.0.1:{gw.port}/api/bootstrap",
        headers={"X-Cagentic-Token": gw.token},
        timeout=5,
    ).text
    assert "What is the weather?" in page and "Said aloud" not in page
    _post(gw, "/api/chat", json={"message": "And tomorrow?"}).close()
    assert until(lambda: not gw.is_busy())
    asked, think = model.asked[1]
    assert "Said aloud" not in asked and think is None


def test_a_word_is_understood_with_the_moment_before_it():
    """Cut where it was noticed, a "Stop." now and then came back as nothing (seen on a Mac)."""
    parts: list = []

    class Library:
        def __getattr__(self, name):
            return lambda *args: None

        VoiceActivityDetectorEmpty = staticmethod(lambda vad: not parts)
        VoiceActivityDetectorFront = staticmethod(lambda vad: ctypes.pointer(parts[0]))
        VoiceActivityDetectorPop = staticmethod(lambda vad: parts.pop(0))

    def part(start: int, count: int):
        floats = (ctypes.c_float * count)(*range(start, start + count))
        return voice_worker._Segment(start=start, samples=floats, count=count)

    ears = object.__new__(voice_worker.Ears)
    ears._lib, ears._vad, ears._sound, ears._since = Library(), None, bytearray(), 0
    heard: list = []
    ears._words = lambda sound: heard.append(array.array("f", sound)) or ""
    second, before = voice_worker.RATE, int(voice_worker._BEFORE * voice_worker.RATE)

    def hear(at: int, **asked) -> None:
        ears.answer(asked, array.array("f", range(at, at + second)).tobytes())

    hear(0, afresh=True)
    parts += [part(second + 8000, 100), part(second + 8200, 100)]
    hear(second)
    assert list(heard[0]) == list(range(second + 8000 - before, second + 8100))
    assert list(heard[1]) == list(range(second + 8100, second + 8300)), "nothing is heard twice"
    for i in range(2, 40):
        hear(i * second)
    assert len(ears._sound) <= 25 * second * 4, "it doesn't keep the whole conversation"
    parts.append(part(39 * second, 100))
    hear(40 * second)
    assert heard[2][0] == 39 * second - before
    # A new conversation counts from nothing again.
    parts.append(part(10, 100))
    ears.answer({}, b"")
    parts.clear()
    hear(0, afresh=True)
    parts.append(part(10, 100))
    hear(second)
    assert heard[-1][0] == 0
