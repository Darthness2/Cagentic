"""A model that sees pictures runs without the part for that until a chat has one.

Muse Glimmer 1.5 30B is 10.7 GB and its picture part 3.9 GB more, which Ollama loads whatever is
asked. What matters here: only a request with a picture, or a chat that has one, gets the whole
model; nothing but `ollama_client` ever sees the second entry this needs in Ollama; and no file
stays on the disk for it once the model is deleted.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cagentic import hardware, model_hub, picture_part
from cagentic import ollama_client as oc
from cagentic.agent import Agent
from cagentic.engine import QueryEngine
from cagentic.ollama_client import OllamaClient, model_key

MODEL, EYES, SEES = "a" * 64, "b" * 64, "hf.co/someone/sees:Q4"
COPY = "cagentic-without-pictures:"


class _Ollama:
    """As 0.40.25 answers: what a model is made of decides what it can do, and a file is in memory
    once, with or without the other one."""

    def __init__(self) -> None:
        self.models: dict[str, dict] = {}
        self.inside: dict | None = None
        self.asked: list[tuple[str, dict]] = []
        self.refuses = False
        self.add(SEES, [MODEL, EYES], stop=["<|a|>", "b c"], temperature=0.7)
        self.add("plain:latest", ["c" * 64])

    def add(self, name: str, files: list[str], **settings) -> None:
        digest = f"{abs(hash((*files, str(settings)))):064x}"[::-1]
        self.models[name] = {"files": files, "digest": digest, "settings": settings}

    def size(self, name: str) -> int:
        return sum(4_000 if f == EYES else 10_000 for f in self.models[name]["files"])

    def can(self, name: str) -> list[str]:
        return ["completion", *(["vision"] if EYES in self.models[name]["files"] else [])]

    def row(self, name: str) -> dict:
        about = {"name": name, "digest": self.models[name]["digest"], "size": self.size(name)}
        return {**about, "capabilities": self.can(name), "details": {"context_length": 8192}}

    def show(self, name: str) -> dict:
        m = self.models[name]
        lines = []
        for key, value in m["settings"].items():
            for one in value if isinstance(value, list) else [value]:
                lines.append(f"{key}    {json.dumps(one)}")
        return {
            "modelfile": "\n".join(f"FROM /models/blobs/sha256-{f}" for f in m["files"]),
            "parameters": "\n".join(lines),
            "template": "{{ messages }}",
            "template_source": "gguf_chat_template",
            "capabilities": self.can(name),
            "model_info": {"general.architecture": "llama", "llama.context_length": 8192},
            **({"projector_info": {"x": 1}} if EYES in m["files"] else {}),
        }

    def answer(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        self.asked.append((path, body))
        name = str(body.get("model") or "")
        if path == "/api/tags":
            return 200, {"models": [self.row(n) for n in self.models]}
        if path == "/api/ps":
            return 200, {"models": [self.inside] if self.inside else []}
        if path == "/api/version":
            return 200, {"version": "0.40.25"}
        if path == "/api/create":
            if self.refuses:
                return 400, {"error": "no"}
            files = [d.removeprefix("sha256:") for d in body["files"].values()]
            self.add(name, files, **body.get("parameters", {}))
            return 200, {"status": "success"}
        if name not in self.models:
            return 404, {"error": f"model '{name}' not found"}
        if path == "/api/show":
            return 200, self.show(name)
        if method == "DELETE":
            del self.models[name]
            return 200, {}
        if body.get("keep_alive") == 0:
            self.inside = None
        else:
            self.inside = {**self.row(name), "size_vram": 0, "context_length": 8192}
        return 200, {"message": {"role": "assistant", "content": "ok"}, "done": True}

    def chats(self) -> list[str]:
        return [body["model"] for path, body in self.asked if path == "/api/chat"]


@pytest.fixture
def ollama(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("_MODELS", "_COPIES", "_cleaned"):
        monkeypatch.setattr(picture_part, name, {})
    for name in ("_WHOLE", "_WANTED"):
        monkeypatch.setattr(picture_part, name, set())
    fake = _Ollama()

    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, said = fake.answer(self.command, self.path, json.loads(raw) if raw else {})
            data = json.dumps(said).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = _serve

        def log_message(self, *_args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.host = f"http://127.0.0.1:{server.server_port}"
    yield fake
    server.shutdown()
    server.server_close()


def _client(ollama: _Ollama, on: bool = True) -> OllamaClient:
    return OllamaClient(ollama.host, num_ctx=8192, pictures_on_demand=on)


def _say(text: str = "Hi", **more) -> list[dict]:
    return [{"role": "user", "content": text, **more}]


def _until(what) -> None:
    end = time.monotonic() + 5
    while not what():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_off_asks_for_the_model_as_it_is(ollama) -> None:
    client = _client(ollama, on=False)
    client.list_models_detailed()
    client.chat(SEES, _say())
    assert ollama.chats() == [SEES] and not any(p == "/api/create" for p, _ in ollama.asked)


def test_only_a_picture_brings_in_the_part_for_it(ollama) -> None:
    client = _client(ollama)
    client.expect_pictures(SEES, False)
    client.chat(SEES, _say())
    client.chat(SEES, _say(images=["x"]))
    client.chat(SEES, _say("A name for this chat?"))  # the same chat's, so no load for it
    client.expect_pictures(SEES, False)
    assert client.loads_again(client.loaded_models()[0])
    client.load(SEES)
    client.chat("plain:latest", _say())
    first, *others = ollama.chats()
    assert first.startswith(COPY) and others == [SEES, SEES, "plain:latest"]
    made = ollama.models[first]
    assert made["files"] == [MODEL]
    assert made["settings"] == {"stop": ["<|a|>", "b c"], "temperature": 0.7}


def test_a_streamed_reply_goes_the_same_way(ollama) -> None:
    client = _client(ollama)
    list(client.chat_stream(SEES, _say()))
    list(client.chat_stream(SEES, _say(images=["x"])))
    first, second = ollama.chats()
    assert first.startswith(COPY) and second == SEES


def test_nobody_sees_the_second_entry(ollama) -> None:
    client = _client(ollama)
    client.chat(SEES, _say())
    listed = client.list_models_detailed()
    assert [m["name"] for m in listed] == [SEES, "plain:latest"]
    assert [picture_part.loads_size(m) for m in listed] == [10_000, 10_000]
    (inside,) = client.loaded_models()
    assert inside["name"] == SEES and inside["digest"] == ollama.models[SEES]["digest"]
    assert inside["without_pictures"] and not client.loads_again(inside)
    assert client.model_limits(SEES)["vision"]  # so a picture is still taken
    # Also in a run that has just begun and has listed nothing yet.
    picture_part.forget(ollama.host)
    oc._LISTED.pop(ollama.host)
    assert [m["name"] for m in _client(ollama).loaded_models()] == [SEES]
    off = _client(ollama, on=False)
    assert picture_part.loads_size(off.list_models_detailed()[0]) == 14_000
    assert off.loads_again(off.loaded_models()[0])


def test_a_list_has_each_model_ready(ollama) -> None:
    client = _client(ollama)
    client.list_models_detailed()
    _until(lambda: len(ollama.models) == 3)


def test_it_goes_with_its_model(ollama) -> None:
    client = _client(ollama)
    client.chat(SEES, _say())
    ollama.models["second:latest"] = ollama.models[SEES]  # `ollama cp`
    client.list_models_detailed()
    client.delete_model("second:latest")
    assert len(ollama.models) == 3
    client.list_models_detailed()
    client.delete_model(SEES)
    assert list(ollama.models) == ["plain:latest"]


@pytest.mark.parametrize("on", [True, False])
def test_it_goes_when_somebody_else_deleted_the_model(ollama, on) -> None:
    _client(ollama).chat(SEES, _say())
    del ollama.models[SEES]
    _client(ollama, on).list_models_detailed()
    _until(lambda: list(ollama.models) == ["plain:latest"])


def test_a_model_that_cannot_be_had_without_it_is_used_as_it_is(ollama) -> None:
    ollama.refuses = True
    client = _client(ollama)
    client.chat(SEES, _say())
    client.chat(SEES, _say())
    assert ollama.chats() == [SEES, SEES]
    assert sum(path == "/api/create" for path, _ in ollama.asked) == 1


def test_one_that_comes_out_different_is_not_used(ollama, monkeypatch) -> None:
    show = ollama.show

    def odd(name: str) -> dict:
        shown = show(name)
        return {**shown, "template": "other"} if name.startswith(COPY) else shown

    monkeypatch.setattr(ollama, "show", odd)
    _client(ollama).chat(SEES, _say())
    assert ollama.chats() == [SEES] and len(ollama.models) == 2


def test_a_copy_that_somebody_deleted_is_made_again(ollama) -> None:
    client = _client(ollama)
    client.chat(SEES, _say())
    del ollama.models[ollama.chats()[0]]
    with pytest.raises(oc.OllamaError):
        client.chat(SEES, _say())
    client.chat(SEES, _say())
    assert ollama.chats()[-1].startswith(COPY)


def test_a_chat_with_a_picture_is_known_before_its_model_is_loaded(ollama, tmp_path) -> None:
    engine: QueryEngine = Agent(_client(ollama), SEES, tmp_path).engine
    engine.messages.append({"role": "user", "content": "Hi"})
    assert not engine.has_pictures()
    engine.messages.append({"role": "user", "content": "Look", "images": ["x"]})
    assert engine.has_pictures()


def test_a_file_on_hugging_face_is_judged_by_what_will_be_loaded() -> None:
    gb = 1024**3
    card = hardware.Hardware(ram=64 * gb, vram=16 * gb, gpu="NVIDIA GeForce RTX 5080")
    files = [
        {"model": "m", "quant": "Q4", "label": "", "size": 27 * gb // 2, "pictures": 18 * gb // 5}
    ]
    info = {"repo": "someone/sees-30b", "quants": files}
    whole, without = (
        model_hub.fit_quants(info, card, on, architecture="muse-glimmer")["quants"][0]
        for on in (False, True)
    )
    assert (whole["fit"], without["fit"]) == ("slow", "good")
    assert without["size"] == 27 * gb // 2  # what the download is


def test_a_copy_that_goes_while_it_is_made_can_be_made_again(ollama, monkeypatch) -> None:
    """It was deleted between being made and being looked at, and the model never got one again."""
    client = _client(ollama)
    show = ollama.show
    made, go_on = threading.Event(), threading.Event()

    def slow(name: str) -> dict:
        if picture_part.is_copy(name):
            made.set()
            go_on.wait(5)
        return show(name)

    monkeypatch.setattr(ollama, "show", slow)
    client.list_models_detailed()  # has one made beside
    assert made.wait(5)
    dropping = threading.Thread(target=picture_part.drop, args=(client, SEES))
    dropping.start()
    dropping.join(0.1)
    go_on.set()
    dropping.join(5)
    assert not any(picture_part.is_copy(n) for n in ollama.models)

    def gone(name: str) -> dict:
        if picture_part.is_copy(name):
            del ollama.models[name]
            return {}
        return show(name)

    monkeypatch.setattr(ollama, "show", gone)
    assert picture_part.copy_of(client, SEES) == ""
    monkeypatch.setattr(ollama, "show", show)
    assert picture_part.copy_of(client, SEES) in ollama.models


def test_a_model_that_magnitude_runs_has_no_copy(ollama, monkeypatch) -> None:
    """Magnitude lists a file once. With a copy there it went by the copy's name, couldn't be found
    for "Run with Magnitude", and a model that had moved no longer saw pictures (tried, Jan 2027)."""
    elsewhere: set[str] = set()
    monkeypatch.setattr(picture_part, "run_elsewhere", lambda: elsewhere)
    client = _client(ollama)
    client.list_models_detailed()
    _until(lambda: any(picture_part.is_copy(n) for n in ollama.models))
    (copy,) = [n for n in ollama.models if picture_part.is_copy(n)]
    assert model_key(picture_part.model_of(copy)) == model_key(SEES)
    assert picture_part.model_of("other:7b") == "other:7b"
    elsewhere.add(model_key(SEES))
    picture_part.drop(client, SEES)
    picture_part.drop(client, SEES)  # there is none any more, and that is fine
    client.list_models_detailed()
    picture_part.prepare(client)
    assert picture_part.copy_of(client, SEES) == "" and copy not in ollama.models
    # One that another program of ours made meanwhile goes as well.
    ollama.add(copy, [MODEL])
    client.list_models_detailed()
    _until(lambda: copy not in ollama.models)
    # Back in Ollama, it gets one again.
    elsewhere.clear()
    client.list_models_detailed()
    _until(lambda: copy in ollama.models)
