"""Load and unload buttons: putting a local model in memory, or freeing it, on request.

Dec 2026, Mete: "make it so you can load and unload models easily". The rules worth pinning are
the ones that would fail quietly: a load has to send the options the next message sends (or Ollama
reloads the model and the wait comes back), "Unload right away" must not undo a load made on
purpose, and Unload pressed while a model is still loading has to win.
"""

from __future__ import annotations

import socket
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests

from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.hang_up import Call
from cagentic.model_memory import ModelMemory
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError


class FakeOllama:
    def __init__(self) -> None:
        self.inside: dict[str, dict] = {}
        self.gate = threading.Event()
        self.gate.set()
        self.load_error: Exception | None = None
        self.up = True
        self.asked: list[str] = []
        self.unloads: list[str] = []

    def load(self, model: str, call: Call | None = None) -> None:
        self.asked.append(model)
        while not self.gate.wait(0.01):
            if call is not None and call.ended:
                raise OllamaError("hung up")
        if self.load_error:
            raise self.load_error
        self.inside[model] = {"name": model, "size": 100, "size_vram": 75}

    def unload(self, model: str) -> bool:
        self.unloads.append(model)
        self.inside.pop(model, None)
        return self.up

    def loaded_models(self, strict: bool = False) -> list[dict]:
        if not self.up:
            raise OllamaError("down")
        return list(self.inside.values())


def _states(memory: ModelMemory) -> dict[str, str]:
    return {m["name"]: m["state"] for m in memory.status()["models"]}


def _loading_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "cagentic-model-load"]


def _until(check) -> None:
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_load_is_reported_while_it_runs_and_when_it_is_in() -> None:
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("qwen3:8b")
    memory.load("qwen3:8b")  # a double click is one load
    assert _states(memory) == {"qwen3:8b": "loading"}
    fake.gate.set()
    _until(lambda: _states(memory) == {"qwen3:8b": "loaded"})
    row = memory.status()["models"][0]
    assert (row["size"], row["vram"], row["cpu_percent"]) == (100, 75, 25)
    memory.unload("qwen3:8b")
    assert _states(memory) == {}


def test_cancel_ends_a_load_at_once() -> None:
    # It used to be only noted: Ollama went on loading for minutes, and nothing else could load.
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("big")
    _until(lambda: fake.asked == ["big"])
    memory.unload("big")
    assert _states(memory) == {}
    _until(lambda: not _loading_threads())
    assert fake.inside == {} and _states(memory) == {}
    fake.gate.set()
    memory.load("big")  # and a second try is an ordinary load
    _until(lambda: _states(memory) == {"big": "loaded"})


def test_cancel_before_ollama_was_even_asked() -> None:
    # Making room in the other engine comes first and can take a while.
    fake, room = FakeOllama(), threading.Event()
    memory = ModelMemory(lambda: fake, make_room=lambda: room.wait(5) and None)
    memory.load("big")
    memory.unload("big")
    room.set()
    _until(lambda: not _loading_threads())
    assert fake.asked == [] and _states(memory) == {}


def test_cancel_that_comes_too_late_still_frees_the_model() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    load = fake.load

    def slow_answer(model: str, call: Call | None = None) -> None:
        load(model, call)
        memory.unload(model)  # it is in, but the answer hasn't reached us yet

    fake.load = slow_answer  # type: ignore[method-assign]
    memory.load("big")
    _until(lambda: fake.unloads == ["big"])
    assert _states(memory) == {}


def test_hanging_up_ends_a_request_on_both_sides() -> None:
    server = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{server.getsockname()[1]}/api/generate"
    call, ended = Call(), threading.Event()

    def ask() -> None:
        with pytest.raises(OllamaError):
            OllamaClient(url.removesuffix("/api/generate")).load("m", call)
        ended.set()

    threading.Thread(target=ask, daemon=True).start()
    conn, _ = server.accept()
    conn.settimeout(5)
    assert conn.recv(4096).startswith(b"POST /api/generate")
    call.hang_up()
    assert ended.wait(2), "the call went on waiting for an answer"
    while conn.recv(4096):  # b"" is how Ollama learns that nobody is waiting any more
        pass
    conn.close()
    with pytest.raises(requests.ConnectionError):
        call.post(url, json={}, timeout=5)  # ended before it began: nothing is sent
    server.settimeout(0.2)
    with pytest.raises(TimeoutError):
        server.accept()
    server.close()


def test_a_failed_load_says_why_and_can_be_retried() -> None:
    fake = FakeOllama()
    fake.load_error = OllamaUnreachableError("nothing is listening")
    memory = ModelMemory(lambda: fake)
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "error"})
    assert memory.status()["models"][0]["error"].startswith("Ollama isn't running")
    fake.load_error = None
    memory.load("m")
    _until(lambda: _states(memory) == {"m": "loaded"})


def test_latest_is_the_same_model() -> None:
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("qwen3")
    fake.inside["qwen3:latest"] = {"name": "qwen3:latest", "size": 1}
    assert len(memory.status()["models"]) == 1
    fake.gate.set()


def test_unload_all_and_ollama_being_down() -> None:
    fake = FakeOllama()
    memory = ModelMemory(lambda: fake)
    fake.inside = {n: {"name": n, "size": 1} for n in ("a", "b")}
    memory.unload_all()
    assert sorted(fake.unloads) == ["a", "b"]
    fake.up = False
    assert memory.status()["available"] is False
    with pytest.raises(OllamaError):
        memory.unload("a")


@pytest.mark.parametrize(
    ("ends", "expected"),
    [
        (datetime.now(timezone.utc) + timedelta(days=365 * 200), None),
        (datetime.now(timezone.utc) - timedelta(seconds=5), 0),
    ],
)
def test_how_long_a_model_stays(ends, expected) -> None:
    fake = FakeOllama()
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": ends.isoformat()}
    assert ModelMemory(lambda: fake).status()["models"][0]["expires_in"] == expected


def test_ollamas_nanosecond_times_are_read_on_every_python() -> None:
    fake = FakeOllama()
    ends = (datetime.now(timezone.utc) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
    fake.inside["m"] = {"name": "m", "size": 1, "expires_at": f"{ends}.1234567Z"}
    assert 1700 < ModelMemory(lambda: fake).status()["models"][0]["expires_in"] <= 1800


class _Answer:
    def __init__(self, status: int = 200, text: str = "{}") -> None:
        self.status_code, self.text = status, text


@pytest.mark.parametrize(("keep", "sent"), [("1h", "1h"), (0, "30m"), ("0", "30m"), (-1, -1)])
def test_a_load_sends_the_options_a_message_sends(monkeypatch, keep, sent) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: calls.append(kw["json"]) or _Answer())
    OllamaClient(num_ctx=4096, keep_alive=keep, load_options={"num_gpu": 20}).load("m")
    assert calls[0]["options"] == {"num_ctx": 4096, "num_gpu": 20}
    assert calls[0]["keep_alive"] == sent
    assert "prompt" not in calls[0]


def test_too_big_says_how_much_is_missing(monkeypatch) -> None:
    body = '{"error":"model requires more system memory (62.1 GiB) than is available (31.9 GiB)"}'
    monkeypatch.setattr(Call, "post", lambda _, url, **kw: _Answer(500, body))
    with pytest.raises(OllamaError, match="needs 62.1 GB and 31.9 GB is free"):
        OllamaClient().load("m")


def test_the_routes_need_the_token_and_refuse_cloud_models(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    fake = FakeOllama()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "qwen3:8b", tmp_path)
    gw = Gateway(agent, {"gateway": {"port": 19533}}, port=19533)
    monkeypatch.setattr(gw.model_memory, "_client", lambda: fake)
    for cloud in ("openai:gpt-4o", "gpt-oss:120b-cloud"):
        assert gw.load_model(cloud)[1] == 400
    assert gw.load_model("../x")[1] == 400
    assert gw.start()
    try:
        base = f"http://127.0.0.1:{gw.port}/api/models"
        assert requests.get(f"{base}/loaded", timeout=5).status_code in (401, 403)
        headers = {"X-Cagentic-Token": gw.token}
        r = requests.post(f"{base}/load", json={"model": "m"}, headers=headers, timeout=5)
        assert r.status_code == 200
        _until(lambda: _states(gw.model_memory) == {"m": "loaded"})
        r = requests.post(f"{base}/unload", json={"all": True}, headers=headers, timeout=5)
        assert r.json()["models"] == []
    finally:
        gw.stop()
