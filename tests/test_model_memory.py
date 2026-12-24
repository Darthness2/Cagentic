"""Load and unload buttons: putting a local model in memory, or freeing it, on request.

Dec 2026, Mete: "make it so you can load and unload models easily". The rules worth pinning are
the ones that would fail quietly: a load has to send the options the next message sends (or Ollama
reloads the model and the wait comes back), "Unload right away" must not undo a load made on
purpose, and Unload pressed while a model is still loading has to win.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests

from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.model_memory import ModelMemory
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError


class FakeOllama:
    def __init__(self) -> None:
        self.inside: dict[str, dict] = {}
        self.gate = threading.Event()
        self.gate.set()
        self.load_error: Exception | None = None
        self.up = True
        self.unloads: list[str] = []

    def load(self, model: str) -> None:
        self.gate.wait(5)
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


def test_unload_pressed_during_a_load_wins() -> None:
    fake = FakeOllama()
    fake.gate.clear()
    memory = ModelMemory(lambda: fake)
    memory.load("big")
    memory.unload("big")
    assert _states(memory) == {"big": "unloading"}
    fake.gate.set()
    _until(lambda: fake.unloads == ["big"])
    assert _states(memory) == {}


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
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append(kw["json"]) or _Answer())
    OllamaClient(num_ctx=4096, keep_alive=keep, load_options={"num_gpu": 20}).load("m")
    assert calls[0]["options"] == {"num_ctx": 4096, "num_gpu": 20}
    assert calls[0]["keep_alive"] == sent
    assert "prompt" not in calls[0]


def test_too_big_says_how_much_is_missing(monkeypatch) -> None:
    body = '{"error":"model requires more system memory (62.1 GiB) than is available (31.9 GiB)"}'
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Answer(500, body))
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
