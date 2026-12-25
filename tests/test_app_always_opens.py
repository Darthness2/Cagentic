"""The app opens whatever is wrong with the model or its settings, and says it in one sentence.

A computer without a model, a cloud model without its key and a settings file with one wrong value
in it each kept the window on a start screen that could do nothing about them. Everything that can
is inside the app, so here the backend the window opens (`cli._run_runtime` in desktop mode) is
started in each of those states and asked for what the page asks.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cagentic import cli, config, desktop, sessions
from cagentic.ollama_client import OllamaClient, OllamaUnreachableError

GETS = (
    "/api/bootstrap",
    "/api/settings",
    "/api/tuning",
    "/api/context",
    "/api/devices",
    "/api/memory",
    "/api/export/everything",
    "/api/chats/export",
    "/api/projects",
    "/api/sessions",
    "/api/workspace/browse",
    "/api/models/catalog",
    "/api/models/recommended",
    "/api/models/installed",
    "/api/models/loaded",
    "/api/models/pulls",
    "/api/models/library",
)


@pytest.fixture(autouse=True)
def a_computer_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "work"))
    for name in ("CAGENTIC_MODEL", "OLLAMA_HOST", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def off(self, *a, **k):
        raise OllamaUnreachableError("nothing is listening")

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(OllamaClient, question, off)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr("cagentic.openai_client.OpenAIClient.list_models", lambda self: ["gpt-5.2"])
    return tmp_path


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def write_config(**values) -> None:
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {"browser": {"enabled": False}, "gateway": {"port": free_port()}, **values}
    path.write_text(json.dumps(values), encoding="utf-8")


class App:
    """The app behind its window: the gateway, and what the page would ask it."""

    def __init__(self, gateway, stop: threading.Event) -> None:
        self.gateway, self.stop = gateway, stop

    def ask(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "X-Cagentic-Token": self.gateway.token,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as answer:
                return answer.status, json.loads(answer.read() or b"{}")
        except urllib.error.HTTPError as refused:
            return refused.code, json.loads(refused.read() or b"{}")

    def says(self, path: str, body: dict) -> str:
        """The error a streamed answer ends with."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.gateway.port}{path}",
            data=json.dumps(body).encode(),
            headers={"X-Cagentic-Token": self.gateway.token},
        )
        with urllib.request.urlopen(request, timeout=20) as stream:
            events = [json.loads(x[6:]) for x in stream.read().decode().split("\n\n") if x]
        return next(e["data"]["text"] for e in events if e["kind"] == "error")


@contextlib.contextmanager
def the_app(tmp_path: Path, model: str | None = None):
    """The app as `desktop.py` starts it, ended again whatever a test does with it."""
    stop, there, result = threading.Event(), threading.Event(), {}
    got: dict = {}

    def on_gateway(gateway) -> None:
        got["gateway"] = gateway
        there.set()

    options = cli.RuntimeOptions(
        mode="desktop",
        model=model,
        cwd=tmp_path / "work",
        on_gateway=on_gateway,
        stop_event=stop,
        result=result,
    )

    def run() -> None:
        try:
            got["code"] = cli._run_runtime(options)
        finally:
            there.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert there.wait(20), "the app didn't open"
        assert "gateway" in got, f"the app didn't open: {got}, {result}"
        yield App(got["gateway"], stop)
    finally:
        stop.set()
        worker.join(20)
    assert not worker.is_alive(), "the app didn't end"


def test_the_app_runs_without_any_model(tmp_path):
    write_config()
    with the_app(tmp_path, "") as app:
        for path in GETS:
            status, answer = app.ask(path)
            assert status == 200, (path, answer)
        page = app.ask("/api/bootstrap")[1]
        assert page["model"] == "" and page["models"] == [], "no nameless entry to choose"
        status, answer = app.ask("/api/chat", {"message": "hello"})
        assert status == 409 and "model" in answer["error"]
        for command in ("/model", "/models", "/diag", "/status", "/context"):
            status, answer = app.ask("/api/cmd", {"cmd": command})
            assert status == 200 and answer, command


def test_the_page_does_not_wait_for_a_list_of_models(tmp_path, monkeypatch):
    # Asked five times, two seconds apart, before the page: every start with a model of
    # Magnitude's, which isn't running yet at that moment, stood on an empty screen for 8 s.
    monkeypatch.setattr(
        cli, "_list_models_with_retry", lambda client: pytest.fail("the page is there first")
    )
    write_config(model="qwen3:8b")
    with the_app(tmp_path, "qwen3:8b") as app:
        assert app.ask("/api/bootstrap")[1]["model"] == "qwen3:8b"


def test_what_runs_at_a_start_does_not_hold_the_page_back(tmp_path, monkeypatch):
    done = threading.Event()
    started = threading.Event()

    def slow(event, payload, cfg) -> None:
        started.set()
        done.wait(15)

    monkeypatch.setattr("cagentic.hooks.emit", slow)
    write_config()
    before = time.monotonic()
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/settings")[0] == 200
        assert time.monotonic() - before < 10
        assert started.is_set(), "but it does run"
        done.set()


def test_a_cloud_model_without_its_key_opens_and_comes_back_with_it(tmp_path):
    write_config(model="openai:gpt-5.2")
    with the_app(tmp_path, "openai:gpt-5.2") as app:
        assert app.ask("/api/bootstrap")[1]["model"] == "", "it can't answer"
        assert "OpenAI needs an API key" in app.gateway.start_problem
        assert config.load()["model"] == "openai:gpt-5.2", "the choice stands"

        status, answer = app.ask("/api/settings", {"openai_api_key": "sk-test-1234567890"})
        assert status == 200, answer
        assert app.ask("/api/bootstrap")[1]["model"] == "openai:gpt-5.2"


def saved_chat(model: str) -> str:
    record = sessions.make(model)
    record["messages"] = [
        {"role": "user", "content": "What is a monad?"},
        {"role": "assistant", "content": "A burrito."},
    ]
    sessions.save(record)
    return record["id"]


def test_old_chats_can_be_read_without_the_model_they_were_with(tmp_path):
    """A chat with a cloud model didn't open any more once its key was gone, and one that wasn't
    on screen answered "session is busy or unavailable"."""
    write_config()
    chats = [saved_chat(model) for model in ("", "openai:gpt-5.2", "anthropic:claude-opus-5")]
    with the_app(tmp_path, "") as app:
        for chat in chats:
            assert "No model" in app.says("/api/chat", {"id": chat, "message": "go on"})
        for chat in chats:
            opened = app.ask("/api/chats/load", {"id": chat})[1]["current"]
            assert [m["content"] for m in opened["messages"]] == ["What is a monad?", "A burrito."]
            assert "No model" in app.says("/api/chat/edit", {"index": 0, "message": "again"})
        assert "deleted" in app.says("/api/chat", {"id": "gone", "message": "go on"})
        for chat in chats:
            assert len(sessions.load(chat)["messages"]) == 2, "nothing was lost by trying"
