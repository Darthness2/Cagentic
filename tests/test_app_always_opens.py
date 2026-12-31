"""The app opens whatever is wrong with the model or its settings, and says it in one sentence.

A computer without a model, a cloud model without its key and a settings file with one wrong value
in it each kept the window on a start screen that could do nothing about them. Everything that can
is inside the app, so here the backend the window opens (`cli._run_runtime` in desktop mode) is
started in each of those states and asked for what the page asks.
"""

from __future__ import annotations

import contextlib
import errno
import http.server
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import requests

from cagentic import cli, command_utils, config, desktop, gateway, providers, sessions, tuning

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

    def off(*a, **k):
        raise requests.ConnectionError("nothing is listening")

    monkeypatch.setattr(requests.Session, "send", off)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr("cagentic.ollama_client._FACTS", {})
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
    config._problem = ""  # each start is a process of its own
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
        assert page["model"] == "" and "" not in page["models"], "no nameless entry to choose"
        status, answer = app.ask("/api/chat", {"message": "hello"})
        assert status == 409 and "model" in answer["error"]
        for command in ("/model", "/models", "/diag", "/status", "/context"):
            status, answer = app.ask("/api/cmd", {"cmd": command})
            assert status == 200 and answer, command


def test_the_page_does_not_wait_for_a_list_of_models(tmp_path, monkeypatch):
    # Asked five times, two seconds apart, before the page: every start with a model of
    # Magnitude's, which isn't running yet at that moment, stood on an empty screen for 8 s.
    monkeypatch.setattr(
        cli.OllamaClient, "list_models", lambda _self: pytest.fail("the page is there first")
    )
    write_config(model="qwen3:8b")
    with the_app(tmp_path, "qwen3:8b") as app:
        assert app.ask("/api/bootstrap")[1]["model"] == "qwen3:8b"


def test_the_app_works_in_the_chosen_folder_or_says_why_not(tmp_path, monkeypatch):
    monkeypatch.delenv("CAGENTIC_WORKSPACE_ROOTS")
    drive = tmp_path / "drive" / "Work"
    write_config(gateway={"port": free_port(), "workspace": str(drive)})
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/settings")[1]["workspace"] == str(tmp_path / "work")
        assert str(drive) in app.gateway.start_problem
    drive.mkdir(parents=True)
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/settings")[1]["workspace"] == str(drive)
        assert app.gateway.start_problem == ""


def test_the_app_asks_again_after_a_restart(tmp_path):
    # "Act without asking" that an older version saved, or the terminal, which keeps it.
    write_config(yolo=True)
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/settings")[1]["yolo"] is False
        assert app.ask("/api/settings", {"yolo": True})[1]["yolo"] is True
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/settings")[1]["yolo"] is False
        assert config.load()["yolo"] is True, "what the terminal does is the terminal's"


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


def test_a_cloud_model_without_its_key_opens_and_comes_back_with_it(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "check_cloud", lambda *_a: providers.Cloud())  # asks OpenAI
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


# ---------------------------------------------------------------- the settings file ---------


def the_file(content: bytes) -> Path:
    path = config.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\0" * 300,  # what a power cut leaves on Windows
        b'{"model": "qwen3:8b", "user_name": "S',
        b'{"model": "qwen3:8b",}',
        b"[]",
        b"\xff\xfe\x00\xd8{}",
        b"[" * 100_000,
    ],
    ids=["empty", "zeros", "half", "comma", "list", "no-text", "deep"],
)
def test_a_damaged_settings_file_is_kept_and_the_app_opens(tmp_path, monkeypatch, content):
    monkeypatch.setitem(config._DEFAULTS["gateway"], "port", free_port())
    monkeypatch.setitem(config._DEFAULTS["browser"], "enabled", False)
    folder = the_file(content).parent
    with the_app(tmp_path, "") as app:
        assert app.ask("/api/bootstrap")[0] == 200
        said = app.gateway.start_problem
        assert said.startswith("Your settings file ") and "char 0" not in said
    kept = list(folder.glob("config.damaged-*.json"))
    if content.strip(b"\0"):
        assert [k.read_bytes() for k in kept] == [content], "a key in it can still be copied out"
        assert str(kept[0]) in said
    else:
        assert not kept, "there is nothing in it"
    with the_app(tmp_path, "") as app:
        assert app.gateway.start_problem == "", "said once"


def test_a_settings_file_that_is_being_replaced_is_read_a_moment_later(monkeypatch):
    # Windows refuses to open a file while another program puts a new one in its place. That
    # moment made the settings the standard ones, and the next save made them so for good.
    class Windows:
        name = "nt"

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(config, "os", Windows())
    the_file(b'{"user_name": "Sam"}')
    looks = []
    really = Path.read_bytes

    def read_bytes(self):
        if self.name == "config.json":
            looks.append(1)
            if len(looks) < 3:
                raise PermissionError(13, "The process cannot access the file")
        return really(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert config.load()["user_name"] == "Sam"


@pytest.mark.parametrize(
    "key, value",
    [
        ("gateway", "yes"),
        ("gateway.port", "eighty"),
        ("ollama", "fast"),
        ("ollama.num_ctx", "big"),
        ("providers", ["openai"]),
        ("temperature", "warm"),
        ("effort", 3),
        ("model", ["qwen3:8b"]),
        ("tool_groups", "files"),
        ("permissions", "allow"),
        ("proactive", 60),
        ("hooks", ["x"]),
        ("mcp", True),
    ],
)
def test_a_wrong_value_opens_the_app_and_is_named(tmp_path, monkeypatch, key, value):
    monkeypatch.setitem(config._DEFAULTS["gateway"], "port", free_port())
    values: dict = {"browser": {"enabled": False}}
    config.set_value(values, key, value)
    the_file(json.dumps(values).encode())
    with the_app(tmp_path) as app:
        for path in ("/api/bootstrap", "/api/settings", "/api/context"):
            assert app.ask(path)[0] == 200
        assert key in app.gateway.start_problem
        assert app.ask("/api/settings", {"user_name": "Sam"})[0] == 200
    with the_app(tmp_path) as app:
        said = app.gateway.start_problem
        if isinstance(config._DEFAULTS.get(key), dict):
            assert key in said, "what was meant can't be guessed, so it stays there and is named"
        else:
            assert said == "", "the standard value is in its place"


def test_no_setting_and_no_kind_of_value_trips_the_check_itself():
    """`x in {"auto", "off"}` raises for a list, and that alone kept the app from opening."""
    checked = [*command_utils._BOOLEAN_SETTINGS, *command_utils._PORT_SETTINGS]
    checked += ["effort", "tool_groups", "host", "shell.windows_sandbox", "providers.openai"]
    checked += tuning.BY_KEY
    odd_numbers = (float("inf"), float("-inf"), float("nan"), 10**400)

    def names(values: dict, prefix: str = "") -> None:
        for name, value in values.items():
            checked.append(prefix + name)
            if isinstance(value, dict):
                names(value, prefix + name + ".")

    names(config.defaults())
    for key in checked:
        for value in ("text", 42, -1, True, None, [], [1, None], {}, {"a": 1}, "", *odd_numbers):
            cfg = config.defaults()
            config.set_value(cfg, key, value)
            command_utils.put_right(cfg)
            assert command_utils.put_right(cfg) == [], f"{key} = {value!r} is not put right"
            if key in tuning.BY_KEY:
                json.dumps(config.get_value(cfg, key), allow_nan=False)  # as it goes to Ollama


def test_what_was_meant_is_taken_for_what_was_written():
    # A number in quotes, and nothing at all, are how people write settings by hand.
    cfg = config.defaults()
    cfg.update(temperature="0.7", yolo="true", mcp=None, user_name="42")
    cfg["gateway"]["port"] = "8800"
    assert command_utils.put_right(cfg) == []
    assert (cfg["temperature"], cfg["yolo"], cfg["gateway"]["port"]) == (0.7, True, 8800)
    assert cfg["mcp"] == {"servers": {}} and cfg["user_name"] == "42", "a name may be a number"


def test_an_impossible_ollama_address_is_named_until_it_is_corrected(tmp_path):
    write_config(host="http://localhost:99999", model="qwen3:8b")
    with the_app(tmp_path, "qwen3:8b") as app:
        assert "http://localhost:99999" in app.gateway.start_problem
        shown = app.ask("/api/settings")[1]["providers"]["ollama"]["host"]
        assert shown == "http://localhost:99999", "Settings shows what there is to correct"
        app.ask("/api/settings", {"ollama_host": "http://localhost:11434"})
    with the_app(tmp_path, "qwen3:8b") as app:
        assert app.gateway.start_problem == ""


def test_ollama_can_be_started_from_the_page(tmp_path, monkeypatch):
    # The button was there before the route: "Start Ollama" answered "not found".
    write_config(model="qwen3:8b")
    with the_app(tmp_path) as app:
        status, answer = app.ask("/api/ollama/start", {})
        assert (status, answer) == (502, {"error": "Ollama isn't installed on this computer."})
        now = app.ask("/api/models/loaded")[1]
        assert (now["ollama"], now["problem"]) == ("stopped", answer["error"])

        monkeypatch.setattr(desktop, "wake_ollama", lambda client: "")
        assert app.ask("/api/ollama/start", {}) == (200, {"ok": True})


def test_ports_that_cannot_be_used_do_not_keep_the_app_from_opening(tmp_path, monkeypatch):
    """Windows keeps blocks of 100 ports for itself (Hyper-V, WSL), and says "access denied"
    about them. Only "in use" was tried again on the next port."""
    refused = []

    class Reserved(gateway._GatewayHTTPServer):
        def __init__(self, address, handler) -> None:
            if address[1]:
                refused.append(address[1])
                raise PermissionError(errno.EACCES, "access denied")
            super().__init__(address, handler)

    monkeypatch.setattr(gateway, "_GatewayHTTPServer", Reserved)
    write_config(gateway={"port": 8700})
    with the_app(tmp_path) as app:
        assert app.ask("/api/bootstrap")[0] == 200
        assert app.gateway.port not in refused
        assert app.gateway.url().endswith(f":{app.gateway.port}")
    assert refused == list(range(8700, 8721))


def test_a_port_another_program_listens_on_is_never_shared_with_it(tmp_path):
    """On Windows, SO_REUSEADDR lets two programs listen on the same port, and then the window can
    show the other one's page."""
    with http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as other:
        write_config(gateway={"port": other.server_port})
        with the_app(tmp_path) as app:
            assert app.gateway.port != other.server_port
            assert app.ask("/api/bootstrap")[0] == 200


def test_a_port_that_is_taken_and_must_be_used_is_said_in_words(tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        write_config(gateway={"port": port, "auto_port": False})
        result: dict = {}
        options = cli.RuntimeOptions(
            mode="desktop", cwd=tmp_path / "work", on_gateway=pytest.fail, result=result
        )
        assert cli._run_runtime(options) == 1
    assert result["error"].startswith(f"Another program on this computer uses port {port}")
    assert "Errno" not in result["error"]


def test_who_had_left_the_app_acting_without_asking_hears_once_that_it_asks(tmp_path):
    def told() -> list[str]:
        with the_app(tmp_path, "") as app:
            return [n["title"] for n in app.ask("/api/notices")[1]["items"]]

    assert told() == []
    write_config(yolo=True)
    assert told() == ["Cagentic asks before it acts"]
    with the_app(tmp_path, "") as app:
        (note,) = app.ask("/api/notices")[1]["items"]
        app.ask("/api/notices", {"id": note["id"], "action": "dismiss"})
    assert told() == []
