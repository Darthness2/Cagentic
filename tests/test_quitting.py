"""Quitting: what this run put in memory is freed, nothing typed is lost, and nothing holds it up.

Quitting freed the model that was chosen at that moment, asked of the engine the run had begun
with. So after a switch the earlier one stayed in memory for half an hour, and one that had only
been chosen was taken from under another program. It also did one thing after the other, so an
Ollama that didn't answer kept the downloads' clean-up waiting, and the window's process alive.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request

import pytest
from test_app_always_opens import free_port, the_app
from test_before_the_first_word import FakeOllama

from cagentic import cli, config, gateway, sessions
from cagentic.ollama_client import OllamaClient, ToolsUnsupportedError, models_asked_for


class RoomyOllama(FakeOllama):
    """One with memory for all of its models side by side."""

    @property
    def loaded(self) -> dict[str, int]:
        return self._loaded

    @loaded.setter
    def loaded(self, now: dict[str, int]) -> None:
        self._loaded = {**getattr(self, "_loaded", {}), **now}


@pytest.fixture
def ollamas(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "work"))
    for name in ("CAGENTIC_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("cagentic.ollama_client._LAST_ASKED", {})
    monkeypatch.setattr(gateway, "_warm_model_cache", lambda _cfg: None)
    (tmp_path / "work").mkdir()
    both = RoomyOllama(), RoomyOllama()
    yield both
    for fake in both:
        fake.close()


def settings(**values) -> None:
    config.save(
        {
            **config.defaults(),
            "browser": {"enabled": False},
            "gateway": {"port": free_port()},
            **values,
        }
    )


def send(app, message: str) -> None:
    """A message from the page, without waiting for the reply."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{app.gateway.port}/api/chat",
        data=json.dumps({"message": message}).encode(),
        headers={"X-Cagentic-Token": app.gateway.token},
    )

    def read() -> None:
        try:
            urllib.request.urlopen(request, timeout=20).read()
        except OSError:
            pass  # the app quit meanwhile

    threading.Thread(target=read, daemon=True).start()


def until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("it never happened")


def load(app, model: str, ollama: FakeOllama) -> None:
    app.ask("/api/models/load", {"model": model})
    until(lambda: model in ollama.loaded)


def test_quitting_frees_the_models_this_run_used_and_no_other(tmp_path, ollamas):
    here, there = ollamas
    settings(host=here.url, model="big")
    here.loaded = {"eyes": 32768}  # another program is working with this one
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
        load(app, "small", here)
        app.ask("/api/settings", {"ollama_host": there.url})
        load(app, "big", there)
        app.ask("/api/settings", {"ollama_host": here.url})
        app.ask("/api/settings", {"model": "eyes"})  # chosen, but nothing was asked of it
        assert app.gateway.model == "eyes"
    assert here.loaded == {"eyes": 32768}
    assert there.loaded == {}


def test_a_model_a_reply_asks_for_during_the_quit_is_freed_too(tmp_path, ollamas, monkeypatch):
    here, _ = ollamas
    settings(host=here.url, model="big")
    stop = gateway.Gateway.stop

    def slow_stop(self) -> None:
        until(lambda: "big" not in here.loaded)
        OllamaClient(here.url).load("small")  # what the next step of a reply would do
        stop(self)

    monkeypatch.setattr(gateway.Gateway, "stop", slow_stop)
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
    assert here.loaded == {} and models_asked_for() == []


def test_a_message_whose_model_is_still_loading_is_in_its_chat_after_a_quit(tmp_path, ollamas):
    here, _ = ollamas
    settings(host=here.url, model="big")
    here.can_load.clear()
    with the_app(tmp_path, "big") as app:
        send(app, "What did we decide about the lighthouse?")
        until(lambda: any(path in ("/api/generate", "/api/chat") for path, _ in here.asked))
        begun = time.monotonic()
    assert time.monotonic() - begun < 8
    until(lambda: here.hung_up)  # Ollama was told, so it doesn't go on loading for nobody
    [chat] = sessions.list_all()
    messages = sessions.load(chat["id"])["messages"]
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        "What did we decide about the lighthouse?"
    ]


def test_a_part_that_hangs_holds_up_neither_the_quit_nor_the_other_parts(
    tmp_path, ollamas, monkeypatch
):
    here, _ = ollamas
    settings(host=here.url, model="big")
    for_ever = threading.Event()
    monkeypatch.setattr(cli, "SHUTDOWN_PATIENCE", 1.0)
    monkeypatch.setattr(gateway.Gateway, "stop", lambda self: for_ever.wait(60))
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
        begun = time.monotonic()
    assert time.monotonic() - begun < 8
    assert here.loaded == {}, "freed, although the gateway never came to its end"
    for_ever.set()


def test_an_ollama_that_does_not_answer_costs_a_quit_a_few_seconds_at_most(
    tmp_path, ollamas, monkeypatch
):
    here, _ = ollamas
    settings(host=here.url, model="big")
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
        load(app, "small", here)
        # Frozen: it takes the connection and never says a word.
        monkeypatch.setattr(OllamaClient, "unload", lambda self, name, timeout=5: time.sleep(60))
        begun = time.monotonic()
    assert time.monotonic() - begun < 15


def test_one_question_in_the_terminal_frees_its_model_too(tmp_path, ollamas):
    here, _ = ollamas
    settings(host=here.url, model="big")
    options = cli.RuntimeOptions(mode="run", prompt="hi", model="big", cwd=tmp_path / "work")
    assert cli._run_runtime(options) == 0
    assert any(path == "/api/chat" for path, _ in here.asked)
    assert here.loaded == {}


def test_a_model_without_tools_is_noted_and_the_rest_of_the_settings_stay(
    tmp_path, ollamas, monkeypatch
):
    """`-m`, `--host` and a project's own model are for one run, and were saved with that note."""
    here, there = ollamas
    settings(host=there.url, model="big")
    chat = OllamaClient.chat_stream_assembled

    def refuses_tools(self, model, messages, tools=None, **kwargs):
        if tools:
            raise ToolsUnsupportedError(f"{model} does not support tools")
        return chat(self, model, messages, tools=tools, **kwargs)

    monkeypatch.setattr(OllamaClient, "chat_stream_assembled", refuses_tools)
    options = cli.RuntimeOptions(
        mode="run", prompt="hi", model="small", host=here.url, cwd=tmp_path / "work"
    )
    cli._run_runtime(options)
    saved = config.load()
    assert config.get_model_capability(saved, "small", "tools_supported", True) is False
    assert (saved["model"], saved["host"]) == ("big", there.url)
