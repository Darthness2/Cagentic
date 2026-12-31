"""Quitting: what this run put in memory is freed, nothing typed is lost, and nothing holds it up.

Quitting freed the model that was chosen at that moment, asked of the engine the run had begun
with. So after a switch the earlier one stayed in memory for half an hour, and one that had only
been chosen was taken from under another program. It also did one thing after the other, so an
Ollama that didn't answer kept the downloads' clean-up waiting, and the window's process alive.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler

import pytest
import requests
from test_app_always_opens import free_port, the_app
from test_before_the_first_word import FakeOllama

from cagentic import cli, config, gateway, ollama_client, sessions, terminal_models
from cagentic.model_memory import seconds_left
from cagentic.ollama_client import (
    OllamaClient,
    ToolsUnsupportedError,
    models_asked_for,
    used_elsewhere,
)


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
    monkeypatch.setattr("cagentic.ollama_client._USES", {})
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


@pytest.mark.parametrize("who", ["loaded it", "used it since"])
def test_quitting_leaves_a_model_that_a_terminal_uses_as_well(tmp_path, ollamas, who):
    # Closing the app took it away from the terminal beside it, whose next message loaded all of
    # it again: minutes, for one that is bigger than the graphics card.
    here, _ = ollamas
    settings(host=here.url, model="big")

    def the_terminals() -> None:
        # Another process, so nothing of it is noted here.
        body = {"model": "big", "keep_alive": "20m", "options": {"num_ctx": 32768}}
        requests.post(f"{here.url}/api/generate", json=body, timeout=5).raise_for_status()

    if who == "loaded it":
        the_terminals()
    with the_app(tmp_path, "big") as app:
        send(app, "Hello")
        until(lambda: len(here.chats()) == 1 and not app.gateway.is_busy())
        if who == "used it since":
            the_terminals()
    assert here.loaded == {"big": 32768}
    assert here.loads == ["big"]


def test_closing_a_terminal_leaves_the_model_that_the_app_loaded(ollamas):
    # One message to the model that was in memory already, and /quit took it away from the app.
    here, _ = ollamas
    here.loaded = {"big": 32768}
    engines = terminal_models.Engines({"host": here.url})
    for model in ("big", "small", "big"):  # from the second message on, both are there
        engines.bring_in(model)
        engines._ollama().short_answer(model, "Name this")
    cli._free_used_models()
    assert here.loaded == {"big": 32768}


def test_a_model_is_ours_again_when_nobody_else_has_used_it_for_long(ollamas, monkeypatch):
    here, _ = ollamas
    here.loaded, here.frees_at = {"big": 32768}, {"big": datetime.now(timezone.utc)}
    client = OllamaClient(here.url, num_ctx=32768)
    client.loaded_models()
    client.short_answer("big", "Name this")
    client.let_go("big", 4)
    assert here.loaded == {"big": 32768}
    monkeypatch.setattr("cagentic.ollama_client._STILL_USED", 0.0)
    client.let_go("big", 4)
    assert here.loaded == {}


def test_a_look_that_was_slow_does_not_take_our_model_for_another_programs(ollamas):
    # Asked for before the load and answered after it, the list has the time that our load led to.
    client = OllamaClient("http://h:1")
    rows = [{"name": "big", "expires_at": (datetime.now(timezone.utc)).isoformat()}]
    with client._noted({"model": "big", "keep_alive": "30m"}) as answered:
        client._look_for_others(client.host, rows, {})
        answered()
    client._look_for_others(client.host, rows, {})
    assert not used_elsewhere(client.host, "big")
    known = {(client.host, "big"): ollama_client._USES[client.host, "big"]}
    client._look_for_others(client.host, rows, known)
    assert used_elsewhere(client.host, "big")


def in_minutes(minutes: float) -> datetime:
    return datetime.now(timezone.utc) + timedelta(minutes=minutes)


def stopped(client: OllamaClient, model: str, keep_alive: str, meanwhile=lambda: None) -> None:
    """A request for *model* that is hung up on before its answer."""
    with contextlib.suppress(requests.ConnectionError):
        with client._noted({"model": model, "keep_alive": keep_alive}):
            meanwhile()
            raise requests.ConnectionError("hung up")


def test_a_reply_stopped_after_another_request_was_answered_leaves_the_model_ours(ollamas):
    # The chat's name was answered while the reply waited, and a minute later came Stop. That is
    # when Ollama begins to count, but we went by the name's time, saw another one and left "the
    # other program's" model in memory on quitting, for the next half hour of quits as well.
    here, _ = ollamas
    here.loaded = {"big": 32768}
    client = OllamaClient(here.url, keep_alive="29m")  # as good as: answered a minute ago
    stopped(client, "big", "30m", lambda: client.short_answer("big", "Name this"))
    here.frees_at = {"big": in_minutes(30)}
    client.let_go("big", 4)
    assert here.loaded == {}


def test_a_look_before_ollama_has_noticed_the_stop_does_not_make_the_model_somebody_elses(ollamas):
    here, _ = ollamas
    here.loaded = {"big": 32768}
    client = OllamaClient(here.url, keep_alive="20m")
    client.short_answer("big", "Name this")
    stopped(client, "big", "30m")
    client.loaded_models()  # still the time from before
    here.frees_at = {"big": in_minutes(30)}
    client.let_go("big", 4)
    assert here.loaded == {}


@pytest.mark.parametrize("looked", (True, False))
def test_a_model_another_program_loads_after_we_called_our_load_off_is_not_ours(ollamas, looked):
    here, _ = ollamas
    client = OllamaClient(here.url, keep_alive="30m")
    client._apply_keep_alive({"model": "big"})
    stopped(client, "big", "30m")
    if looked:
        client.loaded_models()
    here.loaded, here.frees_at = {"big": 32768}, {"big": in_minutes(5)}
    assert (here.url, "big") in models_asked_for()
    client.let_go("big", 4)
    assert here.loaded == {"big": 32768}


def stays(ollama: FakeOllama, model: str) -> float:
    """How many minutes from now the model leaves memory."""
    return round((ollama.frees_at[model] - datetime.now(timezone.utc)).total_seconds() / 60)


def test_a_changed_stay_is_that_of_the_model_in_memory_too(tmp_path, ollamas):
    # "Keep the model loaded" was set to an hour, and the menu went on saying "unloads in 4 min",
    # and it did: the new time came with the next message only (Dec 2026).
    here, _ = ollamas
    settings(host=here.url, model="big", ollama={"keep_alive": "5m", "num_ctx": 16384})
    body = {"model": "small", "keep_alive": "20m"}  # another program works with this one
    requests.post(f"{here.url}/api/generate", json=body, timeout=5).raise_for_status()
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
        assert stays(here, "big") == 5
        for minutes in (60, 30):
            app.ask("/api/settings", {"tuning": {"keep_alive": f"{minutes}m"}})
            assert stays(here, "big") == minutes
        # A dial that needs the model loaded anew waits for the next message, as it did.
        app.ask("/api/settings", {"tuning": {"num_ctx": 8192, "num_batch": 256}})
        app.ask("/api/settings", {"tuning": {"keep_alive": -1}})
        assert stays(here, "big") > 1e6
        assert (here.url, "big") not in models_asked_for()
        app.ask("/api/settings", {"tuning_reset": True})
        assert stays(here, "big") == 30
        assert here.loads == ["small", "big"] and here.loaded["big"] == 16384
        assert stays(here, "small") == 20
        app.ask("/api/settings", {"tuning": {"keep_alive": 0}})
        until(lambda: here.loaded == {"small": 4096})
        app.ask("/api/settings", {"tuning": {"keep_alive": "5m"}})
    assert here.loads == ["small", "big"]  # what has gone isn't brought back by it


def test_a_stay_changed_during_a_reply_leaves_the_model_ours(ollamas):
    # Ollama goes by the last stay it was told, also when an earlier request ends after that.
    here, _ = ollamas
    here.loaded = {"big": 32768}
    client = OllamaClient(here.url, keep_alive="30m")
    client.load("big")
    with client._noted({"model": "big", "keep_alive": "30m"}) as answered:
        client.keep_alive = "5m"
        client.keep(client.loaded_models()[0])
        answered()
    here.frees_at = {"big": in_minutes(5)}
    client.let_go("big", 4)
    assert here.loaded == {}


def test_unload_during_a_request_of_ours_does_not_lose_count_of_it(ollamas):
    here, _ = ollamas
    here.loaded = {"big": 32768}
    client = OllamaClient(here.url)
    with client._noted({"model": "big", "keep_alive": "30m"}) as answered:
        client.unload("big")
        here.loaded, here.frees_at = {"big": 32768}, {"big": in_minutes(-1)}
        client.loaded_models()
        answered()
    here.frees_at = {"big": in_minutes(30)}
    client.let_go("big", 4)
    assert here.loaded == {}


@pytest.mark.parametrize("minutes_ahead", (-10, 10))
def test_an_ollama_with_another_clock(ollamas, monkeypatch, minutes_ahead):
    # On another computer, or in a Linux inside Windows that has slept. Whatever we had used there
    # counted as another program's, and the menu said "frees in 40 min" for 30.
    here, _ = ollamas
    there = lambda *_: formatdate(time.time() + minutes_ahead * 60, usegmt=True)  # noqa: E731
    monkeypatch.setattr(BaseHTTPRequestHandler, "date_time_string", there)
    here.loaded, here.frees_at = {"big": 32768}, {"big": in_minutes(30 + minutes_ahead)}
    client = OllamaClient(here.url)
    with client._noted({"model": "big", "keep_alive": "30m"}) as answered:
        answered()
    (row,) = client.loaded_models()
    assert abs(seconds_left(row["expires_at"]) - 30 * 60) < 5
    client.let_go("big", 4)
    assert here.loaded == {}


def test_what_one_ollama_has_in_memory_is_not_noted_for_the_next(ollamas, monkeypatch):
    # The address was changed while the old one answered, and its models counted as somebody
    # else's at the new one, where they then stayed in memory after a quit.
    here, there = ollamas
    here.loaded = {"big": 32768}
    client, get = OllamaClient(here.url), requests.get

    def moved_meanwhile(url, **kw):
        answer = get(url, **kw)
        client.host = there.url
        return answer

    monkeypatch.setattr(requests, "get", moved_meanwhile)
    assert [m["name"] for m in client.loaded_models()] == ["big"]
    monkeypatch.setattr(requests, "get", get)
    assert used_elsewhere(here.url, "big") and not used_elsewhere(there.url, "big")
    client.load("big")
    client.let_go("big", 4)
    assert there.loaded == {} and here.loaded == {"big": 32768}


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
    left, stop = [], gateway.Gateway.stop

    def hangs(self):
        left.append(self)
        for_ever.wait(60)

    monkeypatch.setattr(cli, "SHUTDOWN_PATIENCE", 1.0)
    monkeypatch.setattr(gateway.Gateway, "stop", hangs)
    with the_app(tmp_path, "big") as app:
        load(app, "big", here)
        begun = time.monotonic()
    assert time.monotonic() - begun < 8
    assert here.loaded == {}, "freed, although the gateway never came to its end"
    for_ever.set()
    for one in left:  # its threads went on, and looked at the reminders of later tests
        stop(one)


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
    monkeypatch.setattr(cli, "takes_tools", lambda *_: True)  # an older one doesn't say before
    options = cli.RuntimeOptions(
        mode="run", prompt="hi", model="small", host=here.url, cwd=tmp_path / "work"
    )
    cli._run_runtime(options)
    saved = config.load()
    assert config.get_model_capability(saved, "small", "tools_supported", True) is False
    assert (saved["model"], saved["host"]) == ("big", there.url)
