"""Every request gets an answer the page can show, and one that arrived broken changes nothing.

An error in a route closed the connection without a word, and a body that was cut off, too long or
unreadable counted as an empty one: it opened a new chat, or made an "Untitled Project".
"""

from __future__ import annotations

import http.client
import json
import re
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import gateway as gateway_module
from cagentic import sessions, storage
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient


@pytest.fixture
def gw(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = {"host": "http://127.0.0.1:1"}
    gateway = Gateway(Agent(OllamaClient(config["host"]), "test", tmp_path), config, port=port)
    assert gateway.start(), gateway.error
    yield gateway
    gateway.stop()


def ask(gw: Gateway, method: str, path: str, body: object = None, token: bool = True, on=None):
    """(status, answer) over *on*, a connection that is kept, or over one of its own."""
    connection = on or http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Cagentic-Token"] = gw.token
    connection.request(method, path, data, headers)
    response = connection.getresponse()
    raw = response.read()
    if on is None:
        connection.close()
    try:
        return response.status, json.loads(raw)
    except ValueError:
        return response.status, raw


def send_raw(gw: Gateway, length: str, body: bytes, path: str = "/api/chats/new", extra: str = ""):
    """A request with a length of its own choosing, whose sender stops sending after *body*."""
    head = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{gw.port}\r\nX-Cagentic-Token: {gw.token}\r\n"
        f"{extra}Content-Length: {length}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", gw.port), timeout=10) as conn:
        conn.sendall(head.encode() + body)
        conn.shutdown(socket.SHUT_WR)
        response = http.client.HTTPResponse(conn)
        response.begin()
        return response.status, json.loads(response.read())


def test_a_body_that_a_route_does_not_read_leaves_the_next_request_alone(gw) -> None:
    # Opening the pairing code did this: the next thing the page asked for on that connection
    # failed with "The gateway returned an unreadable response."
    for path, token in (
        ("/api/pair/open", True),
        ("/api/nothing", True),
        ("/api/chats/new", False),
    ):
        connection = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
        ask(gw, "POST", path, {"some": "fields"}, token=token, on=connection)
        assert ask(gw, "GET", "/api/devices", on=connection) == (200, {"devices": []}), path
        connection.close()


@pytest.mark.parametrize(
    ("length", "body"),
    [
        ("100", b'{"title": '),  # cut off
        ("12", b'{"title": 1,'),  # not JSON
        ("6", b"[1, 2]"),  # nothing with fields
        ("3", b"\xff\xfe{"),  # not text
        ("abc", b"{}"),
        ("-1", b"{}"),
    ],
)
def test_a_request_that_can_not_be_read_changes_nothing(gw, length: str, body: bytes) -> None:
    before = gw.session["id"]
    status, answer = send_raw(gw, length, body)
    assert (status, answer) == (400, {"error": gateway_module.UNREADABLE})
    assert gw.session["id"] == before


def test_a_message_that_is_too_long_is_answered_and_the_connection_goes_on(gw, monkeypatch) -> None:
    # Cut off while it was still sending, the browser never saw an answer, and the page said that
    # Cagentic wasn't responding.
    monkeypatch.setattr(gateway_module._Handler, "_MAX_JSON_BODY", 1000)
    connection = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
    said = ask(gw, "POST", "/api/chat", {"message": "x" * 3_000_000}, on=connection)
    assert said == (413, {"error": gateway_module.TOO_LONG})
    assert ask(gw, "GET", "/api/devices", on=connection)[0] == 200
    connection.close()


def test_an_edit_of_no_message_in_particular_does_not_block_the_chat(gw) -> None:
    # The turn was claimed first and never given back: every later message got "still working on
    # the previous message" until the app restarted.
    assert ask(gw, "POST", "/api/chat/edit", {"index": "abc", "message": "x"})[0] == 400
    assert not gw._turn_lock.locked()


def test_a_failure_inside_is_a_sentence_for_the_page_and_a_line_in_the_log(
    gw, monkeypatch, caplog
) -> None:
    def fail():
        raise RuntimeError("secret detail")

    monkeypatch.setattr(gw, "context_status", fail)
    monkeypatch.setattr(gateway_module._log, "propagate", True)
    status, answer = ask(gw, "GET", f"/api/context?token={gw.token}")
    assert status == 500
    assert "Something went wrong" in answer["error"] and "secret" not in answer["error"]
    assert "GET /api/context failed" in caplog.text and "secret detail" in caplog.text
    assert gw.token not in caplog.text


def test_a_failure_halfway_through_a_reply_reaches_the_page(gw, monkeypatch) -> None:
    def fail(message, emit, prelocked=False, panels=None):
        gw._turn_lock.release()
        emit("delta", {"text": "half a"})
        raise RuntimeError("secret detail")

    monkeypatch.setattr(gw, "run_turn", fail)
    status, stream = ask(gw, "POST", "/api/chat", {"message": "hello"})
    events = [json.loads(line[6:]) for line in stream.decode().splitlines() if line]
    assert status == 200 and [event["kind"] for event in events] == ["delta", "error"]
    assert "Something went wrong" in events[-1]["data"]["text"]


def test_a_full_disk_is_the_reason_given_when_the_open_chat_can_not_be_left(gw, monkeypatch):
    # New chat stores the open one first. With no room for that, the connection just closed.
    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    gw.engine.messages.append({"role": "user", "content": "keep me"})
    before = gw.session["id"]
    monkeypatch.setattr(sessions, "save", full)
    monkeypatch.setattr(storage, "cannot_save", lambda: "Your disk is full.")
    assert ask(gw, "POST", "/api/chats/new", {}) == (500, {"error": "Your disk is full."})
    assert gw.session["id"] == before
    assert [m["content"] for m in gw.engine.messages if m["role"] == "user"] == ["keep me"]
    assert not gw._turn_lock.locked()


def test_start_ollama_starts_it_or_says_why_not(gw, monkeypatch) -> None:
    from cagentic import desktop

    away = SimpleNamespace(running=False)
    monkeypatch.setattr(gateway_module, "_on_this_computer", lambda _config: away)
    started: list[list[str]] = []
    monkeypatch.setattr(desktop, "start_ollama", lambda command: started.append(command) or False)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    status, answer = ask(gw, "POST", "/api/ollama/start", {})
    assert status == 409 and "isn't installed" in answer["error"]
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: ["ollama", "serve"])
    status, answer = ask(gw, "POST", "/api/ollama/start", {})
    assert status == 409 and "Open it yourself" in answer["error"]
    assert started == [["ollama", "serve"]]
    monkeypatch.setattr(gw, "_ensure_ollama_running", lambda: True)
    assert ask(gw, "POST", "/api/ollama/start", {}) == (200, {"ok": True})
    gw.config["host"] = "http://192.168.7.7:11434"
    status, answer = ask(gw, "POST", "/api/ollama/start", {})
    assert status == 409 and "another computer" in answer["error"]


def test_the_page_only_asks_for_what_the_gateway_answers() -> None:
    # "Start Ollama" stood in four places, and pressing it said "The gateway returned an
    # unreadable response": its address was in the page and nowhere else.
    package = Path(gateway_module.__file__).parent
    served = set(re.findall(r'"(/api/[^"?]+)"', (package / "gateway.py").read_text("utf-8")))
    page = (package / "gateway_assets" / "app.js").read_text("utf-8")
    asked = set(re.findall(r"/api/[a-z_/-]+", page))
    assert len(asked) > 40
    assert asked <= served, sorted(asked - served)


def test_two_windows_opening_at_once_all_get_their_connection() -> None:
    # Nobody answers yet, as while the app is busy. The seventh had to try again a second later;
    # on Windows it is turned away.
    server = gateway_module._GatewayHTTPServer(("127.0.0.1", 0), gateway_module._Handler)
    waiting = []
    try:
        for _ in range(24):
            waiting.append(socket.create_connection(server.server_address[:2], timeout=0.5))
    finally:
        for connection in waiting:
            connection.close()
        server.server_close()
    assert len(waiting) == 24
