"""Between pressing Enter and the first word, and what happens when no word can come.

The owner's normal case is a 36 GB model on a 16 GB graphics card, whose load takes minutes. Until
Dec 2026 the app went quiet for all of that time: "Thinking" with no reason, a Stop that was only
noticed once the model had answered, and a model that couldn't be loaded was tried two or three
times over before anybody was told. These run against a small Ollama on a real socket, because who
hangs up on whom, and when, is most of the point.
"""

from __future__ import annotations

import json
import os
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from cagentic import gateway as gateway_module
from cagentic import ollama_client
from cagentic.agent import Agent
from cagentic.engine import STOPPED
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient, OllamaUnreachableError


class FakeOllama:
    """The parts of Ollama a chat uses, one model at a time in memory, with a load that waits."""

    def __init__(self) -> None:
        self.models = {
            "big": {"capabilities": ["completion", "tools", "thinking"], "context": 262144},
            "small": {"capabilities": ["completion"], "context": 8192},
            "eyes": {"capabilities": ["completion", "tools", "vision"], "context": 32768},
            "index": {"capabilities": ["embedding"], "context": 2048},
        }
        self.loaded: dict[str, int] = {}
        self.can_load = threading.Event()  # cleared: a load goes on until it is set
        self.can_load.set()
        self.can_answer = threading.Event()  # cleared: the prompt is being read, no word yet
        self.can_answer.set()
        self.load_error = ""
        self.asked: list[tuple[str, dict]] = []
        self.hung_up: list[str] = []
        self.reply = ["Hello", " there."]
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a) -> None: ...

            def answer(self, data: dict, status: int = 200) -> None:
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def wait(self, gate: threading.Event) -> bool:
                """Until *gate* opens; False when the caller hung up, which Ollama notices too."""
                while not gate.wait(0.01):
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if readable and not self.connection.recv(1, socket.MSG_PEEK):
                        fake.hung_up.append(self.path)
                        self.close_connection = True
                        return False
                return True

            def load(self, model: str, body: dict) -> bool:
                window = int((body.get("options") or {}).get("num_ctx") or 4096)
                window = min(window, fake.models[model]["context"])
                if fake.loaded.get(model) == window:
                    return True
                if not self.wait(fake.can_load):
                    return False
                if fake.load_error:
                    self.answer({"error": fake.load_error}, 500)
                    return False
                fake.loaded = {model: window}
                return True

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/ps":
                    rows = [
                        {"name": n, "size": 10, "size_vram": 10, "context_length": c}
                        for n, c in fake.loaded.items()
                    ]
                    return self.answer({"models": rows})
                if self.path == "/api/tags":
                    rows = [{"name": n, "size": 10, **m} for n, m in fake.models.items()]
                    return self.answer({"models": rows})
                return self.answer({"version": "0.40.25"})

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body.get("model", "")
                fake.asked.append((self.path, body))
                known = fake.models.get(model)
                if known is None:
                    return self.answer({"error": f"model '{model}' not found"}, 404)
                if self.path == "/api/show":
                    info = {"general.architecture": "x", "x.context_length": known["context"]}
                    return self.answer(
                        {"capabilities": known["capabilities"], "model_info": info, "details": {}}
                    )
                if self.path == "/api/generate":
                    if body.get("keep_alive") == 0:
                        fake.loaded.pop(model, None)
                        return self.answer({"done": True, "done_reason": "unload"})
                    if self.load(model, body):
                        self.answer({"done": True, "done_reason": "load"})
                    return None
                if "completion" not in known["capabilities"]:
                    return self.answer({"error": f'"{model}" does not support chat'}, 400)
                if body.get("tools") and "tools" not in known["capabilities"]:
                    return self.answer({"error": f"{model} does not support tools"}, 400)
                if not self.load(model, body) or not self.wait(fake.can_answer):
                    return None
                if not body.get("stream"):
                    message = {"role": "assistant", "content": "A short name"}
                    return self.answer({"message": message, "done": True})
                self.send_response(200)
                self.end_headers()
                for word in fake.reply:
                    self.line({"message": {"role": "assistant", "content": word}})
                self.line({"message": {"role": "assistant", "content": ""}, "done": True})
                self.close_connection = True
                return None

            def line(self, data: dict) -> None:
                self.wfile.write(json.dumps(data).encode() + b"\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def close(self) -> None:
        self.can_load.set()
        self.can_answer.set()
        self.server.shutdown()
        self.server.server_close()

    def chats(self) -> list[dict]:
        """What was asked of a model, titles left out."""
        return [
            body
            for path, body in self.asked
            if path == "/api/chat" and "short title" not in str(body["messages"][-1])
        ]


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.close()


@pytest.fixture
def gw(ollama, tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    (tmp_path / "root").mkdir()
    config = {"host": ollama.url, "ollama": {"num_ctx": 32768}, "gateway": {"port": 19561}}
    agent = Agent(OllamaClient(ollama.url, num_ctx=32768), "big", tmp_path / "root", config=config)
    gw = Gateway(agent, config, port=19561)
    gw.engine.learning = False
    return gw


class Turn:
    """One message on its own thread, as the web server runs it."""

    def __init__(self, gw: Gateway, message: str = "Hello") -> None:
        self.events: list[tuple[str, dict]] = []
        self.thread = threading.Thread(
            target=gw.run_turn, args=(message, lambda k, d: self.events.append((k, d))), daemon=True
        )
        self.thread.start()

    def ends_within(self, seconds: float) -> bool:
        self.thread.join(seconds)
        return not self.thread.is_alive()

    def text(self, kind: str) -> str:
        return "".join(str(d.get("text") or "") for k, d in self.events if k == kind)


def _until(check, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


# -- Stop -------------------------------------------------------------------------------------


@pytest.mark.parametrize("waiting_for", ["can_load", "can_answer"])
@pytest.mark.parametrize("first_message", [True, False], ids=["the title", "the reply"])
def test_stop_ends_the_wait_for_a_silent_model(gw, ollama, waiting_for, first_message) -> None:
    # It was noticed only when the next word arrived. So a load went on to its end for nobody, and
    # every new message was refused with "still working on the previous message" until then.
    if not first_message:
        assert Turn(gw).ends_within(5)
        ollama.loaded.clear()
    getattr(ollama, waiting_for).clear()
    asked = len(ollama.asked)
    turn = Turn(gw, "Wait for it")
    _until(lambda: any(p in ("/api/chat", "/api/generate") for p, _ in ollama.asked[asked:]))

    gw.abort_generation()

    assert turn.ends_within(2), "the turn went on waiting"
    _until(lambda: len(ollama.hung_up) == 1)  # Ollama was told, so it stopped as well
    assert not turn.text("error")
    asked_for, answer = gw.engine.messages[-2:]
    assert (asked_for["role"], asked_for["content"]) == ("user", "Wait for it")
    assert answer == {"role": "assistant", "content": "", "ending": STOPPED}
    getattr(ollama, waiting_for).set()
    following = Turn(gw, "Next")
    assert following.ends_within(5)
    assert following.text("delta") == "Hello there."


def test_localhost_costs_no_waiting(monkeypatch) -> None:
    """Windows tries ::1 first, where Ollama doesn't listen, and takes two seconds to be refused.
    Every request paid that: three before the first word of a new chat, one for each step after."""
    monkeypatch.setattr(ollama_client, "_REFUSES_SLOWLY", os.name == "nt")
    fake = FakeOllama()
    port = fake.url.rpartition(":")[2]
    client = OllamaClient(f"http://localhost:{port}")
    started = time.monotonic()
    for _ in range(4):
        client.model_limits("small")
    assert time.monotonic() - started < 2
    assert client.host == f"http://localhost:{port}"  # still what the person typed

    fake.server.shutdown()
    fake.server.server_close()
    started = time.monotonic()
    with pytest.raises(OllamaUnreachableError):
        client.list_models()
    assert time.monotonic() - started < 1.5  # "Ollama isn't running" took four seconds


@pytest.mark.parametrize(
    ("typed", "listening", "asked"),
    [
        ("http://localhost:11434", "127.0.0.1", "http://127.0.0.1:11434"),
        ("http://LocalHost:1234/v1", "127.0.0.1", "http://127.0.0.1:1234/v1"),
        ("http://me:p%40w@localhost:11434", "127.0.0.1", "http://me:p%40w@127.0.0.1:11434"),
        ("http://localhost:11434", "::1", "http://[::1]:11434"),
        ("http://127.0.0.1:11434", "127.0.0.1", "http://127.0.0.1:11434"),
        ("https://localhost:11434", "127.0.0.1", "https://localhost:11434"),  # its certificate
        ("http://localhost.lan:11434", "127.0.0.1", "http://localhost.lan:11434"),
        ("http://192.168.1.5:11434", "127.0.0.1", "http://192.168.1.5:11434"),
    ],
)
def test_localhost_is_asked_where_something_listens(monkeypatch, typed, listening, asked) -> None:
    def connect(address, timeout=None):
        if address[0] != listening:
            raise ConnectionRefusedError()
        return socket.socket()

    monkeypatch.setattr(ollama_client, "_REFUSES_SLOWLY", True)
    monkeypatch.setattr(ollama_client.socket, "create_connection", connect)
    assert ollama_client.direct(typed) == asked
    if "localhost:" in typed.lower() and typed.startswith("http:"):
        listening = None
        with pytest.raises(requests.ConnectionError):
            ollama_client.direct(typed)
