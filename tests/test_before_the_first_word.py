"""Between pressing Enter and the first word, and what happens when no word can come.

The owner's normal case is a 36 GB model on a 16 GB graphics card, whose load takes minutes. Until
Dec 2026 the app went quiet for all of that time: "Thinking" with no reason, a Stop that was only
noticed once the model had answered, and a model that couldn't be loaded was tried two or three
times over before anybody was told. These run against a small Ollama on a real socket, because who
hangs up on whom, and when, is most of the point.
"""

from __future__ import annotations

import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient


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
        self.tells_loaded = True  # /api/ps is answered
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
                if self.path == "/api/ps" and not fake.tells_loaded:
                    return self.answer({"error": "404 page not found"}, 404)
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


@pytest.mark.parametrize(
    "waiting_for, request_path", [("can_load", "/api/generate"), ("can_answer", "/api/chat")]
)
@pytest.mark.parametrize("first_message", [True, False], ids=["the title", "the reply"])
def test_stop_ends_the_wait_for_a_silent_model(
    gw, ollama, waiting_for, request_path, first_message
) -> None:
    # It was noticed only when the next word arrived. So a load went on to its end for nobody, and
    # every new message was refused with "still working on the previous message" until then.
    if not first_message:
        assert Turn(gw).ends_within(5)
        ollama.loaded.clear()
    getattr(ollama, waiting_for).clear()
    asked = len(ollama.asked)
    turn = Turn(gw, "Wait for it")
    _until(lambda: any(path == request_path for path, _ in ollama.asked[asked:]))

    gw.abort_generation()

    assert turn.ends_within(2), "the turn went on waiting"
    _until(lambda: len(ollama.hung_up) == 1)  # Ollama was told, so it stopped as well
    assert not turn.text("error")
    assert gw.engine.messages[-1] == {"role": "user", "content": "Wait for it"}
    getattr(ollama, waiting_for).set()
    following = Turn(gw, "Next")
    assert following.ends_within(5)
    assert following.text("delta") == "Hello there."


# -- a model that has to be loaded first ------------------------------------------------------


def test_a_load_is_announced_and_is_over_before_the_reply(gw, ollama) -> None:
    # The page said "Thinking 185s" about a model that was still being read from the disk, and
    # the model menu didn't know about it either.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: turn.events and turn.events[-1][1]["size"] == 10)
    model = {"waits_for": "", "model": "big", "name": "big", "size": 10}
    assert turn.events[-1] == ("model", {"state": "loading", **model})
    assert {k for k, _ in turn.events} == {"model"}
    assert [(m["name"], m["state"]) for m in gw.memory_status()["models"]] == [("big", "loading")]

    ollama.can_load.set()
    assert turn.ends_within(5)

    models = [d for k, d in turn.events if k == "model"]
    assert models[-1] == {"state": "ready", **model}
    assert [k for k, _ in turn.events[len(models) :][:2]] == ["chat_titled", "user"]
    assert turn.text("delta") == "Hello there."


def test_a_model_in_memory_is_not_announced(gw, ollama) -> None:
    assert Turn(gw).ends_within(5)
    second = Turn(gw, "And again")
    assert second.ends_within(5)
    assert "model" not in [k for k, _ in second.events]


def test_a_failed_load_is_told_once_and_tried_once(gw, ollama) -> None:
    # The chat's name failed first, unseen, and the reply loaded it all over again: a model that
    # needs four minutes to fail took eight.
    ollama.load_error = (
        "llama-server process has terminated: exit status 1: error loading model: "
        "unknown model architecture: 'dory9'"
    )
    turn = Turn(gw)
    assert turn.ends_within(5)
    assert [k for k, _ in turn.events if k != "model"] == ["error"]
    assert "dory9" in turn.text("error")
    assert len([p for p, _ in ollama.asked if p in ("/api/generate", "/api/chat")]) == 1
    # And the message is there to be sent again.
    assert gw.engine.messages[-1] == {"role": "user", "content": "Hello"}


def test_stop_cancels_the_load_its_message_began(gw, ollama) -> None:
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: turn.events)
    gw.abort_generation()
    assert turn.ends_within(2)
    _until(lambda: ollama.hung_up == ["/api/generate"])
    assert gw.memory_status()["models"] == []


def test_stop_leaves_a_load_alone_that_the_person_began(gw, ollama) -> None:
    ollama.can_load.clear()
    gw.load_model("big")
    turn = Turn(gw)
    _until(lambda: turn.events)
    gw.abort_generation()
    assert turn.ends_within(2)
    assert [m["state"] for m in gw.memory_status()["models"]] == ["loading"]


def test_a_load_cancelled_in_the_menu_is_not_begun_again(gw, ollama) -> None:
    # The message was sent all the same, which loads the model once more, now unseen.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: turn.events)
    gw.unload_model("big")
    assert turn.ends_within(2)
    assert "cancelled" in turn.text("error")
    assert ollama.chats() == []


def test_a_model_chosen_during_the_load_answers_instead(gw, ollama) -> None:
    # Somebody who has waited two minutes for one model and picks another wants an answer from
    # that one, not first the whole load and then the reply of the model they gave up on.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: turn.events)
    chosen = gw.set_model("eyes")
    assert "after_reply" not in chosen
    _until(lambda: ollama.hung_up == ["/api/generate"])
    ollama.can_load.set()
    assert turn.ends_within(5)
    told = [(d["state"], d["name"]) for k, d in turn.events if k == "model"]
    assert list(dict.fromkeys(told)) == [("loading", "big"), ("loading", "eyes"), ("ready", "eyes")]
    assert [c["model"] for c in ollama.chats()] == ["eyes"]


def test_a_server_that_does_not_say_what_is_loaded_is_simply_asked(gw, ollama, monkeypatch) -> None:
    # /host can point at something that only speaks Ollama's chat, such as a proxy.
    monkeypatch.setattr(ollama, "tells_loaded", False)
    turn = Turn(gw)
    assert turn.ends_within(5)
    assert "model" not in [k for k, _ in turn.events]
    assert turn.text("delta") == "Hello there."


def test_ollama_is_started_for_a_message(gw, ollama, monkeypatch) -> None:
    # Its tray app quits or updates itself; a message then ended in "start Ollama with `ollama
    # serve`", which a download and the Load button had long done by themselves.
    running = ollama.url
    gw.engine.client.host = "http://127.0.0.1:1"

    def start() -> bool:
        time.sleep(0.3)
        gw.engine.client.host = running
        return True

    monkeypatch.setattr(gw.model_memory, "_start_ollama", start)
    turn = Turn(gw)
    assert turn.ends_within(10)
    told = [d for k, d in turn.events if k == "model"]
    assert "engine" in [d["waits_for"] for d in told]
    assert told[-1]["state"] == "ready"
    assert turn.text("delta") == "Hello there."
