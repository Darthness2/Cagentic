"""Between pressing Enter and the first word, and what happens when no word can come.

The owner's normal case is a 36 GB model on a 16 GB graphics card, whose load takes minutes. Until
Dec 2026 the app went quiet for all of that time: "Thinking" with no reason, a Stop that was only
noticed once the model had answered, and a model that couldn't be loaded was tried two or three
times over before anybody was told. These run against a small Ollama on a real socket, because who
hangs up on whom, and when, is most of the point.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import select
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from cloud_services import KEY, CloudServices, say

from cagentic import (
    anthropic_client,
    desktop,
    hang_up,
    hardware,
    learn,
    ollama_client,
    providers,
    sessions,
    storage,
    ui,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.engine import STOPPED
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError
from cagentic.providers import estimate_cost
from cagentic.replies import Reply
from cagentic.tuning import in_seconds

NEVER = datetime(2300, 1, 1, tzinfo=timezone.utc)


class FakeOllama:
    """The parts of Ollama a chat uses, one model at a time in memory, with a load that waits."""

    def __init__(self) -> None:
        self.models = {
            "big": {"capabilities": ["completion", "tools", "thinking"], "context": 262144},
            "small": {"capabilities": ["completion"], "context": 8192},
            "eyes": {"capabilities": ["completion", "tools", "vision"], "context": 32768},
            "index": {"capabilities": ["embedding"], "context": 2048},
        }
        self.copy_of: dict[str, str] = {}  # another name of the same model, as `ollama cp` makes
        self.made_from: dict[str, str] = {}  # its file with other instructions, by `ollama create`
        self.loaded: dict[str, int] = {}
        self.frees_at: dict[str, datetime] = {}  # not in here: never
        self.can_load = threading.Event()  # cleared: a load goes on until it is set
        self.can_load.set()
        self.can_answer = threading.Event()  # cleared: the prompt is being read, no word yet
        self.can_answer.set()
        self.can_learn = threading.Event()  # cleared: the same for the pass after a reply
        self.can_learn.set()
        self.can_work = threading.Event()  # and for what a routine or a helper asks
        self.can_work.set()
        self.loads: list[str] = []
        self.load_error = ""
        self.tells_loaded = True  # /api/ps is answered
        self.asked: list[tuple[str, dict]] = []
        self.hung_up: list[str] = []
        self.reply = ["Hello", " there."]
        self.tool_calls: list[dict] = []  # what the next reply asks for, instead of words
        self.later_calls: list[list[dict]] = []  # and what it does after that, step by step
        self.work_calls: list[list[dict]] = []  # the same for a routine or a helper, step by step
        self.one_at_a_time = False  # as the real one, which has several requests wait in line
        self.gone_for: Callable[[dict], bool] = lambda _body: False  # who finds no model any more
        self.line: list[threading.Event] = []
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
                if fake.loaded.get(fake.held_as(model)) == window:
                    return True
                if not self.wait(fake.can_load):
                    return False
                if fake.load_error:
                    self.answer({"error": fake.load_error}, 500)
                    return False
                fake.loaded = {model: window}
                fake.loads.append(model)
                return True

            def answered(self, body: dict) -> None:
                """From the end of a request on, Ollama counts how long its model stays."""
                stay = in_seconds(body.get("keep_alive", "5m")) or 0
                frees = datetime.now(timezone.utc) + timedelta(seconds=min(stay, 1e9))
                fake.frees_at[fake.held_as(body["model"])] = frees

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/ps" and not fake.tells_loaded:
                    return self.answer({"error": "404 page not found"}, 404)
                if self.path == "/api/ps":
                    rows = [
                        {
                            "name": n,
                            "digest": fake.digest(n),
                            "size": 10,
                            "size_vram": 10,
                            "context_length": c,
                            "expires_at": fake.frees_at.get(n, NEVER).isoformat(),
                        }
                        for n, c in fake.loaded.items()
                    ]
                    return self.answer({"models": rows})
                if self.path == "/api/tags":
                    rows = [
                        {
                            "name": n,
                            "digest": fake.digest(n),
                            "size": 10,
                            "capabilities": m["capabilities"],
                            "details": {
                                "context_length": m["context"],
                                "parent_model": fake.made_from.get(n, ""),
                            },
                        }
                        for n, m in fake.models.items()
                    ]
                    return self.answer({"models": rows})
                return self.answer({"version": "0.40.25"})

            def do_DELETE(self) -> None:  # noqa: N802
                gone = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
                known = fake.models.pop(gone, None)
                if fake.digest(gone) not in map(fake.digest, fake.models):  # its file goes as well
                    fake.loaded.pop(gone, None)
                return self.answer({}, 200 if known else 404)

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.asked.append((self.path, body))
                if not fake.one_at_a_time or self.path != "/api/chat":
                    return self.respond(body)
                turn = threading.Event()
                fake.line.append(turn)
                fake.line[0].set()
                if self.wait(turn):
                    self.respond(body)
                fake.line.remove(turn)
                for following in fake.line[:1]:
                    following.set()
                return None

            def respond(self, body: dict) -> None:
                model = body.get("model", "")
                if self.path == "/v1/chat/completions":  # a cloud model, for once
                    if self.wait(fake.can_answer):
                        self.answer({"error": {"message": "no"}}, 400)
                    return None
                known = fake.models.get(model)
                if known is None or fake.gone_for(body):
                    return self.answer({"error": f"model '{model}' not found"}, 404)
                if self.path == "/api/show":
                    info = {"general.architecture": "x", "x.context_length": known["context"]}
                    told = {
                        "capabilities": known["capabilities"],
                        "model_info": info,
                        "details": {},
                        "modelfile": f"# made up\nFROM /blobs/{fake.file(model)}\nTEMPLATE x",
                        "parameters": known.get("parameters", ""),
                    }
                    return self.answer(told)
                if self.path == "/api/generate":
                    if body.get("keep_alive") == 0:
                        fake.loaded.pop(fake.held_as(model), None)
                        return self.answer({"done": True, "done_reason": "unload"})
                    if self.load(model, body):
                        self.answered(body)
                        self.answer({"done": True, "done_reason": "load"})
                    return None
                if "completion" not in known["capabilities"]:
                    return self.answer({"error": f'"{model}" does not support chat'}, 400)
                asked_for = {
                    "tools": body.get("tools"),
                    "thinking": body.get("think"),
                    "vision": any(m.get("images") for m in body["messages"]),
                }
                for ability, wanted in asked_for.items():
                    if wanted and ability not in known["capabilities"]:
                        return self.answer({"error": f"{model} does not support {ability}"}, 400)
                gate = fake.can_answer
                if "You look after the long-term memory" in str(body["messages"][0]):
                    gate = fake.can_learn
                elif _for_an_errand(body):
                    gate = fake.can_work
                if not self.load(model, body) or not self.wait(gate):
                    return None
                self.answered(body)
                if body.get("keep_alive") == 0:
                    fake.loaded.pop(fake.held_as(model), None)
                if not body.get("stream"):
                    message = {"role": "assistant", "content": "A short name"}
                    return self.answer({"message": message, "done": True})
                self.send_response(200)
                self.end_headers()
                words = fake.reply
                if _for_an_errand(body):
                    words = ["All done."]
                    calls = fake.work_calls.pop(0) if fake.work_calls else []
                    if calls:
                        fake.can_work.clear()  # the step after this one waits
                else:
                    calls = fake.tool_calls
                    fake.tool_calls = fake.later_calls.pop(0) if fake.later_calls else []
                if calls:
                    self.line(
                        {"message": {"role": "assistant", "content": "", "tool_calls": calls}}
                    )
                for word in words if not calls else []:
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
        self.can_learn.set()
        self.can_work.set()
        self.server.shutdown()
        self.server.server_close()

    def digest(self, name: str) -> str:
        return f"of-{self.copy_of.get(name, name)}"

    def file(self, name: str) -> str:
        return self.digest(self.made_from.get(name, name))

    def held_as(self, name: str) -> str:
        """What *name* is called in memory: a file is there once, under the name it was first asked
        for by. Asked of the real one (0.40.25), also after that name was deleted."""
        held = [n for n in self.loaded if self.file(n) == self.file(name)]
        return held[0] if held else name

    def chats(self) -> list[dict]:
        """What was asked of a model, titles left out."""
        return [
            body
            for path, body in self.asked
            if path == "/api/chat"
            and "short title" not in str(body["messages"][-1])
            and "You look after the long-term memory" not in str(body["messages"][0])
            and not _for_an_errand(body)
        ]

    def worked(self) -> list[dict]:
        """What a routine or a helper asked."""
        return [body for path, body in self.asked if path == "/api/chat" and _for_an_errand(body)]


def _for_an_errand(body: dict) -> bool:
    """Is this chat a routine's or a helper's? Theirs begin with this word in the tests."""
    began = next((m for m in body["messages"] if m["role"] == "user"), {})
    return "ERRAND" in str(began.get("content"))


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
        """20 where a turn that goes wrong never ends, since a busy Windows took more than 5 for one
        that says hello. Less only where something in the test gives up by itself."""
        self.thread.join(seconds)
        return not self.thread.is_alive()

    def text(self, kind: str) -> str:
        return "".join(str(d.get("text") or "") for k, d in self.events if k == kind)

    def told(self) -> list[tuple[str, str]]:
        """What its page was told about the model: the state, and what or whom that waits for."""
        told = [d for k, d in self.events if k == "model"]
        return [(d["state"], d.get("chat") or d["waits_for"]) for d in told]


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
        assert Turn(gw).ends_within(20)
        ollama.loaded.clear()
    getattr(ollama, waiting_for).clear()
    asked = len(ollama.asked)
    turn = Turn(gw, "Wait for it")
    _until(lambda: any(path == request_path for path, _ in ollama.asked[asked:]))

    gw.abort_generation()

    assert turn.ends_within(2), "the turn went on waiting"
    _until(lambda: len(ollama.hung_up) == 1)  # Ollama was told, so it stopped as well
    assert not turn.text("error")
    asked_for, answer = gw.engine.messages[-2:]
    assert (asked_for["role"], asked_for["content"]) == ("user", "Wait for it")
    assert answer == {"role": "assistant", "content": "", "ending": STOPPED}
    getattr(ollama, waiting_for).set()
    following = Turn(gw, "Next")
    assert following.ends_within(20)
    assert following.text("delta") == "Hello there."


def test_stop_also_ends_the_wait_for_a_cloud_model(gw, ollama) -> None:
    gw.config["providers"] = {"openai": {"api_key": "k", "base_url": f"{ollama.url}/v1"}}
    assert gw.set_model("openai:gpt-9") == {"model": "openai:gpt-9"}
    ollama.can_answer.clear()
    turn = Turn(gw)
    _until(lambda: ollama.asked)
    gw.abort_generation()
    _until(lambda: ollama.hung_up == ["/v1/chat/completions"])
    assert turn.ends_within(2)
    assert not turn.text("error")


def test_a_reply_goes_on_after_the_computer_has_slept(gw, ollama, monkeypatch) -> None:
    # Windows counts the hours in which the lid was closed. The reply ended when it was opened:
    # "The model gave no sign of life for so long that Cagentic stopped waiting."
    slept, awake = [0.0], time.monotonic
    clock = SimpleNamespace(monotonic=lambda: awake() + slept[0])
    monkeypatch.setattr(hang_up, "time", clock)
    ollama.can_answer.clear()
    turn = Turn(gw)
    _until(lambda: any(path == "/api/chat" for path, _ in ollama.asked))
    slept[0] = 8 * 3600
    assert not turn.ends_within(0.5)
    ollama.can_answer.set()
    assert turn.ends_within(20)
    assert (turn.text("delta"), turn.text("error")) == ("Hello there.", "")


def test_a_server_elsewhere_is_not_waited_for_after_the_computer_has_slept(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(hang_up, "time", SimpleNamespace(monotonic=lambda: now[0]))
    here, away = (
        hang_up._Patience(600, SimpleNamespace(getpeername=lambda at=at: (at, 443)))
        for at in ("127.0.0.1", "203.0.113.5")
    )
    now[0] += 8 * 3600
    assert (here.left(), away.left()) == (600, 600 - 8 * 3600)
    for _ in range(601):  # awake, and silent
        now[0] += 1
        said = here.left()
    assert said <= 0


def test_stop_right_after_send_is_not_lost(gw, ollama, monkeypatch) -> None:
    # A Stop that came before the turn had begun was lost: the reply went on, and whatever waited
    # for its end waited 15 seconds and said "still working on the previous message".
    begin = gw._begin_reply

    def slowly(emit, chat=None) -> None:
        begin(emit, chat)
        time.sleep(0.4)

    monkeypatch.setattr(gw, "_begin_reply", slowly)
    ollama.can_answer.clear()
    reply = Reply(gw.session["id"], "Hello")
    gw._write_reply(reply, lambda emit: gw.run_turn("Hello", emit))
    _until(gw._turn_lock.locked)
    gw.abort_generation()
    _until(lambda: reply.over, seconds=3)
    assert gw.engine.messages[-1] == {"role": "assistant", "content": "", "ending": STOPPED}


def test_new_chat_right_after_send_leaves_the_reply_alone(gw, ollama) -> None:
    # It stopped the reply and waited for its end first.
    ollama.can_answer.clear()
    turn = Turn(gw)
    _until(gw._turn_lock.locked)
    asked_in = gw.session["id"]
    began = time.monotonic()
    assert gw.new_chat()["messages"] == []
    assert time.monotonic() - began < 1
    assert not turn.ends_within(0.2)
    ollama.can_answer.set()
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    assert [m["content"] for m in gw.load_chat(asked_in)["messages"]] == ["Hello", "Hello there."]


def test_a_turn_that_fails_to_begin_does_not_lock_the_chat(gw, ollama, monkeypatch) -> None:
    use = gw._use_chosen_model
    monkeypatch.setattr(gw, "_use_chosen_model", lambda _chat: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        gw.run_turn("Hello", lambda *a: None)
    monkeypatch.setattr(gw, "_use_chosen_model", use)
    following = Turn(gw, "Next")
    assert following.ends_within(20)
    assert following.text("delta") == "Hello there."


@pytest.mark.parametrize(
    "tool, arguments, kind",
    [
        ("ask_user_question", {"question": "Which one?", "options": ["a", "b"]}, "question"),
        ("run_bash", {"command": "rm -r build"}, "permission"),
    ],
)
def test_stop_ends_the_wait_for_an_answer_of_the_person(gw, ollama, tool, arguments, kind) -> None:
    # Stop answered a permission with "no" and forgot about questions: the reply went on waiting
    # for five minutes, and every message until then was refused with "still working".
    ollama.tool_calls = [{"function": {"name": tool, "arguments": arguments}}]
    turn = Turn(gw)
    _until(lambda: turn.events and turn.events[-1][0] == kind)
    gw.abort_generation()
    assert turn.ends_within(2)
    following = Turn(gw, "Next")
    assert following.ends_within(20)
    assert following.text("delta") == "Hello there."


# -- a model that has to be loaded first ------------------------------------------------------


def test_a_load_is_announced_and_is_over_before_the_reply(gw, ollama) -> None:
    # The page said "Thinking 185s" about a model that was still being read from the disk, and
    # the model menu didn't know about it either.
    ollama.can_load.clear()
    turn = Turn(gw, "What is a comet made of?")
    _until(lambda: turn.events and turn.events[-1][1].get("size") == 10)
    model = {"waits_for": "", "model": "big", "name": "Big", "size": 10}
    assert turn.events[-1] == ("model", {"state": "loading", **model})
    # The message is in the chat already, and the chat in the list: leaving it costs nothing.
    assert [k for k, _ in turn.events][:3] == ["user", "chat_titled", "model"]
    assert sessions.load(gw.session["id"])["messages"][-1]["content"] == "What is a comet made of?"
    assert [(m["name"], m["state"]) for m in gw.memory_status()["models"]] == [("big", "loading")]

    ollama.can_load.set()
    assert turn.ends_within(20)

    models = [d for k, d in turn.events if k == "model"]
    assert models[-1] == {"state": "ready", **model}
    # Only then is it asked for a name, and after that for the reply.
    assert [k for k, _ in turn.events[len(models) + 2 :][:2]] == ["chat_titled", "context"]
    assert turn.text("delta") == "Hello there."


def test_the_time_a_load_takes_is_not_the_replys(gw, ollama) -> None:
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: "model" in [k for k, _ in turn.events])
    time.sleep(1)
    ollama.can_load.set()
    assert turn.ends_within(20)
    done = next(d for k, d in turn.events if k == "done")
    assert 1000 <= done["stats"]["load_ms"] < 5000
    assert done["stats"]["seconds"] < 1


def test_a_model_in_memory_is_not_announced(gw, ollama) -> None:
    assert Turn(gw).ends_within(20)
    second = Turn(gw, "And again")
    assert second.ends_within(20)
    assert "model" not in [k for k, _ in second.events]


def test_a_failed_load_is_told_once_and_tried_once(gw, ollama) -> None:
    # The chat's name failed first, unseen, and the reply loaded it all over again: a model that
    # needs four minutes to fail took eight.
    ollama.load_error = (
        "llama-server process has terminated: exit status 1: error loading model: "
        "unknown model architecture: 'dory9'"
    )
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert [k for k, _ in turn.events if k != "model"] == ["user", "chat_titled", "error"]
    assert "dory9" in turn.text("error")
    assert next(d for k, d in turn.events if k == "error")["code"] == "cant_run"
    assert len([p for p, _ in ollama.asked if p in ("/api/generate", "/api/chat")]) == 1
    # And the message is there to be sent again, with the reason below it.
    asked, answer = gw.engine.messages[-2:]
    assert asked["content"] == "Hello"
    assert answer["ending"]["how"] == "failed" and "dory9" in answer["ending"]["text"]


def test_stop_cancels_the_load_its_message_began(gw, ollama) -> None:
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: "/api/generate" in [path for path, _ in ollama.asked])
    gw.abort_generation()
    assert turn.ends_within(2)
    _until(lambda: ollama.hung_up == ["/api/generate"])
    assert gw.memory_status()["models"] == []


def test_a_stop_that_comes_as_the_load_is_called_off_is_no_failure(gw, ollama, monkeypatch) -> None:
    # The person's own Stop stood in the chat as something that went wrong, in red: "Loading Big was
    # cancelled, so there is no answer." The load was gone by the time the message looked.
    look, done = gw._in_memory, []

    def looks(spec: str):
        if not done and "/api/generate" in [path for path, _ in ollama.asked]:
            gw._stop(gw.engine)
            done.append(gw.unload_model("big"))
        return look(spec)

    ollama.can_load.clear()
    monkeypatch.setattr(gw, "_in_memory", looks)
    turn = Turn(gw)
    assert turn.ends_within(10) and done  # with all that comes before the Stop
    assert "error" not in [kind for kind, _ in turn.events]
    assert gw.engine.messages[-1]["ending"]["how"] == "stopped"


def test_stop_leaves_a_load_alone_that_the_person_began(gw, ollama) -> None:
    ollama.can_load.clear()
    gw.load_model("big")
    turn = Turn(gw)
    _until(lambda: turn.events)
    gw.abort_generation()
    assert turn.ends_within(2)
    assert [m["state"] for m in gw.memory_status()["models"]] == ["loading"]


def test_unload_right_away_also_after_a_stop_before_the_first_word(gw, ollama) -> None:
    # The load asks for half an hour, because what comes next asks for less. After a Stop between
    # the two nothing came next.
    gw.engine.client.keep_alive = 0
    ollama.can_answer.clear()
    turn = Turn(gw)
    _until(lambda: any(path == "/api/chat" for path, _ in ollama.asked))
    gw.abort_generation()
    assert turn.ends_within(2)
    _until(lambda: ollama.loaded == {})


@pytest.mark.parametrize("takes", [0.1, 0.2, 0.3])
def test_a_slow_ollama_is_given_time_to_say_what_is_loaded(gw, ollama, monkeypatch, takes) -> None:
    # Taken for one that never says, it was asked for the chat's name at once: that loads the
    # model all the same, but nobody can see it or cancel it. And whatever time its answer takes,
    # it is heard: when it came between two looks each time, the message waited for ever.
    monkeypatch.setattr("cagentic.model_memory.PATIENCE", 0.05)
    slowly = OllamaClient.loaded_models

    def loaded_models(self, *a, **kw):
        time.sleep(takes)
        return slowly(self, *a, **kw)

    monkeypatch.setattr(OllamaClient, "loaded_models", loaded_models)
    turn = Turn(gw)
    assert turn.ends_within(10)
    assert [d["state"] for k, d in turn.events if k == "model"][-1:] == ["ready"]
    assert turn.text("delta") == "Hello there."


def test_an_answer_just_after_the_look_gave_up_is_not_taken_for_none(
    gw, ollama, monkeypatch
) -> None:
    # A busy Ollama said what is loaded in the moment after we had stopped waiting for it. That
    # counted as a server that never says, so the model was asked at once: it loaded all the same,
    # but nobody could see it or cancel it.
    status, late = gw.model_memory.status, [True]

    def just_missed(wait: bool = True) -> dict:
        said = status(wait)
        return {**said, "models": [], "ollama": "slow"} if late and late.pop() else said

    monkeypatch.setattr(gw.model_memory, "status", just_missed)
    turn = Turn(gw)
    assert turn.ends_within(10)
    assert [d["state"] for k, d in turn.events if k == "model"][-1:] == ["ready"]


@pytest.mark.parametrize("load_began", [False, True], ids=["before the load", "in the load"])
def test_an_ollama_that_has_stopped_answering_is_what_the_message_waits_for(
    gw, ollama, monkeypatch, load_began
) -> None:
    # "Loading X into memory" stood there for as long as Ollama hung, with not a byte of it on the
    # way. Before the load nothing was told at all, and the page took that for loading.
    monkeypatch.setattr("cagentic.model_memory.PATIENCE", 0.05)
    monkeypatch.setattr("cagentic.model_memory.SILENT_AFTER", 0.2)
    answers, ask = threading.Event(), OllamaClient.loaded_models

    def loaded_models(self, *a, **kw):
        assert load_began and not ollama.asked or answers.wait(10)
        return ask(self, *a, **kw)

    gw.engine.client.list_models_detailed()  # as the page has when it opens
    ollama.can_load.clear()
    monkeypatch.setattr(OllamaClient, "loaded_models", loaded_models)
    monkeypatch.setattr(OllamaClient, "_show", lambda *_a, **_k: answers.wait(10) and {})
    turn = Turn(gw)

    def told() -> list[str]:
        said = [d["waits_for"] or d["state"] for k, d in turn.events if k == "model"]
        return [now for now, before in zip(said, ["", *said]) if now != before]

    _until(lambda: told()[-1:] == ["silent"])
    answers.set(), ollama.can_load.set()
    assert turn.ends_within(10)
    assert [now for now in told() if now != "loading"] == ["silent", "ready"]
    assert turn.text("delta") == "Hello there."


def test_a_load_cancelled_in_the_menu_is_not_begun_again(gw, ollama) -> None:
    # The message was sent all the same, which loads the model once more, now unseen.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: "model" in [k for k, _ in turn.events])
    gw.unload_model("big")
    assert turn.ends_within(2)
    assert "cancelled" in turn.text("error")
    assert ollama.chats() == []


def test_cancel_pressed_twice_during_the_load_ends_the_wait(gw, ollama) -> None:
    # The second press was an Unload of a model that wasn't there. It waited for the reply to end,
    # and the reply for that to be over: for ever, with "Unloading" in the menu.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: "/api/generate" in [path for path, _ in ollama.asked])
    gw.unload_model("big")
    gw.unload_model("big")
    assert turn.ends_within(3)
    assert "cancelled" in turn.text("error")
    _until(lambda: gw.memory_status()["models"] == [])
    assert ollama.chats() == [] and ollama.loads == []


def _as_soon_as_it_is_in(gw, monkeypatch, act) -> None:
    """Do *act* between the end of a load and the moment the message that waits for it looks."""
    look, done = gw._in_memory, []

    def looks(spec: str):
        found = look(spec)
        if done or found[0].get("state") != "loaded":
            return found
        done.append(act())
        return look(spec)

    monkeypatch.setattr(gw, "_in_memory", looks)


def test_unload_pressed_as_the_load_ends_waits_for_the_answer(gw, ollama, monkeypatch) -> None:
    # The unload waited for the reply, and the reply for the model to be anything but "unloading".
    _as_soon_as_it_is_in(gw, monkeypatch, lambda: gw.unload_model("big"))
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    _until(lambda: ollama.loaded == {})


def test_a_model_pushed_out_as_the_load_ends_was_not_cancelled(gw, ollama, monkeypatch) -> None:
    # By "ollama run" in a terminal, say: "Loading big was cancelled", which nobody had done.
    _as_soon_as_it_is_in(gw, monkeypatch, lambda: ollama.loaded.clear())
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert turn.text("error") == "" and turn.text("delta") == "Hello there."
    assert ollama.loads == ["big", "big"]


def test_a_model_chosen_during_the_load_answers_instead(gw, ollama) -> None:
    # Somebody who has waited two minutes for one model and picks another wants an answer from
    # that one, not first the whole load and then the reply of the model they gave up on.
    ollama.can_load.clear()
    turn = Turn(gw)
    _until(lambda: "model" in [k for k, _ in turn.events])
    chosen = gw.set_model("eyes")
    assert "after_reply" not in chosen
    _until(lambda: ollama.hung_up == ["/api/generate"])
    ollama.can_load.set()
    assert turn.ends_within(20)
    told = [(d["state"], d["name"]) for k, d in turn.events if k == "model"]
    assert list(dict.fromkeys(told)) == [("loading", "Big"), ("loading", "Eyes"), ("ready", "Eyes")]
    assert [c["model"] for c in ollama.chats()] == ["eyes"]


def test_a_load_that_the_first_choice_began_ends_with_the_second(gw, ollama) -> None:
    # Choosing a model loads it, and a message sent then only waits for that load. It wasn't the
    # message's own, so it went on when another model was picked: "Waiting for another model to
    # finish loading", two minutes long, for one that nobody wanted any more.
    ollama.can_load.clear()
    gw.model_memory.load("big")
    turn = Turn(gw)
    _until(lambda: "model" in [k for k, _ in turn.events])
    assert "after_reply" not in gw.set_model("eyes")
    _until(lambda: ollama.hung_up == ["/api/generate"])
    ollama.can_load.set()
    assert turn.ends_within(20)
    assert [c["model"] for c in ollama.chats()] == ["eyes"]


def test_a_model_is_not_deleted_from_under_its_reply(gw, ollama) -> None:
    # Only the chosen model was protected. With another one picked for the next message, the one
    # still writing could be deleted: it was freed in the middle of a sentence.
    assert Turn(gw, "What is a comet?").ends_within(20)  # named after this, and not after the next
    ollama.can_answer.clear()
    turn = Turn(gw, "And now a long story")
    _until(lambda: len(ollama.chats()) == 2)
    assert gw.set_model("eyes") == {"model": "eyes", "after_reply": True}
    for model in ("big", "eyes"):  # the second is what a message sent now would be answered by
        said, status = gw.delete_local_model(model)
        assert status == 409 and "message is being answered" in said["error"]
    assert "big" in ollama.loaded and "big" in ollama.models
    ollama.can_answer.set()
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    assert gw.delete_local_model("big")[1] == 200
    assert "big" not in ollama.models and gw._model_spec == "eyes"


def test_a_model_is_not_deleted_from_under_a_reply_in_another_chat(gw, ollama) -> None:
    gw.set_model("eyes")
    ollama.can_answer.clear()
    writing = Turn(gw)
    _until(lambda: any(body["model"] == "eyes" for body in ollama.chats()))
    gw.new_chat()
    gw.set_model("big")
    said, status = gw.delete_local_model("eyes")
    assert status == 409 and "message is being answered" in said["error"]
    assert "eyes" in ollama.models
    ollama.can_answer.set()
    assert writing.ends_within(20) and writing.text("delta") == "Hello there."
    assert gw.delete_local_model("eyes")[1] == 200
    assert "eyes" not in ollama.models and gw._model_spec == "big"


def test_a_server_that_does_not_say_what_is_loaded_is_simply_asked(gw, ollama, monkeypatch) -> None:
    # /host can point at something that only speaks Ollama's chat, such as a proxy.
    monkeypatch.setattr(ollama, "tells_loaded", False)
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert "model" not in [k for k, _ in turn.events]
    assert turn.text("delta") == "Hello there."


# -- the name of a new chat ------------------------------------------------------------------


def _named(ollama) -> int:
    return sum("short title" in str(b.get("messages")) for _, b in ollama.asked)


def test_a_slow_model_does_not_hold_the_reply_up_with_a_name(gw, ollama, monkeypatch) -> None:
    # The name comes before the reply and took as long as it took: a whole request of waiting
    # more, for a line in the sidebar.
    monkeypatch.setattr(gateway_module, "TITLE_PATIENCE", 0.2)
    ollama.can_answer.clear()
    turn = Turn(gw, "What is a comet?")
    _until(lambda: ollama.hung_up == ["/api/chat"])
    ollama.can_answer.set()
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    assert dict(turn.events)["chat_titled"]["title"] == "What is a comet?"

    # It got none for good, and neither did any later chat with that model.
    _until(lambda: gw.session["title"] == "A short name")
    assert sessions.load(gw.session["id"])["title"] == "A short name"
    assert "Hello there." in str(ollama.asked[-1]), "named after what it is about by now"

    # It would only be the same again: the next chat doesn't wait for one before its reply.
    gw.new_chat()
    ollama.asked.clear()
    turn = Turn(gw, "How does a star begin?")
    assert turn.ends_within(20)
    titles = [d["title"] for k, d in turn.events if k == "chat_titled"]
    assert titles == ["How does a star begin?"]
    _until(lambda: gw.session["title"] == "A short name")
    assert _named(ollama) == 1
    # What the model reads ahead once the name is there can be the last thing it was asked.
    first = next(body for path, body in ollama.asked if path == "/api/chat")
    assert "short title" not in str(first["messages"]), "the name was asked for before the reply"


@pytest.fixture
def named_late(gw, ollama):
    """A chat with a slow model. Its reply is there, and its name is being thought of."""
    gw._slow_to_name.add(gw._spec_of(gw.engine))
    ask = gw._ask_title

    def slowly(*args):
        gw._ask_title = ask
        ollama.can_answer.clear()
        return ask(*args)

    gw._ask_title = slowly
    assert Turn(gw, "What is a comet?").ends_within(20)
    _until(lambda: _named(ollama) == 1)
    return gw.session["id"]


def test_the_page_is_told_that_a_name_is_on_its_way_and_when_it_has_come(
    gw, ollama, named_late
) -> None:
    told = gw.beside(named_late)
    assert told["naming"] and told["named"] == 0
    gw.new_chat()  # also when the chat has been left meanwhile
    ollama.can_answer.set()
    _until(lambda: not gw.beside(named_late)["naming"])
    assert gw.beside(named_late)["named"] == 1
    assert {c["id"]: c["title"] for c in gw.list_chats()}[named_late] == "A short name"


def test_a_message_goes_before_the_name_of_its_chat(gw, ollama, named_late) -> None:
    following = Turn(gw, "And a star?")
    _until(lambda: ollama.hung_up == ["/api/chat"])
    ollama.can_answer.set()
    assert following.ends_within(20) and following.text("delta") == "Hello there."
    _until(lambda: gw.session["title"] == "A short name")
    assert _named(ollama) == 2  # asked again, once the reply was there


def test_a_name_that_comes_late_does_not_replace_the_persons_own(gw, ollama, named_late) -> None:
    gw.rename_chat(named_late, "Mine")
    ollama.can_answer.set()
    _until(lambda: not gw.beside(named_late)["naming"])
    assert gw.session["title"] == sessions.load(named_late)["title"] == "Mine"


def test_a_stopped_reply_is_not_followed_by_a_request_for_a_name(gw, ollama) -> None:
    gw._slow_to_name.add(gw._spec_of(gw.engine))
    ollama.can_answer.clear()
    turn = Turn(gw, "What is a comet?")
    _until(lambda: ollama.chats())
    gw.abort_generation()
    assert turn.ends_within(20)
    ollama.can_answer.set()
    assert not gw.beside(gw.session["id"])["naming"] and _named(ollama) == 0
    # The next reply that comes to its end is another chance.
    assert Turn(gw, "And a star?").ends_within(20)
    _until(lambda: gw.session["title"] == "A short name")


def test_an_echo_of_the_message_is_no_name(gw, ollama, monkeypatch) -> None:
    # Muse Glimmer 1.5 called "look around my computer" "Look Around My Computer" (Dec 2026).
    answers = iter(["Look Around My Computer.", "Files on the desktop"])
    monkeypatch.setattr(gateway_module, "ask_briefly", lambda *a, **k: next(answers))
    assert Turn(gw, "look around my computer").ends_within(20)
    _until(lambda: gw.session["title"] == "Files on the desktop")


def test_a_chat_without_a_name_gets_one_after_the_app_was_closed(gw, ollama) -> None:
    # Which chats had none was forgotten with the app, and those kept the message for good.
    gw._slow_to_name.add(gw._spec_of(gw.engine))
    ollama.can_answer.clear()
    turn = Turn(gw, "What is a comet?")
    _until(lambda: ollama.chats())
    gw.abort_generation()
    assert turn.ends_within(20)
    ollama.can_answer.set()
    for chat in gw._all_chats():
        chat.unnamed = ""
    assert Turn(gw, "And how far away are they?").ends_within(20)
    _until(lambda: gw.session["title"] == "A short name")


def test_three_words_are_named_after_the_reply_and_again_after_a_longer_message(gw, ollama) -> None:
    # "Write a poem" is too short to name a chat after, so it was called that for good.
    turn = Turn(gw, "Write a poem")
    assert turn.ends_within(20)
    assert [d["title"] for k, d in turn.events if k == "chat_titled"] == ["Write a poem"]
    _until(lambda: gw.session["title"] == "A short name")
    assert _named(ollama) == 1 and "Hello there." in str(
        next(b for _, b in ollama.asked if "short title" in str(b.get("messages")))
    )
    _until(lambda: not gw.beside(gw.session["id"])["naming"])
    assert Turn(gw, "Now one about the sea in winter").ends_within(20)
    assert _named(ollama) == 2 and gw.session["title"] == "A short name"
    assert Turn(gw, "And one about the hills in summer").ends_within(20)
    assert _named(ollama) == 2


def test_an_attachment_is_in_the_name_without_its_path(gw, ollama) -> None:
    gw.session["id"] = "abc"
    asked = 'What is @.cagentic/uploads/abc/cat.png and @".cagentic/uploads/abc/dog.png"?'
    assert Turn(gw, asked).ends_within(20)
    [ask] = [b for _, b in ollama.asked if "short title" in str(b.get("messages"))]
    assert "What is cat.png and dog.png?" in ask["messages"][-1]["content"]


@pytest.fixture
def cloud(gw, monkeypatch):
    """The same chat on a cloud model, which can be asked two things at once."""
    monkeypatch.setattr(anthropic_client, "_API_URL", "")  # the stand-in's; put back afterwards
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    with CloudServices() as services:
        services.anthropic()
        gw.set_model("anthropic:claude-opus-5-6")
        yield services


def _names_it_when(gate: threading.Event):
    def reply(body: dict) -> list[tuple]:
        if "short title" not in str(body["messages"]):
            return [say("A ball of ice.")]
        gate.wait(5)
        return [say("About comets")]

    return reply


def test_a_cloud_model_answers_while_it_thinks_of_a_name(gw, cloud) -> None:
    """Each of the current ones thinks about any question, and the first reply of every chat waited
    for that, up to five seconds, for a line in the sidebar."""
    thought = threading.Event()
    cloud.otherwise = _names_it_when(thought)
    turn = Turn(gw, "What is a comet?")
    _until(lambda: turn.text("delta") == "A ball of ice.")
    assert gw.session["title"] == "What is a comet?"
    thought.set()
    assert turn.ends_within(20)
    assert [d["title"] for k, d in turn.events if k == "chat_titled"][-1] == "About comets"
    assert sessions.load(gw.session["id"])["title"] == "About comets"
    # Both were paid for, and only the reply was on the bill.
    one = estimate_cost({"input": 1200, "output": 34}, "anthropic:claude-opus-5-6", {})
    assert gw.engine.cost_report()["spent"] == pytest.approx(2 * one)


def test_the_name_is_shown_while_the_cloud_model_still_thinks(gw, cloud) -> None:
    # That can take a minute without an event, and the name was shown with the next one.
    speak = threading.Event()

    def reply(body: dict) -> list[tuple]:
        if "short title" in str(body["messages"]):
            return [say("About comets")]
        speak.wait(5)
        return [say("A ball of ice.")]

    cloud.otherwise = reply
    turn = Turn(gw, "What is a comet?")
    _until(lambda: ("chat_titled", "About comets") in [(k, d.get("title")) for k, d in turn.events])
    assert turn.text("delta") == ""
    speak.set()
    assert turn.ends_within(5) and turn.text("delta") == "A ball of ice."


def test_a_name_that_takes_long_does_not_hold_the_end_of_the_reply_up(
    gw, cloud, monkeypatch
) -> None:
    monkeypatch.setattr(gateway_module, "TITLE_PATIENCE", 0.3)
    thought = threading.Event()
    cloud.otherwise = _names_it_when(thought)
    began = time.monotonic()
    turn = Turn(gw, "What is a comet?")
    assert turn.ends_within(3) and time.monotonic() - began < 2
    assert gw.session["title"] == "What is a comet?"
    # What it thinks of is paid for, so it is used when it comes. It was thrown away.
    thought.set()
    _until(lambda: gw.session["title"] == "About comets")
    assert sessions.load(gw.session["id"])["title"] == "About comets"
    assert sum("short title" in str(b["messages"]) for b in cloud.asked) == 1


# -- what the model learns from a chat ---------------------------------------------------------


def _reads_the_chat(ollama) -> list[dict]:
    return [b for _, b in ollama.asked if "You look after the long-term memory" in str(b)]


@pytest.fixture
def learning(gw, ollama, monkeypatch):
    """A chat whose last message was some time ago: a pass has begun that takes long to answer."""
    monkeypatch.setattr(learn, "LEARN_EVERY_TURNS", 2)
    gw.engine.learning = True
    assert Turn(gw, "I have a dog").ends_within(20)
    ollama.can_learn.clear()
    monkeypatch.setattr(learn, "QUIET_SECONDS", 0.0)
    assert Turn(gw, "She is called Rex").ends_within(20)
    _until(lambda: _reads_the_chat(ollama))
    monkeypatch.setattr(learn, "QUIET_SECONDS", 3600.0)
    assert learn.passes.using()


def test_a_message_does_not_wait_for_what_the_model_learns_from_the_last(
    gw, ollama, learning
) -> None:
    # A local model answers one at a time, and this one was busy thinking about the last answer.
    following = Turn(gw, "And how old is she?")
    assert following.ends_within(20)
    assert following.text("delta") == "Hello there."
    _until(lambda: "/api/chat" in ollama.hung_up)
    [passed] = _reads_the_chat(ollama)
    assert passed["think"] is False  # it only has to fill in a form


@pytest.mark.parametrize(
    "need",
    [
        lambda gw: gw.unload_model("big"),
        lambda gw: gw.load_model("small"),
        lambda gw: gw.delete_local_model("big"),
    ],
    ids=["unload", "load another", "delete"],
)
def test_memory_does_not_wait_for_it_either(gw, ollama, learning, need) -> None:
    began = time.monotonic()
    need(gw)
    _until(lambda: "/api/chat" in ollama.hung_up and "big" not in ollama.loaded)
    assert time.monotonic() - began < 2


def test_unload_right_away_waits_for_it_and_does_not_load_twice(gw, ollama, monkeypatch) -> None:
    monkeypatch.setattr(learn, "LEARN_EVERY_TURNS", 1)
    gw.update_settings({"tuning": {"keep_alive": 0}})
    gw.engine.learning = True
    ollama.can_learn.clear()
    assert Turn(gw).ends_within(20)
    _until(lambda: _reads_the_chat(ollama))
    time.sleep(0.4)
    assert ollama.loaded  # it reads the chat, and would have been loaded again for that
    ollama.can_learn.set()
    _until(lambda: not ollama.loaded)
    assert ollama.loads == ["big"]


def test_a_message_and_a_pass_that_waits_for_quiet_do_not_wait_for_each_other(
    gw, ollama, monkeypatch
) -> None:
    # With "Unload right away" a model stays for the pass that is about to begin. While another
    # chat's message waited to have its own model loaded that pass didn't begin, the model stayed
    # all the same, and the message waited for it to go.
    monkeypatch.setattr(learn, "LEARN_EVERY_TURNS", 1)
    monkeypatch.setattr(hardware, "has_room_beside", lambda *_a, **_kw: False)
    gw.update_settings({"tuning": {"keep_alive": 0}})
    gw.engine.learning = True
    ollama.can_answer.clear()
    first = Turn(gw)
    _until(ollama.chats)
    gw.new_chat()
    gw.set_model("small")
    second = Turn(gw)
    _until(lambda: ("model", "queued") in [(k, d.get("state")) for k, d in second.events])
    ollama.can_answer.set()
    assert first.ends_within(20) and second.ends_within(20)
    assert second.text("delta") == "Hello there."


def test_a_pass_that_unload_ended_does_not_begin_again(gw, ollama, learning) -> None:
    gw.unload_model("big")
    _until(lambda: not ollama.loaded and learn.passes.thread is None)
    assert len(_reads_the_chat(ollama)) == 1 and ollama.loads == ["big"]
    # Nothing is lost: it is read when there is a reply again.
    assert len(storage.list_values(learn.NAMESPACE)) == 1


# -- reading ahead ------------------------------------------------------------------------------


def _read_ahead(ollama) -> list[dict]:
    """The requests that nobody has sent a message for."""
    asked = [body for path, body in ollama.asked if path == "/api/chat"]
    return [body for body in asked if body["options"].get("num_predict") == 1]


def _in_memory(gw, ollama) -> None:
    gw.load_model("big")
    _until(lambda: ollama.loaded and gw.memory_status()["models"][0]["state"] == "loaded")


def _has_been_read(ollama, times: int = 1) -> None:
    _until(lambda: len(_read_ahead(ollama)) == times and ollama.frees_at)
    time.sleep(0.05)


def test_what_a_message_comes_with_is_read_before_it_is_sent(gw, ollama) -> None:
    """With the first message after a load the model began to read its instructions: 7,500 tokens,
    55 seconds on a processor. Only the message itself is left to read now."""
    _in_memory(gw, ollama)
    said = [dict(m) for m in gw.engine.messages]
    gw.read_ahead(gw._open)
    _has_been_read(ollama)
    assert gw.engine.messages == said and not any(gw.engine._usage.values())
    assert Turn(gw, "Which day is it?").ends_within(20)
    [early], asked = _read_ahead(ollama), ollama.chats()[-1]
    assert (
        early["messages"][:-1] == asked["messages"][:-1] and asked["messages"][-1]["role"] == "user"
    )
    for body in (early, asked):
        body["options"].pop("num_predict")  # one word here, there as many as there is room for
    for part in ("tools", "options", "think", "truncate"):
        assert early.get(part) == asked.get(part), part


def test_the_last_answer_is_read_ahead_as_well(gw, ollama) -> None:
    """The next message comes with it, and without the thoughts that led there."""
    assert Turn(gw).ends_within(20)
    gw.read_ahead(gw._open)
    _has_been_read(ollama)
    assert Turn(gw, "And now?").ends_within(20)
    [early], asked = _read_ahead(ollama), ollama.chats()[-1]
    assert [m["role"] for m in early["messages"]] == ["system", "user", "assistant", "user"]
    assert early["messages"][:-1] == asked["messages"][:-1]


def test_it_waits_until_the_reply_before_it_is_saved(gw, ollama) -> None:
    """The page asks when the reply ends, and the chat was still being put away: nothing was read."""
    assert Turn(gw).ends_within(20)
    chat = gw._open
    assert chat.lock.acquire(timeout=5)
    gw.read_ahead(chat)
    time.sleep(0.3)
    assert not _read_ahead(ollama)
    chat.lock.release()
    _has_been_read(ollama)


def test_a_message_does_not_wait_for_it(gw, ollama) -> None:
    ollama.one_at_a_time = True
    _in_memory(gw, ollama)
    ollama.can_answer.clear()  # it takes long to read all that
    gw.read_ahead(gw._open)
    _until(lambda: _read_ahead(ollama))
    message = Turn(gw)
    _until(lambda: ollama.hung_up == ["/api/chat"])
    ollama.can_answer.set()
    assert message.ends_within(20) and message.text("delta") == "Hello there."


@pytest.mark.parametrize(
    "need",
    [
        lambda gw: gw.unload_model("big"),
        lambda gw: gw.load_model("small"),
        lambda gw: gw.delete_local_model("big"),
        lambda gw: gw.set_model("small"),
        lambda gw: gw.stop(),
    ],
    ids=["unload", "load another", "delete", "choose another", "quit"],
)
def test_nothing_waits_for_it(gw, ollama, need) -> None:
    _in_memory(gw, ollama)
    ollama.can_answer.clear()
    gw.read_ahead(gw._open)
    _until(lambda: _read_ahead(ollama))
    assert not gw._in_use("big")  # nor is anything refused because of it
    began = time.monotonic()
    need(gw)
    _until(lambda: ollama.hung_up == ["/api/chat"])
    assert time.monotonic() - began < 2


def _nothing_is_read(gw, ollama) -> bool:
    gw.read_ahead(gw._open)
    _until(lambda: gw._ahead._call is None)
    return not _read_ahead(ollama)


def test_it_never_loads_a_model(gw, ollama) -> None:
    assert _nothing_is_read(gw, ollama) and not ollama.loads
    _in_memory(gw, ollama)
    gw.update_settings({"tuning": {"num_ctx": 16384}})  # which the next message loads it again for
    assert _nothing_is_read(gw, ollama) and ollama.loads == ["big"]


def test_it_keeps_away_while_a_model_here_is_at_work(gw, ollama) -> None:
    """A model keeps what it has read of one chat. Between two steps of a reply the other one's
    would have been there, and the reply had to read its own again."""
    ollama.can_answer.clear()
    reply = Turn(gw)
    _until(lambda: ollama.loaded)
    shown = gw._open
    gw.new_chat()
    assert gw._open is not shown and _nothing_is_read(gw, ollama)
    ollama.can_answer.set()
    assert reply.ends_within(20)
    assert not _nothing_is_read(gw, ollama)


def test_nor_while_a_routine_is(gw, ollama) -> None:
    _in_memory(gw, ollama)
    ollama.can_work.clear()
    routine = Routine(gw)
    _until(lambda: ollama.worked())
    assert _nothing_is_read(gw, ollama)
    ollama.can_work.set()
    assert routine.ends_within(20)


def test_it_leaves_alone_how_long_the_model_stays(gw, ollama) -> None:
    gw.update_settings({"tuning": {"keep_alive": -1}})
    _in_memory(gw, ollama)
    assert (ollama.url, "big") not in ollama_client.models_asked_for()  # quitting leaves it there
    gw.read_ahead(gw._open)
    _has_been_read(ollama)
    assert "keep_alive" not in _read_ahead(ollama)[0]
    assert (ollama.url, "big") not in ollama_client.models_asked_for()


def test_a_chat_that_has_to_be_shortened_first_is_left(gw, ollama) -> None:
    """What is sent of it depends on the message."""
    assert Turn(gw).ends_within(20)
    gw.engine.messages[1:1] = [
        {"role": role, "content": "word " * 9000} for role in ("user", "assistant") * 4
    ]
    assert _nothing_is_read(gw, ollama)


def test_the_newest_chat_is_the_one_that_is_read(gw, ollama) -> None:
    _in_memory(gw, ollama)
    ollama.can_answer.clear()
    first = gw._open
    gw.read_ahead(first)
    _until(lambda: _read_ahead(ollama))
    gw.read_ahead(first)  # the next key: it goes on
    time.sleep(0.05)
    assert not ollama.hung_up and len(_read_ahead(ollama)) == 1
    gw.new_chat()
    gw.engine.messages.append({"role": "user", "content": "In the other one"})
    gw.read_ahead(gw._open)
    _until(lambda: len(_read_ahead(ollama)) == 2)
    _until(lambda: ollama.hung_up == ["/api/chat"])
    assert "In the other one" in str(_read_ahead(ollama)[1])


# -- what nobody sits waiting for --------------------------------------------------------------


def test_a_long_wait_in_a_terminal_says_what_goes_on(gw, monkeypatch) -> None:
    # It said "thinking · prompt-eval" and "check VRAM in /diag", also of a model in the cloud.
    lines: list[ui.Spinner] = []

    class Line(ui.Spinner):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            lines.append(self)

    monkeypatch.setattr(ui, "Spinner", Line)
    assert Turn(gw).ends_within(20)
    reads = "reading the whole chat"
    said = [lines[0]._current_label(seconds) for seconds in (3, 20, 90)]
    assert said == ["thinking", reads, f"{reads} · Ctrl+C stops it"]

    lines.clear()
    monkeypatch.setattr(providers, "sent_to", lambda _spec: "openai")
    assert Turn(gw).ends_within(20)
    assert [lines[0]._current_label(seconds) for seconds in (3, 20)] == [
        "thinking",
        "still thinking",
    ]


class Routine:
    """One that is due, run on the monitor's thread."""

    def __init__(self, gw: Gateway, asked: bool = True) -> None:
        self.said: str | None = None
        self.error = ""
        self.thread = threading.Thread(target=self._run, args=(gw, asked), daemon=True)
        self.thread.start()

    def _run(self, gw: Gateway, asked: bool) -> None:
        try:
            # Asked for by hand, it doesn't wait for minutes of silence after a message.
            routine = {"id": "u1", "name": "Morning", "prompt": "ERRAND: plan my day"}
            self.said = gw._run_proactive_routine({**routine, "asked": asked})
        except Exception as exc:
            self.error = str(exc)

    ends_within = Turn.ends_within


def test_a_routine_loads_its_model_where_it_can_be_seen_and_cancelled(gw, ollama) -> None:
    # It was loaded unseen: the menu said that nothing was in memory while 36 GB went there.
    ollama.can_load.clear()
    routine = Routine(gw)
    _until(lambda: "/api/generate" in [path for path, _ in ollama.asked])
    assert [m["state"] for m in gw.memory_status()["models"]] == ["loading"]
    gw.unload_model("big")
    assert routine.ends_within(3)
    assert routine.said is None and "unloaded" in routine.error
    _until(lambda: ollama.hung_up == ["/api/generate"])
    assert ollama.worked() == []
    ollama.can_load.set()

    following = Routine(gw)
    assert following.ends_within(20)
    assert following.said == "All done."
    assert ollama.loads == ["big"]


def test_loading_the_model_a_routine_is_loading_ends_neither(gw, ollama) -> None:
    ollama.can_load.clear()
    routine = Routine(gw)
    _until(lambda: [m["state"] for m in gw.memory_status()["models"]] == ["loading"])
    gw.load_model("big")
    ollama.can_load.set()
    assert routine.ends_within(20)
    assert routine.said == "All done." and ollama.hung_up == []
    assert ollama.loads == ["big"]


def test_a_routine_pushes_no_other_model_out(gw, ollama, monkeypatch) -> None:
    ollama.loaded = {"small": 8192}  # somebody uses it, here or in another program
    routine = Routine(gw, asked=False)
    assert routine.ends_within(20)
    assert routine.said is None and not routine.error  # it is due again in a minute
    assert ollama.loaded == {"small": 8192}

    monkeypatch.setattr(gateway_module, "ROUTINE_PATIENCE", 0)
    late = Routine(gw, asked=False)
    assert late.ends_within(20)
    assert late.error == "Small stayed in memory, so Big wasn't loaded for it."

    ollama.loaded = {}
    free = Routine(gw)
    assert free.ends_within(20)
    assert free.said == "All done."


def test_run_now_waits_for_no_model_to_leave(gw, ollama) -> None:
    # "Starting…" stood there for up to two hours, as long as any other model was in memory.
    ollama.loaded = {"small": 8192}
    routine = Routine(gw)
    assert routine.ends_within(20)
    assert routine.said == "All done." and ollama.loads == ["big"]


def test_a_message_goes_before_a_routine(gw, ollama) -> None:
    # A local model answers one after the other: each step of the routine came first.
    ollama.can_work.clear()
    routine = Routine(gw)
    _until(lambda: ollama.worked())
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    _until(lambda: ollama.hung_up == ["/api/chat"])
    ollama.can_work.set()
    assert routine.ends_within(20)
    assert routine.said == "All done."  # it was asked again, after the reply
    assert ollama.loads == ["big"]


def test_a_routine_ends_for_a_message_to_another_model(gw, ollama) -> None:
    ollama.can_work.clear()
    routine = Routine(gw)
    _until(lambda: ollama.worked())
    gw.set_model("eyes")
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert routine.ends_within(3)
    assert routine.said is None and not routine.error  # due again, with the model in use by then
    ollama.can_work.set()
    time.sleep(0.3)
    assert ollama.loads == ["big", "eyes"]


def test_a_routine_that_ends_does_not_speak_for_the_waiting_message(gw, ollama) -> None:
    # Its end took back that the chat is still waiting for its model, so another choice was said
    # to count from the next message on, and answered this one.
    ollama.can_load.clear()
    routine = Routine(gw)
    _until(lambda: ollama.asked)
    gw.set_model("eyes")
    turn = Turn(gw)
    assert routine.ends_within(3)
    _until(lambda: "model" in [k for k, _ in turn.events])
    assert "after_reply" not in gw.set_model("small")
    ollama.can_load.set()
    assert turn.ends_within(20)
    assert [c["model"] for c in ollama.chats()] == ["small"]


def test_what_a_routine_has_changed_is_told_however_it_ends(gw, ollama) -> None:
    note = {"name": "note_write", "arguments": {"name": "plan", "content": "Call Ada"}}
    ollama.work_calls = [[{"function": note}]]
    routine = Routine(gw)
    _until(lambda: len(ollama.worked()) == 2)
    gw.unload_model("big")
    assert routine.ends_within(3)
    assert routine.said and "Changes made:" in routine.said and "plan" in routine.said


def _start_helper(gw, ollama) -> None:
    """A chat in which the model has just sent a helper off."""
    gw.engine.state.permissions["agent_call_async"] = "always"
    ollama.can_work.clear()
    helper = {"name": "agent_call_async", "arguments": {"prompt": "ERRAND: read it all"}}
    ollama.tool_calls = [{"function": helper}]
    assert Turn(gw).ends_within(20)
    _until(lambda: ollama.worked())


def test_a_message_goes_before_a_helper(gw, ollama) -> None:
    _start_helper(gw, ollama)
    following = Turn(gw, "And now?")
    assert following.ends_within(20)
    assert following.text("delta") == "Hello there."
    _until(lambda: ollama.hung_up == ["/api/chat"])
    ollama.can_work.set()
    _until(lambda: not gw._errands)
    last = Turn(gw, "Well?")
    assert last.ends_within(20)
    assert "All done." in str(ollama.chats()[-1]["messages"])


def _call(name: str, **arguments) -> list[dict]:
    return [{"function": {"name": name, "arguments": arguments}}]


def _reply_with_a_helper(gw, ollama, *steps: list[dict]) -> Turn:
    """A reply that sends a helper off and then takes these *steps*."""
    ollama.one_at_a_time = True
    gw.engine.state.permissions["agent_call_async"] = "always"
    ollama.can_work.clear()
    ollama.tool_calls = _call("agent_call_async", prompt="ERRAND: read it all")
    ollama.later_calls = list(steps)
    return Turn(gw)


def test_a_helper_does_not_get_between_two_steps_of_a_reply(gw, ollama, monkeypatch) -> None:
    # Ollama answers one request after the other. The reply stood still for as long as the whole
    # answer of the helper took, and that at every step.
    # On a slow computer such a small step is a long one, and then the helper may. It never ends here,
    # so a reply that waits for it doesn't either.
    monkeypatch.setattr(gateway_module, "LONG_STEP", 60.0)
    turn = _reply_with_a_helper(gw, ollama, _call("list_dir", path="."), _call("glob", pattern="*"))
    assert turn.ends_within(20), "it waits for the helper"
    assert turn.text("delta") == "Hello there."
    _until(lambda: ollama.worked())  # now it is the helper's turn


def test_a_helper_works_while_a_step_of_the_reply_takes_its_time(gw, ollama, monkeypatch) -> None:
    monkeypatch.setattr(gateway_module, "LONG_STEP", 0.1)
    turn = _reply_with_a_helper(gw, ollama, _call("sleep", seconds=2))
    _until(lambda: ollama.worked())
    assert not turn.ends_within(0)
    ollama.can_work.set()
    assert turn.ends_within(20)


def test_a_helper_is_not_held_back_for_ever(gw, ollama, monkeypatch) -> None:
    # A reply that asks again and again whether its helper is done would never hear that it is.
    monkeypatch.setattr(gateway_module, "HELD_BACK", 0.3)
    ollama.can_answer.clear()
    ollama.loaded["big"] = 32768
    turn = Turn(gw, "Is a heat pump loud?")
    _until(lambda: gw._needed_by_a_reply())
    with gw._background_errand(gw.session["id"]) as errand:
        assert errand._busy()
        began = time.monotonic()
        _until(lambda: not errand._busy())
        assert time.monotonic() - began >= 0.3
        assert errand._busy(), "the next one waits again"
    ollama.can_answer.set()
    assert turn.ends_within(20)
    assert not gw._needed_by_a_reply()


def test_a_helper_does_not_load_its_model_again(gw, ollama) -> None:
    _start_helper(gw, ollama)
    gw.unload_model("big")
    _until(lambda: not gw._errands and not ollama.loaded)
    # The chat hears of it from another thread, a moment after the helper has ended.
    _until(lambda: gw.engine.messages[-1].get("_job"))
    time.sleep(0.3)
    assert ollama.loads == ["big"]
    told = gw.engine.messages[-1]
    assert told["_job"]["status"] == "failed" and "unloaded" in told["content"]


def test_what_a_helper_found_stays_in_its_chat(gw, ollama) -> None:
    # It went in front of the next message of whichever chat was open: what a local model had
    # read for one chat was sent to the company that answers in another.
    gw.session["title"] = "Private"
    _start_helper(gw, ollama)
    private = gw.session["id"]
    gw.new_chat()
    ollama.can_work.set()
    _until(lambda: not gw._errands)
    assert Turn(gw, "Something else").ends_within(20)
    assert "All done." not in str(ollama.chats()[-1]["messages"])
    gw.load_chat(private)
    assert Turn(gw, "Well?").ends_within(20)
    assert "All done." in str(ollama.chats()[-1]["messages"])


def test_stop_also_ends_helpers_that_work_side_by_side(gw, ollama) -> None:
    # Each runs on a thread of its own, and the turn waited until the last one had done all of
    # its work.
    gw.engine.state.permissions["agent_call"] = "always"
    ollama.can_work.clear()
    ollama.tool_calls = [
        {
            "function": {
                "name": "agent_call",
                "arguments": {"prompt": f"ERRAND {n}", "tools": ["web"]},
            }
        }
        for n in range(2)
    ]
    turn = Turn(gw)
    _until(lambda: len(ollama.worked()) == 2)
    gw.abort_generation()
    assert turn.ends_within(3)
    assert len(ollama.worked()) == 2


def test_whoever_ends_a_call_also_ends_a_reply_that_comes_in_one_piece(ollama) -> None:
    # The summary of a long chat is asked for that way. After Stop, New chat or Quit, Ollama went on
    # writing it for nobody, and the next message waited behind that.
    ollama.can_answer.clear()
    call, client = hang_up.Call(), OllamaClient(ollama.url)

    def ask() -> None:
        with hang_up.on(call), contextlib.suppress(OllamaError):
            client.chat("big", [{"role": "user", "content": "Sum it up"}])

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    _until(lambda: len(ollama.chats()) == 1)
    call.hang_up()
    asking.join(3)
    assert not asking.is_alive()
    _until(lambda: ollama.hung_up == ["/api/chat"])


def test_a_summary_is_not_worth_loading_a_model(gw, ollama) -> None:
    ollama.loaded = {"small": 8192}
    chat = [{"role": "user", "content": "Hello"}]
    assert gw._summarize_compaction(chat, "big") is None
    assert ollama.loaded == {"small": 8192}
    ollama.loaded = {"big": 32768}
    assert gw._summarize_compaction(chat, "big") == "A short name"


# -- two chats at once ------------------------------------------------------------------------


def _elsewhere(gw: Gateway, message: str, model: str = "") -> Turn:
    """Leave the chat that is being answered, and ask something in a new one."""
    _until(gw._turn_lock.locked)
    gw.new_chat()
    if model:
        assert "error" not in gw.set_model(model)
    return Turn(gw, message)


def test_two_names_of_one_model_stand_in_one_line(gw, ollama) -> None:
    # "gemma4" and "gemma4:12b" are one file, and one model in memory. The second chat said
    # "Reading your message" for as long as the first one's answer took.
    ollama.models["also-big"], ollama.copy_of["also-big"] = ollama.models["big"], "big"
    assert Turn(gw, "Is a heat pump loud?").ends_within(20)
    ollama.one_at_a_time = True
    ollama.can_answer.clear()
    first, asked_in = Turn(gw, "And in winter?"), gw.session["id"]
    _until(lambda: ollama.line)
    second = _elsewhere(gw, "What is a comet made of?", model="also-big")
    _until(second.told)

    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert second.told()[0] == ("queued", asked_in)
    assert ollama.loads == ["big"]


def test_a_second_chat_says_whose_reply_comes_first(gw, ollama, monkeypatch) -> None:
    # Ollama answers one request after the other. The second chat said "Reading your message" for
    # as long as the first reply took. Its name counted as too slow, and no chat got one any more.
    monkeypatch.setattr(gateway_module, "TITLE_PATIENCE", 0.2)
    assert Turn(gw, "Is a heat pump loud?").ends_within(20)
    ollama.one_at_a_time = True
    ollama.can_answer.clear()
    first, asked_in = Turn(gw, "And in winter?"), gw.session["id"]
    _until(lambda: ollama.line)
    second = _elsewhere(gw, "What is a comet made of?")
    _until(second.told)
    assert second.told() == [("queued", asked_in)]
    [told] = [d for k, d in second.events if k == "model"]
    assert told["title"] == "A short name"
    time.sleep(2)  # far from what a busy Windows takes for the reply itself: 0.5 s was not less

    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert first.told() == [], "nobody came before the first one"
    assert second.told() == [("queued", asked_in), ("ready", "")]
    assert first.text("delta") == second.text("delta") == "Hello there."
    assert gw.session["title"] == "A short name"
    assert not gw._slow_to_name
    assert dict(second.events)["done"]["stats"]["seconds"] < 1.5, "that time was another reply's"


def test_stop_in_a_chat_that_waits_leaves_the_other_reply_alone(gw, ollama) -> None:
    ollama.one_at_a_time = True
    assert Turn(gw, "Is a heat pump loud?").ends_within(20)
    ollama.can_answer.clear()
    first = Turn(gw, "And in winter?")
    _until(lambda: ollama.line)
    second = _elsewhere(gw, "What is a comet made of?")
    _until(second.told)
    gw.abort_generation()
    assert second.ends_within(2)
    assert gw.engine.messages[-1] == {"role": "assistant", "content": "", "ending": STOPPED}
    assert not first.ends_within(0.2)
    ollama.can_answer.set()
    assert first.ends_within(20)
    assert first.text("delta") == "Hello there."


def test_a_model_given_up_in_the_line_is_not_loaded(gw, ollama, monkeypatch) -> None:
    # The first words typed have the model brought in, and with another chat being answered that
    # waits. For somebody who then chose another one it was loaded all the same as soon as that reply
    # was over, and the message waited behind it: minutes, with a big one.
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware(ram=2 * hardware.GB))
    ollama.models["third"] = ollama.models["small"]
    ollama.can_answer.clear()
    first = Turn(gw, "What is in here?")
    _until(lambda: ollama.loads == ["big"])
    gw.new_chat()
    assert "error" not in gw.set_model("small")
    gw.load_model("small")
    second = Turn(gw, "What is a comet made of?")
    _until(second.told)
    assert [m["name"] for m in gw.memory_status()["models"]] == ["big", "small"]

    assert "error" not in gw.set_model("third")
    _until(lambda: [m["name"] for m in gw.memory_status()["models"]] == ["big"])
    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert ollama.loads == ["big", "third"]
    assert second.text("delta") == "Hello there."


@pytest.mark.parametrize("instead", ["", "small"], ids=["Stop", "another model"])
def test_a_load_that_two_chats_wait_for_goes_on_for_the_other(
    gw, ollama, monkeypatch, instead
) -> None:
    # Stop in the chat whose message had begun it, or another model chosen there, ended the load for
    # the second chat too: "Loading Big was cancelled, so there is no answer."
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware(ram=2 * hardware.GB))
    ollama.can_load.clear()
    first = Turn(gw, "Is a heat pump loud?")
    _until(lambda: ("loading", "") in first.told())
    chat = gw._open
    second = _elsewhere(gw, "What is a comet made of?")
    _until(lambda: ("loading", "") in second.told())
    if instead:
        gw.load_chat(chat.id)
        assert "error" not in gw.set_model(instead)
        _until(lambda: first.told()[-1] == ("loading", "load"))
    else:
        gw.abort_generation(chat.id)
        assert first.ends_within(3)
    time.sleep(0.5)

    ollama.can_load.set()

    assert second.ends_within(20) and first.ends_within(20)
    assert second.text("delta") == "Hello there.", second.text("error")
    assert ollama.loads == (["big", "small"] if instead else ["big"])


def test_a_chat_that_turns_to_another_model_leaves_the_one_a_message_waits_for(
    gw, ollama, monkeypatch
) -> None:
    # The page calls off the load of the model it leaves. In a new chat that was the model of the
    # question in the first one: "Loading Big was cancelled, so there is no answer."
    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware(ram=2 * hardware.GB))
    ollama.can_load.clear()
    first = Turn(gw, "Is a heat pump loud?")
    _until(lambda: ("loading", "") in first.told())
    gw.new_chat()
    assert "error" not in gw.set_model("small")

    assert gw.unload_model("big", unless_needed=True)[1] == 200
    gw.load_model("small")
    _until(lambda: [m["waits_for"] for m in gw.memory_status()["models"]] == ["", "load"])
    ollama.can_load.set()

    assert first.ends_within(20)
    assert first.text("delta") == "Hello there.", first.text("error")
    _until(lambda: ollama.loads == ["big", "small"])


def test_a_load_that_nobody_waits_for_any_more_is_called_off(gw, ollama) -> None:
    ollama.can_load.clear()
    gw.load_model("big")
    assert [m["state"] for m in gw.memory_status()["models"]] == ["loading"]
    assert gw.unload_model("big", unless_needed=True)[1] == 200
    _until(lambda: not gw.memory_status()["models"])


def test_two_chats_do_not_push_out_each_others_model(gw, ollama) -> None:
    # Between two steps of a reply Ollama takes its model for free. So each step of both chats
    # began with loading: minutes, every time.
    ollama.can_answer.clear()
    ollama.tool_calls = [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]
    first, asked_in = Turn(gw, "What is in here?"), gw.session["id"]
    _until(lambda: ollama.loads == ["big"])
    second = _elsewhere(gw, "What is a comet made of?", model="small")
    _until(second.told)
    assert second.told() == [("queued", asked_in)]
    # Or the first one's model would have to wait for somebody who waits for it.
    assert gw._at_work("big") and not gw._at_work("small")
    time.sleep(0.6)
    assert ollama.loads == ["big"]

    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert ollama.loads == ["big", "small"]
    assert [state for state, _ in second.told()] == ["queued", "ready", "loading", "ready"]
    assert first.text("delta") == second.text("delta") == "Hello there."


@pytest.mark.parametrize("chosen", ["", "big"])
def test_a_context_length_changed_meanwhile_loads_the_model_once(gw, ollama, chosen) -> None:
    # A chat whose model was chosen after the change asked for the new length, between the steps of
    # a reply with the old one: each step of both loaded the model again.
    ollama.can_answer.clear()
    ollama.tool_calls = [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]
    first, asked_in = Turn(gw, "What is in here?"), gw.session["id"]
    _until(lambda: _named(ollama) == 1)
    assert "error" not in gw.update_settings({"tuning": {"num_ctx": 8192}})
    second = _elsewhere(gw, "What is a comet made of?", model=chosen)
    _until(second.told)
    assert second.told() == [("queued", asked_in)]

    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert ollama.loads == (["big", "big"] if chosen else ["big"])
    assert Turn(gw, "And of what is a star?").ends_within(20)
    assert ollama.loads == ["big", "big"] and ollama.loaded == {"big": 8192}
    gw.load_chat(asked_in)
    assert Turn(gw, "And in there?").ends_within(20)
    assert ollama.loads == ["big", "big"]


def test_models_that_are_both_in_memory_answer_side_by_side(gw, ollama) -> None:
    assert Turn(gw, "Is a heat pump loud?").ends_within(20)
    ollama.can_answer.clear()
    first = Turn(gw, "And in winter?")
    _until(lambda: len(ollama.chats()) == 2)
    ollama.loaded["small"] = 8192
    second = _elsewhere(gw, "What is a comet made of?", model="small")
    _until(lambda: ollama.chats()[-1]["model"] == "small" or _named(ollama) == 2)
    assert not first.ends_within(0)
    ollama.can_answer.set()
    assert first.ends_within(20) and second.ends_within(20)
    assert second.told() == []
    assert ollama.loads == ["big"]


def test_a_reply_that_waits_for_the_person_lets_the_other_chat_go_first(gw, ollama) -> None:
    ollama.tool_calls = [{"function": {"name": "run_bash", "arguments": {"command": "echo 1"}}}]
    first, asked_in = Turn(gw, "Count to one"), gw.session["id"]
    _until(lambda: first.events and first.events[-1][0] == "permission")
    ollama.can_answer.clear()
    second = _elsewhere(gw, "What is a comet made of?", model="small")
    _until(lambda: ollama.loads == ["big", "small"])
    assert "queued" not in dict(second.told())

    # The answer comes while the other chat is being written: now that one goes first.
    before = len(first.told())
    assert gw.deliver_permission("yes", first.events[-1][1]["id"])
    _until(lambda: len(first.told()) > before)
    assert first.told()[before:] == [("queued", gw.session["id"])]
    time.sleep(0.6)
    assert ollama.loads == ["big", "small"]
    ollama.can_answer.set()

    assert first.ends_within(20) and second.ends_within(20)
    assert ollama.loads == ["big", "small", "big"]
    states = [state for state, _ in first.told()[before:]]
    assert states == ["queued", "ready", "loading", "ready"]
    assert first.text("delta") == second.text("delta") == "Hello there."
    said = gw.load_chat(asked_in)["messages"]
    assert said[-1]["content"] == "Hello there."


def test_a_reply_keeps_its_model_when_that_has_to_be_loaded_again(gw, ollama) -> None:
    # A model that is chosen during a reply is for the next message, also after a wait in which
    # another chat had the memory.
    ollama.tool_calls = [{"function": {"name": "run_bash", "arguments": {"command": "echo 1"}}}]
    turn = Turn(gw, "Count to one")
    _until(lambda: turn.events and turn.events[-1][0] == "permission")
    ollama.loaded.clear()
    assert gw.set_model("small") == {"model": "small", "after_reply": True}
    assert gw.deliver_permission("yes", turn.events[-1][1]["id"])
    assert turn.ends_within(20)
    assert ollama.loads == ["big", "big"]
    assert [body["model"] for body in ollama.chats()] == ["big", "big"]
    assert Turn(gw, "Next").ends_within(20)
    assert ollama.chats()[-1]["model"] == "small"


# -- a model that can't do everything ---------------------------------------------------------


def test_nothing_is_asked_of_a_model_that_it_cannot_do(gw, ollama) -> None:
    # A model without tools got them all the same, three times, and the person got its refusal:
    # no message to such a model was ever answered.
    gw.set_model("small")
    gw.update_settings({"tuning": {"think": True}})
    turn = Turn(gw)
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    assert not turn.text("warn") and not turn.text("error")
    [request] = ollama.chats()
    assert "tools" not in request and "think" not in request
    assert "HOW YOU USE A TOOL" in request["messages"][0]["content"]


def test_tools_are_there_again_for_the_next_model(gw, ollama) -> None:
    gw.set_model("small")
    assert Turn(gw).ends_within(20)
    gw.set_model("big")
    assert Turn(gw).ends_within(20)
    assert ollama.chats()[-1]["tools"]


def test_a_picture_for_a_model_that_cannot_see(gw, ollama) -> None:
    # Ollama refuses the message, and every later one of the chat too, as the picture stays in it.
    picture = gw.agent.state.workspace / "cat.png"
    picture.write_bytes(b"\x89PNG")
    turn = Turn(gw, "What is this? @cat.png")
    assert turn.ends_within(20)
    assert turn.text("delta") == "Hello there."
    assert turn.text("warn").startswith("This model can't see pictures, so it only got the name of")
    [request] = ollama.chats()
    assert not any("images" in m for m in request["messages"])
    assert "You can't see pictures" in request["messages"][-1]["content"]

    following = Turn(gw, "And now?")
    assert following.ends_within(20)
    assert not following.text("warn")

    gw.set_model("eyes")  # the picture is still in the chat
    seeing = Turn(gw, "Look again")
    assert seeing.ends_within(20)
    assert not seeing.text("warn")
    assert any("images" in m for m in ollama.chats()[-1]["messages"])


# -- the length of a chat ---------------------------------------------------------------------


def test_the_meter_knows_a_short_model(gw, ollama) -> None:
    # It said "22% of 32K" about a model made for 8K, which was as good as full: the definitions
    # of the tools alone took half of it.
    gw._refresh_model_list()
    gw.set_model("small")
    meter = gw.context_status()
    assert meter["limit"] == 8192
    assert meter["parts"]["tools"] == 0
    gw.set_model("big")
    meter = gw.context_status()
    assert meter["limit"] == 32768
    assert meter["parts"]["tools"] > 1000


def test_ollama_never_cuts_the_start_of_a_chat_by_itself(gw, ollama) -> None:
    assert Turn(gw).ends_within(20)
    assert ollama.chats()[-1]["truncate"] is False


def test_ollama_is_started_for_a_message(gw, ollama, monkeypatch) -> None:
    # Its tray app quits or updates itself; a message then ended in "start Ollama with `ollama
    # serve`", which a download and the Load button had long done by themselves.
    running = ollama.url
    gw.engine.client.host = "http://127.0.0.1:1"
    turns: list[Turn] = []

    def told() -> list[dict]:
        return [d for turn in turns for kind, d in turn.events if kind == "model"]

    def wake(client) -> str:
        _until(lambda: "engine" in [d["waits_for"] for d in told()])  # the page says why it waits
        gw.engine.client.host = running
        return ""

    monkeypatch.setattr(desktop, "wake_ollama", wake)
    turn = Turn(gw)
    turns.append(turn)
    assert turn.ends_within(10)
    assert told()[-1]["state"] == "ready"
    assert turn.text("delta") == "Hello there."


@pytest.mark.parametrize(
    "path, body, token",
    [
        ("/api/abort", "{}", True),
        ("/api/pair/cancel", "{}", True),
        ("/api/not-there", "{}", True),
        ("/api/settings", "{}", False),
        ("/api/settings", " " * (5 * 1024 * 1024), True),
    ],
)
def test_the_request_after_stop_is_answered(gw, path, body, token) -> None:
    # The page sends "{}" with every press of Stop, and nothing read it. It stayed on the
    # connection, so the next thing the page asked began with it and was refused: "{}GET".
    assert gw.start()
    page = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
    try:
        signed = {"X-Cagentic-Token": gw.token}
        page.request("POST", path, body, signed if token else {})
        page.getresponse().read()
        page.request("GET", "/api/models/pulls", headers=signed)
        assert page.getresponse().status == 200
    finally:
        page.close()
        gw.stop()


@pytest.mark.parametrize("path, body", [("/api/models/pulls", None), ("/api/models/load", "{}")])
def test_a_question_that_goes_wrong_is_answered_all_the_same(
    gw, monkeypatch, path, body, caplog
) -> None:
    # It was answered by hanging up, which the page takes for an app that is gone: "Cagentic isn't
    # answering. If the app was closed, open it again." And the reason was in no log.
    def full(*_a, **_k):
        raise RuntimeError("database or disk is full")

    monkeypatch.setattr(gw, "list_pulls", full)
    monkeypatch.setattr(gw, "load_model", full)
    assert gw.start()
    page = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
    try:
        page.request("POST" if body else "GET", path, body, headers={"X-Cagentic-Token": gw.token})
        reply = page.getresponse()
        assert reply.status == 500
        assert json.loads(reply.read())["error"].startswith("Something went wrong in Cagentic")
    finally:
        page.close()
        gw.stop()
    assert "disk is full" in caplog.text and gw.token not in caplog.text


def test_an_answer_is_not_kept_back_until_the_page_confirms_its_beginning(gw) -> None:
    # Head and body of an answer are two packets, and the system held the second one until the
    # first was confirmed. So everything the page asked took 40 ms, and a click asks several times.
    assert gw.start()
    page = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
    took = []
    try:
        for _ in range(30):
            asked = time.perf_counter()
            page.request("GET", "/api/models/pulls", headers={"X-Cagentic-Token": gw.token})
            page.getresponse().read()
            took.append(time.perf_counter() - asked)
    finally:
        page.close()
        gw.stop()
    # The first ones are confirmed at once whatever is done. One of the others being quick is
    # enough: a computer that is busy with something else makes some of them wait.
    assert min(took[15:]) < 0.025


def test_a_message_says_why_ollama_cannot_be_started(gw, monkeypatch) -> None:
    monkeypatch.setattr(desktop, "_starts", {})
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    gw.engine.client.host = "http://127.0.0.1:1"
    turn = Turn(gw)
    assert turn.ends_within(10)
    assert "Ollama isn't installed on this computer." in turn.text("error")


def test_localhost_costs_no_waiting() -> None:
    """Windows tries ::1 first, where Ollama doesn't listen, and takes two seconds to be refused.
    Every request paid that: three before the first word of a new chat, one for each step after."""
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


# -- one file, two names -------------------------------------------------------------------------


@pytest.fixture
def twins(gw, ollama, monkeypatch) -> Gateway:
    """ "big" is there as "twin" too, as "gemma4" and "gemma4:12b" are, and is in memory as "big"."""
    for noted in ("_LAST_ASKED", "_USES", "_LISTED"):
        monkeypatch.setattr(ollama_client, noted, {}, raising=False)
    ollama.models["twin"] = ollama.models["big"]
    ollama.copy_of["twin"] = "big"
    gw.installed_models()
    gw.load_model("big")
    _until(lambda: _states(gw) == {"big": "loaded"})
    return gw


def _states(gw: Gateway) -> dict[str, str]:
    return {row["name"]: row["state"] for row in gw.memory_status()["models"]}


def test_a_model_is_in_memory_under_each_of_its_names(twins, ollama) -> None:
    # The dot in the header was grey ("isn't in memory yet. Your next message loads it.") while it
    # answered, and "Load" stood beside it in the menu.
    [row] = twins.memory_status()["models"]
    assert (row["name"], row["also"]) == ("big", ["twin"])
    assert twins.memory_status()["total"] == 10  # it is there once
    twins.set_model("twin")
    turn = Turn(twins)
    assert turn.ends_within(20) and turn.text("delta") == "Hello there."
    assert [d["state"] for k, d in turn.events if k == "model"] == []  # nothing to wait for
    assert ollama.loads == ["big"] and _states(twins) == {"big": "loaded"}


def test_a_model_is_unloaded_by_any_of_its_names(twins, ollama) -> None:
    twins.unload_model("twin")
    _until(lambda: not ollama.loaded)
    _until(lambda: _states(twins) == {})


def test_a_model_that_answers_under_another_name_is_not_freed(twins, ollama) -> None:
    twins.set_model("twin")
    ollama.can_answer.clear()
    turn = Turn(twins)
    _until(lambda: ollama.chats())
    twins.unload_model("big")
    time.sleep(0.4)
    assert ollama.loaded and _states(twins) == {"big": "unloading"}
    ollama.can_answer.set()
    assert turn.ends_within(20) and turn.text("delta") == "Hello there."
    _until(lambda: not ollama.loaded)


def test_what_is_used_under_two_names_is_not_another_programs(twins, ollama) -> None:
    # Quitting then left it in memory, for the program that wasn't there.
    twins.set_model("twin")
    assert Turn(twins).ends_within(20)
    twins.memory_status()
    host = ollama.url
    assert not ollama_client.used_elsewhere(host, "big")
    assert ollama_client.is_ours(host, "big") and ollama_client.is_ours(host, "twin")
    assert len(ollama_client.models_asked_for()) == 1


@pytest.mark.parametrize("gone, stays", [("big", "twin"), ("twin", "big")])
def test_deleting_one_of_two_names_leaves_the_model_in_memory(twins, ollama, gone, stays) -> None:
    # The file stays, for the other name. Freed, a big one took minutes to come back for nothing;
    # and Ollama went on calling it by the name that was gone, under which nothing frees it.
    twins.set_model(stays)
    changed, status = twins.delete_local_model(gone)
    assert status == 200 and ollama.loaded and _states(twins) == {stays: "loaded"}
    twins.unload_model("", everything=True)
    _until(lambda: not ollama.loaded and _states(twins) == {})


@pytest.mark.parametrize("gone, stays", [("big", "twin"), ("twin", "big")])
def test_what_loses_a_name_or_gets_one_is_still_ours(twins, ollama, gone, stays) -> None:
    # It is noted under the first of its names. When that one was deleted, or `ollama cp` made one
    # that comes before it, the model counted as another program's, and quitting left it in memory.
    host = ollama.url
    assert Turn(twins).ends_within(20)
    twins.set_model(stays)
    assert twins.delete_local_model(gone)[1] == 200
    twins.memory_status()
    assert ollama_client.is_ours(host, stays)
    assert ollama_client.models_asked_for() == [(host, stays)]
    assert Turn(twins).ends_within(20)

    ollama.models["a-copy"], ollama.copy_of["a-copy"] = ollama.models[stays], "big"
    twins.installed_models()
    twins.memory_status()
    assert ollama_client.is_ours(host, stays) and ollama_client.is_ours(host, "a-copy")
    assert len(ollama_client.models_asked_for()) == 1
    for where, name in ollama_client.models_asked_for():
        OllamaClient(where).let_go(name, 4)  # as `cli` does at the end
    assert not ollama.loaded


def test_the_list_knows_the_other_names_and_goes_on_with_one(twins) -> None:
    # What a delete frees goes by it. And "goes on with Small", which has to be loaded first, was
    # the answer to deleting one name of a model that is in memory and stays.
    also = {m["name"]: m["also"] for m in twins.installed_models()["models"]}
    assert also == {"big": ["twin"], "twin": ["big"], "small": [], "eyes": [], "index": []}
    assert twins.installed_models()["after_delete"] == "twin"  # "big" is selected
    changed, status = twins.delete_local_model("big")
    assert status == 200 and changed["settings"]["model"] == "twin"


@pytest.mark.parametrize("own, same", [("", True), ("num_gpu    3", False)])
def test_a_model_made_from_another_is_that_one_in_memory(gw, ollama, monkeypatch, own, same):
    # "qwen3-pirate", made of qwen3 with `ollama create`, is the same file with other instructions.
    for noted in ("_LAST_ASKED", "_USES", "_LISTED", "_FILES"):
        monkeypatch.setattr(ollama_client, noted, {}, raising=False)
    ollama.models["pirate"] = {**ollama.models["big"], "parameters": f"{own}\ntemperature 1"}
    ollama.made_from["pirate"] = "big"
    gw.installed_models()
    gw.load_model("big")
    _until(lambda: _states(gw) == {"big": "loaded"})
    _until(lambda: not any(t.name == "cagentic-model-files" for t in threading.enumerate()))
    [row] = gw.memory_status()["models"]
    # Unless it asks for the memory in another way itself: then Ollama loads it anew.
    assert row["also"] == (["pirate"] if same else [])
    gw.installed_models()
    shown = [body["model"] for path, body in ollama.asked if path == "/api/show"]
    assert sorted(shown) == ["big", "pirate"]  # once is enough
