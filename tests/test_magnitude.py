"""Magnitude, the second local engine: its chat protocol, its command line, and the two together.

Nothing here runs the real program. The records below are cut from what 0.3.51 printed, and the
chat server speaks the event stream it was seen to send.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from cagentic import (
    config,
    local_models,
    magnitude,
    magnitude_client,
    magnitude_files,
    model_names,
    providers,
    storage,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.engine import _context_overflow
from cagentic.gateway import Gateway
from cagentic.magnitude_client import MagnitudeClient
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError

MODEL = "hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf"
OTHER = "hf:unsloth/Other-8B-A1B-GGUF/Other-8B-A1B-Q4_K_M.gguf"


def record(state, **over):
    return {
        "modelId": MODEL,
        "storageBytes": 44 * 1024**3,
        "presentation": {"displayName": "Qwen4 35B A3B", "variantLabel": "Q4_K_M"},
        "explore": {
            "parameterization": {
                "architecture": "mixtureOfExperts",
                "totalParameters": 35_000_000_000,
                "activeParameters": 3_000_000_000,
            }
        },
        "servingState": {
            "_tag": "Assessed",
            "capabilities": {"tools": True},
            "assessment": {
                "_tag": "Fits",
                "served": {"contextLength": 131072},
                "placement": {"deviceBytes": 13, "hostBytes": 20, "diskBytes": 11},
                "residency": {
                    "_tag": "Streamed",
                    "performance": {
                        "_tag": "Estimated",
                        "samples": [
                            {"contextTokens": 0, "estimatedTokensPerSecond": 20.0},
                            {"contextTokens": 50000, "estimatedTokensPerSecond": 12.34},
                        ],
                    },
                },
            },
        },
        "acquisitionState": state,
        **over,
    }


INSTALLED = {"_tag": "Installed", "residencyState": {"_tag": "Unloaded"}}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No real engine, home folder or port, whatever is on the machine running the tests."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("MAGNITUDE_PORT", "9")
    monkeypatch.setattr(magnitude, "_home", lambda: tmp_path / "home")
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    monkeypatch.setattr(magnitude, "engine", magnitude.Engine())
    monkeypatch.setattr(magnitude_client, "_contexts", {})
    monkeypatch.setattr(magnitude_client, "_always_think", set())
    monkeypatch.setattr(magnitude_client, "_efforts", {})
    monkeypatch.setattr(magnitude_client, "_no_effort", set())
    monkeypatch.setattr(magnitude_client, "_sees", {})


# -- the chat protocol ------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass

    def _send(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = {"object": "list", "data": self.server.models}
        self._send(200, json.dumps(body).encode())

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(size))
        self.server.bodies.append(body)
        reply = self.server.reply
        self._send(*(reply(body) if callable(reply) else reply))


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.bodies = []
    httpd.models = [{"id": MODEL, "context_length": 131072}]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _client(server, **kw):
    return MagnitudeClient(f"http://127.0.0.1:{server.server_port}", **kw)


def _stream(*chunks, done=True):
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return 200, (text + ("data: [DONE]\n\n" if done else "")).encode(), "text/event-stream"


def _delta(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


ASK = [{"role": "user", "content": "hi"}]


def test_reasoning_stays_apart_and_tool_calls_are_assembled(server):
    part = {"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": '{"path":'}}
    rest = {"index": 0, "function": {"arguments": '"a.txt"}'}}
    server.reply = _stream(
        _delta(reasoning_content="Look "),
        _delta(reasoning_content="first."),
        _delta(content="Reading."),
        _delta(tool_calls=[part]),
        _delta(tool_calls=[rest], finish="tool_calls"),
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 60},
            },
        },
    )
    events = list(_client(server).chat_stream_assembled(MODEL, ASK))
    done = events[-1][1]
    message = done["message"]
    assert "".join(v for k, v in events if k == "delta") == "Reading." == message["content"]
    assert "".join(v for k, v in events if k == "thinking") == "Look first." == message["thinking"]
    assert done["message"]["tool_calls"] == [
        {"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
    ]
    assert (done["prompt_eval_count"], done["cache_read_count"], done["eval_count"]) == (40, 60, 7)


def test_a_cut_stream_runs_no_half_written_tool_call(server):
    part = {"index": 0, "id": "c1", "function": {"name": "write_file", "arguments": '{"path":'}}
    server.reply = _stream(_delta(content="Ok"), _delta(tool_calls=[part]), done=False)
    done = list(_client(server).chat_stream_assembled(MODEL, ASK))[-1][1]
    assert done["truncated"] and done["message"]["tool_calls"] == []


def test_an_error_after_the_reply_began_is_raised_in_its_own_words(server):
    server.reply = _stream(_delta(content="Ok"), {"error": {"message": "the GPU was lost"}})
    with pytest.raises(OllamaError, match="^the GPU was lost$"):
        list(_client(server).chat_stream_assembled(MODEL, ASK))


@pytest.mark.parametrize(
    "said",
    [
        "the input requires 9000 tokens but the loaded context is 4096",
        "prompt is too long: 9000 tokens leave no generation capacity in a 4096-token context",
    ],
)
def test_a_prompt_that_is_too_long_reaches_the_engines_recovery(server, said):
    error = {"error": {"message": said, "code": "context_length_exceeded"}}
    server.reply = (400, json.dumps(error).encode())
    with pytest.raises(OllamaError) as caught:
        _client(server).chat(MODEL, ASK)
    assert _context_overflow(str(caught.value)) == (9000, 4096)


def _refusal(code, message, status=400):
    return status, json.dumps({"error": {"message": message, "code": code}}).encode()


# What 0.3.51 answered, and what a person needs to know.
RAW = [
    ("worker_exited", "worker lost: the worker ended", "crashed", "The model crashed"),
    ("model_instance_stopped", "model unloaded: shutdown", "other", "was unloaded before"),
    (
        "model_not_found",
        f"Model '{MODEL}' is not installed. Currently loaded: …",
        *("not_installed", "isn't installed"),
    ),
    ("model_not_installed", f"{MODEL} has not finished downloading", "not_installed", "installed"),
    ("model_transition_failed", "model not found: package_bff", "other", "couldn't load"),
    ("memory_shortage", "needs 21 GiB", "no_memory", "ran out of memory"),
    ("weight_read_failed", "pread: Input/output error (os error 5)", "other", "Check the drive"),
]


@pytest.mark.parametrize("raw, message, code, words", RAW)
def test_what_went_wrong_is_said_in_words_for_people(server, raw, message, code, words):
    # "worker lost: the worker ended" was the whole answer to a message, and the page had no idea
    # what to offer.
    for reply in (
        _refusal(raw, message),
        _stream(_delta(content="Hel"), json.loads(_refusal(raw, message)[1])),
    ):
        server.reply = reply
        with pytest.raises(OllamaError) as told:
            list(_client(server).chat_stream_assembled(MODEL, ASK))
        assert (told.value.code, message in str(told.value)) == (code, False)
        assert words in str(told.value)
        assert not told.value.retry  # by itself: that would load the model once more, unseen


def test_a_load_can_take_as_long_as_another_models_answer_and_be_called_off(monkeypatch, tmp_path):
    # Its command returns only then. After 60 s that was "Magnitude took too long to answer".
    script = tmp_path / "magnitude.py"
    script.write_text("import time, sys\ntime.sleep(0 if 'context' in sys.argv else 30)", "utf-8")
    monkeypatch.setattr(magnitude, "executable", lambda: sys.executable)
    run = magnitude.Engine._run
    monkeypatch.setattr(
        magnitude.Engine, "_run", lambda self, *a, **k: run(self, str(script), *a, **k)
    )
    began, looks = time.monotonic(), iter([True, True, False])
    with pytest.raises(magnitude.MagnitudeError):
        magnitude.engine.act("load", MODEL, lambda: next(looks, False))
    assert 0.4 < time.monotonic() - began < 10


def test_a_load_that_failed_says_the_same(cli):
    failed = {
        "code": "worker_exited",
        "message": "worker diagnostics: INFO tuned",
        "retryable": True,
    }
    short = {"_tag": "MemoryShortage", "code": "memory_shortage", "message": "x"}
    short["shortage"] = {"requiredBytes": 30 * 10**9, "availableBytes": 12 * 10**9}
    cli.models = [
        record({"_tag": "Installed", "residencyState": {"_tag": "Failed", "failure": f}})
        for f in (failed, short)
    ]
    crashed, full = magnitude.engine.rows()
    assert crashed["error"].startswith("The model crashed") and crashed["code"] == "crashed"
    assert "it needs 30 GB and 12 GB is free" in full["error"] and full["code"] == "no_memory"


def test_a_model_whose_files_were_deleted_by_hand_says_that_it_is_gone(cli, caplog):
    # "Magnitude gave a reason that Cagentic doesn't know. It is in Cagentic's log.", with "Try
    # again" beside it (seen with 0.3.51).
    gone = magnitude._error(f"{MODEL} has not finished downloading", "model_not_installed")
    assert str(gone) == "This model isn't installed. Download it under Models, or pick another one."
    assert gone.code == "not_installed"  # the page offers the download
    # What somebody keeps in Ollama's folder and Magnitude can't serve is on its list too. Each
    # look at that wrote a line into the log, one a second while a model loads.
    small = {"code": "model_context_too_small", "message": "The selected target has no context"}
    cli.models = [record({"_tag": "Unavailable", "failure": small})]
    caplog.clear()
    (listed,) = magnitude.engine.rows()
    assert (listed["state"], caplog.text) == ("broken", "")
    assert listed["error"].startswith("Magnitude can't run this kind of model")


def test_a_picture_goes_along(server):
    # It was left out without a word, and the model described a picture it had never seen.
    call = {"id": "c1", "function": {"name": "look", "arguments": {}}}
    server.reply = _stream(_delta("stop", content="Red."))
    chat = [
        {"role": "user", "content": "And this?", "images": ["/9j/abc", "iVBORdef"]},
        {"role": "user", "content": "Be brief."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "name": "look", "content": "taken", "images": ["iVBORxyz"]},
    ]
    list(_client(server).chat_stream_assembled(MODEL, chat))
    asked, _call, taken, shown = server.bodies[-1]["messages"]
    jpeg, png = (part["image_url"]["url"] for part in asked["content"][1:])
    assert asked["content"][0] == {"type": "text", "text": "And this?\nBe brief."}
    assert (jpeg, png) == ("data:image/jpeg;base64,/9j/abc", "data:image/png;base64,iVBORdef")
    assert taken["content"] == "taken" and shown["role"] == "user"
    assert shown["content"][0]["image_url"]["url"].endswith("iVBORxyz")


def test_a_picture_is_never_mistaken_for_text_that_a_tool_read(server):
    # What a Windows program writes as UTF-16 has a zero byte on either side of every digit.
    read = "a5b".encode("utf-16-le").decode("latin-1")
    calls = [{"id": f"c{n}", "function": {"name": "look", "arguments": {}}} for n in range(2)]
    server.reply = _stream(_delta("stop", content="Red."))
    chat = [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "name": "look", "content": read},
        {"role": "tool", "name": "look", "content": "taken", "images": ["iVBORxyz"]},
        {"role": "user", "content": "And now?"},
    ]
    list(_client(server).chat_stream_assembled(MODEL, chat))
    _calls, first, second, asked = server.bodies[-1]["messages"]
    assert (first["content"], second["content"]) == (read, "taken")
    words, picture = asked["content"]
    assert words["text"] == "And now?" and picture["image_url"]["url"].endswith("iVBORxyz")
    list(_client(server).chat_stream_assembled(MODEL, [*chat[:2], chat[3]]))
    assert server.bodies[-1]["messages"][1]["content"] == read


@pytest.mark.parametrize(
    "takes, sees", [(["text"], False), (["text", "image"], True), (None, None)]
)
def test_whether_a_model_can_see_is_known_from_its_listing(server, takes, sees):
    server.models = [{"id": MODEL, "architecture": {"input_modalities": takes}}]
    assert _client(server).model_limits(MODEL).get("vision") is sees


def test_dials_are_sent_under_magnitudes_names(server):
    message = {"message": {"content": "hi"}}
    server.reply = (200, json.dumps({"choices": [message]}).encode())
    client = _client(server, num_predict=50, think=False)
    client.chat(MODEL, ASK, options={"repeat_penalty": 1.2, "num_ctx": 8192})
    body = server.bodies[0]
    assert body["repetition_penalty"] == 1.2
    assert body["max_tokens"] == 50 and body["enable_thinking"] is False
    assert "num_ctx" not in body and "repeat_penalty" not in body


def test_one_request_can_ask_for_no_thoughts(server):
    message = {"message": {"content": "hi"}}
    server.reply = (200, json.dumps({"choices": [message]}).encode())
    client = _client(server)
    client.chat(MODEL, ASK, options={"think": False})
    client.chat(MODEL, ASK, options={"temperature": 0.4})
    assert [body.get("enable_thinking") for body in server.bodies] == [False, None]


def _always_thinks(body):
    """LFM2.5: what 0.3.51 says to a request that wants its thoughts left out."""
    if body.get("enable_thinking") is False:
        why = "reasoning cannot be disabled for this model; supported values: high"
        return 400, json.dumps({"error": {"message": why, "code": "invalid_request"}}).encode()
    if body.get("stream"):
        return _stream(_delta(reasoning_content="Hm."), _delta(content="Yellow", finish="stop"))
    message = {"message": {"content": "Colour of lemons", "reasoning_content": "Hm."}}
    return 200, json.dumps({"choices": [message]}).encode()


def test_a_model_that_always_thinks_answers_with_thinking_switched_off(server):
    # Every message ended in "reasoning cannot be disabled for this model; supported values: high",
    # and no chat with such a model ever got a name.
    server.reply = _always_thinks
    client = _client(server, think=False)
    for _ in range(2):
        done = list(client.chat_stream_assembled(MODEL, ASK))[-1][1]
        assert done["message"]["content"] == "Yellow"
    assert len(server.bodies) == 3  # it isn't asked for the impossible twice
    assert client.short_answer(MODEL, "Name this chat") == "Colour of lemons"
    assert len(server.bodies) == 4
    # Its thoughts come first, and 32 tokens were over before the name began.
    assert server.bodies[-1]["max_tokens"] > 300
    client.short_answer("hf:a/b/other.gguf", "Name this chat")
    assert server.bodies[4]["enable_thinking"] is False and server.bodies[4]["max_tokens"] == 32


def test_a_model_that_thinks_without_saying_so_still_names_a_chat(server, monkeypatch):
    monkeypatch.setattr("cagentic.magnitude_client._think_anyway", set())

    def reply(body):
        message = {"content": None, "reasoning_content": "Okay, so I need to"}
        enough = body["max_tokens"] > 400
        if enough:
            message["content"] = "Colour of lemons"
        choice = {"message": message, "finish_reason": "stop" if enough else "length"}
        return 200, json.dumps({"choices": [choice]}).encode()

    server.reply = reply
    client = _client(server)
    for _ in range(2):
        assert client.short_answer(MODEL, "Name this chat") == "Colour of lemons"
    assert len(server.bodies) == 3
    assert all(body["enable_thinking"] is False for body in server.bodies)


@pytest.mark.parametrize(
    "thoughts, name", [("Colour of lemons", "Colour of lemons"), ("Okay.\nLemons, then.", "")]
)
def test_a_name_that_is_all_in_the_thoughts(server, thoughts, name):
    choice = {
        "message": {"content": None, "reasoning_content": thoughts},
        "finish_reason": "stop",
    }
    server.reply = lambda body: (200, json.dumps({"choices": [choice]}).encode())
    assert _client(server).short_answer(MODEL, "Name this chat") == name


def test_whether_a_model_always_thinks_is_known_from_its_listing(server):
    server.models = [{"id": MODEL, "context_length": 131072, "reasoning": {"mandatory": True}}]
    server.reply = _always_thinks
    client = _client(server, think=False)
    client.models()
    client.chat(MODEL, ASK)
    assert len(server.bodies) == 1 and "enable_thinking" not in server.bodies[0]


def _with_efforts(server, *efforts, **kw):
    server.models = [{"id": MODEL, "reasoning": {"supported_efforts": list(efforts)}}]
    message = {"message": {"content": "hi"}}
    server.reply = lambda body: (200, json.dumps({"choices": [message]}).encode())
    client = _client(server, **kw)
    client.models()
    return client


def test_the_effort_reaches_a_model_with_levels(server):
    """Magnitude was never told, and Muse Glimmer thought at full strength on Low (Jan 2027)."""
    client = _with_efforts(server, "low", "medium", "high", "xhigh", think=True)
    for effort in ("low", "medium", "high"):
        client.chat(MODEL, ASK, options={"effort": effort})
        assert server.bodies[-1]["reasoning_effort"] == effort
        assert "enable_thinking" not in server.bodies[-1], "it refuses the two together"
    client.chat(MODEL, ASK, options={"effort": "high", "think": False})
    assert server.bodies[-1]["enable_thinking"] is False
    assert "reasoning_effort" not in server.bodies[-1]


def test_the_effort_limits_the_thoughts_of_a_model_without_levels(server):
    client = _with_efforts(server, "none", "high", think=True)
    for effort, most in (("low", 512), ("medium", 4096), ("high", 16384)):
        client.chat(MODEL, ASK, options={"effort": effort})
        assert server.bodies[-1]["thinking_budget_tokens"] == most
        assert server.bodies[-1]["enable_thinking"] is True
    # One that doesn't think at all is asked nothing about it.
    _with_efforts(server, "none").chat(MODEL, ASK, options={"effort": "low"})
    assert "thinking_budget_tokens" not in server.bodies[-1]


def test_a_magnitude_that_knows_no_efforts_still_answers(server):
    client = _with_efforts(server, "low", "medium", "high")
    error = json.dumps({"error": {"message": "unknown field reasoning_effort"}}).encode()
    fine = server.reply
    server.reply = lambda body: (400, error) if "reasoning_effort" in body else fine(body)
    for _ in range(2):
        assert client.chat(MODEL, ASK, options={"effort": "low"})["content"] == "hi"
    assert len(server.bodies) == 3, "refused once, and not asked again"


def test_the_context_window_is_the_one_magnitude_serves(server):
    client = _client(server)
    assert client.list_models() == [f"magnitude:{MODEL}"]
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 131072
    assert providers.price_for(f"magnitude:{MODEL}", {}) == (0.0, 0.0)


def test_a_window_that_shrank_is_known_from_the_next_reply_on(server):
    # `magnitude memory set --ram-max` made 32,768 out of 128,000 in the middle of a chat, and the
    # meter and the shortening of the chat went by 128,000 until the app was closed.
    server.reply = 200, json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
    client = _client(server)
    client.chat(MODEL, ASK)
    server.models = [{"id": MODEL, "context_length": 32768}]
    client.chat(MODEL, ASK)
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 32768


def test_a_refusal_tells_the_window(server):
    said = "the input requires 9000 tokens but the loaded context is 4096"
    error = {"message": said, "code": "context_length_exceeded"}
    server.reply = 400, json.dumps({"error": error}).encode()
    with pytest.raises(OllamaError):
        _client(server).chat(MODEL, ASK)
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 4096
    server.reply = _stream(_delta(content="Ok"), {"error": {**error, "message": "9 of 8000"}})
    with pytest.raises(OllamaError):
        list(_client(server).chat_stream_assembled(MODEL, ASK))
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 8000


def test_a_message_starts_the_engine_once_and_says_so_when_it_cannot():
    starts = []

    def ensure():
        starts.append(1)
        return False

    client = MagnitudeClient("http://127.0.0.1:9", ensure=ensure)
    with pytest.raises(OllamaUnreachableError, match="Magnitude, which runs this model"):
        client.chat(MODEL, ASK)
    assert starts == [1]


def test_what_comes_with_the_next_message_is_read_ahead(server):
    """Magnitude 0.3.51 keeps what a model has read, also of a request that was hung up on."""
    server.reply = _stream(_delta(content="Hi"))
    begun = []
    client = _client(server, ensure=lambda: begun.append("start"), prepare=begun.append)
    messages = [{"role": "system", "content": "Be kind."}, *ASK]
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    client.read_ahead(MODEL, messages, tools=tools, options={"temperature": 0.5, "think": False})
    list(client.chat_stream_assembled(MODEL, messages, tools, {"temperature": 0.5, "think": False}))
    ahead, asked = server.bodies
    assert ahead.pop("max_tokens") == 1 and "max_tokens" not in asked
    asked.pop("stream_options")
    assert ahead == asked and begun == [MODEL]  # by the message, not by this
    # Closed meanwhile: nobody asked for it to be started again.
    gone = MagnitudeClient("http://127.0.0.1:9", ensure=lambda: begun.append("start"))
    with pytest.raises(requests.ConnectionError):
        gone.read_ahead(MODEL, messages, None, None)
    assert "start" not in begun


# -- its command line -------------------------------------------------------


def _blobs(model=MODEL):
    """The folder with the contents of a model's files."""
    repo = magnitude_files.repository(model).replace("/", "--")
    folder = magnitude._home() / "models" / "hub" / f"models--{repo}" / "blobs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _blob(name, size=10, model=MODEL):
    file = _blobs(model) / f"lfs-sha256-{name}"
    file.write_bytes(b"x" * size)
    return file


@pytest.fixture()
def cli(monkeypatch):
    """A `magnitude` that answers from a table and remembers what it was asked."""

    class Cli:
        calls: list[list[str]] = []
        models: list[dict] = []
        picks: list[dict] = []
        versions: list[dict] = []
        error = ""
        refuse = ""
        memory = ("System", "PhysicalDevice")
        context = ("Auto", 32768)
        rungs = ((524288, False), (131072, True), (65536, True), (32768, True), (4096, True))

        def drop(self, action, model):
            """What "cancel" and "rm" do to a download, as 0.3.51 was seen to."""
            held = {m["modelId"]: m["acquisitionState"]["_tag"] for m in self.models}
            if action == "cancel" and held.get(model) == "Installing":
                for part in _blobs(model).glob("*.incomplete"):
                    part.unlink()
            ends = {"cancel": ("Installing",), "rm": ("InstallFailed", "NotInstalled")}
            if held.get(model) in ends[action]:
                self.models = [m for m in self.models if m["modelId"] != model]

    fake = Cli()
    fake.calls = []

    def run(command, **_k):
        fake.calls.append(command[1:])
        if fake.error or command[2:3] == [fake.refuse]:
            body = json.dumps({"error": {"message": fake.error or "no"}}).encode()
            return subprocess.CompletedProcess(command, 1, b"", body)
        out: dict = {"modelId": MODEL}
        if command[1:3] == ["models", "list"]:
            ready = {"assessment": {"complete": True}, "measurement": {"_tag": "Measured"}}
            out = {"initializing": False, "preparation": ready, "models": fake.models}
        elif command[1:3] == ["models", "context"]:
            out = {"current": {"_tag": fake.context[0]}, "autoRung": fake.context[1]}
            out["rungs"] = [{"tokens": n, "fits": fits} for n, fits in fake.rungs]
        elif command[1] == "hardware":
            out = {"hardware": {"memoryDomains": [{"kind": k} for k in fake.memory]}}
        elif command[1:3] == ["models", "show"]:
            out = {"inspection": {"versions": fake.versions}}
        elif command[1:3] == ["models", "recommend"]:
            out = {"models": [{"model": m} for m in fake.picks]}
        elif command[2] in ("cancel", "rm"):
            fake.drop(*command[2:4])
        return subprocess.CompletedProcess(command, 0, json.dumps(out).encode(), b"")

    def start(command, **_k):
        process = _Process()
        process.wait = lambda timeout=None: run(command).returncode
        process.communicate = lambda timeout=None: (run(command).stdout, b"")
        process.returncode = 0
        return process

    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    monkeypatch.setattr(magnitude.subprocess, "run", run)
    monkeypatch.setattr(magnitude.subprocess, "Popen", start)
    # Tests change what it says at any time, so no answer is kept: not for a while, and not for as long
    # as the last look took, which can be a tick of Windows' clock, 16 ms.
    monkeypatch.setattr(magnitude.Engine, "FRESH", 0.0)
    no_time = property(lambda _self: 0.0, lambda _self, _took: None)
    monkeypatch.setattr(magnitude.Engine, "_took", no_time, raising=False)
    return fake


def test_a_model_record_becomes_one_flat_row():
    row = magnitude.simplify(record(INSTALLED))
    assert (row["name"], row["state"], row["fit"]) == ("Qwen4 35B A3B", "installed", "yes")
    assert (row["gpu"], row["ram"], row["disk"], row["streamed"]) == (13, 20, 11, True)
    assert row["active_params"] == 3_000_000_000


@pytest.mark.parametrize(
    ("held", "state"),
    [
        ({"_tag": "NotInstalled"}, "available"),
        ({"_tag": "Installing", "progress": {"completedBytes": 5, "totalBytes": 9}}, "downloading"),
        ({"_tag": "Installed", "residencyState": {"_tag": "Ready"}}, "loaded"),
        ({"_tag": "Optimizing", "residencyState": {"_tag": "Loading"}}, "loading"),
        ({"_tag": "External", "residencyState": {"_tag": "Unloaded"}}, "installed"),
        ({"_tag": "SomethingNew"}, "installed"),
    ],
)
def test_every_state_has_a_word_the_page_knows(held, state):
    assert magnitude.simplify(record(held))["state"] == state


@pytest.mark.parametrize(
    "written, minutes",
    [
        ("", 60),
        ('{"modelIdleTimeoutMinutes": 5}', 5),
        ('{"modelIdleTimeoutMinutes": null}', None),
        ("{broken", 60),
    ],
)
def test_how_long_an_unused_model_stays_is_what_magnitude_was_told(
    tmp_path, monkeypatch, written, minutes
):
    # "It stays in memory until you unload it" stood there, and after an hour it was gone.
    monkeypatch.setattr(magnitude, "_home", lambda: tmp_path)
    if written:
        (tmp_path / "config.json").write_text(written, encoding="utf-8")
    assert magnitude.idle_minutes() == minutes


def test_a_failed_download_says_what_to_do():
    failure = {
        "_tag": "InsufficientDiskSpace",
        "requiredBytes": 73 * 1024**3,
        "availableBytes": 41 * 1024**3,
    }
    row = magnitude.simplify(record({"_tag": "InstallFailed", "failure": failure}))
    assert row["state"] == "failed"
    assert row["error"].startswith("This download needs 78.4 GB of disk space, and the drive")


def test_an_unfamiliar_record_costs_facts_not_the_list():
    row = magnitude.simplify({"modelId": "local:x:1"})
    assert row["name"] == "local:x:1" and row["fit"] == "checking"


def _changed(part, path=()):
    """*part* with one of its fields renamed, or with another kind of value, for each of them."""
    for key, value in part.items():
        yield (*path, key), {**{k: v for k, v in part.items() if k != key}, key + "New": value}
        for other in (None, "new", 7, 1.5, True, [], ["new"], {}, {"_tag": "New"}):
            yield (*path, key), {**part, key: other}
        if isinstance(value, dict):
            for where, inner in _changed(value, (*path, key)):
                yield where, {**part, key: inner}


def test_a_newer_magnitude_that_says_things_otherwise_costs_facts_not_the_list(cli):
    # Magnitude updates itself unless Cagentic installed it. A field that was a record and became a
    # word took the whole list away, and with it every model and every load that was watched.
    memory = {
        "_tag": "Failed",
        "failure": {"code": "memory_shortage", "message": "no"},
        "fraction": 0.4,
        "allocation": {
            "contextWindowTokens": 9,
            "memoryDomains": [{"kind": "System", "hostBytes": 5}],
        },
    }
    held = {
        "_tag": "Installed",
        "residencyState": memory,
        "progress": {"stage": "queued", "completedBytes": 1, "totalBytes": 2},
        "failure": {"_tag": "InsufficientDiskSpace", "requiredBytes": 2, "availableBytes": 1},
    }
    origin = {"_tag": "External", "source": {"_tag": "Ollama"}}
    whole = record(held, origin=origin)
    whole["servingState"]["capabilities"]["reasoning"] = {"efforts": ["none", "high"]}
    whole["servingState"]["metadata"] = {"quantizationName": "Q4_K_M", "storageBytes": 3}
    other = record(INSTALLED, modelId=OTHER)
    for state in ("Installed", "InstallFailed", "Installing", "External"):
        for where, model in _changed({**whole, "acquisitionState": {**held, "_tag": state}}):
            cli.models = [model, other]
            rows = {m["id"]: m for m in magnitude.engine.rows()}
            assert rows[OTHER]["state"] == "installed", where
            assert MODEL in rows or where == ("modelId",), where
            local_models.facts(rows.get(MODEL) or rows[OTHER])
            local_models._held(rows.get(MODEL) or rows[OTHER])


@pytest.mark.parametrize("model", ["--force", "", "hf:a b", "a/b/../../c d", "/etc/passwd"])
def test_a_name_that_could_be_an_option_or_a_path_is_never_run(cli, model):
    with pytest.raises(magnitude.MagnitudeError):
        magnitude.engine.act("pull", model)
    assert cli.calls == []


def test_its_own_error_sentence_is_what_the_person_reads(cli):
    cli.error = "Not enough memory to load this model."
    with pytest.raises(magnitude.MagnitudeError, match="^Not enough memory to load this model.$"):
        magnitude.engine.act("load", MODEL)


def test_downloaded_models_are_remembered_for_when_it_is_not_running(cli, monkeypatch):
    cli.models = [record(INSTALLED)]
    assert magnitude.engine.rows()
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    later = magnitude.Engine()
    assert [m["id"] for m in later.known_models()] == [MODEL]
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    assert later.known_models() == []


def test_the_window_is_known_before_the_first_message_after_a_start(cli, monkeypatch):
    # 32,768 stood in the meter until a reply had come, for a model that was loaded with 131,072.
    spec = f"magnitude:{MODEL}"
    assert providers.context_window_for(spec, {}) == 32768  # nothing is known of it yet
    cli.models = [record(INSTALLED)]
    magnitude.engine.rows()
    assert providers.context_window_for(spec, {}) == 131072
    # In its first minutes Magnitude tries its models out again and says nothing about them.
    cli.models = [record(INSTALLED, servingState={"_tag": "Pending"})]
    magnitude.engine.rows()
    monkeypatch.setattr(magnitude_client, "_contexts", {})  # and then Cagentic is started again
    monkeypatch.setattr(magnitude, "engine", magnitude.Engine())
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert providers.context_window_for(spec, {}) == 131072


@pytest.mark.parametrize("sees", [True, False])
def test_whether_a_model_can_see_is_known_before_magnitude_runs(cli, monkeypatch, sees):
    # The first message after a start came without the warning, and the model, which had got only
    # the name red.png, said that the picture was red.
    serving = {"_tag": "Assessed", "capabilities": {"vision": sees}}
    for said in (serving, {"_tag": "Pending"}):  # it says nothing in its first minutes, see above
        cli.models = [record(INSTALLED, servingState=said)]
        magnitude.engine.rows()
    monkeypatch.setattr(magnitude_client, "_sees", {})  # and then Cagentic is started again
    monkeypatch.setattr(magnitude, "engine", magnitude.Engine())
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    client = magnitude_client.MagnitudeClient("http://127.0.0.1:9")
    assert client.model_limits(MODEL) == {"vision": sees}


def test_a_loaded_model_takes_as_long_a_chat_as_it_was_loaded_for(cli):
    loaded = {"_tag": "Ready", "allocation": {"contextWindowTokens": 65536}}
    cli.models = [record({"_tag": "Installed", "residencyState": loaded})]
    assert magnitude.engine.rows()[0]["context"] == 65536
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 65536


def test_its_suggestions_are_remembered_for_when_it_is_not_running(cli, monkeypatch):
    cli.picks = [record(None, modelId="hf:a/b/c")]
    assert [p["id"] for p in magnitude.engine.picks()] == ["hf:a/b/c"]
    cli.picks = []  # it says nothing while it is still measuring the computer
    assert magnitude.engine.picks()
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert [p["id"] for p in magnitude.Engine().picks()] == ["hf:a/b/c"]


@pytest.mark.parametrize(
    ("memory", "gpu", "ram"),
    [(("System", "PhysicalDevice"), 13, 20), (("System",), 0, 33), (("UnifiedMemory",), 0, 33)],
)
def test_no_graphics_card_is_claimed_where_there_is_none(cli, memory, gpu, ram):
    # Seen for real on a machine with no card: "9.8 GB on the graphics card".
    cli.memory, cli.models = memory, [record(INSTALLED)]
    row = magnitude.engine.rows()[0]
    assert (row["gpu"], row["ram"], row["disk"]) == (gpu, ram, 11)


# -- a stopped download leaves nothing ---------------------------------------

DOWNLOADING = {"_tag": "Installing", "progress": {"completedBytes": 5, "totalBytes": 9}}
OFFLINE = {"_tag": "InstallFailed", "failure": {"_tag": "NetworkUnavailable"}}
# How one that was cut off stands there for about a second after a start. Then it goes on.
CUT_OFF = {"_tag": "NotInstalled"}


@pytest.mark.parametrize(
    "chosen, largest, limited",
    [("Auto", 786432, True), ("Auto", 65536, False), ("Fixed", 786432, False)],
)
def test_a_huge_automatic_context_is_limited_before_the_first_load(
    cli, monkeypatch, chosen, largest, limited
):
    cli.context = (chosen, largest)
    monkeypatch.setattr(magnitude_client, "_contexts", {MODEL: 786432})
    engine = magnitude.Engine()
    engine.act("load", MODEL)
    engine.limit_context(MODEL)  # the first message, after the load: nothing left to ask
    asked = [c for c in cli.calls if c[1] == "context"]
    change = ["models", "context", MODEL, "131072", "--json"]
    assert asked == [["models", "context", MODEL, "--json"]] + [change] * limited
    assert cli.calls[-1][1] == "load"
    assert magnitude_client.known_context(MODEL) == (131072 if limited else 786432)


def test_the_context_of_a_model_is_one_of_the_sizes_there_is_room_for(cli, monkeypatch):
    monkeypatch.setattr(magnitude_client, "_contexts", {MODEL: 131072})
    engine = magnitude.Engine()
    assert engine.context_sizes(MODEL) == [32768, 65536, 131072]
    assert magnitude.usual_size([32768, 131072, 786432]) == 131072
    engine.set_context(MODEL, 65536)
    assert cli.calls[-1] == ["models", "context", MODEL, "65536", "--json"]
    assert magnitude_client.known_context(MODEL) == 65536
    # A choice is no automatic size any more, so nothing limits it before the next message.
    asked = len(cli.calls)
    engine.limit_context(MODEL)
    assert len(cli.calls) == asked
    for refused in (524288, 4096, 64000):  # no room, too short, none of its sizes
        with pytest.raises(magnitude.MagnitudeError):
            engine.set_context(MODEL, refused)
    # What it said last stands in while it isn't running.
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert magnitude.Engine().context_sizes(MODEL) == [32768, 65536, 131072]
    assert magnitude.Engine().context_sizes("hf:a/b/other.gguf") == []


def test_a_chosen_context_counts_before_magnitude_has_reckoned_with_it():
    # 0.3.60 went on naming the old size for some seconds, and the meter went back to it.
    model = record(INSTALLED)
    model["contextChoice"] = {"_tag": "Fixed", "tokens": 49152}
    assert magnitude.simplify(model)["context"] == 49152


def test_a_model_still_loads_when_its_context_cannot_be_read(cli):
    cli.refuse = "context"
    magnitude.Engine().act("load", MODEL)
    assert cli.calls[-1][1] == "load"


def test_the_context_is_settled_before_the_first_message_is_sent(server):
    order = []
    server.reply = 200, json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
    client = _client(server, prepare=lambda model: order.append((model, len(server.bodies))))
    client.chat(MODEL, ASK)
    assert order == [(MODEL, 0)]


def _actions(cli):
    return [c[1] for c in cli.calls if c[0] == "models" and c[1] not in ("list", "recommend")]


# -- a stopped download leaves nothing (Mete, Dec 2026) ----------------------


def _half_a_model():
    """Two of its files are here, the third is on its way."""
    done = [_blob("aa"), _blob("aa.integrity"), _blob("bb")]
    return [*done, _blob("cc.incomplete")]


@pytest.mark.parametrize(
    ("held", "asked"), [(DOWNLOADING, ["pull", "cancel"]), (OFFLINE, ["pull", "rm"])]
)
def test_a_stopped_download_in_several_files_leaves_none_of_them(cli, held, asked):
    # "cancel" deletes the file that is on its way, "rm" of a failed one deletes none, and both
    # say it went well: 154 of 229 MB stayed for good (0.3.51).
    magnitude.engine.note(MODEL)
    magnitude.engine.act("pull", MODEL)
    cli.models = [record(held)]
    files = _half_a_model()
    assert magnitude.engine.discard(MODEL)
    assert not any(f.exists() for f in files)
    assert _actions(cli) == asked and cli.models == []
    assert not magnitude.engine.unfinished()


def test_a_download_is_deleted_without_magnitude_and_noted_for_its_next_start(cli, monkeypatch):
    # It writes down what it was asked for, and goes on with that when it runs again.
    magnitude.engine.note(MODEL)
    files = _half_a_model()
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert magnitude.engine.discard(MODEL)
    assert not any(f.exists() for f in files) and _actions(cli) == []
    assert list(magnitude.engine.unfinished()) == [MODEL]


@pytest.mark.parametrize("kind", ["link", "hard link", "copy"])
def test_the_files_of_an_installed_model_stay(cli, kind):
    other = MODEL.replace("Q4_K_M", "Q8_0")
    theirs, half = _blob("dd", 77), _blob("ee", 20)
    name = theirs.parent.parent / "snapshots" / "9f3c" / "Qwen4-35B-A3B-Q8_0.gguf"
    name.parent.mkdir(parents=True)
    try:
        if kind == "link":
            name.symlink_to(theirs)
        elif kind == "hard link":
            name.hardlink_to(theirs)
        else:
            name.write_bytes(theirs.read_bytes())
    except OSError:
        pytest.skip("links need special rights here")
    magnitude.engine.note(MODEL)
    cli.models = [record(OFFLINE), record(INSTALLED, modelId=other)]
    assert magnitude.engine.discard(MODEL)
    assert theirs.exists() and not half.exists()


def test_nothing_is_deleted_where_the_names_are_of_an_unknown_kind(cli):
    blob = _blob("aa")
    note = blob.parent.parent / "snapshots" / "9f3c" / "model.gguf"
    note.parent.mkdir(parents=True)
    note.write_text("../../blobs/lfs-sha256-aa")
    assert magnitude_files.clear(magnitude._home() / "models" / "hub", MODEL)
    assert blob.exists()


def test_a_download_beside_it_keeps_its_files(cli):
    # Nobody can tell which of two downloads from one repository a finished part belongs to. So
    # that waits until the other one is over.
    other = MODEL.replace("Q4_K_M", "Q8_0")
    for model in (MODEL, other):
        magnitude.engine.note(model)
    cli.models = [record(DOWNLOADING), record(OFFLINE, modelId=other)]
    done = _blob("aa")
    assert not magnitude.engine.discard(MODEL)
    assert done.exists() and list(magnitude.engine.unfinished()) == [MODEL, other]
    assert magnitude.engine.discard(other)
    assert not done.exists() and not magnitude.engine.unfinished()


def test_a_download_from_elsewhere_holds_nothing_up(cli):
    # The files of the one that goes on are new too, and were taken for leftovers of this one.
    other = "hf:somebody/Else-GGUF/x.gguf"
    for model in (MODEL, other):
        magnitude.engine.note(model)
    cli.models = [record(DOWNLOADING), record(DOWNLOADING, modelId=other)]
    mine, theirs = _blob("aa"), _blob("bb", model=other)
    assert magnitude.engine.discard(MODEL)
    assert not mine.exists() and theirs.exists()


def test_a_drafter_from_another_repository_goes_too(cli):
    # Magnitude fetches a small second model that makes the first one quicker, from wherever.
    elsewhere = "hf:somebody/Drafters-GGUF/x.gguf"
    old = _blob("aa", model=elsewhere)
    os.utime(old, (1, 1))
    magnitude.engine.note(MODEL)
    new = _blob("bb.incomplete", model=elsewhere)
    # The disk's clock lags behind Python's: on Windows this file could look 15 ms older than the
    # download that brought it, and was kept.
    noted = magnitude.engine.unfinished()[MODEL]
    os.utime(new, (noted - 0.015, noted - 0.015))
    cli.models = [record(OFFLINE)]
    assert magnitude.engine.discard(MODEL)
    assert old.exists() and not new.exists()


def test_quitting_deletes_a_running_download_of_ours(cli, monkeypatch):
    process = _Process()
    magnitude.engine.note(MODEL)
    cli.models = [record(DOWNLOADING)]
    files = _half_a_model()
    magnitude.engine._process = process
    monkeypatch.setattr(sys, "platform", "linux")
    magnitude.engine.stop()
    assert _actions(cli) == ["cancel"] and process.ended
    assert not any(f.exists() for f in files) and not magnitude.engine.unfinished()


def test_quitting_never_waits_for_a_magnitude_that_hangs(cli, monkeypatch):
    # The program ends 10 seconds after a quit, whatever is busy then, and what it started and
    # didn't stop stays behind with a model's memory.
    process, killed = _Process(), []

    class Hanging:
        def wait(self, timeout=None):
            time.sleep(min(timeout or 0, 0.05))
            raise subprocess.TimeoutExpired("magnitude", timeout or 0)

        def kill(self):
            killed.append(1)

    for n in range(3):
        magnitude.engine.note(MODEL.replace("Q4", f"Q{n}"))
    files = _half_a_model()
    magnitude.engine._process = process
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(magnitude, "GOODBYE", 0.2)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: Hanging())
    began = time.monotonic()
    magnitude.engine.stop()
    assert time.monotonic() - began < 2 and process.ended and len(killed) == 3
    assert not any(f.exists() for f in files)
    assert len(magnitude.engine.unfinished()) == 3  # for its next start, to call them off


def test_quitting_ends_our_download_in_somebody_elses_magnitude_too(cli):
    theirs = MODEL.replace("Q4_K_M", "Q8_0")
    magnitude.engine.note(MODEL)
    cli.models = [record(DOWNLOADING), record(DOWNLOADING, modelId=theirs)]
    files = _half_a_model()
    magnitude.engine.stop()
    # Which of the finished parts are whose, nobody can tell.
    assert _actions(cli) == ["cancel"] and [f.exists() for f in files] == [True, True, True, False]
    assert list(magnitude.engine.unfinished()) == [MODEL]


@pytest.mark.parametrize(
    ("held", "expected"), [(DOWNLOADING, ["cancel"]), (CUT_OFF, ["rm"]), (INSTALLED, [])]
)
def test_a_download_cut_off_by_a_power_loss_is_deleted_at_the_next_start(
    cli, monkeypatch, held, expected
):
    # Looked at a second after its start, Magnitude hadn't begun again yet. That was taken for
    # over, and then it fetched the whole model, 5.2 GB, with nothing in the app that said so.
    magnitude.engine.note(MODEL)
    cli.models = [record(held)]
    files = _half_a_model()
    process, up = _Process(), []
    monkeypatch.setattr(magnitude, "alive", lambda _url: bool(up) and not process.ended)
    later = magnitude.Engine()
    assert later.clean_up() == [MODEL]
    # The files go at once. Magnitude, which still has it on its list, isn't started for that.
    assert not up and list(later.unfinished()) == [MODEL]
    assert not any(f.exists() for f in files)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: up.append(1) or process)
    assert later.ensure()
    assert _actions(cli) == expected and not later.unfinished()


def test_a_download_that_was_through_when_the_power_went_is_a_model(cli, monkeypatch):
    magnitude.engine.note(MODEL)
    file = _blob("aa")
    name = file.parent.parent / "snapshots" / "9f3c" / MODEL.rpartition("/")[2]
    name.parent.mkdir(parents=True)
    name.write_bytes(file.read_bytes())
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    assert magnitude.Engine().clean_up() == []
    assert file.exists() and not magnitude.engine.unfinished()


def test_a_download_that_goes_on_is_not_taken_for_one_that_was_cut_off(cli, monkeypatch):
    # Magnitude crashed in the middle of it, and the download starts it again.
    magnitude.engine.note(MODEL)
    cli.models = [record(DOWNLOADING)]
    files, up = _half_a_model(), []
    monkeypatch.setattr(magnitude, "alive", lambda _url: bool(up))
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: up.append(1) or _Process())
    assert magnitude.engine.ensure()
    assert _actions(cli) == [] and all(f.exists() for f in files)


def test_a_finished_download_and_other_peoples_are_left_alone(cli):
    magnitude.engine.note(MODEL)
    cli.models = [record(INSTALLED), record(OFFLINE, modelId="hf:a/b/theirs.gguf")]
    assert magnitude.engine.follow(MODEL)["state"] == "installed"
    assert _actions(cli) == [] and not magnitude.engine.unfinished()


def test_a_clean_up_that_fails_is_tried_again_at_the_next_start(cli):
    magnitude.engine.note(MODEL)
    cli.models, cli.refuse = [record(DOWNLOADING)], "cancel"
    with pytest.raises(magnitude.MagnitudeError):
        magnitude.engine.discard(MODEL)
    assert list(magnitude.engine.unfinished()) == [MODEL]


def test_notes_an_older_version_wrote_are_read(cli):
    storage.put("magnitude", "unfinished", [MODEL])
    assert list(magnitude.engine.unfinished()) == [MODEL]


# -- starting, stopping, installing -----------------------------------------


class _Process:
    pid = 4242

    def __init__(self, code=None):
        self.code, self.ended = code, False

    def poll(self):
        return 0 if self.ended else self.code

    def terminate(self):
        self.ended = True

    kill = terminate

    def wait(self, timeout=None):
        return 0


def test_an_engine_that_hangs_at_startup_is_ended(monkeypatch):
    # Reported on Windows for 0.3.19: one core at 100% and the port never opens.
    process = _Process()
    monkeypatch.setattr(magnitude, "START_TIMEOUT", 0.05)
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: process)
    monkeypatch.setattr(magnitude.subprocess, "run", lambda *_a, **_k: process.terminate())
    assert magnitude.engine.ensure() is False
    assert process.ended


def _refused(*_a, **_k):
    raise PermissionError(5, "Access is denied")


@pytest.mark.parametrize(
    "installed, start, says",
    [
        # The real one, half installed: "not inside a complete Magnitude installation", after 0.4 s.
        (True, lambda *_a, **_k: _Process(code=1), "closes right after it starts"),
        (True, _refused, "didn't let it start"),
        (False, None, "isn't on this computer any more"),
    ],
)
def test_a_magnitude_that_cannot_start_does_not_ask_for_patience(
    monkeypatch, installed, start, says
):
    # "Try again in a minute" stood there each time, for as long as anybody tried.
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude" if installed else None)
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    monkeypatch.setattr(magnitude.Engine, "SIGN_OF_LIFE", 0.05)
    monkeypatch.setattr(magnitude.subprocess, "Popen", start)
    assert magnitude.engine.ensure() is False
    said = magnitude.engine.trouble
    assert says in said and "in a minute" not in said and "models stay" in said
    # The next download installs it again, which its file being there had ruled out.
    tried = []
    monkeypatch.setattr(magnitude.Engine, "_install", lambda _self: tried.append(1))
    assert magnitude.missing()
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    assert magnitude.missing() is not installed  # somebody else has repaired it meanwhile
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    if installed:  # and after an install that brought nothing better
        with pytest.raises(magnitude.MagnitudeError, match=says):
            magnitude.engine.install()
        assert tried == [1]


def test_somebody_elses_magnitude_that_is_just_starting_again_is_waited_for(monkeypatch):
    # Its engine had crashed, or was being updated: nothing answers for two seconds. Ours ended at
    # once, because that one is there, and the person was told to install Magnitude again.
    back = time.monotonic() + 0.4
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: time.monotonic() > back)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: _Process(code=1))
    assert magnitude.engine.ensure() and not magnitude.engine.broken


def test_a_port_that_another_program_has_is_named(monkeypatch):
    # Only a program that speaks HTTP was found there. With any other one the advice was to install
    # Magnitude again, and the next download would have done so.
    with socket.create_server(("127.0.0.1", 0)) as theirs:
        port = theirs.getsockname()[1]
        monkeypatch.setenv("MAGNITUDE_PORT", str(port))
        monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
        monkeypatch.setattr(magnitude, "alive", lambda _url: False)
        monkeypatch.setattr(magnitude, "_health", lambda _url: None)
        monkeypatch.setattr(magnitude.Engine, "SIGN_OF_LIFE", 0.05)
        monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: _Process(code=1))
        assert magnitude.engine.ensure() is False
    assert magnitude.engine.trouble.startswith(f"Another program is using port {port},")
    assert not magnitude.engine.broken


def test_an_engine_that_was_already_running_is_left_alone(monkeypatch):
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: pytest.fail("started"))
    assert magnitude.engine.ensure()
    magnitude.engine.stop()


@pytest.fixture()
def served(cli, monkeypatch):
    """The copies of `magnitude serve` that this process started, one after the other."""
    copies: list[_Process] = []
    before = threading.enumerate()
    start, run = magnitude.subprocess.Popen, magnitude.subprocess.run

    def end(command, **_k):  # as Windows does it
        ends = Path(command[0]).stem.lower() == "taskkill"
        return copies[-1].terminate() if ends else run(command, **_k)

    def begin(command, **_k):
        if command[1:] != ["serve"]:
            return start(command, **_k)
        copies.append(_Process())
        return copies[-1]

    monkeypatch.setattr(magnitude, "alive", lambda _url: any(c.poll() is None for c in copies))
    monkeypatch.setattr(magnitude.subprocess, "Popen", begin)
    monkeypatch.setattr(magnitude.subprocess, "run", end)
    monkeypatch.setattr(magnitude.Engine, "REST", 0.05)
    yield copies
    magnitude.engine._over = True
    for thread in threading.enumerate():
        # Or it goes on with what the next test puts there. Those of other tests sleep for minutes.
        if thread.name == "cagentic-magnitude" and thread not in before:
            thread.join(5)


def test_the_magnitude_we_started_ends_once_nothing_needs_it(cli, served):
    # After "Unload" it kept 600 MB and more until Cagentic was closed, while somebody played a game,
    # and nothing on the page showed that or could end it.
    busy = [
        {"_tag": "Installed", "residencyState": {"_tag": "Ready"}},
        {"_tag": "Installing", "progress": {}},
        {"_tag": "Optimizing"},
    ]
    cli.models = [record(busy[0])]
    assert magnitude.engine.ensure()
    for held in busy:
        cli.models = [record(held)]
        time.sleep(0.3)
        assert not served[0].ended
    cli.models = [record(INSTALLED)]
    deadline = time.monotonic() + 5
    while not served[0].ended and time.monotonic() < deadline:
        magnitude.engine.known_models()  # what the menu asks for doesn't keep it
        time.sleep(0.01)
    assert served[0].ended and len(served) == 1
    assert [m["id"] for m in magnitude.engine.known_models()] == [MODEL]  # still offered
    assert magnitude.engine.ensure() and len(served) == 2 and not served[1].ended


def test_a_magnitude_that_is_too_busy_to_answer_is_not_taken_for_an_idle_one(
    cli, served, monkeypatch
):
    # Its list is empty here for as long as it says nothing, as with a big model on its way in: two
    # such moments would have ended it in the middle of an answer.
    cli.models = [record({"_tag": "Installed", "residencyState": {"_tag": "Ready"}})]
    assert magnitude.engine.ensure()
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    magnitude.engine.changed()  # a look that is still under way has seen it alive
    time.sleep(0.4)
    assert magnitude.engine.rows() == [] and not served[0].ended
    cli.error = "Magnitude can't be reached"
    time.sleep(0.4)
    assert not served[0].ended


@pytest.mark.parametrize("asked_for", ["a load", "a message"])
def test_what_it_was_asked_for_and_has_not_begun_is_not_nothing_to_do(
    cli, served, server, monkeypatch, asked_for
):
    # Its list says "installed" until it has taken the order to load, which was 20 s and more before
    # a first one. Cagentic took it for idle, and the load failed with "Magnitude closed while it
    # was loading this model" (GitHub's Windows machine with a shorter `REST`, Dec 2026).
    cli.models = [record(INSTALLED)]
    begins, run = threading.Event(), magnitude.subprocess.run

    def slowly(command, **kwargs):
        if command[1:3] == ["models", "load"]:
            begins.wait(5)
        return run(command, **kwargs)

    def answer(_body):
        begins.wait(5)
        return 200, json.dumps({"choices": [{"message": {"content": "Hello."}}]}).encode()

    monkeypatch.setattr(magnitude.subprocess, "run", slowly)
    server.reply = answer
    asked = {
        "a load": lambda: magnitude.engine.act("load", MODEL),
        "a message": lambda: _client(server).chat(MODEL, [{"role": "user", "content": "Hi"}]),
    }
    assert magnitude.engine.ensure()
    order = threading.Thread(target=asked[asked_for], daemon=True)
    order.start()
    time.sleep(0.5)
    assert not served[0].ended
    begins.set()
    order.join(5)
    deadline = time.monotonic() + 5
    while not served[0].ended and time.monotonic() < deadline:
        time.sleep(0.01)
    assert served[0].ended  # nothing came of it here, so nobody needs it any more


def test_a_message_in_the_moment_it_ends_starts_it_again(cli, served, monkeypatch):
    cli.models = [record(INSTALLED)]
    ending, end = threading.Event(), _Process.terminate

    def slowly(process):
        ending.set()
        time.sleep(0.2)  # it still answers for that long
        end(process)

    monkeypatch.setattr(_Process, "terminate", slowly)
    assert magnitude.engine.ensure() and ending.wait(5)
    assert magnitude.engine.ensure() and served[0].ended
    assert len(served) == 2 and not served[1].ended


def test_nothing_starts_it_again_once_the_app_quits(monkeypatch):
    # Whoever waited for its start tried again at once: a second Magnitude 2 ms after the quit had
    # ended the first, and nobody was left to end that one.
    started = []
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    monkeypatch.setattr(
        magnitude.subprocess, "Popen", lambda *_a, **_k: started.append(_Process()) or started[-1]
    )
    monkeypatch.setattr(magnitude.subprocess, "run", lambda *_a, **_k: started[-1].terminate())
    answers = []
    waiting = threading.Thread(
        target=lambda: answers.extend([magnitude.engine.ensure(), magnitude.engine.ensure()])
    )
    waiting.start()
    while not started:
        time.sleep(0.01)
    magnitude.engine.stop()
    waiting.join(5)
    assert answers == [False, False] and len(started) == 1 and started[0].ended


def test_quitting_frees_what_we_loaded_into_somebody_elses_magnitude(cli):
    # Ours ends with the app, and the memory with it. One that its own app started goes on, and
    # held the 35 GB that Cagentic had put there.
    theirs = record({"_tag": "Installed", "residencyState": {"_tag": "Ready"}}, modelId=OTHER)
    cli.models = [record(INSTALLED), theirs]
    magnitude.engine.rows()
    magnitude.engine.act("load", MODEL)
    magnitude.engine.limit_context(OTHER)  # what a message to it does; it was there already
    cli.calls.clear()
    magnitude.engine.stop()
    assert [c[1:3] for c in cli.calls if c[1] != "list"] == [["stop", MODEL]]


def test_an_engine_that_comes_back_by_itself_is_waited_for(monkeypatch):
    # Its service starts the engine again when that has crashed, within seconds. Cagentic ended the
    # service at that moment, and everything began all over.
    process, looks = _Process(), iter([False, False, False, True])
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: next(looks))
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: pytest.fail("started"))
    magnitude.engine._process = process
    assert magnitude.engine.ensure() and not process.ended


def test_a_message_waits_for_an_engine_that_is_coming_back(server):
    answers = iter(
        [_refusal("gateway_unavailable", "unavailable", 502), _stream(_delta("stop", content="Hi"))]
    )
    server.reply = lambda _body: next(answers)
    waited = []
    client = _client(server, ensure=lambda: not waited.append(1))
    assert list(client.chat_stream_assembled(MODEL, ASK))[0] == ("delta", "Hi") and waited == [1]


def test_another_program_at_its_port_is_not_magnitude(server, monkeypatch):
    # Any program that answers "/health" counted as Magnitude, and nothing worked. Where one is in
    # the way, trying again in a minute doesn't help either.
    port = server.server_port
    monkeypatch.setenv("MAGNITUDE_PORT", str(port))
    assert not magnitude.alive(magnitude.base_url())
    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: _Process(code=1))
    client = _client(server, ensure=magnitude.engine.ensure)
    client.base_url = "http://127.0.0.1:9"
    with pytest.raises(OllamaUnreachableError, match=f"Another program is using .*{port}"):
        client.chat(MODEL, ASK)


def test_after_a_crash_the_models_are_looked_at_again(server, cli, monkeypatch):
    # For a moment the list still said "loaded", so the next message waited without a word for a
    # model that was being loaded.
    monkeypatch.setattr(magnitude.Engine, "FRESH", 60.0)
    cli.models = [record({"_tag": "Installed", "residencyState": {"_tag": "Ready"}})]
    assert magnitude.engine.rows()[0]["state"] == "loaded"
    cli.models = [record(INSTALLED)]
    server.reply = _stream(json.loads(_refusal("worker_exited", "worker lost")[1]))
    with pytest.raises(OllamaError):
        list(_client(server).chat_stream_assembled(MODEL, ASK))
    assert magnitude.engine.rows()[0]["state"] == "installed"


def test_the_installer_is_pinned_and_never_asks_to_skip_the_script_policy(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    command = magnitude.install_command()
    assert command[-1].endswith(f"-Version {magnitude.TESTED_VERSION}")
    assert "https://magnitude.dev/install.ps1" in command[-1]
    assert "Bypass" not in command
    monkeypatch.setattr(sys, "platform", "linux")
    assert magnitude.install_command("/tmp/i.sh")[1:] == [
        "/tmp/i.sh",
        "--version",
        magnitude.TESTED_VERSION,
    ]


def test_the_installer_does_not_inherit_powershell_7s_modules(monkeypatch):
    monkeypatch.setenv("PSModulePath", "C:/Program Files/PowerShell/7/Modules")
    env = magnitude._install_env()
    assert "PATH" in env and not [k for k in env if k.upper() == "PSMODULEPATH"]


def test_a_failed_install_can_be_tried_again(monkeypatch):
    def refuse(*_a, **_k):
        raise magnitude.requests.ConnectionError("no route")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(magnitude.requests, "get", refuse)
    for _ in range(2):
        with pytest.raises(magnitude.MagnitudeError, match="can't be reached"):
            magnitude.engine.install()


@pytest.mark.parametrize("why", ["no internet", "full disk", "refused"])
def test_an_install_that_fails_says_what_helps(monkeypatch, why):
    # "Magnitude's installer didn't finish. The reason is in Cagentic's log." On Windows that was
    # also the answer to a missing internet: the installer is fetched by PowerShell there, which
    # says what is wrong in the language of the computer.
    def head(*_a, **_k):
        if why == "no internet":
            raise magnitude.requests.ConnectionError("no route")

    free = 300 * 10**6 if why == "full disk" else 900 * 10**9
    script = SimpleNamespace(content=b"", raise_for_status=lambda: None)
    monkeypatch.setattr(magnitude.requests, "get", lambda *_a, **_k: script)
    line = [sys.executable, "-c", "import sys; sys.exit('Er is iets misgegaan')"]
    monkeypatch.setattr(magnitude, "install_command", lambda _script="": line)
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    monkeypatch.setattr(magnitude.requests, "head", head)
    monkeypatch.setattr(magnitude.shutil, "disk_usage", lambda _path: SimpleNamespace(free=free))
    with pytest.raises(magnitude.MagnitudeError) as told:
        magnitude.Engine().install()
    words, passes = {
        "no internet": ("magnitude.dev can't be reached. Check your internet", magnitude.WAIT),
        "full disk": ("needs about 2 GB to install, and the drive has 300 MB free. Free some", ""),
        "refused": ("didn't finish. Try again, or install it yourself from magnitude.dev", ""),
    }[why]
    assert words in str(told.value)
    assert not passes or told.value.problem.passes == passes  # the download goes on by itself


def _installer(monkeypatch, tmp_path, seconds=20.0):
    """A stand-in for the installer. A program it starts does the work, as one that unpacks does,
    and leaves a file where temporary ones go. Returns what that program writes to as it works."""
    works = tmp_path / "works.txt"
    child = (
        "import sys, tempfile, time\n"
        "open(tempfile.mkstemp()[1], 'w').write('half of Magnitude')\n"
        "open(sys.argv[1], 'w').write(tempfile.gettempdir())\n"
        "for _ in range(int(float(sys.argv[2]) * 20)):\n"
        "    open(sys.argv[1], 'a').write('.')\n"
        "    time.sleep(0.05)\n"
    )
    parent = (
        "import subprocess, sys\n"
        f"sys.exit(subprocess.call([sys.executable, '-c', {child!r}, *sys.argv[1:]]))\n"
    )
    line = [sys.executable, "-c", parent, str(works), str(seconds)]
    monkeypatch.setattr(magnitude, "install_command", lambda _script="": line)
    script = SimpleNamespace(content=b"", raise_for_status=lambda: None)
    monkeypatch.setattr(magnitude.requests, "get", lambda *_a, **_k: script)
    return works


def _until(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it never happened"
        time.sleep(0.01)


def _at_work(works):
    before = works.stat().st_size
    time.sleep(0.4)
    return works.stat().st_size > before


@pytest.mark.parametrize("how", ["cancel", "quit"])
def test_the_installer_ends_with_the_download_it_is_for(monkeypatch, tmp_path, how):
    # "Cancelled", said the row, and the installer went on unseen for minutes, also after a quit.
    works, big = _installer(monkeypatch, tmp_path), local_models.PREFIX + MODEL
    downloads = local_models.Downloads()
    downloads.start(big)
    _until(lambda: works.exists() and works.stat().st_size)
    if how == "cancel":
        assert downloads.cancel(big)
    else:
        downloads.stop()
    _until(lambda: downloads.over(big), 5.0)
    assert not _at_work(works)
    # And what it had fetched so far isn't left among the temporary files.
    assert not os.path.isdir(works.read_text().rstrip("."))


def test_the_installer_goes_on_for_another_model_that_waits_for_it(monkeypatch, tmp_path):
    works = _installer(monkeypatch, tmp_path)
    first, second = (local_models.PREFIX + m for m in (MODEL, OTHER))
    downloads = local_models.Downloads()
    downloads.start(first)
    _until(lambda: works.exists() and works.stat().st_size)
    downloads.start(second)
    # Not after a time: on GitHub's Windows the second one came later than 0.3 s.
    _until(lambda: len(magnitude.engine._awaited) == 2)
    assert downloads.cancel(first)
    before = works.read_text()
    _until(lambda: len(works.read_text()) > len(before) + 8)
    assert works.read_text().startswith(before), "the same installer, not one begun anew"
    assert downloads.cancel(second)
    _until(lambda: downloads.over(first) and downloads.over(second), 5.0)
    assert not _at_work(works)


def test_the_port_follows_magnitudes_own_settings(monkeypatch, tmp_path):
    assert magnitude.base_url() == "http://127.0.0.1:9"
    monkeypatch.delenv("MAGNITUDE_PORT")
    assert magnitude.base_url() == "http://127.0.0.1:10100"
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.json").write_text('{"network": {"port": 12000}}', "utf-8")
    assert magnitude.base_url() == "http://127.0.0.1:12000"


# -- in the app -------------------------------------------------------------


class _Idle:
    def list_models(self):
        return []


@pytest.fixture()
def gateway(monkeypatch, tmp_path):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    agent = Agent(_Idle(), "qwen3:8b", tmp_path, stream=True)
    return Gateway(agent, {"host": "http://127.0.0.1:9"}, port=0)


def test_a_spec_is_split_and_named():
    spec = f"magnitude:{MODEL}"
    assert providers.parse_model(spec) == ("magnitude", MODEL)
    assert model_names.parts(spec)[:2] == ("Qwen4 35B A3B", "unsloth")
    assert model_names.parts("magnitude:local:My model:ab12")[:2] == ("My model", "")
    cfg: dict = {}
    config.set_model_capability(cfg, spec, "context_window", 5000)
    assert providers.context_window_for(spec, cfg) == 5000


def test_only_a_reply_in_progress_stops_a_model_from_being_deleted(gateway, cli, monkeypatch):
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: [])
    loaded = {"_tag": "Installed", "residencyState": {"_tag": "Ready"}}
    cli.models = [record(loaded)]
    assert magnitude.simplify(cli.models[0])["state"] == "loaded"
    gateway._activate_model(f"magnitude:{MODEL}")
    with gateway._turn_lock:
        result, status = gateway.delete_local_model(f"magnitude:{MODEL}")
    assert status == 409 and "message is being answered" in result["error"]
    assert not any(call[1] == "rm" for call in cli.calls)

    real = magnitude.subprocess.run

    def run(command, **kw):
        if command[1:3] == ["models", "stop"]:
            cli.models = [record(INSTALLED)]
        if command[1:3] == ["models", "rm"]:
            cli.models = []
        return real(command, **kw)

    monkeypatch.setattr(magnitude.subprocess, "run", run)
    result, status = gateway.delete_local_model(f"magnitude:{MODEL}")
    assert status == 200 and result["switched"] and result["model"] == ""
    acted = [call[1] for call in cli.calls if call[1] in ("stop", "rm")]
    assert acted == ["stop", "rm"]


# ------------------------------------------------------------- an older one ----


@pytest.fixture()
def older(monkeypatch):
    """Magnitude 0.3.51 is installed; its installer brings the tested version."""
    here = SimpleNamespace(version=(0, 3, 51), installs=0, theirs=False)

    def install(_self):
        here.installs += 1
        here.version = magnitude._numbers(magnitude.TESTED_VERSION)

    monkeypatch.setattr(magnitude, "executable", lambda: sys.executable)
    monkeypatch.setattr(magnitude, "_version", lambda *_a: here.version)
    monkeypatch.setattr(magnitude, "alive", lambda _url: here.theirs)
    monkeypatch.setattr(magnitude.Engine, "_install", install)
    monkeypatch.setattr(magnitude.Engine, "ensure", lambda _self: True)
    return here


OWN = "hf:magnitudedev/Muse-Glimmer-1.5-30B-Magnitude/EQ3/Muse-Glimmer-1.5-30B-EQ3.gguf"


def test_only_a_file_in_its_own_format_needs_the_newer_magnitude(older):
    assert magnitude.needs(OWN) == "update"
    assert magnitude.needs(MODEL) == ""
    for version in ((0, 3, 60), (0, 4, 0), ()):  # and one that doesn't say is left alone
        older.version = version
        assert magnitude.needs(OWN) == ""


def test_an_update_waits_until_a_reply_has_ended(older, monkeypatch):
    # Windows can't replace a program that runs, and ending it would cut the reply off.
    engine = magnitude.Engine()
    busy = [True]
    monkeypatch.setattr(magnitude.Engine, "_in_use", lambda _self: busy[0])
    updating = threading.Thread(target=engine.install, kwargs={"update": True})
    updating.start()
    time.sleep(0.2)
    assert older.installs == 0
    busy[0] = False
    updating.join(5)
    assert older.installs == 1 and not magnitude.outdated()


def test_somebody_elses_magnitude_is_never_ended_for_an_update(older):
    older.theirs = True
    with pytest.raises(magnitude.MagnitudeError, match="close it and try again"):
        magnitude.Engine().install(update=True)
    assert older.installs == 0


def test_an_update_nobody_asked_for_does_not_happen(older):
    magnitude.Engine().install()
    assert older.installs == 0


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a shell script")
def test_an_update_is_seen_though_the_programs_date_stays_the_same(monkeypatch, tmp_path):
    # All of Magnitude's programs are dated 1970. The version was remembered by that date, so on a
    # real Windows and a real Mac "updating it changed nothing" ended every update (Dec 2026).
    program = tmp_path / "magnitude"
    monkeypatch.setattr(magnitude, "executable", lambda: str(program))
    for version, old in (("0.3.51", True), (magnitude.TESTED_VERSION, False)):
        program.write_text(f"#!/bin/sh\necho {version}\n")
        program.chmod(0o755)
        os.utime(program, (0, 0))
        assert magnitude.outdated() is old


def test_what_it_says_of_a_files_fit_is_read_before_a_download(cli, monkeypatch):
    """`models show` answers for every file of a repository, as 0.3.60 was seen to."""
    monkeypatch.setattr(magnitude, "executable", lambda: Path("/opt/magnitude"))
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    place = {"deviceBytes": 5, "hostBytes": 6, "diskBytes": 7}
    fits = {"_tag": "Fits", "residency": {"_tag": "Streamed"}, "placement": place}
    cli.versions = [
        {"modelId": "hf:a/B-GGUF/Q4.gguf", "assessment": fits},
        {"modelId": "hf:a/B-GGUF/Q8.gguf", "assessment": {"_tag": "DoesNotFit", "deficitBytes": 9}},
        {"modelId": "hf:a/B-GGUF/odd.gguf"},
        {"assessment": fits},
    ]
    told = magnitude.Engine().inspect("a/B-GGUF")
    assert ["models", "show", "a/B-GGUF", "--json"] in cli.calls
    small, large, odd = told.values()
    assert (small["fit"], small["streamed"], small["disk"]) == ("yes", True, 7)
    assert (large["fit"], large["short_by"]) == ("no", 9)
    assert odd["fit"] == "checking"


@pytest.mark.parametrize("repo", ["--help", "-x/y", "a/b/c", "a", "a/b c"])
def test_only_a_repository_is_asked_about(cli, repo):
    with pytest.raises(magnitude.MagnitudeError):
        magnitude.Engine().inspect(repo)
    assert cli.calls == []
