"""Magnitude, the second local engine: its chat protocol, its command line, and the two together.

Nothing here runs the real program. The records below are cut from what 0.3.51 printed, and the
chat server speaks the event stream it was seen to send.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cagentic import config, magnitude, magnitude_client, providers
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.engine import _context_overflow
from cagentic.gateway import Gateway, model_display_name
from cagentic.magnitude_client import MagnitudeClient
from cagentic.ollama_client import OllamaError, OllamaUnreachableError

MODEL = "hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf"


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
        data = [{"id": MODEL, "context_length": 131072}]
        self._send(200, json.dumps({"object": "list", "data": data}).encode())

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        self.server.bodies.append(json.loads(self.rfile.read(size)))
        self._send(*self.server.reply)


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    httpd.bodies = []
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


def test_reasoning_is_wrapped_and_tool_calls_are_assembled(server):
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
    text = "<think>Look first.</think>Reading."
    assert "".join(v for k, v in events if k == "delta") == text == done["message"]["content"]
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


def test_dials_are_sent_under_magnitudes_names(server):
    message = {"message": {"content": "hi"}}
    server.reply = (200, json.dumps({"choices": [message]}).encode())
    client = _client(server, num_predict=50, think=False)
    client.chat(MODEL, ASK, options={"repeat_penalty": 1.2, "num_ctx": 8192})
    body = server.bodies[0]
    assert body["repetition_penalty"] == 1.2
    assert body["max_tokens"] == 50 and body["enable_thinking"] is False
    assert "num_ctx" not in body and "repeat_penalty" not in body


def test_the_context_window_is_the_one_magnitude_serves(server):
    client = _client(server)
    assert client.list_models() == [f"magnitude:{MODEL}"]
    assert providers.context_window_for(f"magnitude:{MODEL}", {}) == 131072
    assert providers.price_for(f"magnitude:{MODEL}", {}) == (0.0, 0.0)


def test_a_message_starts_the_engine_once_and_says_so_when_it_cannot():
    starts = []

    def ensure():
        starts.append(1)
        return False

    client = MagnitudeClient("http://127.0.0.1:9", ensure=ensure)
    with pytest.raises(OllamaUnreachableError, match="Magnitude isn't running"):
        client.chat(MODEL, ASK)
    assert starts == [1]


# -- its command line -------------------------------------------------------


@pytest.fixture()
def cli(monkeypatch):
    """A `magnitude` that answers from a table and remembers what it was asked."""

    class Cli:
        calls: list[list[str]] = []
        models: list[dict] = []
        picks: list[dict] = []
        error = ""
        refuse = ""
        memory = ("System", "PhysicalDevice")
        context = ("Auto", 32768)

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
        elif command[1] == "hardware":
            out = {"hardware": {"memoryDomains": [{"kind": k} for k in fake.memory]}}
        elif command[1:3] == ["models", "recommend"]:
            out = {"models": [{"model": m} for m in fake.picks]}
        return subprocess.CompletedProcess(command, 0, json.dumps(out).encode(), b"")

    monkeypatch.setattr(magnitude, "executable", lambda: "/opt/magnitude")
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    monkeypatch.setattr(magnitude.subprocess, "run", run)
    return fake


def test_a_model_record_becomes_one_flat_row():
    row = magnitude.simplify(record(INSTALLED))
    assert (row["name"], row["state"], row["fit"]) == ("Qwen4 35B A3B", "installed", "yes")
    assert (row["gpu"], row["ram"], row["disk"], row["streamed"]) == (13, 20, 11, True)
    assert row["speed"] == 12.3 and row["active_params"] == 3_000_000_000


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


def test_a_failed_download_says_what_to_do():
    failure = {
        "_tag": "InsufficientDiskSpace",
        "requiredBytes": 73 * 1024**3,
        "availableBytes": 41 * 1024**3,
    }
    row = magnitude.simplify(record({"_tag": "InstallFailed", "failure": failure}))
    assert row["state"] == "failed"
    assert row["error"] == "Not enough disk space: it needs 73 GB and 41 GB is free."


def test_an_unfamiliar_record_costs_facts_not_the_list():
    row = magnitude.simplify({"modelId": "local:x:1"})
    assert row["name"] == "local:x:1" and row["fit"] == "checking" and row["speed"] is None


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
    assert magnitude.engine.status()["running"]
    monkeypatch.setattr(magnitude, "alive", lambda _url: False)
    later = magnitude.Engine()
    assert [m["id"] for m in later.known_models()] == [MODEL]
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    assert later.known_models() == []


def test_a_downloaded_model_is_not_also_recommended(cli):
    cli.models, cli.picks = [record(INSTALLED)], [record(None), record(None, modelId="hf:a/b/c")]
    assert [p["id"] for p in magnitude.engine.status()["picks"]] == ["hf:a/b/c"]


@pytest.mark.parametrize(
    ("memory", "gpu", "ram"),
    [(("System", "PhysicalDevice"), 13, 20), (("System",), 0, 33), (("UnifiedMemory",), 0, 33)],
)
def test_no_graphics_card_is_claimed_where_there_is_none(cli, memory, gpu, ram):
    # Seen for real on a machine with no card: "9.8 GB on the graphics card".
    cli.memory, cli.models = memory, [record(INSTALLED)]
    row = magnitude.engine.status()["models"][0]
    assert (row["gpu"], row["ram"], row["disk"]) == (gpu, ram, 11)


# -- a stopped download leaves nothing ---------------------------------------

DOWNLOADING = {"_tag": "Installing", "progress": {"completedBytes": 5, "totalBytes": 9}}
OFFLINE = {"_tag": "InstallFailed", "failure": {"_tag": "NetworkUnavailable"}}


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
    assert (MODEL in magnitude_client._contexts) is not limited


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


def test_a_failed_download_is_deleted_and_still_says_why(cli):
    magnitude.engine.act("pull", MODEL)
    cli.models = [record(OFFLINE)]
    magnitude.engine.status()
    # "rm" and "cancel" alone leave the files of a download that has ended (seen in 0.3.51).
    assert _actions(cli) == ["pull", "pull", "cancel"]
    cli.models = [record({"_tag": "NotInstalled"})]
    row = magnitude.engine.status()["models"][0]
    assert row["state"] == "failed" and "No connection" in row["error"]
    cli.models = []
    assert magnitude.engine.status()["models"][0]["error"] == row["error"]
    magnitude.engine.act("rm", MODEL)
    assert magnitude.engine.status()["models"] == []
    assert _actions(cli) == ["pull", "pull", "cancel"]


def test_quitting_deletes_a_running_download_of_ours(cli, monkeypatch):
    process = _Process()
    magnitude.engine.act("pull", MODEL)
    magnitude.engine._process = process
    monkeypatch.setattr(sys, "platform", "linux")
    magnitude.engine.stop()
    assert _actions(cli) == ["pull", "cancel"] and process.ended
    assert magnitude.engine._unfinished() == []


@pytest.mark.parametrize(("held", "expected"), [(DOWNLOADING, ["pull", "cancel"]), (INSTALLED, [])])
def test_a_download_cut_off_by_a_power_loss_is_deleted_at_the_next_start(
    cli, monkeypatch, held, expected
):
    magnitude.engine.act("pull", MODEL)
    cli.calls.clear()
    cli.models = [record(held)]
    process, up = _Process(), []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(magnitude, "alive", lambda _url: bool(up) and not process.ended)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: up.append(1) or process)
    later = magnitude.Engine()
    later.clean_up()
    assert _actions(cli) == expected
    assert later._unfinished() == [] and process.ended


def test_a_finished_download_and_other_peoples_are_left_alone(cli):
    magnitude.engine.act("pull", MODEL)
    cli.models = [record(INSTALLED), record(OFFLINE, modelId="hf:a/b/theirs.gguf")]
    magnitude.engine.status()
    assert _actions(cli) == ["pull"] and magnitude.engine._unfinished() == []


def test_a_clean_up_that_fails_is_tried_again_at_the_next_start(cli):
    magnitude.engine.act("pull", MODEL)
    cli.models, cli.refuse = [record(OFFLINE)], "cancel"
    magnitude.engine.status()
    magnitude.engine.status()
    assert _actions(cli) == ["pull", "pull", "cancel"]
    assert magnitude.engine._unfinished() == [MODEL]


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


def test_an_engine_that_was_already_running_is_left_alone(monkeypatch):
    monkeypatch.setattr(magnitude, "alive", lambda _url: True)
    monkeypatch.setattr(magnitude.subprocess, "Popen", lambda *_a, **_k: pytest.fail("started"))
    assert magnitude.engine.ensure()
    magnitude.engine.stop()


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
    magnitude.engine._install_now(None)
    install = magnitude.engine.status()["install"]
    assert install["state"] == "failed" and "couldn't be reached" in install["error"]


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
    assert model_display_name(spec) == ("Qwen4-35B-A3B-Q4_K_M", "unsloth")
    assert model_display_name("magnitude:local:My model:ab12") == ("My model", "")
    cfg: dict = {}
    config.set_model_capability(cfg, spec, "context_window", 5000)
    assert providers.context_window_for(spec, cfg) == 5000


def test_the_model_menu_lists_it_in_its_own_group(gateway, cli):
    cli.models = [record(INSTALLED)]
    gateway.magnitude_status()
    groups = {g["id"]: g for g in gateway.model_catalog()["groups"]}
    row = groups["magnitude"]["models"][0]
    assert (row["spec"], row["name"]) == (f"magnitude:{MODEL}", "Qwen4 35B A3B")
    assert row["params"] == "35B" and not row["remote"]
    assert all(m["source"] == "ollama" for m in groups["local"]["models"])


def test_switching_engines_frees_the_model_left_behind(gateway, cli, monkeypatch):
    freed, ready = [], threading.Event()

    def unload(name):
        freed.append(name)

    monkeypatch.setattr(gateway.model_memory, "unload", unload)
    monkeypatch.setattr(magnitude.engine, "ensure", lambda: ready.set() or True)
    assert "error" not in gateway.set_model(f"magnitude:{MODEL}")
    assert ready.wait(5) and freed == ["qwen3:8b"]
    stopped = threading.Event()
    monkeypatch.setattr(
        magnitude.engine, "act", lambda a, m: (a, m) == ("stop", MODEL) and stopped.set()
    )
    assert "error" not in gateway.set_model("qwen3:8b")
    assert stopped.wait(5)


def test_only_a_reply_in_progress_stops_a_model_from_being_deleted(gateway, cli, monkeypatch):
    monkeypatch.setattr(gateway, "installed_models", lambda: {"models": []})
    loaded = {"_tag": "Installed", "residencyState": {"_tag": "Ready"}}
    cli.models = [record(loaded)]
    assert magnitude.simplify(cli.models[0])["state"] == "loaded"
    gateway._activate_model(f"magnitude:{MODEL}")
    with gateway._turn_lock:
        result, status = gateway.magnitude_action("rm", MODEL)
    assert status == 409 and "writing a reply" in result["error"]
    assert not any(call[1] == "rm" for call in cli.calls)

    real = magnitude.subprocess.run

    def run(command, **kw):
        if command[1:3] == ["models", "stop"]:
            cli.models = [record(INSTALLED)]
        if command[1:3] == ["models", "rm"]:
            cli.models = []
        return real(command, **kw)

    monkeypatch.setattr(magnitude.subprocess, "run", run)
    result, status = gateway.magnitude_action("rm", MODEL)
    assert status == 200 and result["switched"] and result["model"] == result["active"] == ""
    acted = [call[1] for call in cli.calls if call[1] in ("stop", "rm")]
    assert acted == ["stop", "rm"]
    assert gateway.magnitude_action("nonsense")[1] == 404


def test_a_download_holds_off_a_restart_until_it_ends(gateway, cli):
    cli.models = [record({"_tag": "Installing", "progress": {}})]
    assert gateway.magnitude_action("pull", MODEL)[1] == 200
    assert gateway.is_busy()
    # Nobody has the page open when it ends, so asking has to notice.
    cli.models = [record(INSTALLED)]
    magnitude.engine._looked -= 60
    assert not gateway.is_busy()
