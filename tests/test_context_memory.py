"""Settings > Tuning > Context memory: Ollama keeps the context in less memory, without PowerShell.

Ollama takes it from its environment when it starts. So what has to hold: the system hands it to an
Ollama that we don't start, one that we do start gets today's value and not that of our own start, a
running one is restarted but never in the middle of a reply, and the page names a number only for
models whose context is plain to reckon.
"""

from __future__ import annotations

import plistlib
import subprocess
from types import SimpleNamespace

import pytest

from cagentic import desktop, ollama_env
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient

# As it was imported: for the tests, conftest puts a stand-in in its place.
WRITE_MAC = ollama_env._write_mac

GLIMMER = {  # from Ollama 0.40.26, as is what Ollama set aside for it
    "general.architecture": "muse-glimmer",
    "muse-glimmer.block_count": 52,
    "muse-glimmer.embedding_length": 6656,
    "muse-glimmer.attention.head_count": 32,
    "muse-glimmer.attention.head_count_kv": 2,
    "muse-glimmer.attention.key_length": 128,
    "muse-glimmer.attention.value_length": 128,
    "muse-glimmer.attention.sliding_window": 2048,
    "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13,
}
QWEN = {
    "general.architecture": "qwen3",
    "qwen3.block_count": 28,
    "qwen3.attention.head_count": 16,
    "qwen3.attention.head_count_kv": 8,
    "qwen3.attention.key_length": 128,
    "qwen3.attention.value_length": 128,
}
MIB = 1024 * 1024


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
    (tmp_path / "root").mkdir()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19517}}, port=19517)


@pytest.fixture
def with_app(monkeypatch) -> list[str]:
    """A Windows computer with Ollama's app, which is running. Returns what was done to it."""
    did: list[str] = []
    state = ["running"]
    monkeypatch.setattr(ollama_env, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ollama_env, "_registry", lambda name, machine=False: "")
    monkeypatch.setattr(ollama_env, "why_not", lambda host: "")
    monkeypatch.setattr(
        ollama_env, "stop", lambda: (did.append("stop"), state.__setitem__(0, "stopped"))
    )
    monkeypatch.setattr(desktop, "ollama_state", lambda client: state[0])

    def wake(client) -> str:
        did.append("start")
        state[0] = "running"
        return ""

    monkeypatch.setattr(desktop, "wake_ollama", wake)
    return did


def test_what_a_context_takes_is_what_ollama_sets_aside() -> None:
    plain = ollama_env.cost(QWEN)
    assert plain == {"token": 3584 * MIB // 32768, "fixed": 0}
    lean = ollama_env.cost(GLIMMER)
    assert lean is not None
    assert lean["token"] * 32768 == 416 * MIB and lean["token"] * 65536 == 832 * MIB
    assert lean["fixed"] == 117 * MIB
    assert ollama_env.SHARES["q8_0"] * 416 == 221, "as Ollama's log has it"


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        {k: v for k, v in GLIMMER.items() if not k.endswith("pattern")},
        {**QWEN, "qwen3.full_attention_interval": 4},
        {**QWEN, "qwen3.ssm.state_size": 16},
        {**QWEN, "qwen3.attention.shared_kv_layers": 10},
        {**QWEN, "qwen3.attention.key_length_mla": 128},
        {**QWEN, "qwen3.attention.head_count_kv": [8, 8]},
        {**QWEN, "qwen3.block_count": "many"},
    ],
)
def test_no_number_for_a_model_that_is_not_plain(info) -> None:
    assert ollama_env.cost(info) is None


def test_a_change_is_kept_by_the_system_and_restarts_ollama(gw, with_app, system_env) -> None:
    got, status = gw.set_context_memory("q8_0")
    assert status == 200 and got["context_memory"]["kind"] == "q8_0" and "problem" not in got
    assert system_env == {"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_FLASH_ATTENTION": "1"}
    assert with_app == ["stop", "start"]
    gw.set_context_memory("q8_0")
    assert with_app == ["stop", "start"], "nothing changed, so nothing is restarted"
    got, status = gw.set_context_memory("")
    assert status == 200 and got["context_memory"]["kind"] == "" and system_env == {}


def test_what_was_set_by_hand_shows(gw, system_env) -> None:
    system_env["OLLAMA_KV_CACHE_TYPE"] = "Q8_0"
    assert gw.tuning_status()["context_memory"]["kind"] == "q8_0"
    system_env["OLLAMA_KV_CACHE_TYPE"] = "f16"
    assert gw.tuning_status()["context_memory"]["kind"] == ""


def test_an_administrators_choice_can_be_undone(monkeypatch, system_env) -> None:
    monkeypatch.setattr(ollama_env, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ollama_env, "_registry", lambda name, machine=False: "q8_0" * machine)
    ollama_env.choose("")
    assert system_env == {"OLLAMA_KV_CACHE_TYPE": "f16"}


def test_a_reply_is_not_cut_off_for_it(gw, with_app, system_env) -> None:
    chat = gw._open
    chat.emit = lambda *a: None
    got, status = gw.set_context_memory("q8_0")
    assert status == 409 and "writing a reply" in got["error"]
    assert not with_app and not system_env


def test_an_ollama_that_is_not_running_is_left_alone(gw, with_app, system_env, monkeypatch) -> None:
    monkeypatch.setattr(desktop, "ollama_state", lambda client: "stopped")
    assert gw.set_context_memory("q4_0")[1] == 200
    assert system_env["OLLAMA_KV_CACHE_TYPE"] == "q4_0" and not with_app


def test_one_that_does_not_end_is_said(gw, with_app, system_env, monkeypatch) -> None:
    monkeypatch.setattr(desktop, "ollama_state", lambda client: "running")
    monkeypatch.setattr(ollama_env, "PATIENCE", 0.0)
    got, status = gw.set_context_memory("q8_0")
    assert status == 200 and "Quit it and open it again" in got["problem"]
    assert got["context_memory"]["kind"] == "q8_0", "it is saved, and counts at the next start"


@pytest.mark.parametrize("kind", ["q5", None, True, ["q8_0"], {}])
def test_only_sizes_that_ollama_has(gw, with_app, kind) -> None:
    assert gw.set_context_memory(kind)[1] == 400 and not with_app


def test_where_it_cannot_be_set_the_reason_is_said(gw, monkeypatch) -> None:
    assert "another computer" in ollama_env.why_not("http://192.168.1.5:11434")
    monkeypatch.setattr(ollama_env, "sys", SimpleNamespace(platform="linux"))
    assert "Linux" in ollama_env.why_not("http://localhost:11434")
    assert gw.set_context_memory("q8_0")[1] == 400
    monkeypatch.setattr(ollama_env, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(desktop, "_is_a_service", lambda host: False)
    for command, offered in (
        ([r"C:\x\Programs\Ollama\ollama app.exe", "hidden"], True),
        ([r"C:\x\ollama.exe", "serve"], False),
        (None, False),
    ):
        monkeypatch.setattr(desktop, "ollama_launch_command", lambda command=command: command)
        assert bool(ollama_env.why_not("http://localhost:11434")) is not offered


def test_an_ollama_we_start_gets_what_was_set_since_we_started(monkeypatch, system_env) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(
        desktop.subprocess, "Popen", lambda command, **kw: seen.append(kw["env"]) or object()
    )
    desktop.start_ollama(["ollama", "serve"])
    assert "OLLAMA_KV_CACHE_TYPE" not in seen[0]
    system_env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
    desktop.start_ollama(["ollama", "serve"])
    assert seen[1]["OLLAMA_KV_CACHE_TYPE"] == "q8_0"


def test_a_mac_is_told_again_at_every_sign_in(monkeypatch, tmp_path) -> None:
    ran: list[tuple] = []

    def run(*command):
        ran.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ollama_env, "_run", run)
    agent = tmp_path / "LaunchAgents" / "x.plist"
    monkeypatch.setattr(ollama_env, "_agent_file", lambda: agent)
    WRITE_MAC({"OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_FLASH_ATTENTION": "1"})
    assert ("launchctl", "setenv", "OLLAMA_KV_CACHE_TYPE", "q8_0") in ran
    job = plistlib.loads(agent.read_bytes())
    assert job["RunAtLoad"] and "setenv OLLAMA_KV_CACHE_TYPE q8_0" in job["ProgramArguments"][2]
    WRITE_MAC({"OLLAMA_KV_CACHE_TYPE": "", "OLLAMA_FLASH_ATTENTION": ""})
    assert ("launchctl", "unsetenv", "OLLAMA_KV_CACHE_TYPE") in ran and not agent.exists()


def test_the_advice_on_length_counts_the_smaller_memory() -> None:
    room = {"good": 32768, "slow": None}
    assert ollama_env.longer(room, 131072, "") == room
    assert ollama_env.longer(room, 131072, "q8_0") == {"good": 61440, "slow": None}
    assert ollama_env.longer(room, 40960, "q4_0") == {"good": 40960, "slow": None}
