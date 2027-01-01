from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from cagentic import cli, command_utils, config, github, notes, providers
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.browser import BrowserBridge
from cagentic.completion import script as completion_script
from cagentic.engine import Message, QueryEngine, process_user_input
from cagentic.gateway import GATEWAY_COMMAND_NAMES, GATEWAY_COMMANDS, Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.permissions import can_use_tool
from cagentic.prompt import (
    COMMAND_GROUPS,
    _attachment_completions,
    _safe_for_history,
    _toolbar_text,
)
from cagentic.state import AppState
from cagentic.tools import ToolContext, all_tool_schemas, dispatch, t_write_file

_RUN_SPEC = importlib.util.spec_from_file_location(
    "cagentic_source_runner", Path(__file__).resolve().parents[1] / "run.py"
)
assert _RUN_SPEC is not None and _RUN_SPEC.loader is not None
source_runner = importlib.util.module_from_spec(_RUN_SPEC)
_RUN_SPEC.loader.exec_module(source_runner)


class _NullClient:
    pass


class _CommandClient:
    def list_models(self) -> list[str]:
        return ["test-model"]

    def list_models_detailed(self) -> list[dict]:
        return [{"name": name} for name in self.list_models()]


class _ModelClient(_CommandClient):
    def list_models(self) -> list[str]:
        return ["llama3.2:3b", "qwen3.8:8b", "qwen3.8:27b"]


class _ReplyClient:
    def chat(self, **_kwargs) -> dict:
        return {"role": "assistant", "content": "preview complete"}


class _MCPStub:
    file_problem = ""

    def names(self) -> list[str]:
        return []

    def list_tools(self, _server: str) -> list[dict]:
        return []


class _BrowserStub:
    error = None

    def connect(self) -> bool:
        return False

    def how_to_connect(self) -> dict:
        return {"connected": False, "note": "", "folder": "/somewhere/extension"}


class _ScriptedPrompt:
    status_note = None
    backend = "test"

    def __init__(self, *lines: str) -> None:
        self._lines = iter(lines)
        self.workspace_provider = None
        self.context_provider = None
        # Every pre-fill the REPL offered, in order — this is how a half-typed
        # type-ahead line is handed back to the user.
        self.defaults: list[str] = []

    def set_workspace_provider(self, provider) -> None:
        self.workspace_provider = provider

    def set_context_provider(self, provider) -> None:
        self.context_provider = provider

    def ask(self, _prefix: str, default: str = "") -> str:
        self.defaults.append(default)
        return next(self._lines)


_COMMAND_PATHS = [
    ("chat",),
    ("run",),
    ("doctor",),
    ("sessions",),
    ("search",),
    ("context",),
    ("compact",),
    ("setup",),
    ("login",),
    ("logout",),
    ("completion",),
    ("config",),
    ("config", "reset"),
]


def _click_command(path: tuple[str, ...]) -> click.Command:
    command: click.Command = cli.cli
    for part in path:
        assert isinstance(command, click.Group)
        command = command.commands[part]
    return command


def _agent(tmp_path, monkeypatch) -> Agent:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return Agent(_NullClient(), "test-model", tmp_path, stream=True)


def _gateway(tmp_path, monkeypatch, *, client=None, cfg=None) -> Gateway:
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    agent = Agent(client or _NullClient(), "test-model", tmp_path, stream=True)
    return Gateway(agent, cfg if cfg is not None else {}, port=18990)


def test_terminal_model_command_resolves_short_words(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    there = _ModelClient()
    monkeypatch.setattr(
        cli.OllamaClient, "list_models_detailed", lambda _self: there.list_models_detailed()
    )
    agent = Agent(there, "llama3.2:3b", tmp_path, stream=True)
    activated: list[str] = []

    def activate(target, _cfg, model):
        activated.append(model)
        target.model = model
        target.state.update(active_model_spec=model)

    monkeypatch.setattr(cli, "_activate_model", activate)
    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    monkeypatch.setattr(cli.config, "save", lambda _cfg: None)
    monkeypatch.setattr(cli.sessions, "save", lambda _session, **_: None)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/model qwen 27b", "/quit"))

    assert cli.repl(agent, {}) == 0
    assert activated == ["qwen3.8:27b"]
    output = capsys.readouterr().out
    assert "switched to Qwen3.8 27B" in output


def test_the_terminal_can_correct_a_memory(tmp_path, monkeypatch, capsys):
    """It could only forget one, or ask the model to put it right."""
    from cagentic import memory

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    kept, _ = memory.remember("Sam lives in Izmir", source="noticed")
    agent = Agent(_ModelClient(), "llama3.2:3b", tmp_path, stream=False)
    monkeypatch.setattr(cli.sessions, "save", lambda _session, **_: None)
    lines = (
        f"/memory edit {kept.id} Sam lives in Berlin",
        f"/memory edit {kept.id}",
        f"/memory edit {kept.id} the password is kedi",
        "/groups disable memory",
        "/memory",
        "/quit",
    )
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))

    assert cli.repl(agent, {}) == 0
    (fixed,) = memory.list_memories()
    assert (fixed.id, fixed.text, fixed.source) == (kept.id, "Sam lives in Berlin", "told")
    said = capsys.readouterr().out
    assert "now: Sam lives in Berlin" in said and "/memory edit <id>" in said
    assert "looks like a password" in said and "memory is switched off" in said


def test_the_terminal_says_what_was_noticed_and_takes_back_what_was_kept(
    tmp_path, monkeypatch, capsys
):
    """The app has a line with Undo and a notice; the terminal had neither."""
    from cagentic import memory
    from cagentic.tools import dispatch

    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(cli.sessions, "save", lambda _session, **_: None)
    for text in ("Sam likes tea", "Sam likes black tea", "Sam lives in Izmir"):
        ctx = agent.ctx
        said = dispatch("memory", {"op": "remember", "text": text}, ctx)
        agent.messages.append({"role": "tool", "content": said, "_undo": ctx.undo})

    class _Away(_ScriptedPrompt):
        def ask(self, prefix: str, default: str = "") -> str:
            line = super().ask(prefix, default)
            if line == "/cost":
                memory.remember("Sam studies physics", source="noticed")  # nobody is typing
            return line

    lines = ("/cost", "/memory undo", "/memory undo", "/memory undo", "/memory undo", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _Away(*lines))
    # The clock of Windows ticks every 16 ms, so all of it can happen at one time.
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    assert cli.repl(agent, {}) == 0
    out = capsys.readouterr().out
    assert out.count("noticed in your chats: Sam studies physics") == 1
    steps = ["forgot: Sam lives in Izmir", "back to: Sam likes tea", "forgot: Sam likes tea"]
    assert [out.index(step) for step in steps] == sorted(out.index(step) for step in steps)
    assert "changed no memory or skill that can be taken back" in out
    assert [m.text for m in memory.list_memories()] == ["Sam studies physics"]


def test_memory_commands_change_nothing_in_a_dry_run(tmp_path, monkeypatch, capsys):
    """`/memory forget` and `/memory clear` really deleted, whatever the start screen said."""
    from cagentic import learn, memory

    agent = _agent(tmp_path, monkeypatch)
    kept, _ = memory.remember("Sam lives in Izmir")
    agent.state.update(dry_run=True)
    changes = (
        f"/memory forget {kept.id}",
        f"/memory edit {kept.id} Sam lives in Berlin",
        "/memory clear --yes",
        "/memory undo",
        "/memory learn off",
        "/learn off",
    )
    cfg: dict = {}
    lines = (*changes, "/memory", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda **_: _ScriptedPrompt(*lines))
    assert cli.repl(agent, cfg) == 0
    out = capsys.readouterr().out
    assert out.count("dry run: would execute") == len(changes)
    assert f"{kept.id}  Sam lives in Izmir" in out  # looking is fine
    assert [m.text for m in memory.list_memories()] == ["Sam lives in Izmir"] and learn.enabled(cfg)


def test_the_terminal_offers_to_remember_only_when_it_can(tmp_path, monkeypatch, capsys):
    from cagentic import memory
    from cagentic.tools import active_groups

    agent = _agent(tmp_path, monkeypatch)
    cli._settle_in(agent)
    assert "ask me to remember something" in capsys.readouterr().out
    memory.remember("Sam lives in Izmir")
    cli._settle_in(agent)
    assert "I know 1 thing about you  (/memory)" in capsys.readouterr().out
    agent.state.update(tool_groups=active_groups(None) - {"memory"})
    cli._settle_in(agent)
    out = capsys.readouterr().out
    assert "remember" not in out and "I know" not in out


def test_a_skill_loaded_by_hand_reaches_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    folder = tmp_path / ".cagentic" / "skills"
    folder.mkdir(parents=True)
    (folder / "review.md").write_text("description: how we review\n\nRead the tests first.\n")
    agent = Agent(_ModelClient(), "llama3.2:3b", tmp_path, stream=False)
    sent: list[list[dict]] = []

    def chat(model, messages, **_kw):
        sent.append(messages)
        return {"role": "assistant", "content": "ok"}

    monkeypatch.setattr(agent.engine.client, "chat", chat, raising=False)
    saved: list[dict] = []
    monkeypatch.setattr(cli.sessions, "save", lambda session, **_: saved.append(session))
    monkeypatch.setattr(
        cli.terminal_models.Engines, "get_ready", lambda *_: 0
    )  # there is no Ollama
    monkeypatch.setattr(
        cli, "Prompt", lambda: _ScriptedPrompt("/skill Review", "look at my change", "/quit")
    )

    assert cli.repl(agent, {}) == 0
    assert "Read the tests first." in str(sent[0])
    assert "Read the tests first." not in str(sent[0][0])  # not in the system prompt
    assert "loaded 'Review'" in capsys.readouterr().out
    # The chat is called after the question and shows only that.
    messages = agent.engine.messages
    assert cli.sessions.derive_title(messages) == "look at my change"
    assert cli.sessions.spoken(messages) == [("user", "look at my change"), ("assistant", "ok")]


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["service", "install"],
        ["doctor", "unexpected"],
        ["--serve"],
        ["--port", "8700"],
        ["--install-service"],
        ["--threshold", "0.5"],
        ["--format", "json"],
        ["context", "session", "--threshold", "1.1"],
        ["run", "hello", "--temperature", "-0.1"],
        ["run", "hello", "--model", "openai:"],
        ["run", "hello", "--host", "localhost:not-a-port"],
        ["run"],
        ["login", "openai"],
    ],
)
def test_cli_rejects_ambiguous_or_invalid_arguments(argv, capsys):
    assert cli.main(argv) == 2
    assert "traceback" not in capsys.readouterr().err.casefold()


def test_cli_help_is_grouped_and_includes_examples(capsys):
    assert cli.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "Commands:" in output
    assert "chat" in output
    assert "run" in output
    assert "doctor" in output
    assert "-p, --prompt" in output
    assert "--doctor" in output
    # No standalone gateway: the desktop app is the gateway.
    assert "serve" not in output
    assert "install-service" not in output
    assert "Examples:" in output


@pytest.mark.parametrize("path", _COMMAND_PATHS)
def test_every_command_supports_short_help(path, capsys):
    assert cli.main([*path, "-h"]) == 0
    assert "Usage:" in capsys.readouterr().out


def test_root_without_a_mode_starts_the_interactive_repl(monkeypatch):
    seen: list[cli.RuntimeOptions] = []
    monkeypatch.setattr(cli, "_run_terminal", lambda options: seen.append(options) or 0)
    assert cli.main([]) == 0
    assert seen[0].mode == "chat"
    assert seen[0].prompt is None


def test_double_dash_allows_a_positional_that_starts_with_a_hyphen(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(cli, "_search_sessions", lambda query: seen.append(query) or [])
    assert cli.main(["search", "--", "-needle"]) == 0
    assert seen == ["-needle"]


def test_unknown_command_suggests_the_nearest_valid_command(capsys):
    assert cli.main(["doctro"]) == 2
    assert "Did you mean 'doctor'?" in capsys.readouterr().err


def test_usage_errors_follow_the_requested_json_format(capsys):
    assert cli.main(["setup", "--format", "JSON"]) == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["exit_code"] == 2
    assert "--interactive" in payload["error"]
    assert captured.err == ""
    assert "\x1b" not in captured.out


def test_runtime_failures_remain_machine_readable(monkeypatch, capsys):
    def fail(_options):
        cli.ui.error("provider unavailable; start it and retry")
        return 1

    monkeypatch.setattr(cli, "_run_terminal", fail)
    assert cli.main(["-p", "hello", "--json"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["exit_code"] == 1
    assert any("start it and retry" in line for line in payload["errors"])
    assert captured.err == ""


def test_unexpected_errors_are_clean_unless_debug_is_enabled(monkeypatch, capsys):
    monkeypatch.setattr(
        cli.sessions,
        "list_all",
        lambda: (_ for _ in ()).throw(RuntimeError("broken store")),
    )
    assert cli.main(["--sessions"]) == 1
    captured = capsys.readouterr()
    assert "broken store" in captured.err
    assert "Traceback (most recent call last)" not in captured.out + captured.err

    with pytest.raises(RuntimeError, match="broken store"):
        cli.main(["--debug", "--sessions"])


@pytest.mark.parametrize(
    "path",
    [
        ("run",),
        ("doctor",),
        ("sessions",),
        ("search",),
        ("context",),
        ("compact",),
        ("setup",),
        ("login",),
        ("logout",),
        ("config", "reset"),
    ],
)
def test_scriptable_commands_offer_json(path):
    options = {
        option
        for parameter in _click_command(path).params
        if isinstance(parameter, click.Option)
        for option in parameter.opts
    }
    assert "--format" in options


@pytest.mark.parametrize(
    "path",
    [
        ("chat",),
        ("run",),
        ("compact",),
        ("setup",),
        ("login",),
        ("logout",),
        ("config", "reset"),
    ],
)
def test_mutating_commands_offer_dry_run(path):
    options = {
        option
        for parameter in _click_command(path).params
        if isinstance(parameter, click.Option)
        for option in parameter.opts
    }
    assert "--dry-run" in options


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["chat", "--help"],
        ["run", "--help"],
        ["doctor", "--help"],
        ["setup", "--help"],
        ["login", "--help"],
        ["logout", "--help"],
        ["completion", "--help"],
        ["sessions", "--help"],
        ["search", "--help"],
        ["context", "--help"],
        ["compact", "--help"],
        ["config", "--help"],
        ["config", "reset", "--help"],
    ],
)
def test_every_documented_command_has_help(argv, capsys):
    assert cli.main(argv) == 0
    assert "Usage:" in capsys.readouterr().out


def test_every_cli_option_has_help_text():
    def commands(command: click.Command):
        yield command
        if isinstance(command, click.Group):
            for child in command.commands.values():
                yield from commands(child)

    for command in commands(cli.cli):
        for option in command.params:
            if isinstance(option, click.Option):
                assert option.help and option.help.strip(), (command.name, option.opts)


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_shell_completion_covers_every_long_cli_option(shell):
    output = completion_script(shell)
    assert "_CAGENTIC_COMPLETE" in output
    assert "cagentic" in output
    if shell == "bash":
        assert "complete" in output
    elif shell == "zsh":
        assert "#compdef" in output
    else:
        assert "complete --no-files --command cagentic" in output


def test_sessions_json_is_machine_readable(monkeypatch, capsys):
    rows = [{"id": "abc", "title": "Example", "updated_at": 1}]
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(cli.sessions, "list_all", lambda: rows)
    assert cli.main(["--sessions", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "sessions": rows}


def test_reset_config_removes_only_the_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = cli.config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    note = path.parent / "keep-me.txt"
    note.write_text("keep")
    assert cli.main(["--reset-config"]) == 0
    assert not path.exists()
    assert note.read_text() == "keep"


def test_config_reset_dry_run_preserves_the_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = cli.config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text('{"model": "keep"}')

    assert cli.main(["--reset-config", "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["dry_run"] is True
    assert path.read_text() == '{"model": "keep"}'


def test_setup_dry_run_does_not_save(monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: pytest.fail("dry-run setup must not save"),
    )

    monkeypatch.setattr(cli.model_choice, "for_later", lambda name, _cfg: (name, ""))
    assert cli.main(["setup", "--model", "test-model", "--dry-run", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["changes"] == ["model"]


def test_public_setup_flag_runs_the_guided_wizard(tmp_path, monkeypatch):
    answers = iter(["Alex", str(tmp_path)])
    saved: list[dict] = []
    chosen = cli.model_choice.Model("test-model", "test-model")
    monkeypatch.setattr(cli.model_choice, "choose", lambda *_args, **_kwargs: chosen)
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(cli.config, "save", lambda cfg: saved.append(copy.deepcopy(cfg)))
    monkeypatch.setattr(cli.ui, "input_prompt", lambda *_args, **_kwargs: next(answers))

    assert cli.main(["--setup"]) == 0
    assert saved == [
        {
            "model": "test-model",
            "user_name": "Alex",
            "gateway": {"workspace_roots": [str(tmp_path)]},
        }
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--doctor", "--model", "test-model"],
        ["--sessions", "--name", "Alex"],
        ["--setup", "--host", "http://localhost:11434"],
        ["--search", "needle", "--dry-run"],
        ["--context", "session", "--dry-run"],
    ],
)
def test_public_modes_reject_options_that_would_be_ignored(argv, capsys):
    assert cli.main(argv) == 2
    error = capsys.readouterr().err
    assert "cannot be used" in error or "has no effect" in error


def test_login_dry_run_needs_no_secret_or_input(monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: pytest.fail("dry-run login must not save"),
    )

    class _NoStdin:
        def read(self, *_args):
            pytest.fail("dry-run login must not read stdin")

    monkeypatch.setattr(cli.sys, "stdin", _NoStdin())

    assert cli.main(["--login", "openai", "--dry-run", "--json"]) == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["dry_run"] is True
    assert "dry-run-placeholder" not in output


def test_compact_dry_run_does_not_save_or_mutate_loaded_data(monkeypatch, capsys):
    loaded = {
        "id": "abc",
        "model": "test-model",
        "messages": [
            {"role": "user", "content": f"message {index} " + "x" * 1000} for index in range(12)
        ],
    }
    before = copy.deepcopy(loaded)
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(cli.sessions, "list_all", lambda: [{"id": "abc"}])
    monkeypatch.setattr(cli.sessions, "load", lambda _session_id: loaded)
    monkeypatch.setattr(
        cli.sessions,
        "save",
        lambda _data: pytest.fail("dry-run compaction must not save"),
    )

    assert cli.main(["--compact", "abc", "--threshold", "0.01", "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert loaded == before


def test_compact_save_failure_reports_possible_partial_state(monkeypatch, capsys):
    loaded = {
        "id": "abc",
        "model": "test-model",
        "messages": [
            {"role": "user", "content": f"message {index} " + "x" * 1000} for index in range(12)
        ],
    }
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(cli.sessions, "list_all", lambda: [{"id": "abc"}])
    monkeypatch.setattr(cli.sessions, "load", lambda _session_id: loaded)
    monkeypatch.setattr(
        cli.sessions,
        "save",
        lambda _data: (_ for _ in ()).throw(OSError("index unavailable")),
    )

    assert cli.main(["--compact", "abc", "--threshold", "0.01", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "file and index may differ" in payload["error"]


def test_dry_run_permission_cannot_be_bypassed_by_yolo_or_cached_approval(tmp_path):
    state = AppState(
        workspace=tmp_path,
        home=tmp_path,
        yolo=True,
        dry_run=True,
        plan_mode=False,
    )
    state.permissions["write_file"] = "always"
    allowed, reason = can_use_tool("write_file", {"path": "x"}, state)
    assert allowed is False
    assert "dry run" in reason


def test_dry_run_engine_uses_ephemeral_state_and_skips_transcripts(tmp_path, monkeypatch):
    config_root = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_root))
    monkeypatch.setattr(
        "cagentic.engine.record_transcript",
        lambda *_args, **_kwargs: pytest.fail("dry-run turns must not append transcripts"),
    )
    state = AppState(workspace=tmp_path, home=tmp_path, dry_run=True, plan_mode=True)
    engine = QueryEngine(
        _ReplyClient(),
        state,
        "test-model",
        session_id="dry-run-session",
        stream=False,
    )

    events = list(engine.submit_message("preview this"))

    assert any(event.kind == "done" for event in events)
    assert not config_root.exists()
    assert config_root not in engine.task_graph.root.parents


def test_version_mode_exits_cleanly(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"cagentic {cli.__version__}\n"


def test_context_json_errors_are_machine_readable(monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(cli.sessions, "list_all", lambda: [])
    assert cli.main(["--context", "missing", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "ok": False,
        "error": "no session matching 'missing'",
    }


def test_noninteractive_setup_requires_explicit_values(monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: pytest.fail("setup without values must not save config"),
    )
    assert cli.main(["setup"]) == 2
    assert "--interactive" in capsys.readouterr().err


def test_setup_save_failure_returns_a_clean_exit(monkeypatch):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(cli.model_choice, "for_later", lambda name, _cfg: (name, ""))
    assert cli.main(["setup", "--model", "test-model"]) == 1


def test_top_level_login_saves_a_hidden_key_before_provider_startup(monkeypatch):
    cfg: dict = {}
    saved: list[dict] = []
    monkeypatch.setattr(cli.config, "load", lambda: cfg)
    monkeypatch.setattr(cli.config, "save", lambda data: saved.append(copy.deepcopy(data)))
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "sk-hidden")
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda *_args, **_kwargs: pytest.fail("credential mode must not start a provider"),
    )

    assert cli.main(["--login", "openai"]) == 0
    assert saved[-1]["providers"]["openai"]["api_key"] == "sk-hidden"


def test_top_level_logout_removes_key_and_warns_about_environment(monkeypatch):
    cfg = {"providers": {"anthropic": {"api_key": "saved-key"}}}
    saved: list[dict] = []
    warnings: list[str] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "environment-key")
    monkeypatch.setattr(cli.config, "load", lambda: cfg)
    monkeypatch.setattr(cli.config, "save", lambda data: saved.append(copy.deepcopy(data)))
    monkeypatch.setattr(cli.ui, "warn", warnings.append)

    assert cli.main(["--logout", "anthropic"]) == 0
    assert saved[-1]["providers"]["anthropic"]["api_key"] is None
    assert any("ANTHROPIC_API_KEY" in warning for warning in warnings)


def test_github_logout_warns_for_either_supported_environment_variable(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setenv("GH_TOKEN", "environment-key")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(cli.ui, "warn", warnings.append)
    cli._warn_credential_environment("github", login=False)
    assert any("GH_TOKEN" in warning for warning in warnings)


@pytest.mark.parametrize("secret", ["", "   "])
def test_top_level_login_rejects_empty_keys_without_saving(secret, monkeypatch):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr("getpass.getpass", lambda _prompt: secret)
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: pytest.fail("an empty credential must not be saved"),
    )
    assert cli.main(["--login", "github"]) == 1


def test_invalid_workspace_fails_before_provider_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda *_args, **_kwargs: pytest.fail("provider should not start"),
    )
    missing = tmp_path / "does-not-exist"
    assert cli.main(["-p", "hello", "--model", "test", "-C", str(missing)]) == 2


def test_name_save_failure_stops_before_provider_startup(monkeypatch):
    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(
        cli,
        "_build_client",
        lambda *_args, **_kwargs: pytest.fail("provider should not start after save failure"),
    )
    assert cli.main(["--name", "Alice", "--model", "test-model"]) == 1


def test_session_prefixes_must_be_unambiguous():
    listed = [{"id": "abc111"}, {"id": "abc222"}, {"id": "def333"}]
    assert cli._resolve_session_arg("def", listed) == listed[2]
    assert cli._resolve_session_arg("abc", listed) is None
    assert "matches 2 sessions" in cli._session_miss("abc", listed)


def test_created_file_undo_removes_the_file(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path, monkeypatch)
    target = tmp_path / "new.txt"
    assert t_write_file({"path": "new.txt", "content": "hello\n"}, agent.ctx).startswith("OK:")
    assert t_write_file({"path": "new.txt", "content": "bye\n"}, agent.ctx).startswith("OK:")
    assert [e["op"] for e in agent.state.edit_history] == ["create", "write"]

    prompt = _ScriptedPrompt("/undo", "/undo", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: prompt)
    assert cli.repl(agent, {}) == 0
    assert not target.exists()
    # It said "reverted create on /home/me/work/new.txt".
    said = capsys.readouterr().out
    assert "new.txt is as it was" in said and "new.txt was new, and is gone again" in said


def test_undo_refuses_to_destroy_newer_user_changes(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    target = tmp_path / "new.txt"
    assert t_write_file({"path": "new.txt", "content": "agent\n"}, agent.ctx).startswith("OK:")
    target.write_text("user changed this\n")

    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/undo", "/quit"))
    assert cli.repl(agent, {}) == 0
    assert target.read_text() == "user changed this\n"
    assert len(agent.state.edit_history) == 1


def test_clear_persists_the_empty_conversation(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent.engine.messages.extend(
        [
            {"role": "user", "content": "keep this only until clear"},
            {"role": "assistant", "content": "okay"},
        ]
    )
    saved: list[dict] = []
    monkeypatch.setattr(cli.sessions, "save", lambda data, **_: saved.append(dict(data)))
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/clear", "/clear", "/quit"))
    answers = iter(["", "y"])
    monkeypatch.setattr(cli.ui, "input_prompt", lambda *_a, **_k: next(answers))

    assert cli.repl(agent, {}) == 0
    # Only after a yes: the saved chat is emptied as well, and nothing brings it back.
    assert [len(chat["messages"]) for chat in saved] == [0]


def test_tools_command_uses_grouped_renderer(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    calls: list[Agent] = []
    monkeypatch.setattr(cli, "print_tools", calls.append)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/tools", "/quit"))
    assert cli.repl(agent, {}) == 0
    assert calls == [agent]


def test_login_uses_hidden_prompt_and_rejects_inline_secrets(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    cfg: dict = {}
    saved: list[dict] = []
    monkeypatch.setattr(cli.config, "save", lambda data: saved.append(dict(data)))
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/login openai", "/quit"))
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "sk-hidden")
    monkeypatch.setattr(providers, "_ask_cloud", lambda *_a: providers.Cloud("works"))
    assert cli.repl(agent, cfg) == 0
    assert cfg["providers"]["openai"]["api_key"] == "sk-hidden"
    assert saved

    saved.clear()
    monkeypatch.setattr(
        cli,
        "Prompt",
        lambda: _ScriptedPrompt("/login openai sk-must-not-enter-history", "/quit"),
    )
    assert cli.repl(agent, cfg) == 0
    assert not saved


@pytest.fixture
def keys(tmp_path, monkeypatch):
    """What `/login` and `/set` do with something pasted: (what was said, who was asked with which
    key, what is saved). The services take any key that ends in "good"."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent, cfg = _agent(tmp_path, monkeypatch), {}
    asked, said = [], []

    def answer(client, provider, base):
        asked.append((base, client.api_key))
        if client.api_key.endswith("good") or "localhost" in base:
            return providers.Cloud("works", models=(f"{provider}:one", f"{provider}:two"))
        return providers._refused(providers._service(client, provider), provider, client.api_key)

    monkeypatch.setattr(providers, "_ask_cloud", answer)
    for tone in ("info", "warn", "meta"):
        monkeypatch.setattr(cli.ui, tone, lambda text, **_kw: said.append(str(text)))

    def type_(command: str, pasted: str = "") -> str:
        asked.clear(), said.clear()
        monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(command, "/quit"))
        monkeypatch.setattr("getpass.getpass", lambda _prompt: pasted)
        assert cli.repl(agent, cfg) == 0
        return "\n".join(said)

    return type_, asked, cfg, agent


def test_the_terminal_reads_a_pasted_key_as_the_app_does(keys):
    # It saved the whole line, said "saved", and the first message failed.
    type_, asked, cfg, _agent = keys
    assert "OpenAI is connected, with 2 models" in type_(
        "/login openai", 'export OPENAI_API_KEY="sk-good"'
    )
    assert config.get_value(cfg, "providers.openai.api_key") == "sk-good"
    assert asked == [("https://api.openai.com/v1", "sk-good")]
    assert "paste only the key" in type_("/login openai", "my key is sk-good")
    assert config.get_value(cfg, "providers.openai.api_key") == "sk-good"
    assert "refused this key" in type_("/login anthropic", "sk-ant-mistyped")
    assert "paste only the token" in type_("/login github", "two words")


def test_a_key_is_not_handed_to_another_company(keys):
    # OpenRouter's went to OpenAI, which said to copy it again.
    type_, asked, cfg, _agent = keys
    for key, address in (
        ("sk-or-v1-good", "https://openrouter.ai/api/v1"),
        ("gsk_good", "https://api.groq.com/openai/v1"),
        ("sk-proj-good", "https://api.openai.com/v1"),
        ("hf_good", "https://router.huggingface.co/v1"),
    ):
        assert "is connected" in type_("/login openai", key)
        assert asked == [(address, key)]
        assert config.get_value(cfg, "providers.openai.base_url") == address
    said = type_("/login openai", "sk-ant-good")
    assert "from Anthropic" in said and "/login anthropic" in said and asked == []
    said = type_("/login anthropic", "gsk_good")
    assert "from Groq" in said and "/login openai" in said and asked == []
    # A service in between is told apart from those, and can take anybody's.
    type_("/set providers.openai.base_url https://gateway.example/v1")
    type_("/login openai", "sk-proj-good")
    assert asked == [("https://gateway.example/v1", "sk-proj-good")]


def test_an_address_typed_in_the_terminal_is_one_that_can_be_asked(keys):
    # "localhost:1234" was saved as it is, which is no address, and OpenAI was asked instead.
    type_, asked, cfg, agent = keys
    said = type_("/set providers.openai.base_url localhost:1234/v1/models")
    assert "localhost:1234 is connected, with 2 models" in said
    assert asked == [("http://localhost:1234/v1", "")]
    assert config.get_value(cfg, "providers.openai.base_url") == "http://localhost:1234/v1"
    assert "address can't be used" in type_("/set providers.openai.base_url http://my server/")
    assert config.get_value(cfg, "providers.openai.base_url") == "http://localhost:1234/v1"
    # The model in use goes on at the new one.
    cli._activate_model(agent, cfg, "openai:one")
    type_("/set providers.openai.base_url localhost:8080/v1")
    assert agent.client.base_url == "http://localhost:8080/v1"


def test_a_key_from_a_pipe_is_looked_at_too(monkeypatch, capsys):
    saved: list[dict] = []
    monkeypatch.setattr(cli.config, "load", dict)
    monkeypatch.setattr(cli.config, "save", saved.append)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "OPENAI_API_KEY=sk-or-v1-good\n")
    assert cli.main(["--login", "openai"]) == 0
    ours = saved.pop()["providers"]["openai"]
    assert (ours["api_key"], ours["base_url"]) == ("sk-or-v1-good", "https://openrouter.ai/api/v1")
    assert cli.main(["--login", "anthropic"]) == 1
    assert saved == [] and "cagentic --login openai" in capsys.readouterr().err


def test_logout_clears_the_active_cloud_clients_credential(tmp_path, monkeypatch):
    from cagentic.openai_client import OpenAIClient

    client = OpenAIClient("sk-live")
    agent = Agent(client, "gpt-test", tmp_path, stream=True)
    agent.state.update(active_model_spec="openai:gpt-test")
    cfg = {"providers": {"openai": {"api_key": "sk-live"}}}
    monkeypatch.setattr(cli.config, "save", lambda _cfg: None)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/logout openai", "/quit"))
    assert cli.repl(agent, cfg) == 0
    assert client.api_key == ""
    assert "Authorization" not in client._session.headers


def test_secret_commands_are_excluded_from_input_history():
    assert _safe_for_history("/login openai") is False
    assert _safe_for_history("/login openai sk-secret") is False
    assert _safe_for_history("/set gateway.token secret") is False
    assert _safe_for_history("/set ollama.num_ctx 8192") is True


def test_attachment_completion_uses_the_live_workspace_and_quotes_spaces(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "release notes.md").write_text("ship it\n")
    (tmp_path / "config(v2).json").write_text("{}\n")
    (tmp_path / "résumé.md").write_text("hello\n")
    (tmp_path / ".secret").write_text("hidden\n")

    rows = _attachment_completions("summarize @", tmp_path)
    replacements = {display: replacement for replacement, display, _detail, _length in rows}
    assert replacements[f"src{os.sep}"] == f"src{os.sep}"
    assert replacements["release notes.md"] == '"release notes.md"'
    assert replacements["config(v2).json"] == '"config(v2).json"'
    assert replacements["résumé.md"] == "résumé.md"
    assert ".secret" not in replacements
    assert _attachment_completions("email me@example", tmp_path) == []


@pytest.mark.parametrize("columns", [32, 48, 72, 104])
def test_live_prompt_toolbar_prioritizes_state_and_fits(columns):
    toolbar = _toolbar_text(
        {
            "model": "openai:gpt-4o",
            "workspace": "/Users/example/a/long/project/path",
            "mode": "plan",
            "approval": "ask changes",
            "tools": "tools on",
        },
        columns,
    )

    assert len(toolbar) <= columns
    assert "plan" in toolbar
    assert "ask" in toolbar
    assert "/" in toolbar
    assert "\x1b" not in toolbar


def test_the_toolbars_hints_give_way_to_where_you_are():
    """At 110 columns the folder's place read "· …", with half the line full of hints."""
    context = {
        "model": "llama3.2:latest",
        "workspace": "/home/me/work/notes",
        "mode": "act",
        "approval": "ask changes",
        "tools": "tools on",
    }
    for columns in (72, 80, 104, 110, 140):
        toolbar = _toolbar_text(context, columns)
        assert "/home/me/work/notes  |  " in toolbar and "…" not in toolbar
        assert len(toolbar) <= columns
    assert "Esc+Enter newline" in _toolbar_text(context, 140)
    assert "@ files" in _toolbar_text(context, 110)


def test_the_toolbar_cuts_no_name_that_has_room():
    """ "Qwen3 0.6B (Q4_K_M, uns… · …Documents/projects/cagentic" stood in 120 columns, and in 80
    the folder ended before its own name."""
    model = "Qwen3 0.6B (Q4_K_M, unsloth)"
    context = {
        "model": model,
        "workspace": "/home/me/Documents/projects/cagentic",
        "mode": "act",
        "approval": "ask changes",
        "tools": "tools off",
    }
    for columns in (76, 80, 100, 120, 160):
        toolbar = _toolbar_text(context, columns)
        assert f"· {model} ·" in toolbar and "/cagentic  |  " in toolbar, columns
        assert len(toolbar) <= columns
    assert "/home/me/Documents/projects/cagentic" in _toolbar_text(context, 120)
    # Too narrow for both: the folder stays, as a whole.
    assert _toolbar_text(context, 60) == " act · ask changes · …/cagentic  |  / commands · @ files "
    # A short model still has its place there.
    assert "· SmolLM2 135M ·" in _toolbar_text({**context, "model": "SmolLM2 135M"}, 60)


def test_repl_toolbar_context_tracks_live_workspace_and_mode(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    workspace = tmp_path / "next workspace"
    workspace.mkdir()
    prompt = _ScriptedPrompt(f"/cd {workspace}", "/plan on", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: prompt)

    assert cli.repl(agent, {}) == 0
    assert prompt.context_provider is not None
    context = prompt.context_provider()
    assert context["workspace"] == workspace
    assert context["mode"] == "plan"
    assert context["approval"] == "ask changes"


def test_attachments_support_home_paths_quoted_spaces_and_line_ranges(tmp_path):
    workspace = tmp_path / "workspace"
    home = tmp_path / "home"
    workspace.mkdir()
    home.mkdir()
    (workspace / "local.txt").write_text("local one\nlocal two\n")
    (workspace / "résumé.md").write_text("unicode path\n")
    (home / "project notes.md").write_text("home one\nhome two\nhome three\n")

    message = process_user_input(
        'compare @local.txt:2, @résumé.md, and @"~/project notes.md":1-2',
        workspace=workspace,
        home=home,
    )

    assert message["_attachment_count"] == 3
    assert "local two" in message["content"]
    assert "local one" not in message["content"]
    assert "home one" in message["content"]
    assert "home two" in message["content"]
    assert "home three" not in message["content"]
    assert "unicode path" in message["content"]


def test_agent_marks_error_only_turn_as_failed(capsys):
    agent = Agent.__new__(Agent)
    agent.engine = SimpleNamespace(
        messages=[],
        submit_message=lambda _prompt, **_kw: iter([Message("error", {"text": "provider failed"})]),
        # The status bar asks the engine for the live context budget so it can
        # show pressure rather than a bare token count.
        context_window=lambda: 200_000,
        compact_threshold=lambda: 120_000,
        context_usage=lambda: {"used": 0},
    )
    agent.on_turn_complete = None
    agent.last_turn_failed = False

    assert agent.turn("hello") == ""
    assert agent.last_turn_failed is True
    assert "provider failed" in capsys.readouterr().err


def test_invalid_local_server_ports_return_clean_errors():
    gateway = Gateway.__new__(Gateway)
    gateway._server = None
    gateway.requested_port = 70000
    assert gateway.start() is False
    assert "70000" in gateway.error and "1 to 65535" in gateway.error

    browser = BrowserBridge(port=-1)
    assert browser.start() is False
    assert browser.error == "invalid browser bridge port -1; expected 1-65535"


def test_invalid_config_ports_fall_back_cleanly(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(cli.ui, "warn", warnings.append)
    assert cli._configured_port({"gateway": {"port": True}}, "gateway", 8700) == 8700
    assert cli._configured_port({"browser": "broken"}, "browser", 8765) == 8765
    assert len(warnings) == 2


def test_string_booleans_never_enable_sensitive_settings(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(cli.ui, "warn", warnings.append)
    cfg = {"yolo": "false", "insecure_ssl": "false", "ollama": {"stream": "false"}}
    assert cli._configured_bool(cfg, "yolo", False) is False
    assert cli._configured_bool(cfg, "insecure_ssl", False) is False
    assert cli._configured_bool(cfg, "ollama.stream", True) is True
    assert len(warnings) == 3


def test_malformed_nested_config_does_not_break_command_surfaces(tmp_path, monkeypatch):
    from cagentic.providers import build_client

    cfg = {
        "host": 123,
        "ollama": "broken",
        "gateway": "broken",
        "browser": "broken",
        "proactive": "broken",
        "mcp": "broken",
        "system_prompt": 123,
    }
    client = build_client(cfg, "ollama")
    assert client.host == "http://localhost:11434"
    assert client.num_ctx == 32768  # automatic, as in a new install
    gateway = _gateway(tmp_path, monkeypatch, client=_CommandClient(), cfg=cfg)
    assert gateway.handle_cmd("diag")["ok"] is True
    assert "Settings > Connections" in gateway.handle_cmd("mcp")["text"]


def test_failed_browser_command_can_be_retried(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    starts: list[int] = []

    class FailedBrowser:
        error = "port unavailable"

        def __init__(self, *, port, site_rules=None):
            self.port = port
            self.site_rules = site_rules

        def start(self):
            starts.append(self.port)
            return False

    monkeypatch.setattr("cagentic.browser.BrowserBridge", FailedBrowser)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/browser", "/browser", "/quit"))
    assert cli.repl(agent, {}) == 0
    assert starts == [8765, 8765]
    assert agent.state.browser is None


def test_diag_and_host_errors_return_to_the_prompt(tmp_path, monkeypatch):
    client = OllamaClient("http://localhost:11434")
    agent = Agent(client, "test-model", tmp_path, stream=True)

    def fail_status(_model):
        raise RuntimeError("status unavailable")

    monkeypatch.setattr(client, "model_vram_status", fail_status)
    monkeypatch.setattr(
        cli,
        "Prompt",
        lambda: _ScriptedPrompt("/diag", "/host localhost:not-a-port", "/quit"),
    )
    assert cli.repl(agent, {}) == 0
    assert client.host == "http://localhost:11434"


def test_config_redaction_covers_gateway_and_nested_secrets():
    raw = {
        "gateway": {"token": "gateway-secret"},
        "mcp": {"servers": {"x": {"env": {"CUSTOM_ACCESS_TOKEN": "nested-secret"}}}},
        "ollama": {"num_ctx": 8192},
    }
    safe = cli.config.redact_secrets(raw)
    assert safe["gateway"]["token"] != "gateway-secret"
    assert safe["mcp"]["servers"]["x"]["env"]["CUSTOM_ACCESS_TOKEN"] != "nested-secret"
    assert safe["ollama"]["num_ctx"] == 8192
    assert raw["gateway"]["token"] == "gateway-secret"


@pytest.fixture()
def keys_everywhere():
    """Settings with a key, "hunter…" or "sk-…", in every place a person may have to put one."""
    servers = {
        "db": {"command": "pg-mcp", "env": {"DATABASE_URL": "postgres://me:hunter1@db/x"}},
        "web": {
            "url": "https://mcp.example.com/s/hunter2/mcp?key=hunter3",
            "headers": {"X": "hunter4"},
        },
        "maps": {"command": ["npx", "-y", "maps-mcp", "--key", "hunter5"], "cwd": "/work"},
    }
    return {
        "github": {"token": "hunter6hunter6hunter6"},
        "providers": {
            "openai": {"api_key": "sk-hunter7", "base_url": "https://me:hunter8@models.example/v1"}
        },
        "mcp": {"servers": servers},
        "mcpServers": {"x": {"command": "uvx", "args": ["--token=hunter9"]}},
        "hooks": {"Stop": [{"command": "curl https://chat.example/T0/hunter10"}]},
        "permissions": {"allow": ["run_bash(curl -H 'X: ghp_hunter0123456789abc')", "web_fetch"]},
        "email": {"credentials": {"password": "hunter11"}, "password": "hunter12."},
        "max_tokens": 4096,
        "user_name": "İpek",
    }


def test_no_key_is_in_what_config_shows(keys_everywhere, tmp_path, monkeypatch, capsys):
    gateway = _gateway(tmp_path, monkeypatch, cfg=keys_everywhere)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/config", "/quit"))
    assert cli.repl(_agent(tmp_path, monkeypatch), keys_everywhere) == 0
    for shown in (gateway.handle_cmd("config")["text"], capsys.readouterr().out):
        # The beginning and the end of a long key say which one it is, and no more.
        assert "hunter" not in shown.replace("hunt…ter6", ""), shown
        for kept in ("pg-mcp", "mcp.example.com", "npx", "models.example", "web_fetch", "/work"):
            assert kept in shown, kept
        assert "İpek" in shown and "••••" in shown  # it showed the escapes


def test_the_model_never_reads_a_key_out_of_the_settings(keys_everywhere, tmp_path):
    """config_get asked only for the name: "github.token" was masked, "github" had it in clear."""
    engine = SimpleNamespace(config=keys_everywhere, model="m")
    ctx = ToolContext(tmp_path, engine=engine)

    def paths(value, at=""):
        yield at
        for key, inner in value.items() if isinstance(value, dict) else ():
            yield from paths(inner, f"{at}.{key}".strip("."))

    for path in filter(None, paths(keys_everywhere)):
        said = dispatch("config_get", {"key": path}, ctx)
        assert "hunter" not in said.replace("hunt…ter6", ""), said
    assert dispatch("config_get", {"key": "max_tokens"}, ctx) == "max_tokens = 4096"


def test_gateway_cli_tools_notes_clear_and_group_validation(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch)

    monkeypatch.setattr(gateway_module._config, "save", lambda _cfg: None)
    secret_result = gateway.handle_cmd("set", "gateway.token", "never-print-this")
    assert secret_result["ok"] is True
    assert "never-print-this" not in secret_result["text"]

    tools_result = gateway.handle_cmd("tools")
    assert tools_result["ok"] is True
    assert "read_file" in tools_result["text"]

    notes.write("release-checklist", "Ship it carefully")
    notes_result = gateway.handle_cmd("notes")
    assert notes_result["ok"] is True
    assert "release-checklist" in notes_result["text"]

    gateway.engine.messages.append({"role": "user", "content": "temporary"})
    gateway._save_current()
    saved: list[dict] = []
    monkeypatch.setattr(
        gateway_module.sessions,
        "save",
        lambda data, **_: saved.append({**data, "messages": list(data.get("messages", []))}),
    )
    clear_result = gateway.handle_cmd("clear")
    assert clear_result["ok"] is True
    assert clear_result["current"]["messages"] == []
    assert gateway.engine.messages[0]["role"] == "system"
    assert saved[-1]["messages"] == []

    before = gateway.agent.state.tool_groups
    group_result = gateway.handle_cmd("groups", "enable", "does-not-exist")
    assert group_result == {"ok": False, "text": "unknown tool group 'does-not-exist'"}
    assert gateway.agent.state.tool_groups == before


def test_gateway_host_uses_canonical_config_key(tmp_path, monkeypatch):
    cfg: dict = {}
    gateway = _gateway(
        tmp_path,
        monkeypatch,
        client=OllamaClient("http://localhost:11434"),
        cfg=cfg,
    )
    result = gateway.handle_cmd("host", "localhost:1234")
    assert result["ok"] is True
    assert cfg["host"] == "http://localhost:1234"
    assert "ollama" not in cfg


def test_gateway_host_works_like_the_address_in_the_settings(tmp_path, monkeypatch):
    # With a cloud model in use it refused ("switch to a local model first"), a typo was
    # answered with Python's own "Port out of range 0-65535", and ".../api" was kept as typed.
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    cfg: dict = {}
    gateway = _gateway(tmp_path, monkeypatch, cfg=cfg)

    assert gateway.handle_cmd("host", "localhost:1234/api")["ok"] is True
    assert cfg["host"] == "http://localhost:1234"
    refused = gateway.handle_cmd("host", "localhost:99999")

    assert refused["ok"] is False and "should look like" in refused["text"]
    assert cfg["host"] == "http://localhost:1234"
    assert "http://localhost:1234" in gateway.handle_cmd("host")["text"]


def test_gateway_model_switch_restores_per_model_tool_capability(tmp_path, monkeypatch):
    cfg = {"models": {"openai:gpt.5": {"tools_supported": False}}}
    gateway = _gateway(tmp_path, monkeypatch, cfg=cfg)
    monkeypatch.setattr(gateway_module, "_build_client", lambda *_args: _NullClient())

    assert gateway._activate_model("openai:gpt.5") is None
    assert gateway.engine.state.active_model_spec == "openai:gpt.5"
    assert gateway.engine.state.tools_enabled is False


def test_show_widget_emits_a_widget_event_to_the_web_ui(tmp_path, monkeypatch):
    """show_widget is rendered by the gateway web UI (app.js draws it as a HUD
    window), so the tool has to reach the SSE stream — it outlived the iOS
    client it was originally written for."""
    gateway = _gateway(tmp_path, monkeypatch)
    emitted: list[tuple[str, dict]] = []
    gateway._active_emit = lambda kind, data: emitted.append((kind, data))

    schema_names = {
        schema["function"]["name"]
        for schema in all_tool_schemas(gateway.agent.state.tool_groups, compact=False)
    }
    assert "show_widget" in schema_names

    events = list(
        gateway.engine.executor._run_one(
            (
                "show_widget",
                {"type": "stats", "title": "Build", "data": {"items": []}},
                "assistant",
            )
        )
    )
    result = next(event for event in events if event.kind == "tool_result")
    assert result.data["ok"] is True
    assert emitted == [("widget", {"type": "stats", "title": "Build", "data": {"items": []}})]


@pytest.mark.parametrize(
    "call",
    [
        {"type": "pie", "title": "Votes", "data": {"labels": ["Yes", "No"], "values": [3, 1]}},
        {"type": "donut", "title": "Votes", "data": '{"labels": ["Yes", "No"], "values": [3, 1]}'},
        {"type": "Pie Chart", "title": "Votes", "labels": ["Yes", "No"], "values": [3, 1]},
    ],
)
def test_a_widget_call_is_taken_the_way_small_models_write_it(tmp_path, monkeypatch, call):
    """The last two came back as errors, and a slow model had to write the whole call again."""
    from cagentic.gateway import _tool_details

    gateway = _gateway(tmp_path, monkeypatch)
    emitted: list[tuple[str, dict]] = []
    gateway._active_emit = lambda kind, data: emitted.append((kind, data))
    asked = {"function": {"name": "show_widget", "arguments": call}}
    result = [
        event.data
        for event in gateway.engine.executor._run_one(("show_widget", call, "assistant"))
        if event.kind == "tool_result"
    ][0]
    assert result["ok"] is True
    shown = {"type": "pie", "title": "Votes", "data": {"labels": ["Yes", "No"], "values": [3, 1]}}
    assert emitted == [("widget", shown)]
    # The same card when the chat is opened again.
    saved = [
        {"role": "assistant", "content": "", "tool_calls": [asked]},
        {"role": "tool", "name": "show_widget", "content": "OK: displayed pie widget 'Votes'"},
    ]
    assert _tool_details([asked], saved, 1)[0]["widget"] == shown


def test_no_phone_tools_remain_in_the_registry():
    """The iOS backend is gone; nothing should re-introduce a phone tool
    without also rebuilding the client bridge that used to execute it."""
    from cagentic.tools import TOOL_GROUPS, TOOLS

    assert not [name for name in TOOLS if name.startswith("phone_")]
    assert "phone" not in TOOL_GROUPS


@pytest.mark.parametrize(
    ("content", "args", "message"),
    [
        ("[]", {"op": "get"}, "root must be a JSON object"),
        ('{"cells": "bad"}', {"op": "get"}, "cells' must be a list"),
        ('{"cells": []}', {"op": "replace", "source": "x"}, "cell_index is required"),
        (
            '{"cells": []}',
            {"op": "insert", "cell_index": "nope", "source": "x"},
            "cell_index must be an integer",
        ),
    ],
)
def test_notebook_edit_reports_malformed_input(tmp_path, monkeypatch, content, args, message):
    from cagentic.coding_tools import t_notebook_edit

    agent = _agent(tmp_path, monkeypatch)
    (tmp_path / "bad.ipynb").write_text(content)
    result = t_notebook_edit({"path": "bad.ipynb", **args}, agent.ctx)
    assert result.startswith("ERROR:")
    assert message in result


def test_tool_support_keys_allow_provider_and_dotted_model_names():
    cfg = {"models": {"openai:gpt.5": {"tools_supported": False}}}
    assert cli._tools_supported(cfg, "openai:gpt.5") is False
    cli._remember_tools_unsupported(cfg, "anthropic:claude.5")
    assert cfg["models"]["anthropic:claude.5"]["tools_supported"] is False


def test_source_runner_on_windows_waits_and_keeps_every_argument_whole(monkeypatch, tmp_path):
    """The shell had its prompt back while Cagentic ran, and both read what was typed."""
    folder = tmp_path / "Ada Lovelace"
    folder.mkdir()
    script, seen = folder / "run.py", folder / "seen.txt"
    script.write_text(
        "import sys, pathlib\n"
        "pathlib.Path(sys.argv[1]).write_text('|'.join(sys.argv[1:]))\n"
        "sys.exit(7)\n"
    )
    monkeypatch.setattr(source_runner, "_venv_python", lambda: sys.executable)
    monkeypatch.setattr(source_runner.os, "execv", lambda *_a: pytest.fail("ends this process"))
    monkeypatch.setattr(sys, "argv", [str(script), str(seen), "-p", "two words"])
    with monkeypatch.context() as on_windows:
        on_windows.setattr(source_runner.os, "name", "nt")
        assert source_runner._reexec_in_venv() == 7
    assert seen.read_text() == f"{seen}|-p|two words"


def test_source_runner_leaves_ctrl_c_to_cagentic(monkeypatch):
    class Running:
        presses = 2

        def wait(self) -> int:
            if self.presses:
                self.presses -= 1
                raise KeyboardInterrupt
            return 0

    monkeypatch.setattr(source_runner.subprocess, "Popen", lambda _command: Running())
    monkeypatch.setattr(source_runner, "_venv_python", lambda: sys.executable)
    with monkeypatch.context() as on_windows:
        on_windows.setattr(source_runner.os, "name", "nt")
        assert source_runner._reexec_in_venv() == 0


def test_source_runner_install_only_does_not_launch(monkeypatch):
    monkeypatch.setattr(source_runner, "_in_project_venv", lambda: True)
    monkeypatch.setattr(source_runner, "_install_deps", lambda: True)
    monkeypatch.setattr(
        source_runner,
        "_run_cagentic",
        lambda _args: pytest.fail("--install should not launch Cagentic"),
    )
    monkeypatch.setattr(sys, "argv", ["run.py", "--install"])
    assert source_runner.main() == 0


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--yolo"], True), (["--no-yolo"], False)],
)
def test_cli_yolo_has_an_explicit_safe_override(flag, expected, monkeypatch):
    seen: list[cli.RuntimeOptions] = []
    monkeypatch.setattr(cli, "_run_terminal", lambda options: seen.append(options) or 0)
    assert cli.main(flag) == 0
    assert seen[0].yolo is expected


def test_command_config_values_are_typed_and_validated():
    assert command_utils.parse_config_value("false") is False
    assert command_utils.parse_config_value("8192") == 8192
    assert command_utils.parse_config_value('["files", "web"]') == ["files", "web"]
    assert command_utils.parse_config_value("qwen2.5:7b") == "qwen2.5:7b"
    assert command_utils.validate_config_value("temperature", "hot") is not None
    assert command_utils.validate_config_value("gateway.port", 70000) is not None
    assert command_utils.validate_config_value("proactive.interval", 29) is not None
    assert command_utils.validate_config_value("proactive.interval", 60) is None
    assert command_utils.validate_config_key("ollama..stream") is not None


def test_repl_accepts_workspace_and_note_names_with_spaces(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path, monkeypatch)
    workspace = tmp_path / "workspace with spaces"
    workspace.mkdir()
    notes.write("release checklist", "Ship carefully")
    monkeypatch.setattr(
        cli,
        "Prompt",
        lambda: _ScriptedPrompt(f"/cd {workspace}", "/note release checklist", "/quit"),
    )

    assert cli.repl(agent, {}) == 0
    assert agent.state.workspace == workspace
    assert "Ship carefully" in capsys.readouterr().out


def test_repl_rejects_an_unparseable_reminder_due_time(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli._reminders,
        "add",
        lambda *_args, **_kwargs: pytest.fail("invalid due time must not be saved"),
    )
    monkeypatch.setattr(
        cli,
        "Prompt",
        lambda: _ScriptedPrompt("/remind add call mom @ someday-ish", "/quit"),
    )
    assert cli.repl(agent, {}) == 0


def test_new_title_belongs_only_to_the_new_session(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent.engine.messages.extend(
        [
            {"role": "user", "content": "old conversation"},
            {"role": "assistant", "content": "old reply"},
        ]
    )
    saved: list[dict] = []
    monkeypatch.setattr(cli.sessions, "save", lambda data, **_: saved.append(copy.deepcopy(data)))
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/new New Project", "/quit"))

    assert cli.repl(agent, {}) == 0
    assert saved
    assert saved[0].get("title") != "New Project"


def test_resume_saves_current_session_before_switching_models(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    agent.engine.messages.extend(
        [
            {"role": "user", "content": "current conversation"},
            {"role": "assistant", "content": "current reply"},
        ]
    )
    target = {
        "id": "target-session",
        "title": "Target",
        "model": "new-model",
        "updated_at": 1,
        "turns": 1,
    }
    loaded = {**target, "messages": [{"role": "user", "content": "target turn"}]}
    saved: list[dict] = []
    monkeypatch.setattr(cli.sessions, "list_all", lambda: [target])
    monkeypatch.setattr(cli.sessions, "load", lambda _session_id: copy.deepcopy(loaded))
    monkeypatch.setattr(cli.sessions, "save", lambda data, **_: saved.append(copy.deepcopy(data)))

    def activate(a, _cfg, model):
        assert saved and saved[-1]["model"] == "test-model"
        a.model = model
        a.state.update(active_model_spec=model)

    monkeypatch.setattr(cli, "_activate_model", activate)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/resume target-session", "/quit"))

    assert cli.repl(agent, {}) == 0
    assert saved[0]["model"] == "test-model"


def test_retry_restores_the_history_before_the_previous_turn(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    histories: list[list[dict]] = []

    def turn(text: str, typeahead=None) -> str:
        histories.append(copy.deepcopy(agent.messages))
        agent.engine.messages.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": f"reply {len(histories)}"},
            ]
        )
        return "ok"

    monkeypatch.setattr(agent, "turn", turn)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("hello", "/retry", "/quit"))

    assert cli.repl(agent, {}) == 0
    assert len(histories) == 2
    assert [m for m in histories[0] if m.get("role") == "user"] == []
    assert [m for m in histories[1] if m.get("role") == "user"] == []
    assert [m["content"] for m in agent.messages if m.get("role") == "user"] == ["hello"]


def test_rules_are_saved_and_removed_from_the_terminal(tmp_path, monkeypatch, capsys):
    """/rules allow <rule> answered with its own usage line, whatever was typed."""
    agent = _agent(tmp_path, monkeypatch)
    cfg: dict = {}
    saved: list = []
    monkeypatch.setattr(cli.config, "save", lambda c: saved.append(c["permissions"]["allow"][:]))
    rule = "run_bash(git status *)"
    prompt = _ScriptedPrompt(f"/rules allow {rule}", f"/rules remove {rule}", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: prompt)
    assert cli.repl(agent, cfg) == 0
    assert saved == [[rule], []]
    assert "usage:" not in capsys.readouterr().out


def test_rules_are_listed_in_words_and_removed_by_their_number(tmp_path, monkeypatch, capsys):
    """After a "never" the list was empty, a rule for no tool was saved and did nothing, and one
    could only be removed by typing it once more."""
    (tmp_path / ".cagentic").mkdir()
    (tmp_path / ".cagentic" / "settings.json").write_text(
        '{"permissions": {"deny": ["run_bash(rm *)"]}}', encoding="utf-8"
    )
    agent = _agent(tmp_path, monkeypatch)
    agent.state.update(permissions={"write_file": "never", "run_bash(echo *)": "always"})
    cfg: dict = {}
    monkeypatch.setattr(cli.config, "save", lambda _c: None)

    def said(*lines: str) -> str:
        monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines, "/quit"))
        capsys.readouterr()
        assert cli.repl(agent, cfg) == 0
        return " ".join(capsys.readouterr().out.split())

    shown = said("/rules")
    assert "Runs without asking 1 echo … run_bash(echo *) · until you quit" in shown
    assert "Never runs 2 write a file write_file · until you quit 3 rm … run_bash(rm *)" in shown

    assert "no tool called 'git status'" in said("/rules allow git status")
    assert not cfg.get("permissions")
    said("/rules remove 2")
    assert agent.state.permissions == {"run_bash(echo *)": "always"}
    assert "in its .cagentic folder" in said("/rules remove 2")
    assert "no such rule: 7" in said("/rules remove 7")


_AGENTS_MD = "# Demo\n\nRun the tests:\n\n```\npytest -q\n```\n\nKeep functions short."


@pytest.mark.parametrize(
    "reply, written",
    [
        (_AGENTS_MD, _AGENTS_MD),
        (f"Here is the file:\n\n```markdown\n{_AGENTS_MD}\n```\n\nAnything else?", _AGENTS_MD),
        ("I can't see a project here.", None),
    ],
)
def test_init_writes_the_document_and_nothing_else(tmp_path, monkeypatch, reply, written):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(agent, "turn", lambda _line, typeahead=None: reply)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/init", "/quit"))
    assert cli.repl(agent, {}) == 0
    target = tmp_path / "AGENTS.md"
    assert (target.read_text(encoding="utf-8") if target.exists() else None) == (
        written and written + "\n"
    )


def test_init_keeps_the_file_the_model_wrote_itself(tmp_path, monkeypatch, capsys):
    # Asked for the contents, many models write the file with their tool and answer "Done.",
    # and that sentence replaced what they had written.
    agent = _agent(tmp_path, monkeypatch)
    target = tmp_path / "AGENTS.md"

    def turn(_line, typeahead=None):
        target.write_text(_AGENTS_MD, encoding="utf-8")
        return "I looked at the project.\nI wrote AGENTS.md.\nIt says how to run the tests."

    monkeypatch.setattr(agent, "turn", turn)
    lines = ("/init", "/init", "/diag", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, {}) == 0
    assert target.read_text(encoding="utf-8") == _AGENTS_MD
    out = capsys.readouterr().out
    assert "already exists" in out  # the second time
    assert "instructions" in out and "AGENTS.md" in out.split("Diagnostics", 1)[1]


def test_a_project_command_runs_as_what_was_typed(tmp_path, monkeypatch, capsys):
    cmds = tmp_path / ".cagentic" / "commands"
    cmds.mkdir(parents=True)
    (cmds / "review.md").write_text("Review $ARGUMENTS.", encoding="utf-8")
    (cmds / "later.md").write_text("description: not written yet\n", encoding="utf-8")
    (cmds / "quit.md").write_text("Never mind.", encoding="utf-8")
    agent = _agent(tmp_path, monkeypatch)
    said = []
    monkeypatch.setattr(agent, "turn", lambda line, typeahead=None: said.append(line) or "")
    lines = ("/review src/x.py", "/later", "/retry", "/help", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, {}) == 0
    # The engine fills it in; /retry says the same again.
    assert said == ["/review src/x.py", "/review src/x.py"]
    out = capsys.readouterr().out
    assert "/later is empty" in out
    # It was listed as if it could be used, and /quit quit.
    assert re.search(r"/quit +not available", out)


def test_an_opened_chat_shows_what_was_typed_and_not_what_went_with_it(capsys):
    page = {"role": "user", "content": "A web page.\n\nSum it up", "_display_content": "Sum it up"}
    cli._replay_conversation([page, {"role": "assistant", "content": "It is short."}])
    out = capsys.readouterr().out
    assert "Sum it up" in out and "A web page." not in out


def test_invalid_set_value_does_not_mutate_or_save_config(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    cfg = {"temperature": 0.4}
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: pytest.fail("invalid setting must not be saved"),
    )
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/set temperature hot", "/quit"))
    assert cli.repl(agent, cfg) == 0
    assert cfg == {"temperature": 0.4}


def test_repl_config_write_failure_returns_to_prompt(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.config,
        "save",
        lambda _cfg: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/stream off", "/quit"))
    assert cli.repl(agent, {}) == 0


def test_gateway_config_write_failure_is_a_command_error(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gateway_module._config,
        "save",
        lambda _cfg: (_ for _ in ()).throw(OSError("disk full")),
    )
    result = gateway.handle_cmd("yolo", "off")
    assert result["ok"] is False
    assert result["text"].startswith("Not saved (disk full)")


def test_session_write_failures_do_not_crash_command_surfaces(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cli.sessions,
        "save",
        lambda _session, **_: (_ for _ in ()).throw(OSError("disk full")),
    )
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/save", "/quit"))
    assert cli.repl(agent, {}) == 0

    monkeypatch.undo()
    gateway = _gateway(tmp_path, monkeypatch)
    gateway.engine.messages.append({"role": "user", "content": "something to clear"})
    gateway._save_current()
    monkeypatch.setattr(
        gateway_module.sessions,
        "save",
        lambda _session, **_: (_ for _ in ()).throw(OSError("disk full")),
    )
    result = gateway.handle_cmd("clear")
    assert result["ok"] is False
    assert "command failed" in result["text"]


def test_every_terminal_catalog_command_has_a_safe_smoke_path(tmp_path, monkeypatch):
    probes = {
        "/new": "/new",
        "/resume": "/resume",
        "/sessions": "/sessions",
        "/search": "/search",
        "/save": "/save",
        "/rename": "/rename",
        "/delete": "/delete",
        "/clear": "/clear",
        "/retry": "/retry",
        "/background": "/background",
        "/context": "/context",
        "/cost": "/cost",
        "/compact": "/compact",
        "/effort": "/effort",
        "/memory": "/memory",
        "/research": "/research",
        "/notes": "/notes",
        "/note": "/note",
        "/remind": "/remind",
        "/todo": "/todo",
        "/name": "/name",
        "/cd": "/cd",
        "/init": "/init",
        "/diff": "/diff",
        "/undo": "/undo",
        "/rewind": "/rewind",
        "/tools": "/tools",
        "/groups": "/groups",
        "/plan": "/plan off",
        "/accept": "/accept off",
        "/yolo": "/yolo off",
        "/rules": "/rules",
        "/mcp": "/mcp",
        "/browser": "/browser",
        "/token": "/token off",
        "/login": "/login",
        "/logout": "/logout",
        "/whoami": "/whoami",
        "/model": "/model",
        "/models": "/models",
        "/pull": "/pull ../nothing",
        "/load": "/load openai:nothing",
        "/unload": "/unload openai:nothing",
        "/host": "/host",
        "/stream": "/stream on",
        "/config": "/config",
        "/set": "/set",
        "/diag": "/diag",
        "/hooks": "/hooks",
        "/skill": "/skill",
        "/help": "/help",
        "/quit": "/quit",
    }
    catalog = {name for _section, entries in COMMAND_GROUPS for name, _args, _hint in entries}
    assert set(probes) == catalog

    # /init asks the model to draft an AGENTS.md, which a stub client can't
    # answer. An existing file makes it take its refuse-and-explain branch,
    # which is the path this smoke test is here to check.
    (tmp_path / "AGENTS.md").write_text("# already here\n", encoding="utf-8")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # /whoami sends the token of whoever runs the tests to GitHub. It did so again when the
    # request moved to another function than the one replaced here, so what was asked is looked at.
    asked: list[str] = []
    monkeypatch.setenv("GITHUB_TOKEN", "made-up")
    monkeypatch.setattr(
        github, "_json", lambda path, *_a, **_k: asked.append(path) or {"login": "somebody"}
    )
    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    monkeypatch.setattr(cli.config, "save", lambda _cfg: None)
    monkeypatch.setattr(cli.sessions, "save", lambda _session, **_: None)
    monkeypatch.setattr(cli.sessions, "list_all", lambda: [])
    monkeypatch.setattr(cli.sessions, "search", lambda _query: [])
    monkeypatch.setattr(cli._notes, "list_all", lambda: [])
    monkeypatch.setattr(cli._reminders, "list_all", lambda **_kwargs: [])

    for name, probe in probes.items():
        agent = Agent(_CommandClient(), "test-model", tmp_path, stream=True)
        agent.state.update(mcp=_MCPStub(), browser=_BrowserStub())
        lines = (probe, "/quit")
        monkeypatch.setattr(cli, "Prompt", lambda lines=lines: _ScriptedPrompt(*lines))
        assert cli.repl(agent, {}) == 0, name
    assert asked == ["/user"]


def test_terminal_command_aliases_have_safe_smoke_paths(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    monkeypatch.setattr(cli._reminders, "list_all", lambda **_kwargs: [])
    lines = ("/reminders", "/skills", "/learn", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, {}) == 0
    # "Did you mean /clear?" was the answer to /learn, and that empties the chat.
    out = capsys.readouterr().out
    assert "learning from chats is on" in out and "unknown command" not in out


def test_exit_leaves_too_and_the_catalog_lists_quit_once(tmp_path, monkeypatch, capsys):
    """It was unknown, and the hint for it was "Did you mean /set?"."""
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/exit"))
    assert cli.repl(agent, {}) == 0
    assert "unknown command" not in capsys.readouterr().out
    catalog = {name for _section, entries in COMMAND_GROUPS for name, _args, _hint in entries}
    assert "/exit" not in catalog
    assert "/quit" in catalog


def test_commands_reject_ignored_extra_arguments(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/models extra", "/quit"))
    assert cli.repl(agent, {}) == 0
    assert "usage: /models" in capsys.readouterr().out

    gateway = _gateway(tmp_path, monkeypatch)
    assert gateway.handle_cmd("clear", "extra") == {
        "ok": False,
        "text": "usage: /clear",
    }


def test_gateway_catalog_help_and_handlers_stay_in_sync(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch, client=_CommandClient())
    gateway.lan = True  # where /token is offered: pairing is paused for everybody else
    gateway.agent.state.update(mcp=_MCPStub())
    monkeypatch.setattr(gateway_module._config, "save", lambda _cfg: None)
    monkeypatch.setattr(gateway_module.sessions, "save", lambda _session, **_: None)
    monkeypatch.setattr(gateway, "new_chat", lambda: {"id": "new-chat"})
    probes = {
        "help": (),
        "new": (),
        "clear": (),
        "retry": (),
        "model": (),
        "models": (),
        "effort": (),
        "stream": ("on",),
        "tools": (),
        "groups": (),
        "plan": ("off",),
        "yolo": ("off",),
        "notes": (),
        "mcp": (),
        "name": (),
        "host": (),
        "token": ("off",),
        "config": (),
        "set": ("temperature", "0.5"),
        "diag": (),
    }
    assert set(probes) == GATEWAY_COMMAND_NAMES

    for command, args in probes.items():
        result = gateway.handle_cmd(command, *args)
        assert "unknown command" not in result["text"], command

    help_text = gateway.handle_cmd("help")["text"]
    assert gateway.handle_cmd("?")["text"] == help_text
    for name, _args, _hint in GATEWAY_COMMANDS:
        assert f"/{name}" in help_text
    assert "/save" not in help_text
    assert "/undo" not in help_text


def test_gateway_stream_name_and_set_apply_consistently(tmp_path, monkeypatch):
    cfg: dict = {}
    gateway = _gateway(tmp_path, monkeypatch, client=_CommandClient(), cfg=cfg)
    monkeypatch.setattr(gateway_module._config, "save", lambda _cfg: None)

    stream_result = gateway.handle_cmd("stream", "off")
    assert stream_result["ok"] is True
    assert gateway.engine.stream is False
    assert gateway.agent.engine.stream is False
    assert cfg["ollama"]["stream"] is False

    name_result = gateway.handle_cmd("name", "Ada", "Lovelace")
    assert name_result["ok"] is True
    assert gateway.agent.state.user_name == "Ada Lovelace"

    set_result = gateway.handle_cmd("set", "temperature", "1.25")
    assert set_result["ok"] is True
    assert gateway.engine.temperature == 1.25
    assert gateway.agent.engine.temperature == 1.25
    before = copy.deepcopy(cfg)
    invalid = gateway.handle_cmd("set", "gateway.port", "70000")
    assert invalid["ok"] is False
    assert cfg == before
    groups = gateway.handle_cmd("set", "tool_groups", "[]")
    assert groups["ok"] is True

    proactive = gateway.handle_cmd("set", "proactive.interval", "120")
    assert proactive["ok"] is True
    assert gateway.proactive_monitor.interval == 120
    assert "applied live" in proactive["text"]
    assert gateway.agent.state.tool_groups == set()


def test_gateway_retry_targets_the_last_visible_user_message(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch)
    gateway.engine.messages.extend(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "Tool result for read_file:\nsecret"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "reply two"},
        ]
    )
    before = copy.deepcopy(gateway.engine.messages)
    result = gateway.handle_cmd("retry")
    assert result == {
        "ok": True,
        "text": "retrying the most recent message",
        "action": {"type": "retry", "index": 1, "message": "second"},
    }
    assert gateway.engine.messages == before


def test_gateway_mcp_command_lists_one_servers_tools(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path, monkeypatch)
    manager = SimpleNamespace(
        names=lambda: ["docs"],
        list_tools=lambda server: [{"name": "search", "description": f"Search {server} documents"}],
    )
    gateway.agent.state.update(mcp=manager)
    result = gateway.handle_cmd("mcp", "docs")
    assert result["ok"] is True
    assert "search" in result["text"]


def test_gateway_frontend_executes_retry_actions():
    source = (Path(gateway_module.__file__).parent / "gateway_assets" / "app.js").read_text(
        encoding="utf-8"
    )
    assert "d.action.type==='retry'" in source
    assert "streamEdit(idx,String(d.action.message||''))" in source


def test_gateway_frontend_reindexes_users_after_history_truncation():
    source = (
        Path(__file__).resolve().parents[1] / "cagentic" / "gateway_assets" / "app.js"
    ).read_text(encoding="utf-8")
    assert "_userMsgIdx=thread.querySelectorAll('.msg-row.user').length" in source


# -- /token talks to the desktop app, which is the gateway -------------------


def _run_token(tmp_path, monkeypatch, cfg, remote):
    agent = _agent(tmp_path, monkeypatch)
    calls: list[tuple] = []

    def fake_open(port, token, path="/api/pair/open"):
        calls.append((port, token, path))
        return remote

    monkeypatch.setattr(cli, "_settle_in", lambda _agent: None)
    monkeypatch.setattr(cli.config, "save", lambda _cfg: None)
    monkeypatch.setattr(Gateway, "open_pairing_on_running_gateway", staticmethod(fake_open))
    monkeypatch.setattr(cli.ui, "input_prompt", lambda *_a, **_k: "y")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt("/token", "/quit"))
    assert cli.repl(agent, cfg) == 0
    return calls


def test_terminal_token_asks_the_running_desktop_app_for_a_code(tmp_path, monkeypatch, capsys):
    cfg = {"gateway": {"lan": True, "token": "pinned", "port": 8711}}
    remote = ({"code": "123456", "expires_in": 120, "name": "pc", "address": "http://x"}, None)
    calls = _run_token(tmp_path, monkeypatch, cfg, remote)
    assert calls == [(8711, "pinned", "/api/pair/open")]
    assert "123456" in capsys.readouterr().out


def test_terminal_token_never_starts_a_gateway_of_its_own(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        Gateway, "start", lambda self: pytest.fail("the terminal must not host the gateway")
    )
    cfg = {"gateway": {"lan": True, "token": "pinned"}}
    _run_token(tmp_path, monkeypatch, cfg, (None, "unreachable"))
    out = " ".join(capsys.readouterr().out.split())
    assert "desktop app isn't running" in out


def test_terminal_token_no_longer_turns_network_access_on(tmp_path, monkeypatch, capsys):
    """Plain HTTP over Wi-Fi exposes the key (audit gap 3), so /token says so."""
    cfg: dict = {}
    calls = _run_token(tmp_path, monkeypatch, cfg, (None, "stale-token"))
    assert not (cfg.get("gateway") or {}).get("lan")
    assert calls == []
    out = " ".join(capsys.readouterr().out.split())
    assert "paused" in out


def test_terminal_token_pins_a_token_and_asks_for_a_restart(tmp_path, monkeypatch, capsys):
    cfg: dict = {"gateway": {"lan": True}}
    calls = _run_token(tmp_path, monkeypatch, cfg, (None, "stale-token"))
    assert cfg["gateway"]["token"]
    assert calls and calls[0][1] == cfg["gateway"]["token"]
    out = " ".join(capsys.readouterr().out.split())
    assert "open it again" in out


def test_research_in_the_terminal_is_an_ordinary_message(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path, monkeypatch)
    sent: list[str] = []
    monkeypatch.setattr(agent, "turn", lambda text, **_k: sent.append(text))
    lines = ("/research", "/research how low is the lake?", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, {}) == 0
    assert sent == ["/research how low is the lake?"]
    assert "usage: /research <question>" in capsys.readouterr().out


def test_a_search_service_from_the_terminal(tmp_path, monkeypatch, capsys):
    agent, cfg = _agent(tmp_path, monkeypatch), {}
    monkeypatch.setattr(cli.config, "save", lambda data: None)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "tvly-0123456789abcdef")
    monkeypatch.setattr("cagentic.search_services.check", lambda found, verify=True: "")
    lines = ("/login tavily", "/set search.service nobody", "/logout tavily", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, cfg) == 0
    out = capsys.readouterr().out
    assert "Searches go to Tavily. It works." in out
    assert "search.service must be" in out
    assert "Searches go to DuckDuckGo and Bing." in out
    assert "0123456789" not in out
    assert cfg["search"] == {"tavily_api_key": None, "service": ""}
