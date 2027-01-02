"""Scriptable installation and connectivity diagnostics."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
from pathlib import Path

from . import __version__, command_utils, config, sessions, storage
from .providers import CLOUD, context_window_for, parse_model, service_name

# How much of the window the uncompactable floor may take before this is a finding rather than a
# note. The chat still works above it (the engine always leaves it a fifth of the window), but with
# less than half left its older messages are summarised all the time.
_FLOOR_LIMIT = 0.5


def about() -> str:
    """What a report of a problem has to say first."""
    system = platform.platform(aliased=True, terse=True)
    return f"{__version__} on {system}, Python {platform.python_version()}"


def _chosen_model(cfg: dict, spec: str) -> tuple[bool, str]:
    """Whether the chosen model can be talked to, and what to do if not.

    Any answer from its provider was enough, so a model that had been deleted passed with a tick,
    and so did a cloud key that is refused.
    """
    from . import model_choice

    try:
        model = model_choice.resolve(spec, cfg, exact=True, wake=False)
        provider = parse_model(spec)[0]
        if provider not in CLOUD:
            return True, f"{model.name} is installed"
        label = service_name(cfg, provider)
        for refused in model_choice.cloud(cfg)[1]:
            if str(refused).startswith(label):
                raise refused
        return True, f"{model.name}, at {label}"
    except model_choice.Unusable as exc:
        return False, model_choice.in_one_line(exc, exc.outside)


def run(cfg: dict) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    add("version", True, about())
    cfg_dir = config.config_dir()
    try:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        probe = cfg_dir / ".doctor-write"
        probe.write_text("ok")
        probe.unlink()
        add("config", True, str(cfg_dir))
    except OSError as exc:
        add("config", False, str(exc))
    if config.file_problem():
        add("settings file", False, config.file_problem())

    model_spec = str(cfg.get("model") or "")
    if model_spec:
        try:
            add("provider", *_chosen_model(cfg, model_spec))
        except Exception as exc:  # a diagnostic must never be the thing that breaks
            add("provider", False, f"{model_spec}: {exc}")
    else:
        add("provider", False, "No model is chosen yet. Choose one with: cagentic --setup")

    # What every request costs before a single word of conversation: the tool
    # definitions plus the system prompt. Neither can be compacted away, so when
    # this floor approaches the model's window there is nothing the agent can do
    # at runtime to recover — turns just start failing. The shipped defaults were
    # once past 100% of the configured window, which is the kind of thing that
    # should be a line in `--doctor` rather than a mystery.
    if model_spec:
        try:
            from . import held_back
            from .engine import (
                fetch_system_prompt_parts,
                groups_for_window,
                idle_tools,
                left_out,
            )
            from .services.compact import approx_schema_tokens, approx_tokens
            from .state import AppState
            from .tools import TOOL_GROUPS, active_groups, all_tool_schemas

            groups_raw = cfg.get("tool_groups")
            probe_state = AppState(
                workspace=Path.cwd(),
                home=Path.home(),
                tool_groups=set(groups_raw) if isinstance(groups_raw, list) else None,
            )
            window = context_window_for(model_spec, cfg)
            # What this model is really given: a small window gets fewer of the chosen tools.
            chosen = active_groups(probe_state.tool_groups)
            groups = groups_for_window(chosen, window)
            idle = idle_tools(probe_state, cfg) | left_out(window)
            held: set[str] = set()
            if parse_model(model_spec)[0] in ("ollama", "magnitude"):
                held = held_back.groups(groups, idle, not idle.issuperset(TOOL_GROUPS["git"]))
            idle = idle | held_back.tools(held)
            schemas = all_tool_schemas(groups) if groups else []
            schemas = [s for s in schemas if s["function"]["name"] not in idle]
            prompt = fetch_system_prompt_parts(
                probe_state, cfg, groups=groups, window=window, held=held
            )
            floor = approx_schema_tokens(schemas) + approx_tokens(
                [{"role": "system", "content": prompt}]
            )
            share = (floor / window) if window else 0.0
            detail = (
                f"~{floor:,} tokens before any conversation "
                f"({len(schemas)} tools + system prompt) of a {window:,}-token window"
            )
            fits = share < _FLOOR_LIMIT
            if chosen and not groups:
                fits = False
                detail += ". Too small for tools, so it can only chat. Raise the context size."
            elif not fits:
                detail += f" — {share:.0%}. Raise the context size or turn off tool groups."
            add("context_floor", fits, detail)
        except Exception as exc:  # a diagnostic must never be the thing that breaks
            add("context_floor", True, f"not measured ({type(exc).__name__}: {exc})")

    roots = os.environ.get("CAGENTIC_WORKSPACE_ROOTS") or str(Path.cwd())
    add("workspace_roots", True, roots)
    try:
        saved = len(sessions.list_all())
        # Asked after the reading, which is what finds the damage. It said all was well while the
        # database was being put together again from a backup.
        trouble = storage.problem()
        add("sqlite", not trouble, trouble or str(storage.database_path()))
        add("sessions", True, f"{saved} saved")
    except (OSError, sqlite3.Error) as exc:
        add("sqlite", False, str(exc))
    add("git", shutil.which("git") is not None, shutil.which("git") or "not installed")
    raw_browser = cfg.get("browser")
    browser = raw_browser if isinstance(raw_browser, dict) else {}
    browser_enabled = command_utils.boolean_value(browser.get("enabled", True), True)
    add("browser", browser_enabled, "enabled in config")

    # Report the sandbox explicitly: shell commands are confined by default, so
    # a missing backend (or a deliberate shell.sandbox=off) changes what an
    # approval actually grants, and that shouldn't be something you discover by
    # accident when a command fails to reach the network.
    from . import sandbox as _sandbox

    raw_shell = cfg.get("shell")
    shell = raw_shell if isinstance(raw_shell, dict) else {}
    sandbox_setting = str(shell.get("sandbox", "auto")).lower()
    network_setting = str(shell.get("network", "deny")).lower()
    if sandbox_setting == "off":
        add("shell_sandbox", False, "disabled by config (shell.sandbox=off)")
    else:
        # Without one nothing keeps a command from the network, whatever the setting says.
        confined = _sandbox.backend(cfg) != "none"
        network = f"; network {network_setting}" if confined else ""
        add("shell_sandbox", confined, f"{_sandbox.describe(cfg)}{network}")
    return {"ok": all(item["ok"] for item in checks), "checks": checks}
