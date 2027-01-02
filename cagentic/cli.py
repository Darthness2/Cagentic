"""Command-line entry point for Cagentic."""

from __future__ import annotations

import contextlib
import copy
import errno
import io
import json
import logging
import os
import re
import secrets
import sys
import textwrap
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, cast

import click

logger = logging.getLogger(__name__)

from . import (
    __version__,
    background,
    command_utils,
    config,
    connections,
    github,
    local_models,
    mcp_catalog,
    mcp_config,
    model_choice,
    processes,
    providers,
    search_services,
    sessions,
    storage,
    terminal_models,
    ui,
    workspaces,
)
from . import diff as _diff
from . import learn as _learn
from . import logs as _logs
from . import memory as _memory
from . import (
    notes as _notes,
)
from . import (
    reminders as _reminders,
)
from .agent import Agent
from .ollama_client import OllamaClient, OllamaError, _is_apple_silicon, _normalize_host
from .prompt import ALL_COMMANDS, LEAVE_WORDS, Closed, Prompt, leave_open_prompt
from .providers import CLOUD, service_name, takes_tools
from .providers import (
    build_client as _build_client,
)
from .providers import (
    ollama_host as _ollama_host,
)
from .providers import (
    parse_model as _parse_model_provider,
)
from .services.compact import SUMMARY_MARKER
from .terminal_background import Beside
from .tools import revert_edits as _revert_edits

OUTPUT_FORMAT = click.Choice(("text", "json", "stream-json"), case_sensitive=False)
_SERVICES = ("github", "openai", "anthropic", "tavily", "brave")
SERVICE = click.Choice(_SERVICES, case_sensitive=False)
SHELL = click.Choice(("bash", "zsh", "fish"), case_sensitive=False)
PERMISSION_MODE = click.Choice(("ask", "accept-edits", "plan", "yolo"), case_sensitive=False)


def _nonempty(_ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise click.BadParameter("must not be empty", param=param)
    return cleaned


def _model_value(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    value = _nonempty(ctx, param, value)
    if value is None:
        return None
    _provider, model_name = _parse_model_provider(value)
    if not model_name:
        raise click.BadParameter(
            "must include a model name after the provider prefix",
            param=param,
        )
    return value


# What the person's environment says, which `--host` and `/host` overrule for one run.
_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "")
_NOT_AN_ADDRESS = "That address can't be used. It should look like http://localhost:11434"


def _host_value(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    value = _nonempty(ctx, param, value)
    if value is None:
        return None
    from .gateway import ollama_address

    try:
        ollama_address(value)
    except ValueError:
        raise click.BadParameter(_NOT_AN_ADDRESS, param=param) from None
    return value


@dataclass
class RuntimeOptions:
    mode: str
    model: str | None = None
    host: str | None = None
    cwd: Path | None = None
    temperature: float | None = None
    name: str | None = None
    yolo: bool | None = None
    prompt: str | None = None
    dry_run: bool = False
    result: dict[str, Any] | None = None
    # Automation surface — what lets Cagentic be driven from a script or CI
    # rather than only from a person's terminal.
    continue_last: bool = False
    resume_id: str | None = None
    allowed_tools: str | None = None
    disallowed_tools: str | None = None
    permission_mode: str | None = None
    append_system_prompt: str | None = None
    # Emit newline-delimited JSON events instead of rendering to a terminal.
    stream_json: bool = False
    # The real stdout, held while human-facing output is redirected to stderr.
    stream_sink: Any = None
    # The answer to `prompt` is only in `result`, not among what is shown while working on it.
    answer_apart: bool = False
    # What another program hands over with `prompt`, for `git diff | cagentic -p "…"`.
    piped: _Piped | None = None
    # Desktop mode only: the window that hosts the app. It is handed the
    # running gateway instead of the terminal parking on it, and owns the stop
    # event that ends the run when the app quits. `before_gateway` gets it before
    # it starts, because the first reminders go out in that moment.
    before_gateway: Any = None
    on_gateway: Any = None
    stop_event: Any = None


def _search_sessions(query: str) -> list[dict]:
    needle = query.casefold().strip()
    if not needle:
        return []
    results = []
    for data in sessions.search(needle):
        results.append(
            {
                "id": data.get("id", ""),
                "title": data.get("title", "untitled"),
                "model": data.get("model", "?"),
                "updated_at": data.get("updated_at", 0),
                "turns": data.get("turns", 0),
            }
        )
    return results


def _setup_wizard(cfg: dict, *, named: str | None = None, dry_run: bool = False) -> bool:
    """*named* is the model that the command line asks for."""
    print()
    ui.heading("Setup")
    ui.info("Press Enter to keep the current value.")
    try:
        # The question a first start asks. A free line saved any slip of the finger as the model.
        if named:
            cfg["model"] = model_choice.prepare(cfg, named=named, ask=True)[0]
        else:
            cfg["model"] = model_choice.choose(cfg, current=str(cfg.get("model") or "")).spec
        ui.info(f"Model: {terminal_models.display_name(cfg['model'])}")
    except model_choice.Unusable as exc:  # nothing to choose from, which the rest can do without
        ui.warn(str(exc))
        ui.meta(exc.outside or "the next start asks for a model again")
    print()
    name = ui.input_prompt("Your name", str(cfg.get("user_name") or "")).strip()
    if name:
        cfg["user_name"] = name
    between = f'Folders the app may work in, with "{os.pathsep}" between them'
    roots = ui.input_prompt(between).strip()
    if roots:
        config.set_value(cfg, "gateway.workspace_roots", roots.split(os.pathsep))
    # No LAN question any more: network access is plain HTTP until it is
    # encrypted (checklist audit, gap 3). `--setup --lan` is still there for
    # someone who wants it anyway, and says what it costs.
    if dry_run:
        ui.info(f"dry run: would save setup to {config.config_path()} · no settings changed")
    else:
        try:
            config.save(cfg)
        except (OSError, TypeError, ValueError) as exc:
            ui.error(f"could not save setup: {exc}; no settings were changed")
            return False
        ui.info(f"saved setup to {config.config_path()}")
    return True


def _print_context(
    session_ref: str,
    threshold: float,
    *,
    compact: bool = False,
    dry_run: bool = False,
    as_json: bool = False,
    context_limit: int = 8192,
) -> int:
    from .engine import normalize_messages_for_api
    from .services.compact import SUMMARY_MARKER, manage_context
    from .token_count import count_messages

    listed = sessions.list_all()
    target = _resolve_session_arg(session_ref, listed)
    if target is None:
        message = _session_miss(session_ref, listed)
        if as_json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            ui.error(message)
        return 1
    session_id = target["id"]
    loaded = sessions.load(session_id)
    if loaded is None:
        message = f"could not load session: {session_id}"
        if as_json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            ui.error(message)
        return 1
    # Compaction mutates nested message dictionaries. Work on an isolated copy
    # so --dry-run cannot alter an object supplied by an in-memory store.
    data = copy.deepcopy(loaded)
    messages = [dict(message) for message in data.get("messages", [])]
    session_model = str(data.get("model") or "")
    # What the model is sent, not everything that is saved: the messages a summary stands for
    # stay in the chat.
    before = count_messages(normalize_messages_for_api(messages), session_model)
    # The session records the model it ran under, which beats the caller's
    # config-derived default: inspecting a Claude session from a machine
    # configured for a local model must not report an 8k window.
    if session_model:
        context_limit = command_utils.context_window(
            config.load(), default=context_limit, model_spec=session_model
        )
    limit = max(1, int(context_limit * threshold))
    if compact:
        manage_context(messages, max_tokens=limit, keep_recent=6)
        data["messages"] = [
            message
            for message in messages
            if message.get("role") != "system"
            or SUMMARY_MARKER in str(message.get("content") or "")
        ]
        if not dry_run:
            try:
                sessions.save(data)
            except Exception as exc:
                logger.warning("could not save compacted session", exc_info=True)
                message = (
                    f"could not finish saving compacted session: {exc}; "
                    "the session file and index may differ, so reload before retrying"
                )
                if as_json:
                    print(json.dumps({"ok": False, "error": message}))
                else:
                    ui.error(message)
                return 1
    after = count_messages(normalize_messages_for_api(messages), session_model)
    report = {
        "ok": True,
        "id": session_id,
        "before": before,
        "after": after,
        "dry_run": bool(compact and dry_run),
    }
    if as_json:
        print(json.dumps(report, indent=2))
    elif compact:
        verb = "would compact" if dry_run else "compacted"
        suffix = " · no changes saved" if dry_run else ""
        ui.info(f"{verb} {session_id}: {before:,} → {after:,} estimated tokens{suffix}")
    else:
        percent = before / max(1, limit)
        ui.info(
            f"{session_id}: {before:,} estimated tokens "
            f"({percent:.0%} of the {limit:,}-token compaction target)"
        )
    return 0


def print_help(workspace: Path | None = None) -> None:
    """Render the shared command catalog as a responsive reference.

    Project commands (.cagentic/commands/*.md) are appended as their own
    section, so a repo's custom commands are discoverable the same way the
    built-ins are rather than being a thing you have to already know about.
    """
    from .prompt import COMMAND_GROUPS

    groups = list(COMMAND_GROUPS)
    if workspace is not None:
        from .project_scope import command_summaries

        taken = "not available: Cagentic has a command of that name. Rename the file"
        own = [
            (f"/{name}", "", taken)
            if name in _BUILTIN_COMMAND_NAMES
            else (f"/{name}", "[args]", summary)
            for name, summary in sorted(command_summaries(workspace).items())
        ]
        if own:
            groups.append(("this project", own))

    usage = {
        name: (f"{name} {args}" if args else name)
        for _s, entries in groups
        for name, args, _h in entries
    }
    columns = ui.width()
    max_usage = max(len(value) for value in usage.values())
    usage_col = min(max_usage + 2, max(18, min(34, columns // 2)))

    print()
    ui.heading("Commands")
    for section, entries in groups:
        print()
        print("  " + ui.color(section.title(), ui.SURFACE + ui.BOLD))
        for name, _args, hint in entries:
            command = usage[name]
            hint_width = columns - 4 - usage_col
            if columns >= 44 and len(command) < usage_col and hint_width >= 16:
                hint_lines = textwrap.wrap(
                    hint,
                    width=hint_width,
                    break_long_words=True,
                    break_on_hyphens=False,
                ) or [""]
                for index, hint_line in enumerate(hint_lines):
                    if index == 0:
                        lead = "    " + ui.color(command, ui.DUSK)
                        lead += " " * (usage_col - len(command))
                    else:
                        lead = " " * (4 + usage_col)
                    print(lead + ui.color(hint_line, ui.MUTED))
                continue

            command_width = max(1, columns - 4)
            print("    " + ui.color(ui.truncate(command, command_width), ui.DUSK))
            for hint_line in textwrap.wrap(
                hint,
                width=max(1, columns - 6),
                break_long_words=True,
                break_on_hyphens=False,
            ) or [""]:
                print("      " + ui.color(hint_line, ui.MUTED))

    print()
    ui.info("Type / for completions · use @path to attach a file")
    print()


def print_tools(agent: Agent) -> None:
    """List the model's tools by group, marking which groups are actually sent.

    A flat 60-line column told you nothing about why a tool wasn't being used;
    grouping shows the off switches (/groups) right next to what they control.
    """
    from .tools import DEFAULT_GROUPS, TOOL_GROUPS, _all_tools

    active = agent.state.tool_groups if agent.state.tool_groups is not None else DEFAULT_GROUPS
    known = set(_all_tools())

    print()
    ui.heading("Tools")
    print()
    for group, names in TOOL_GROUPS.items():
        on = group in active
        mark = ui.color("✓", ui.OK) if on else ui.color("·", ui.SOFT)
        head = ui.color(group, (ui.DUSK + ui.BOLD) if on else ui.SOFT)
        print(f"  {mark} {head}")
        if not on:
            for line in textwrap.wrap(
                f"off · enable with /groups enable {group}",
                width=max(1, ui.width() - 6),
            ):
                print("      " + ui.color(line, ui.SOFT))
        body = ", ".join(n for n in names if n in known)
        for line in textwrap.wrap(body, max(1, ui.width() - 6)):
            print("      " + ui.color(line, ui.MUTED if on else ui.SOFT))
    print()
    how = "" if agent.tools_enabled else ", described in words because it can't use them by itself"
    sent = len({n for g in active for n in TOOL_GROUPS.get(g, ()) if n in known})
    ui.info(f"{sent} of {len(known)} tools sent to the model{how}")


def _reminder_miss(rid: str) -> str:
    """Why an id didn't resolve — genuinely absent, or an ambiguous prefix."""
    matches = [r for r in _reminders.list_all(include_done=True) if r.id.startswith(rid)]
    if len(matches) > 1:
        return (
            f"'{rid}' matches {len(matches)} reminders "
            f"({', '.join(r.id for r in matches[:5])}) — use the full id"
        )
    return f"no reminder {rid}"


def _client_provider(client) -> str:
    """Which provider an already-built client speaks to."""
    name = type(client).__name__
    for provider in ("OpenAI", "Anthropic", "Magnitude"):
        if name.startswith(provider):
            return provider.lower()
    return "ollama"


def _set_live_provider_key(agent: Agent, service: str, secret: str | None) -> bool:
    """Update or clear credentials on the active cloud client immediately."""
    if _client_provider(agent.client) != service:
        return False
    value = secret or ""
    setattr(agent.client, "api_key", value)
    session = getattr(agent.client, "_session", None)
    headers = getattr(session, "headers", None)
    if headers is None:
        return True
    header = "Authorization" if service == "openai" else "x-api-key"
    if secret:
        headers[header] = f"Bearer {secret}" if service == "openai" else secret
    else:
        headers.pop(header, None)
    return True


def _put_credential(cfg: dict, service: str, pasted: str, login: str) -> list[str]:
    """Put a key in the settings as somebody pasted it. Returns the settings that this changed.

    Raises ValueError with a sentence when it can't be one, or belongs to another service, which
    *login* would save it for. The app looked at what was pasted and the terminal didn't: a whole
    line of a .env file was saved, or a key of another company, which was then sent to OpenAI.
    """
    if service == "github":
        token = providers.pasted_key(pasted)
        if not providers.looks_like_a_key(token):
            raise ValueError(
                "That doesn't look like an access token. Copy it again and paste only the token."
            )
        config.set_value(cfg, "github.token", token)
        return ["github.token"]
    if service in search_services.BY_ID:
        key = search_services.as_pasted(search_services.BY_ID[service], pasted)
        config.set_value(cfg, _CREDENTIAL_KEYS[service], key)
        # Nobody pastes one to leave it unused.
        config.set_value(cfg, "search.service", service)
        return [_CREDENTIAL_KEYS[service], "search.service"]
    try:
        new = providers.new_key(cfg, service, pasted)
    except providers.WrongKeyError as exc:
        there = f" Save it with: {login} {exc.goes_to}" if exc.goes_to else ""
        raise ValueError(f"{exc}{there}") from None
    providers.save_cloud(cfg, new)
    return ["providers.openai.key_for", *(f"providers.{place}" for place in new)]


def _try_search(cfg: dict) -> None:
    """Say who searches the web from now on, after one search that shows whether it works."""
    found = search_services.chosen(cfg)
    if found is None:
        ui.info("Searches go to DuckDuckGo and Bing.")
        return
    with terminal_models.busy(f"asking {found.name}"):
        problem = search_services.check(found)
    if problem:
        ui.warn(f"{problem} Until that is settled, DuckDuckGo and Bing are asked instead.")
    else:
        ui.info(f"Searches go to {found.name}. It works.")


_CREDENTIAL_KEYS = {
    "github": "github.token",
    "openai": "providers.openai.api_key",
    "anthropic": "providers.anthropic.api_key",
    "tavily": "search.tavily_api_key",
    "brave": "search.brave_api_key",
}
_CREDENTIAL_ENV = {
    "github": ("GITHUB_TOKEN", "GH_TOKEN"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def _warn_credential_environment(service: str, *, login: bool) -> None:
    active = _credential_environment(service)
    if not active:
        return
    joined = " and ".join(active)
    if login:
        ui.warn(f"{joined} is set and takes precedence over the saved key on new clients.")
    else:
        ui.warn(f"{joined} is still set in the environment and remains active.")


def _credential_environment(service: str) -> list[str]:
    return [name for name in _CREDENTIAL_ENV.get(service, ()) if os.environ.get(name)]


def _credential_mode(
    cfg: dict,
    service: str,
    *,
    login: bool,
    secret: str | None = None,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Persist or preview one credential change without starting a provider."""
    if login and not (secret or "").strip():
        message = "credential was empty; no settings were changed"
        if as_json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            ui.error(message)
        return 1

    working = copy.deepcopy(cfg)
    if login and secret and not dry_run:
        try:
            _put_credential(working, service, secret, "cagentic --login")
        except ValueError as exc:
            if as_json:
                print(json.dumps({"ok": False, "error": str(exc)}))
            else:
                ui.error(f"{exc}\nNo settings were changed.")
            return 1
    else:
        config.set_value(working, _CREDENTIAL_KEYS[service], None)
    action = "save" if login else "remove"
    environment = _credential_environment(service)
    payload: dict[str, Any] = {
        "ok": True,
        "action": "login" if login else "logout",
        "service": service,
        "dry_run": dry_run,
        "config_key": _CREDENTIAL_KEYS[service],
        "environment_overrides": environment,
    }

    if dry_run:
        if as_json:
            print(json.dumps(payload, indent=2))
        else:
            ui.info(
                f"dry run: would {action} the {service} key at {_CREDENTIAL_KEYS[service]}"
                " · no settings changed"
            )
        return 0

    try:
        config.save(working)
    except (OSError, TypeError, ValueError) as exc:
        message = f"could not {action} {service} key: {exc}; no settings were changed"
        if as_json:
            print(json.dumps({"ok": False, "error": message}))
        else:
            ui.error(message)
        return 1
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        ui.info(f"{service} key {'saved' if login else 'removed'}.")
        _warn_credential_environment(service, login=login)
    return 0


def _configured_port(cfg: dict, section: str, default: int) -> int:
    section_cfg = cfg.get(section)
    if section_cfg is not None and not isinstance(section_cfg, dict):
        ui.warn(f"ignoring invalid {section} config; using port {default}")
        return default
    raw = (section_cfg or {}).get("port", default)
    try:
        port = 0 if isinstance(raw, bool) else int(raw)
    except (TypeError, ValueError):
        port = 0
    if 1 <= port <= 65535:
        return port
    ui.warn(f"ignoring invalid {section}.port={raw!r}; using {default}")
    return default


def _configured_bool(cfg: dict, key: str, default: bool) -> bool:
    raw = config.get_value(cfg, key, default)
    if isinstance(raw, bool):
        return raw
    ui.warn(f"ignoring invalid {key}={raw!r}; using {str(default).lower()}")
    return default


def _tools_supported(cfg: dict, model_spec: str) -> bool:
    raw = config.get_model_capability(cfg, model_spec, "tools_supported", True)
    if not isinstance(raw, bool):
        ui.warn(f"ignoring invalid tools_supported metadata for {model_spec!r}; enabling tools")
    return takes_tools(model_spec, cfg)


def _remember_tools_unsupported(cfg: dict, model_spec: str) -> None:
    config.set_model_capability(cfg, model_spec, "tools_supported", False)


def _save_settings(cfg: dict, *keys: str) -> None:
    """Write these settings of *cfg* to the file, and leave the rest there as it is.

    *cfg* is this session's copy. It also holds what was meant for this run only (`-m`, `--host`,
    a project's own settings), and what the file said when the session began. Saving all of it
    made `cagentic -m x` the model for good, and undid what the app had saved in the meantime.
    """
    saved = config.load()
    for key in keys:
        config.set_value(saved, key, copy.deepcopy(config.get_value(cfg, key)))
    config.save(saved)


def _redact(cfg: dict) -> dict:
    # Delegate to the single source of truth so every secret-bearing key
    # (github token, provider api_keys, smtp/email password, mcp env secrets)
    # is masked consistently — the gateway reuses config.redact_secrets too.
    return config.redact_secrets(cfg)


def _report_cost(agent: Agent) -> None:
    """`/cost` — session token spend and, where the rate is known, dollars.

    Deliberately says "no published rate" rather than printing $0.00 for an
    unpriced model: a fabricated zero is worse than an honest gap, and the
    override hint turns the gap into something the user can close.
    """
    from .fmt import fmt_cost, fmt_tokens

    usage = dict(agent.engine._usage)
    if not any(usage.values()):
        ui.info("no model calls yet this session")
        return

    report = agent.engine.cost_report()
    spec = report.get("model") or agent.model
    ui.info(f"session usage · {spec}")
    ui.list_item("input", detail=f"{int(usage.get('input', 0)):,} tokens")
    ui.list_item("output", detail=f"{int(usage.get('output', 0)):,} tokens")
    cache_read = int(usage.get("cache_read", 0) or 0)
    cache_write = int(usage.get("cache_write", 0) or 0)
    if cache_read or cache_write:
        ui.list_item(
            "cached",
            detail=f"{cache_read:,} read · {cache_write:,} written",
        )

    spent = report.get("spent")
    if spent is None:
        ui.list_item("cost", detail="no published rate for this model")
        ui.meta(f"add one with:  /set models.{spec}.pricing <in_per_1M>,<out_per_1M>")
        return
    # A chat can go from one model to another, and only some of them have a known price.
    more = " and what the replies of models without a published rate cost"
    ui.list_item("cost", detail=fmt_cost(spent) + (more if report["unpriced"] else ""))
    if report["helpers"] > 0:
        ui.list_item("helpers", detail=f"{fmt_cost(report['helpers'])} of it")
    saved = report.get("saved") or 0.0
    if saved >= 0.005:
        ui.list_item("saved by caching", detail=fmt_cost(saved))
    total_tokens = sum(
        int(usage.get(k, 0) or 0) for k in ("input", "output", "cache_read", "cache_write")
    )
    if total_tokens:
        ui.meta(f"{fmt_tokens(total_tokens)} tokens billed across the session")


def _last_question(agent: Agent) -> tuple[str, int]:
    """What was asked last in this chat, and how many questions stand before it."""
    asked = _user_message_indices(agent.messages)
    return (_typed(agent.messages[asked[-1]]), len(asked) - 1) if asked else ("", 0)


def _apply_to_agent(agent: Agent, cfg: dict) -> None:
    # Go through state.update() so subscribers (autosave, tool-support
    # detection) actually see the change — direct assignment skips them.
    agent.state.update(
        github_token=config.get_value(cfg, "github.token"),
        yolo=_configured_bool(cfg, "yolo", agent.state.yolo),
        insecure_ssl=_configured_bool(cfg, "insecure_ssl", False),
    )


def _connect_service(agent: Agent, cfg: dict, manager: Any, what: str, name: str) -> None:
    """/mcp connect notion, and /mcp disconnect notion."""
    service, state = mcp_catalog.find(name), agent.state
    there = {one.lower(): one for one in mcp_config.servers_in(cfg)}
    called = (manager.called(service) if service and service.url else "") or there.get(name.lower())
    title = service.name if service else called or name
    try:
        if service is not None and service.id == "github":
            if what == "connect":
                login = connections.connect_github(state, cfg)
                ui.info(f"GitHub is connected as {login}")
            elif github.has_token(state):
                config.set_value(cfg, "github.token", None)
                state.update(github_token=None)
                config.save(cfg)
                ui.info("GitHub is disconnected")
            else:
                ui.info("GitHub isn't connected")
            return
        if what == "disconnect":
            if not called:
                ui.info(f"{title or 'that'} isn't connected")
                return
            connections.disconnect(state, cfg, called)
            ui.info(f"{title} is disconnected")
            return
        if service is None and not called:
            names = ", ".join(one.id for one in mcp_catalog.SERVICES)
            ui.warn(f"usage: /mcp connect <name>, with one of: {names}")
            return
        attempt = (
            connections.connect(state, cfg, service)
            if service is not None
            else manager.sign_in(called)
        )
        told = False
        try:
            with ui.Spinner(f"waiting for you to sign in to {title}"):
                while not attempt.done.wait(0.2):
                    if attempt.address and not told:
                        told = True
                        ui.info(f"Sign in in your browser. If it didn't open: {attempt.address}")
        except KeyboardInterrupt:
            attempt.cancel()
            attempt.done.wait(5)
            print()
        if attempt.error:
            (ui.info if attempt.cancelled else ui.error)(f"{title}: {attempt.error}")
            return
        called = manager.called(service) if service is not None else called
        tools = manager.tools_known(called)
        ui.info(f"{title} is connected, with {len(tools)} tools")
    except Exception as exc:
        ui.error(str(exc))


def _activate_model(agent: Agent, cfg: dict, model_spec: str) -> None:
    """Switch both the provider client and model, preserving the full spec."""
    model_spec = str(model_spec or "").strip()
    provider, model_name = _parse_model_provider(model_spec)
    if not model_name:
        raise RuntimeError("model name is required")
    new_client = _build_client(cfg, provider)
    agent.client = new_client
    agent.engine.client = new_client
    agent.model = model_name
    agent.state.update(active_model_spec=model_spec if provider != "ollama" else model_name)


def _use_saved_tools(agent: Agent, cfg: dict) -> None:
    """The tools that are switched on in the settings, by the names that exist today."""
    saved = config.get_value(cfg, "tool_groups", None)
    if saved is None:
        agent.state.update(tool_groups=None)
    if not isinstance(saved, list):
        return
    # Ignore group names that no longer exist rather than silently sending
    # the model an empty toolset from a stale config.
    from .tools import TOOL_GROUPS, resolve_groups

    # Through resolve_groups first: a config that pinned a since-renamed
    # group ("worktree" -> "workspace") would otherwise fail the membership
    # test here and be dropped silently, which is the failure mode the alias
    # exists to prevent.
    resolved = resolve_groups(g for g in saved if isinstance(g, str))
    known = {g for g in resolved if g in TOOL_GROUPS}
    if known or not saved:
        agent.state.update(tool_groups=known)


def _use_rules(agent: Agent, cfg: dict) -> None:
    """The saved rules, and those given on the command line for this run. The first rule saved with
    /rules used to put `--disallowed-tools` out of force."""
    rules = copy.deepcopy(config.get_value(cfg, "permissions", {}) or {})
    for bucket, given in agent.rules_for_this_run.items():
        if given:
            rules[bucket] = [*(rules.get(bucket) or []), *given]
    agent.state.update(permission_rules=rules)


class _SharedSettings:
    """What the app, or another terminal, changes in the settings while this one is open.

    Where the models are, the keys, and how a model is loaded count for all of them. A key put in
    there "wasn't there yet" here before the next start, and with another context length on each
    side, a large model was loaded again with every change between the two.
    """

    GROUPS = ("host", "providers", "ollama")
    # The app follows the same ones: `Gateway._follow_settings_file`.
    ALSO = {
        "user_name": "your name",
        "tool_groups": "the tools",
        "memory": "learning from chats",
        "permissions": "what runs without asking",
        "github": "the GitHub token",
        "insecure_ssl": "checking certificates",
        "shell": "the sandbox",
    }

    def __init__(self) -> None:
        self._stamp = self._when()
        self._then = config.load()

    @staticmethod
    def _when() -> tuple[int, int] | None:
        try:
            file = config.config_path().stat()
        except OSError:
            return None
        return file.st_mtime_ns, file.st_size

    def take(self, agent: Agent, cfg: dict) -> None:
        """Put what has changed in the file since the last look into *cfg* and the client.

        Only that: *cfg* also holds what is meant for this run alone.
        """
        stamp = self._when()
        if stamp in (None, self._stamp):
            return
        then, self._then, self._stamp = self._then, config.load(), stamp
        self._take_the_rest(agent, cfg)
        old = {key: then[key] for key in self.GROUPS}
        new = {key: self._then[key] for key in self.GROUPS}
        if new == old:
            return
        spec, before = agent.state.active_model_spec or agent.model, _ollama_host(cfg)
        cfg.update(config._with_changes({k: cfg.get(k) for k in self.GROUPS}, old, new))
        if _ollama_host(cfg) != before:
            ui.meta(f"Ollama's address is {_ollama_host(cfg)} now, changed in another window")
        try:
            _activate_model(agent, cfg, spec)
        except (RuntimeError, ValueError):
            provider = _client_provider(agent.client)
            if provider in CLOUD and _set_live_provider_key(agent, provider, None):
                ui.warn(f"the {service_name(cfg, provider)} key was removed in another window")
                ui.meta(f"/login {provider} adds one, /model picks another model")

    def _take_the_rest(self, agent: Agent, cfg: dict) -> None:
        """Who the person is, and what the model may do. "Learn from chats" was switched off in the
        app, and a terminal went on learning until it was started again."""
        before = {key: copy.deepcopy(cfg.get(key)) for key in self.ALSO}
        config.reread(cfg, *self.ALSO)
        changed = [key for key in self.ALSO if cfg.get(key) != before[key]]
        if not changed:
            return
        if "tool_groups" in changed:
            from .project_scope import apply_project_settings

            _use_saved_tools(agent, cfg)
            apply_project_settings(agent.state, cfg)  # the folder's own choice stays the stronger
        if "permissions" in changed:
            _use_rules(agent, cfg)
        name = cfg.get("user_name")
        agent.state.update(
            user_name=name.strip() or None if isinstance(name, str) else None,
            github_token=config.get_value(cfg, "github.token"),
            insecure_ssl=_configured_bool(cfg, "insecure_ssl", False),
        )
        agent.refresh_system_prompt()
        ui.meta(f"changed in another window: {', '.join(self.ALSO[key] for key in changed)}")


def _agreed(question: str) -> bool:
    """Ask before something that can't be undone. Anything but a yes is a no."""
    try:
        return ui.input_prompt(question, "y/N").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _change_folder(agent: Agent, cfg: dict, folder: Path) -> None:
    """Work in *folder* from now on, with the instructions and settings kept in it."""
    from .project_scope import apply_project_settings

    agent.state.update(workspace=folder)
    # A project can carry its own tool groups and model. Say what it
    # changed — a directory that quietly reconfigures the agent is
    # worse than one that cannot.
    applied = apply_project_settings(agent.state, cfg)
    agent.engine.refresh_system_prompt()
    ui.info(f"workspace → {folder}")
    if instructions := agent.engine.instruction_labels():
        ui.meta(f"  instructions · {', '.join(instructions)}")
    for line in applied:
        ui.meta(f"  project settings · {line}")


def _chat_folder(agent: Agent, session: dict, *, stay: bool = False) -> Path | None:
    """The folder a chat opened again should work in, or None to go on in this one.

    The app goes back to a chat's folder. Here the next "make the header blue" was done in
    whatever folder the terminal happened to be in. With `stay` (`-C` was given) it is only said."""
    project = session.get("project")
    pinned = project if isinstance(project, dict) else {}
    if pinned.get("kind") == "gatewayFolder":
        left = str(pinned.get("value") or "")
    else:
        left = str(session.get("workspace") or "")
    here = agent.state.workspace
    if not left or Path(left) == here:
        return None
    if stay or not os.path.isdir(left):
        gone = "" if stay else ", which is not there any more"
        was, now = ui._short_path(left), ui._short_path(str(here))
        ui.warn(f"this chat worked in {was}{gone}; it goes on in {now}")
        return None
    return Path(left)


def _use_model_of(agent: Agent, cfg: dict, session: dict) -> None:
    """Answer with the model a chat opened again was held with, if it can be had."""
    spec, now = str(session.get("model") or ""), agent.state.active_model_spec or agent.model
    if not spec or spec == now:
        return
    try:
        # Looked up, because one that was deleted since failed with the next message.
        _activate_model(agent, cfg, model_choice.resolve(spec, cfg, exact=True).spec)
    except (model_choice.Unusable, RuntimeError, ValueError) as exc:
        ui.warn(f"this chat was held with {spec}, which can't be used now: {exc}")
        ui.meta(f"{now} answers instead · /model chooses another")


def _autosave(
    session: dict,
    agent: Agent,
    answering: bool = False,
    replaced: tuple[list[dict], int] | None = None,
) -> None:
    # In the middle of an /edit or /retry, with the first step of another reply there, or not at all.
    kept = agent.engine.edit_so_far(*replaced) if replaced else agent.messages
    if kept is None:
        return
    messages = [
        m
        for m in kept
        if m.get("role") != "system" or SUMMARY_MARKER in str(m.get("content") or "")
    ]
    # A new name, or leaving a chat that was only read, doesn't make it today's.
    talked = messages != session.get("messages")
    session["model"] = agent.state.active_model_spec or agent.model
    session["messages"] = messages
    sessions.keep_checklist(session, agent.state.todos)
    sessions.answering(session, answering)
    if talked:
        # The app opens a chat in the folder it was held in, and so does /resume.
        session["workspace"] = str(agent.state.workspace)
    sessions.save(session, touch=talked)
    if session["messages"] is not messages:
        agent.load_messages(session["messages"])  # the app had added to this chat


def _open_stored(session: dict, agent: Agent) -> None:
    """Go on with a stored chat, also one whose reply ended with the program that wrote it."""
    agent.load_messages(session.get("messages") or [])
    if sessions.was_cut_off(session):
        agent.engine.settle_cut_off()
        session["messages"] = agent.messages[1:]
    agent.state.update(todos=sessions.checklist_of(session))


def _catch_up(session: dict, agent: Agent) -> bool:
    """Take in what was said in this chat in the app since the last turn here, if there is any.

    Both can have one chat open. Without this the model answered an older conversation, as if
    the messages written in the app had never been."""
    newer = None if agent.state.dry_run else sessions.newer(session)
    if newer is None:
        return False
    session.clear()
    session.update(newer)
    _open_stored(session, agent)
    ui.meta("this chat was continued in the app; what was said there is included")
    return True


def _print_sessions(active_id: str | None = None) -> list[dict]:
    listed = sessions.list_all()
    if not listed:
        ui.info("(no saved conversations)")
        return []
    print()
    ui.heading("Conversations")
    print()
    for i, s in enumerate(listed, 1):
        active = s["id"] == active_id
        marker = ui.color("●", ui.GLOW) if active else ui.color("·", ui.SOFT)
        prefix = f"  {i:>2} {marker} "
        title = ui.single_line(s.get("title") or "untitled")
        print(prefix + ui.color(ui.truncate(title, max(1, ui.width() - 7)), ui.SURFACE))
        turns = int(s.get("turns") or 0)
        metadata = ui.sanitize(
            f"{s.get('id', '')} · {sessions.fmt_time(s.get('updated_at') or 0)} · "
            f"{turns} {'turn' if turns == 1 else 'turns'} · "
            f"{terminal_models.display_name(str(s.get('model') or '?'))}"
        )
        for line in textwrap.wrap(
            metadata,
            width=max(1, ui.width() - 7),
            break_long_words=True,
            break_on_hyphens=False,
        ) or [""]:
            print("       " + ui.color(line, ui.MUTED))
    return listed


def _resolve_session_arg(arg: str, listed: list[dict]) -> dict | None:
    if not arg:
        return None
    exact = [s for s in listed if s.get("id") == arg]
    if exact:
        return exact[0]
    if arg.isdigit():
        idx = int(arg) - 1
        if 0 <= idx < len(listed):
            return listed[idx]
        return None
    matches = [s for s in listed if str(s.get("id", "")).startswith(arg)]
    return matches[0] if len(matches) == 1 else None


def _session_miss(arg: str, listed: list[dict]) -> str:
    matches = [s for s in listed if str(s.get("id", "")).startswith(arg)] if arg else []
    if len(matches) > 1:
        ids = ", ".join(str(s.get("id", "")) for s in matches[:5])
        return f"'{arg}' matches {len(matches)} sessions ({ids}) — use more of the id"
    return f"no session matching '{arg}'"


def _typed(message: dict) -> str:
    """What the user wrote, without the text of the files, pages or command that went with it."""
    shown = message.get("_display_content")
    return (shown if isinstance(shown, str) else str(message.get("content") or "")).strip()


def _change_rules(agent: Agent, cfg: dict, action: str, rule: str) -> bool:
    """/rules: what runs, or never runs, without asking. True when the saved rules have changed."""
    from .permissions import _split_rule, rule_title
    from .tools import TOOL_GROUPS

    example = "/rules allow run_bash(git status *)"
    entries = [e for allowed in (True, False) for e in _sorted_rules(agent, allowed)]
    if not action:
        if not entries:
            ui.info("no rules yet: what changes something is asked about each time")
            ui.meta(f"add one with {example}")
            return False
        for number, entry in enumerate(entries, 1):
            if number == 1 or entries[number - 2]["allowed"] != entry["allowed"]:
                print()
                ui.heading("Runs without asking" if entry["allowed"] else "Never runs")
            ui.list_item(
                entry["text"], detail=f"{entry['key']} · {entry['kept']}", marker=str(number)
            )
        print()
        ui.meta(f"/rules remove <number> takes one back · {example} adds one")
        return False

    saved = cfg.get("permissions")
    if not isinstance(saved, dict):
        saved = cfg["permissions"] = {}
    if action in ("allow", "deny") and rule:
        tool = _split_rule(rule)[0]
        if tool not in {name for names in TOOL_GROUPS.values() for name in names}:
            # "/rules allow git status" was saved, and did nothing.
            ui.warn(f"there is no tool called {tool!r}, so this would never apply")
            ui.meta(f"a rule is a tool, or tool(what it may do), like {example}")
            return False
        bucket = saved.setdefault(action, [])
        if rule not in bucket:
            bucket.append(rule)
        _use_rules(agent, cfg)
        text = "any command" if rule == "run_bash" else rule_title(rule)
        ui.info(
            f"{text}: {'runs without asking' if action == 'allow' else 'never runs'} from now on"
        )
        return True
    if action in ("remove", "rm", "delete") and rule:
        number = int(rule) if rule.isdigit() else 0
        if 0 < number <= len(entries):
            rule = entries[number - 1]["key"]
        named = [e for e in entries if e["key"] == rule]
        if not named:
            ui.warn(f"no such rule: {rule} · /rules lists them")
            return False
        entry = named[0]
        if entry["kept"].startswith("from"):
            ui.warn("this project brings that rule; it is in its .cagentic folder")
            return False
        agent.state.update(
            permissions={k: v for k, v in agent.state.permissions.items() if k != rule}
        )
        ui.info(f"{entry['text']}: asked about again from now on")
        was = any(rule in (saved.get(key) or []) for key in ("allow", "deny"))
        for rules in (saved, agent.rules_for_this_run):
            for key in ("allow", "deny"):
                rules[key] = [kept for kept in rules.get(key) or [] if kept != rule]
        _use_rules(agent, cfg)
        return was
    ui.warn("usage: /rules [allow <rule> | deny <rule> | remove <number>]")
    return False


def _sorted_rules(agent: Agent, allowed: bool) -> list[dict]:
    """The answers given at a prompt, the saved rules, and those that the project brings."""
    from .permissions import effective_rules, rule_title, standing_answers

    given = [e for e in standing_answers(agent.state) if e["allowed"] == allowed]
    now = agent.rules_for_this_run.get("allow" if allowed else "deny") or []
    out = [
        {**e, "kept": "saved" if e["saved"] and e["key"] not in now else "until you quit"}
        for e in given
    ]
    known = {e["key"] for e in out}
    for key in effective_rules(agent.state)["allow" if allowed else "deny"]:
        if key not in known:
            known.add(key)
            text = rule_title(key)
            out.append({"key": key, "allowed": allowed, "text": text, "kept": "from this project"})
    return out


def _in_workspace(agent: Agent, path: str) -> str:
    """The path of a file as a person says it: from the folder they work in, or from home."""
    try:
        return str(Path(path).relative_to(agent.state.workspace))
    except ValueError:
        return ui._short_path(path)


def _replay_conversation(messages: list[dict], max_turns: int = 12) -> None:
    """Show a saved chat the way it looked while it was held."""
    from .agent import _RenderState, render_event, show_ended
    from .engine import Message, _extract_plan, _summarize_args, _tidy_calls
    from .services.compact import is_turn_start
    from .steps import told
    from .tool_labels import label_pair, permission_label

    convo = [m for m in messages if m.get("role") != "system"]
    if not convo:
        ui.info("(empty conversation)")
        return
    user_idxs = [i for i, m in enumerate(convo) if is_turn_start(m)]
    start = 0
    if len(user_idxs) > max_turns:
        start = user_idxs[-max_turns]
        ui.info(f"… {user_idxs.index(user_idxs[-max_turns])} earlier turn(s) hidden")
    ui.hr()
    shown = _RenderState()
    calls: list[dict] = []  # what has no result yet, oldest first
    for m in convo[start:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role == "user" and is_turn_start(m):
            shown, calls = _RenderState(), []
            _show_question(_typed(m))
        elif role == "user" and m.get("_job"):
            show_ended(m, shown)
        elif role == "assistant":
            steps, content = _extract_plan(content)
            if steps:
                shown.run = None
                ui.plan(steps)
            if content:
                shown.run = None
                ui.assistant(content)
            for tc in _tidy_calls(m).get("tool_calls") or []:
                name, args = tc["function"]["name"] or "?", tc["function"]["arguments"]
                label, plural = label_pair(name)
                call = {
                    "id": str(tc.get("id") or f"{name} {len(calls)}"),
                    "name": name,
                    "args": args,
                    "summary": _summarize_args(name, args),
                    "label": label,
                    "label_plural": plural,
                    "ask": permission_label(name),
                }
                calls.append(call)
                render_event(Message("tool_call", call), shown)
            ending = m.get("ending")
            if isinstance(ending, dict) and ending.get("text"):
                ui.warn(str(ending["text"]))
        elif role == "tool" and calls:
            answered = next((c for c in calls if c["id"] == m.get("tool_call_id")), calls[0])
            calls.remove(answered)
            result = {
                **answered,
                "result": content,
                "first_line": content.split("\n", 1)[0],
                "ok": not content.startswith("ERROR"),
                **told(answered["name"], answered["args"], content, answered["summary"]),
            }
            render_event(Message("tool_result", result), shown)
    last = convo[-1]
    if last.get("role") == "tool" or is_turn_start(last):
        # The window was closed, or the program killed, while it was answered.
        ui.warn("This was not answered to the end. /retry asks it again.")
    ui.hr()


def _show_question(text: str, most: int = 12) -> None:
    """What the person wrote, line by line; a long paste is cut, as it is only a reminder."""
    print()
    lines = ui._wrap_visible(ui.sanitize(text), max(1, ui.width() - 4)) or [""]
    left_out = len(lines) - most if len(lines) > most + 1 else 0
    for index, line in enumerate(lines[: len(lines) - left_out]):
        print((ui.color("  › ", ui.GLOW) if index == 0 else "    ") + ui.color(line, ui.SURFACE))
    if left_out:
        ui.meta(f"  … {left_out} more lines")


def _settle_in(agent: Agent, greet: bool = True) -> None:
    """First thing Cagentic says — a short, warm orientation rather than a
    log dump. Mentions overdue reminders and how much it remembers, so the
    user knows it's picked up where they left off. In a chat that goes on, only
    what can't wait."""
    from .tools import active_groups

    name, groups = agent.state.user_name, active_groups(agent.state.tool_groups)
    try:
        rems = _reminders.list_all()
        notes_n = len(_notes.list_all())
        known_n = len(_memory.list_memories(agent.state.workspace))
    except Exception:
        rems, notes_n, known_n = [], 0, 0
    import time as _t

    # Not one that comes back every day: nobody ticks off each time it rang.
    overdue = [r for r in rems if r.due_at and r.due_at < _t.time() and not r.repeat]

    if trouble := storage.problem():  # damaged and repaired, or nothing can be saved
        ui.warn(trouble)

    bits = []
    if rems:
        bits.append(f"{len(rems)} reminder{'s' if len(rems) != 1 else ''} on your list")
    if notes_n:
        bits.append(f"{notes_n} note{'s' if notes_n != 1 else ''}")
    if not greet:
        pass
    elif bits:
        ui.info("I've got " + " and ".join(bits) + ".")
        # The tools for them can be switched off, and those for notes are at first. Someone who
        # has some saved came here for them, so say plainly that the model can't reach them yet:
        # otherwise this line reads as a promise the next turn quietly fails to keep.
        saved = {"reminders"} if rems else set()
        saved |= {"notes"} if notes_n else set()
        missing = sorted(saved - groups)
        if missing:
            ui.meta(f"ask me to use them with /groups enable {' '.join(missing)}")
    else:
        opener = f"I'm here, {name}." if name else "I'm here."
        offer = " — or ask me to remember something" if "memory" in groups and not known_n else ""
        ui.info(f"{opener} Tell me what you need{offer}.")
    if greet and known_n and "memory" in groups:
        ui.meta(f"I know {known_n} thing{'s' if known_n != 1 else ''} about you  (/memory)")

    if overdue:
        print()
        ui.warn(
            f"a heads-up — {len(overdue)} reminder"
            f"{'s are' if len(overdue) != 1 else ' is'} overdue:"
        )
        for r in overdue[:5]:
            ui.list_item(r.short().strip(), marker="!")
        if len(overdue) > 5:
            ui.meta(f"{len(overdue) - 5} more · use /remind to see all")


# For the model that wants something to go on in the background where nobody will be left to hear
# of it: `cagentic -p`, or a file as the input. It said it would, and the program ended.
_ENDS_WITH_ITS_ANSWER = (
    "nothing can go on in the background here, because Cagentic ends as soon as it has answered. Do "
    "it now instead: agent_call and run_bash wait until it is done."
)

# How long a first Ctrl-C stays "armed" at the prompt. Long enough to be a
# deliberate second press, short enough that an accidental one earlier in the
# session cannot quit you much later.
_QUIT_CONFIRM_SECONDS = 2.0


def repl(
    agent: Agent,
    cfg: dict,
    resumed: dict | None = None,
) -> int:
    # The models in the order `/models` last showed them, which is what a number refers to.
    shown_models: list[str] | None = None

    def _refresh_live_prompts() -> None:
        agent.engine.refresh_system_prompt()

    def _apply_live_setting(key: str, value) -> bool:
        applied = command_utils.apply_runtime_setting(agent.state, agent.engine, key, value)
        if key == "ollama.keep_alive":
            terminal_models.engines(cfg).memory.keep_as_set()
        return applied

    def _activate_live_model(model_spec: str) -> None:
        _activate_model(agent, cfg, model_spec)

    def _active_spec() -> str:
        return agent.state.active_model_spec or agent.model

    def _active_name() -> str:
        return terminal_models.display_name(_active_spec())

    def _has_tools() -> bool:
        """Not `agent.tools_enabled`: without that the model has them too, described in words."""
        from .tools import active_groups

        return bool(active_groups(agent.state.tool_groups))

    def _use_new_access(provider: str) -> None:
        """Give the model in use the key and address that were just saved, and ask what they are
        good for: "saved" was also said of a key that every message then failed with."""
        if _client_provider(agent.client) == provider:
            with contextlib.suppress(RuntimeError):  # no key for this address
                _activate_live_model(_active_spec())
        name = providers.service_name(cfg, provider)
        try:
            with terminal_models.busy(f"asking {name}"):
                known = providers.check_cloud(cfg, provider)
        except RuntimeError as exc:
            ui.warn(providers.cloud_status(cfg, provider).problem or str(exc))
            return
        if known.address:  # "/v1" was left out
            config.set_value(cfg, "providers.openai.base_url", known.address)
            _persist_config("providers.openai.base_url")
        if known.problem:
            ui.warn(known.problem)
        if known.models:
            count = f"{len(known.models)} model{'s' if len(known.models) != 1 else ''}"
            ui.info(f"{name} is connected, with {count}.")
            ui.meta("/models lists them")

    def _pick_model(typed: str) -> model_choice.Model | None:
        """The model `/model` asks for, its engine running. None after saying why there is none."""
        nonlocal shown_models
        try:
            return model_choice.resolve(typed, cfg, shown=shown_models)
        except model_choice.Unusable as exc:
            ui.warn(str(exc))
            if exc.choices:
                shown_models = model_choice.show(exc.choices, _active_spec(), cfg)
                print()
                ui.meta("pick one with /model <number>, or add another word")
            elif exc.missing:
                return _download_for(exc.missing)
            elif exc.in_chat:
                ui.meta(exc.in_chat)
        except KeyboardInterrupt:
            print()
        return None

    def _choose_model() -> model_choice.Model | None:
        """`/model` alone: the list and the question of a first start, where Enter keeps the model
        in use. It said the name of that one and sent people to `/models`, then back again."""
        nonlocal shown_models
        numbers: list[str] = []  # for a "/load 3" below the list, whatever came of the question
        try:
            return model_choice.choose(cfg, current=_active_spec(), numbers=numbers)
        except model_choice.Unusable as exc:
            ui.warn(str(exc))
            if exc.in_chat:
                ui.meta(exc.in_chat)
        except (EOFError, KeyboardInterrupt):
            print()
        finally:
            shown_models = numbers or shown_models
        return None

    def _download_for(name: str) -> model_choice.Model | None:
        try:
            fetched = model_choice.fetch(name, cfg)
            if fetched:
                return model_choice.resolve(fetched, cfg)
        except model_choice.Unusable as exc:
            ui.warn(str(exc))
        except (EOFError, KeyboardInterrupt):
            print()
        return None

    def _say_what_is_there() -> None:
        """Whether Ollama answers at its new address, and has the model that is in use."""
        models, trouble = model_choice.local(cfg)
        spec = _active_spec()
        if trouble:
            ui.warn(str(trouble))
            if trouble.in_chat:
                ui.meta(trouble.in_chat)
        elif _parse_model_provider(spec)[0] == "ollama" and not any(
            model_choice.same(m.spec, spec) for m in models
        ):
            ui.warn(f"{_active_name()}, the current model, isn't there.")
            ui.meta("/models shows what is")

    def _persist_config(*keys: str) -> bool:
        if agent.state.dry_run:
            ui.warn("dry run: configuration was not saved")
            return False
        try:
            _save_settings(cfg, *keys)
            return True
        except (OSError, TypeError, ValueError) as exc:
            ui.error(f"could not save config: {exc}; any live change lasts only until exit")
            return False

    def _persist_session() -> bool:
        if agent.state.dry_run:
            return True
        try:
            _autosave(session, agent)
            return True
        except Exception as exc:
            logger.warning("slash command could not save session", exc_info=True)
            ui.error(
                f"could not finish saving conversation: {exc}; "
                "the session file and index may differ, so reload before retrying"
            )
            return False

    def _keep_todos(todos: list[dict]) -> None:
        agent.state.update(todos=todos)
        if len(agent.messages) > 1:  # a chat in which nothing was said isn't stored
            _persist_session()

    ui.banner(
        _active_name(),
        str(agent.state.workspace),
        tools_enabled=_has_tools(),
        user_name=agent.state.user_name,
        version=__version__,
        plan_mode=agent.state.plan_mode,
        yolo=agent.state.yolo,
        dry_run=agent.state.dry_run,
    )

    # A resumed conversation keeps its own record, so autosave appends to it
    # rather than forking a second session with the same content.
    session = resumed or sessions.make(agent.state.active_model_spec or agent.model)

    turn_of: dict[str, int] = {}  # for /rewind, see _edits_by_turn

    def _on_turn(a):
        asked = _user_message_indices(a.messages)
        if asked and a.state.turn_index not in turn_of.values():
            turn_of[str(a.messages[asked[-1]].get("_id") or "")] = a.state.turn_index
        if replaced and a.engine.settle_edit(*replaced) is None:
            before, at = replaced
            if any(m.get("role") == "assistant" and m.get("content") for m in before[at:]):
                ui.meta("there is no new reply, so the earlier one stays")
        terminal_models.engines(cfg).reply_over()
        if a.state.dry_run:
            return
        try:
            _autosave(session, a)
        except Exception as exc:  # a full disk: nobody heard of it until the chat was gone
            logger.warning("could not save the chat after a turn", exc_info=True)
            ui.warn(f"this chat can't be saved right now, so closing this window loses it: {exc}")

    def _on_step(a):
        """Store the chat while it is being answered, as the app does. Windows ends a program at once
        when its window is closed, and with it went the question and all the work so far."""
        try:
            if not a.state.dry_run and sessions.newer(session) is None:
                _autosave(session, a, answering=True, replaced=replaced)
        except Exception:  # told at the end of the turn, if it still can't be done by then
            logger.warning("could not save the chat during a turn", exc_info=True)

    agent.on_step = _on_step
    agent.on_turn_complete = _on_turn
    agent.engine.session_id = session["id"]
    beside = Beside(agent, session, _persist_session, terminal_models.engines(cfg))
    agent.engine.get_ready = lambda: terminal_models.engines(cfg).get_ready(agent.engine)
    agent.engine.executor.picture_room = terminal_models.engines(cfg).picture_room

    if resumed:
        ui.info(f"resumed {resumed['id']} — {resumed.get('title', '')}")
        _replay_conversation(resumed.get("messages") or [])
    if not agent.state.dry_run:
        _settle_in(agent, **({"greet": False} if resumed else {}))

    prompt = Prompt(persist_history=False) if agent.state.dry_run else Prompt()
    set_workspace_provider = getattr(prompt, "set_workspace_provider", None)
    if callable(set_workspace_provider):
        set_workspace_provider(lambda: agent.state.workspace)
    set_context_provider = getattr(prompt, "set_context_provider", None)
    if callable(set_context_provider):
        set_context_provider(
            lambda: {
                "model": _active_name(),
                "workspace": agent.state.workspace,
                "mode": (
                    "dry run" if agent.state.dry_run else "plan" if agent.state.plan_mode else "act"
                ),
                "approval": (
                    "auto approve"
                    if agent.state.yolo
                    else "accept edits"
                    if agent.state.approval_mode == "accept_edits"
                    else "ask changes"
                ),
                "tools": "tools on" if _has_tools() else "tools off",
                "beside": beside.footer(),
                # Cached for a few seconds inside branch_label — the toolbar
                # repaints per keystroke and must not shell out to git that often.
                "branch": _branch_label(agent.state.workspace),
            }
        )
    if prompt.status_note:
        ui.warn(prompt.status_note)
    if getattr(prompt, "_piped", False):
        agent.engine.background.closed_to_new = _ENDS_WITH_ITS_ANSWER
    if not agent.engine.stream:
        ui.warn("streaming is OFF — use /stream on to see tokens live.")
    if agent.state.dry_run:
        ui.warn("dry run is ON — mutating tools and persistent slash commands are blocked")

    last_user_input = ""
    asked_before = 0  # how many questions stand before that one in the chat
    # For a turn of /retry: the chat before it, and where in it the question was.
    replaced: tuple[list[dict], int] | None = None
    # The chats, from /sessions, /resume or /search. Counted in a new list, "/delete 2" took
    # whatever had become the second since, because the app or a save had changed the order.
    shown_chats: list[dict] | None = None

    def _may_leave() -> bool:
        """Quitting ends what goes on in the background. Whoever has it running may not know."""
        ends = background.ends_with_us()
        return not ends or _agreed(f"{ends} Quit anyway?")

    def _saved_chat(arg: str) -> dict | None:
        """The saved chat that *arg* names, by number or id. Says so when there is none."""
        listed = sessions.list_all()
        if arg.isdigit() and shown_chats and not any(s.get("id") == arg for s in listed):
            listed = shown_chats
        found = _resolve_session_arg(arg, listed)
        if found is None:
            ui.warn(_session_miss(arg, listed))
        return found

    # Type-ahead: lets the user compose while the model streams. Constructed
    # once and reused; a no-op when the terminal can't support it.
    from .project_scope import command_in, render_command
    from .typeahead import TypeAhead

    typeahead = TypeAhead()
    shared_settings = _SharedSettings()
    queued: str | None = None
    # A line the user was mid-typing when a turn ended. Held across any
    # type-ahead-queued turns that run first, and cleared once a prompt has
    # actually pre-filled with it.
    carried: str = ""
    # When the last unconfirmed Ctrl-C arrived at the prompt, so a second press
    # within the window exits and a stray one does not.
    interrupted_at: float = 0.0
    # Not a time to compare with: a clock that ticks every 16 ms, as on Windows, lost what was
    # kept right after a look.
    told = set(_learn.noticed())
    while True:
        replaced = None
        if queued is not None:
            # Submitted mid-turn via type-ahead — run it straight away rather
            # than throwing away what the user already typed and re-prompting.
            line, queued = queued.strip(), None
            if not line:
                continue
            ui.prepare_for_input()
            _show_question(line)
            remember = getattr(prompt, "remember", None)
            if callable(remember):
                remember(line)
        else:
            ui.prepare_for_input()
            if waiting := typeahead.waiting():
                rest = "message waits" if waiting == 1 else "messages wait"
                ui.meta(f"{waiting} more {rest}, and will be sent after your next one")
            beside.take_in()  # what has ended during the last step of a reply
            if news := [kept for kept in _learn.noticed() if kept not in told]:
                # Kept while nobody was here, so nobody saw it happen. The app says it too.
                told.update(news)
                what = f"{len(news)} things" if len(news) > 1 else news[0][1]
                ui.meta(f"noticed in your chats: {what}  (/memory, /skills)")
            print()
            try:
                line = prompt.ask(ui.prompt_prefix(), default=carried).strip()
                interrupted_at = 0.0
            except Closed:
                print()
                return 0
            except EOFError:
                # Ctrl-D is "end of input" and means it. Only Ctrl-C, which is
                # far easier to hit by accident, has to be confirmed.
                print()
                if _may_leave():
                    return 0
                continue
            except KeyboardInterrupt:
                print()
                now = time.monotonic()
                if now - interrupted_at <= _QUIT_CONFIRM_SECONDS:
                    return 0
                interrupted_at = now
                if ends := background.ends_with_us():
                    ui.warn(ends)
                ui.meta("press Ctrl-C again to exit, or /quit")
                carried = ""
                continue
            finally:
                # Consumed either way: on Ctrl-C the user is discarding it, and
                # re-offering it at the next prompt would be a resurrection.
                carried = ""
            if not line:
                continue

        if line.lower() in LEAVE_WORDS:
            if _may_leave():
                return 0
            continue
        shared_settings.take(agent, cfg)

        # A project command (.cagentic/commands/*.md) runs as an ordinary turn, and the engine
        # fills it in. Looked up every time, so that a file counts as soon as it is there; the
        # built-ins come first, so that a project can't shadow /quit or /yolo.
        project_command = None
        if line.startswith("/") and line.split()[0][1:].lower() not in _BUILTIN_COMMAND_NAMES:
            project_command = command_in(agent.state.workspace, line)
        if project_command is not None:
            name, template, arguments = project_command
            if not render_command(template, arguments):
                ui.warn(f"/{name} is empty — nothing to run")
                continue
            ui.meta(f"running project command /{name}")
        elif line.startswith("/"):
            parts = line.split(maxsplit=2)
            if parts[0].lower() == "/set" and parts[1:2] in (["model"], ["host"]) and parts[2:]:
                # /model and /host look before they save. This saved a model that isn't here, or
                # half an address, and the next start was the first to say so.
                parts = f"/{parts[1]} {parts[2]}".split(maxsplit=2)
            cmd = parts[0][1:].lower()
            arg1 = parts[1] if len(parts) > 1 else ""
            arg2 = parts[2] if len(parts) > 2 else ""
            full_arg = command_utils.full_argument(arg1, arg2)

            if cmd == "learn":
                # "Did you mean /clear?" is what it said, and that empties the chat.
                cmd, arg1, arg2 = "memory", "learn", full_arg
                full_arg = f"learn {full_arg}".strip()

            no_argument_commands = {
                "browser",
                "bye",
                "clear",
                "compact",
                "config",
                "context",
                "cost",
                "diag",
                "exit",
                "help",
                "hooks",
                "models",
                "notes",
                "q",
                "quit",
                "retry",
                "sessions",
                "tools",
                "undo",
                "whoami",
            }
            if cmd in no_argument_commands and full_arg:
                ui.warn(f"usage: /{cmd}")
                continue
            single_argument_usage = {
                "delete": "/delete <id|number>",
                "diff": "/diff [N]",
                "effort": "/effort [low|medium|high]",
                "host": "/host [address]",
                "logout": f"/logout {'|'.join(_SERVICES)}",
                "plan": "/plan [on|off]",
                "resume": "/resume [id|number]",
                "stream": "/stream [on|off]",
                "yolo": "/yolo [on|off]",
            }
            if cmd in single_argument_usage and arg2:
                ui.warn(f"usage: {single_argument_usage[cmd]}")
                continue

            dry_run_mutation = (
                cmd
                in {
                    "browser",
                    "clear",
                    "compact",
                    "delete",
                    "load",
                    "login",
                    "logout",
                    "new",
                    "pull",
                    "rename",
                    "save",
                    "set",
                    "undo",
                    "unload",
                    "yolo",
                }
                or (cmd == "groups" and bool(arg1))
                or (
                    cmd in {"remind", "reminders"}
                    and arg1.lower() in {"add", "done", "delete", "clear"}
                )
                or (cmd in {"effort", "host", "model", "name", "stream"} and bool(full_arg))
                or (cmd == "memory" and arg1.lower() not in {"", "all"} and full_arg != "learn")
            )
            if agent.state.dry_run and dry_run_mutation:
                ui.warn(f"dry run: would execute {line!r} · no changes made")
                continue

            if cmd in ("quit", "exit", "bye", "q"):
                if _may_leave():
                    return 0
                continue
            if cmd == "init":
                from .project_scope import PROJECT_DIR, instruction_files
                from .tools import apply_change

                workspace = agent.state.workspace
                there = instruction_files(workspace, workspace)
                if there and arg1.lower() != "force":
                    ui.warn(f"{there[0]} already exists, and every chat in this folder gets it")
                    ui.meta("edit it directly, or let /init force write a new AGENTS.md")
                    continue
                if agent.state.dry_run:
                    ui.warn("dry run is ON — /init would write but is blocked")
                    continue
                target = workspace / "AGENTS.md"
                before = target.read_bytes() if target.is_file() else b""
                facts = _project_facts(workspace)
                ui.info("asking the model to describe this project…")
                # The model writes it, because a template full of blanks is
                # worse than nothing — but ground it in what's actually on disk
                # so it describes this repo rather than a generic one.
                draft = agent.turn(
                    "Write the contents of an AGENTS.md for this project. It is loaded "
                    "into your context at the start of every future session, so include "
                    "only what a competent newcomer could not work out quickly: how to "
                    "run and test it, the conventions that aren't obvious from the code, "
                    "and any traps. Be concise and concrete — no filler, no restating "
                    "the directory listing. Reply with the file contents only, no "
                    "commentary and no code fence.\n\n"
                    f"What's on disk:\n{facts}",
                    typeahead=typeahead,
                )
                queued = agent.pending_input
                carried = agent.pending_partial or carried
                body = _document_in(draft or "")
                # Many models use their tool for it, whatever they are asked for. Their closing
                # sentence ("I have written AGENTS.md.") then took the place of the file.
                if target.is_file() and target.read_bytes() != before:
                    ui.info(f"the model wrote {target} itself")
                elif agent.last_turn_failed or len(body.splitlines()) < 3:
                    ui.error("the reply holds no AGENTS.md, so nothing was written")
                    continue
                else:
                    file = {"path": target.name, "content": body + "\n"}
                    done = apply_change("write_file", file, agent.ctx)
                    if done.startswith("ERROR"):
                        ui.error(done.removeprefix("ERROR: "))
                        continue
                    ui.info(f"wrote {target} ({len(body)} chars)")
                ui.meta("every chat in this folder gets it from now on  (/undo takes it back)")
                ui.meta(f"project settings/commands/skills live in {workspace / PROJECT_DIR}/")
                continue
            if cmd == "help":
                print_help(agent.state.workspace)
                continue
            if cmd == "tools":
                print_tools(agent)
                continue
            if cmd == "groups":
                from .tools import DEFAULT_GROUPS, TOOL_GROUPS

                active = (
                    agent.state.tool_groups
                    if agent.state.tool_groups is not None
                    else DEFAULT_GROUPS
                )
                if not arg1:
                    print()
                    ui.heading("Tool groups")
                    print()
                    for g, names in TOOL_GROUPS.items():
                        ui.list_item(
                            g,
                            detail=f"{len(names)} tools · {'enabled' if g in active else 'disabled'}",
                            marker="✓" if g in active else "·",
                            active=g in active,
                        )
                    continue
                action = arg1.lower()
                group = arg2.lower()
                if action in ("enable", "disable") and group:
                    if group not in TOOL_GROUPS:
                        ui.warn(f"unknown group '{arg2}' — see /groups")
                        continue
                    groups = set(active)
                    if action == "enable":
                        groups.add(group)
                    else:
                        groups.discard(group)
                    agent.state.update(tool_groups=groups)
                    _refresh_live_prompts()
                    config.set_value(cfg, "tool_groups", sorted(groups))
                    if not _persist_config("tool_groups"):
                        continue
                    verb = "enabled" if action == "enable" else "disabled"
                    ui.info(f"{verb} '{group}' — {len(groups)} group(s) active")
                else:
                    ui.warn("usage: /groups  |  /groups enable <name>  |  /groups disable <name>")
                continue
            if cmd == "cd":
                if not full_arg:
                    ui.info(f"workspace: {agent.state.workspace}")
                    continue
                raw = os.path.expanduser(os.path.expandvars(full_arg))
                workspace_target = Path(raw)
                if not workspace_target.is_absolute():
                    workspace_target = agent.state.workspace / workspace_target
                workspace_target = workspace_target.resolve()
                if not workspace_target.is_dir():
                    ui.error(f"not a directory: {workspace_target}")
                    continue
                _change_folder(agent, cfg, workspace_target)
                continue

            # ---- notes ----
            if cmd == "notes":
                from .tools import active_groups

                items = _notes.list_all()
                if not items:
                    ui.info("no notes yet. Ask Cagentic to write something down for you.")
                else:
                    print()
                    ui.heading("Notes")
                    print()
                    for note in items[:40]:
                        ui.list_item(note.short())
                    if len(items) > 40:
                        ui.meta(f"{len(items) - 40} more notes")
                    ui.meta(f"/note <name> shows one  ·  they are files in {_notes.notes_dir()}")
                if "notes" not in active_groups(agent.state.tool_groups):
                    ui.meta("notes are switched off  (/groups enable notes)")
                continue
            if cmd == "memory":
                from .tools import active_groups

                mem_action, _, mem_rest = full_arg.partition(" ")
                mem_action = mem_action.lower()
                mem_rest = mem_rest.strip()
                if mem_action in {"forget", "delete", "rm"}:
                    if not mem_rest:
                        ui.warn("usage: /memory forget <id>  (ids are shown by /memory)")
                        continue
                    gone = _memory.forget(mem_rest)
                    if gone is None:
                        ui.warn(f"no memory has the id '{mem_rest}'  (/memory shows them)")
                    else:
                        ui.info(f"forgot: {gone.text}")
                        agent.engine.refresh_system_prompt()
                    continue
                if mem_action in {"edit", "update", "fix"}:
                    mem_id, _, mem_text = mem_rest.partition(" ")
                    if not mem_text.strip():
                        ui.warn("usage: /memory edit <id> <what it should say>")
                        continue
                    try:
                        fixed = _memory.update(mem_id, mem_text, source="told")
                    except _memory.MemoryRefused as exc:
                        ui.warn(str(exc))
                        continue
                    ui.info(f"now: {fixed.text}")
                    agent.engine.refresh_system_prompt()
                    continue
                if mem_action == "undo":
                    try:
                        taken_back = _learn.undo_last(agent.messages)
                    except ValueError as exc:  # MemoryRefused, SkillRefused
                        ui.warn(str(exc))
                        continue
                    if not taken_back:
                        ui.warn("this chat has changed no memory or skill that can be taken back")
                        continue
                    ui.info(taken_back)
                    agent.engine.refresh_system_prompt()
                    continue
                if mem_action == "clear":
                    total = len(_memory.list_memories(everything=True))
                    if mem_rest != "--yes":
                        # Every memory, every folder, with no undo: say how many first.
                        ui.warn(f"this forgets all {total} memories. Type /memory clear --yes")
                        continue
                    ui.info(f"forgot {_memory.forget_all()} memories")
                    agent.engine.refresh_system_prompt()
                    continue
                if mem_action == "learn":
                    if mem_rest.lower() not in {"on", "off"}:
                        state_word = "on" if _learn.enabled(cfg) else "off"
                        ui.info(f"learning from chats is {state_word}  (/memory learn on|off)")
                        continue
                    config.set_value(cfg, "memory.learn", mem_rest.lower() == "on")
                    if not _learn.enabled(cfg):
                        _learn.passes.drop()
                    if not _persist_config("memory.learn"):
                        continue
                    ui.info(f"learning from chats {mem_rest.lower()}")
                    continue
                if mem_action not in {"", "all"}:
                    ui.warn(
                        "usage: /memory [all]  |  /memory edit <id> <text>  |  /memory forget <id>"
                        "  |  /memory undo  |  /memory learn on|off  |  /memory clear"
                    )
                    continue
                if "memory" not in active_groups(agent.state.tool_groups):
                    ui.warn("memory is switched off: nothing is saved, and no chat gets what is")
                    ui.meta("saved already  (/groups enable memory)")
                remembered = _memory.list_memories(
                    agent.state.workspace, everything=mem_action == "all"
                )
                if not remembered:
                    ui.info(
                        'nothing remembered yet. Tell me about yourself, or say "remember ...".'
                    )
                    continue
                print()
                ui.heading("What I remember")
                for mem_kind, mem_label in _memory.KIND_LABELS.items():
                    mem_group = [m for m in remembered if m.kind == mem_kind]
                    if not mem_group:
                        continue
                    ui.meta(mem_label)
                    for mem in mem_group:
                        where = "  (this folder)" if mem.scope else ""
                        noticed = "  · noticed" if mem.source == "noticed" else ""
                        ui.list_item(f"{mem.id}  {mem.text}{where}{noticed}")
                ui.meta("/memory edit <id> <text> corrects one, /memory forget <id> removes one")
                if not _learn.enabled(cfg):
                    ui.meta("learning from chats is off  (/memory learn on)")
                continue
            if cmd == "note":
                if not full_arg:
                    ui.warn("usage: /note <name>")
                    continue
                selected_note = _notes.get(full_arg)
                if not selected_note:
                    ui.warn(f"no note named '{full_arg}'")
                else:
                    print()
                    ui.panel(selected_note.body, title=selected_note.name, markdown=True)
                continue

            # ---- reminders ----
            if cmd in ("remind", "reminders"):
                reminder_action = arg1.lower()
                if reminder_action == "add":
                    if not arg2:
                        ui.warn("usage: /remind add <text>  (like: call mom tomorrow at 9)")
                        continue
                    # "@" still works, for a time that isn't at the end of the sentence.
                    text, _, said = arg2.rpartition(" @ ") if " @ " in arg2 else (arg2, "", "")
                    if not text.strip():
                        ui.warn("reminder text cannot be empty")
                        continue
                    try:
                        added_reminder = _reminders.add_said(text.strip(), said.strip())
                    except ValueError as e:
                        ui.warn(f"{e}. Nothing was saved.")
                        continue
                    ui.info(f"added: {added_reminder.short().strip()}")
                    if not added_reminder.due_at:
                        ui.meta("no time given, so it will not ring")
                    continue
                if reminder_action == "done":
                    if not arg2:
                        ui.warn("usage: /remind done <id>")
                        continue
                    updated_reminder = _reminders.done(arg2)
                    if updated_reminder:
                        ui.info(f"marked done: {updated_reminder.short().strip()}")
                    else:
                        ui.warn(_reminder_miss(arg2))
                    continue
                if reminder_action == "delete":
                    if not arg2:
                        ui.warn("usage: /remind delete <id>")
                        continue
                    if _reminders.delete(arg2):
                        ui.info("deleted")
                    else:
                        ui.warn(_reminder_miss(arg2))
                    continue
                if reminder_action == "clear":
                    # Don't actually delete — just mark all done. Safer.
                    count = 0
                    for pending_reminder in _reminders.list_all():
                        _reminders.update(pending_reminder.id, status="done")
                        count += 1
                    ui.info(f"marked {count} reminder(s) done")
                    continue
                if reminder_action not in ("", "all"):
                    ui.warn(
                        "usage: /remind [all]  |  /remind add <text>  |  "
                        "/remind done|delete <id>  |  /remind clear"
                    )
                    continue
                # bare /remind — list
                rems = _reminders.list_all(include_done=(reminder_action == "all"))
                if not rems:
                    ui.info("(no reminders)")
                else:
                    print()
                    ui.heading("Reminders")
                    print()
                    for listed_reminder in rems[:40]:
                        ui.list_item(
                            listed_reminder.short().strip(),
                            marker="✓" if listed_reminder.status == "done" else "•",
                            active=listed_reminder.status != "done",
                        )
                    if len(rems) > 40:
                        ui.meta(f"{len(rems) - 40} more reminders")
                continue

            # ---- mcp ----
            if cmd == "mcp":
                # Lazy-init the MCP manager on the state
                from .mcp_client import MCPManager

                if agent.state.mcp is None:
                    agent.state.update(mcp=MCPManager(cfg))
                mgr = cast(MCPManager, agent.state.mcp)
                if arg1 in ("connect", "disconnect"):
                    _connect_service(agent, cfg, mgr, arg1, arg2)
                    continue
                if not full_arg:
                    if not mgr.names() and not mcp_config.servers_in(cfg):
                        ui.info("no service is connected yet.")
                        if mgr.file_problem:
                            ui.warn(mgr.file_problem)
                        known = ", ".join(one.id for one in mcp_catalog.SERVICES)
                        ui.info(f"/mcp connect <name> connects one of these: {known}")
                        ui.meta(
                            "any other MCP server: paste the block from its own page in the desktop "
                            f"app (Settings > Connections), or put it into {config.config_path()}"
                        )
                    else:
                        print()
                        ui.heading("Connected services")
                        print()
                        for one in mgr.overview():
                            ui.list_item(
                                one["name"],
                                detail=one["said"],
                                marker={"ready": "✓", "failed": "×"}.get(one["state"], "•"),
                                active=one["state"] != "off",
                            )
                        if mgr.file_problem:
                            ui.warn(mgr.file_problem)
                        ui.meta("/mcp <name> lists its tools. /mcp connect <name> adds one")
                else:
                    slow = f"starting {full_arg}. The first time can take a few minutes"
                    try:
                        with ui.Spinner(f"asking {full_arg}", escalations=[(5, slow)]):
                            tools = mgr.list_tools(full_arg)
                    except KeyboardInterrupt:
                        print()
                        continue
                    except Exception as e:
                        ui.error(str(e))
                        continue
                    if not tools:
                        ui.info(f"{full_arg} has no tools")
                    else:
                        print()
                        ui.heading(full_arg)
                        print()
                        for t in tools[:40]:
                            n = t.get("name", "?")
                            d = " ".join(str(t.get("description") or "").split())[:140]
                            ui.list_item(n, detail=d)
                        if len(tools) > 40:
                            ui.meta(f"{len(tools) - 40} more tools")
                continue
            if cmd == "browser":
                from .browser import bridge_of
                from .tools import active_groups

                bridge = bridge_of(agent.state, cfg)
                if bridge.error:
                    ui.error(bridge.error)
                    continue
                bridge.connect()
                browser = bridge.how_to_connect()
                tools_on = "browser" in active_groups(agent.state.tool_groups)
                if browser["connected"]:
                    ui.info("Chrome is connected.")
                    if tools_on:
                        ui.meta('ask about the page you have open: "what does this page say?"')
                elif browser["folder"]:
                    print()
                    ui.heading("Connect Chrome")
                    print()
                    if browser["note"]:
                        ui.warn(browser["note"])
                    paste = "press Cmd+Shift+G and " if sys.platform == "darwin" else ""
                    ui.list_item("Open chrome://extensions in Chrome", marker="1")
                    ui.list_item("Switch on Developer mode, and leave it on", marker="2")
                    ui.list_item(
                        f"Press Load unpacked, {paste}paste this folder there, and choose it",
                        detail=browser["folder"],
                        marker="3",
                    )
                    ui.meta("it connects by itself. /browser tells whether it worked")
                else:
                    ui.warn(browser["note"])
                if not tools_on:
                    ui.warn("the browser tools are off. /groups enable browser switches them on")
                continue
            if cmd == "token":
                from .gateway import Gateway

                # The gateway is the desktop app: it runs in the tray and is
                # what a phone pairs with. The terminal never hosts one, so this
                # only walks the settings and asks the running app for a code.
                configured_port = _configured_port(cfg, "gateway", 8700)
                pinned = str(config.get_value(cfg, "gateway.token") or "")
                if arg1.lower() in ("off", "cancel", "stop"):
                    Gateway.open_pairing_on_running_gateway(
                        configured_port, pinned, path="/api/pair/cancel"
                    )
                    ui.info("pairing cancelled.")
                    continue

                # Pairing needs a gateway a phone can reach, and network access is
                # plain HTTP for now (checklist audit, gap 3), so this no longer
                # offers to switch it on. Someone who set gateway.lan by hand made
                # that choice knowingly; for them it works as before. Over Tailscale it is
                # encrypted, and that switch is in the app, under Settings > Devices.
                if not any(
                    command_utils.boolean_value(config.get_value(cfg, key), False)
                    for key in ("gateway.lan", "gateway.tailscale")
                ):
                    from .gateway import LAN_PAUSED

                    ui.info(LAN_PAUSED)
                    continue
                needs_restart = False
                if not pinned.strip():
                    # Without a pinned token the app mints a new one on every
                    # restart, and the terminal can't ask it for a code.
                    pinned = secrets.token_urlsafe(32)
                    config.set_value(cfg, "gateway.token", pinned)
                    needs_restart = True
                    try:
                        _save_settings(cfg, "gateway.token")
                    except (OSError, TypeError, ValueError) as exc:
                        ui.error(f"could not save the gateway settings: {exc}")
                        continue

                remote, failure = Gateway.open_pairing_on_running_gateway(configured_port, pinned)
                if remote is not None:
                    minutes = max(1, int(remote.get("expires_in", 120)) // 60)
                    ui.info(f"pairing code:  {remote.get('code', '')}")
                    ui.info(
                        f"good for {minutes} minute(s) · this computer is "
                        f'"{remote.get("name", "")}"'
                    )
                    if remote.get("tailscale"):
                        ui.info(f"On the phone: open {remote['address']} and enter the code.")
                        continue
                    ui.info(
                        "On the phone: add a Cagentic gateway and pick this computer "
                        "from the list, then enter the code."
                    )
                    if remote.get("address"):
                        ui.info(f"not listed? enter {remote['address']} by hand.")
                    continue
                if failure == "stale-token" or (needs_restart and failure != "unreachable"):
                    ui.warn("the desktop app is running with older gateway settings.")
                    ui.info("quit it from the tray, open it again, then run /token again.")
                    continue
                ui.warn("the Cagentic desktop app isn't running, and it is the gateway.")
                ui.info("open it (it can stay in the tray), then run /token again.")
                continue

            if cmd == "plan":
                plan_enabled = command_utils.switch_value(arg1, agent.state.plan_mode)
                if plan_enabled is None:
                    ui.warn("usage: /plan [on|off]")
                    continue
                agent.state.update(plan_mode=plan_enabled)
                _refresh_live_prompts()
                ui.info(f"plan mode: {'ON (read-only)' if agent.state.plan_mode else 'off'}")
                continue
            if cmd == "effort":
                from .engine import EFFORT_LEVELS

                if not arg1:
                    ui.info(
                        f"effort: {getattr(agent.state, 'effort', 'medium')}  "
                        f"(usage: /effort [{'|'.join(EFFORT_LEVELS)}])"
                    )
                    continue
                level = arg1.lower()
                if level not in EFFORT_LEVELS:
                    ui.warn(f"usage: /effort [{'|'.join(EFFORT_LEVELS)}]")
                    continue
                agent.state.update(effort=level)
                _refresh_live_prompts()
                cfg["effort"] = level
                if not _persist_config("effort"):
                    continue
                ui.info(f"effort: {level}")
                continue
            if cmd == "background":
                beside.command(arg1.lower(), arg2.strip().lower())
                continue
            if cmd == "todo":
                todos = list(agent.state.todos or [])
                todo_action = arg1.lower()
                if not todo_action:
                    if not todos:
                        ui.info("nothing on the checklist of this chat")
                    else:
                        print()
                        ui.heading("Checklist of this chat")
                        print()
                        for i, t in enumerate(todos, 1):
                            status = t.get("status", "pending")
                            mark = {"done": "✓", "pending": "•", "active": "→"}.get(status, "×")
                            ui.list_item(
                                f"{i}. {t.get('text', '')}",
                                detail=status,
                                marker=mark,
                                active=status != "done",
                            )
                    # "Put it on my to-do list", said to the assistant, goes there.
                    if theirs := len(_reminders.list_all()):
                        ui.meta(f"{theirs} open on your own list, which every chat has: /remind")
                    continue
                if todo_action == "add":
                    text = arg2.strip()
                    if not text:
                        ui.warn("usage: /todo add <text>")
                        continue
                    todos.append({"text": text, "status": "pending", "by": "user"})
                    _keep_todos(todos)
                    ui.info(f"added: {text}")
                    ui.meta("only in this chat; /remind add keeps it for all of them")
                    continue
                if todo_action == "done" and arg2.isdigit():
                    i = int(arg2) - 1
                    if 0 <= i < len(todos):
                        todos[i]["status"] = "done"
                        _keep_todos(todos)
                        ui.info(f"done: {todos[i]['text']}")
                    else:
                        ui.warn(f"no todo {arg2}; choose a number from /todo")
                    continue
                if todo_action == "clear":
                    _keep_todos([])
                    ui.info("cleared todos")
                    continue
                ui.warn("usage: /todo  |  /todo add <text>  |  /todo done <n>  |  /todo clear")
                continue
            if cmd in ("skill", "skills"):
                from .config import config_dir
                from .project_scope import describe_skills, project_dir

                skill_rows = describe_skills(agent.state.workspace)
                if not full_arg:
                    if not skill_rows:
                        ui.info("no skills installed.")
                        ui.meta(f"project: {project_dir(agent.state.workspace) / 'skills'}")
                        ui.meta(f"yours:   {config_dir() / 'skills'}")
                        continue
                    from .skills import learned_skills

                    learned = {s.name for s in learned_skills()}
                    ui.heading("Skills")
                    for skill_name, origin, summary in skill_rows:
                        if origin == "user" and skill_name in learned:
                            # Written by Cagentic itself, from a task it worked out.
                            origin = "learned"
                        ui.field(f"{skill_name} ({origin})", summary or "—")
                    continue
                from .tools import ToolContext, dispatch

                tool_ctx = ToolContext(
                    **agent.state.to_tool_ctx_kwargs(),
                    state=agent.state,
                    engine=agent.engine,
                )
                out = dispatch("skill", {"op": "use", "name": full_arg}, tool_ctx)
                if out.startswith("ERROR"):
                    ui.warn(out.removeprefix("ERROR: "))
                    continue
                # What the model reads before the next message, the way it reads a finished
                # background job.
                agent.engine.messages.append({"role": "user", "content": f"[skill] {out[4:]}"})
                ui.info(f"loaded '{full_arg}'. Now say what you want done with it.")
                continue
            if cmd == "hooks":
                from . import hooks as _hooks

                hook_rows = _hooks.describe(cfg)
                configured = sum(count for _event, count in hook_rows)
                ui.heading("Lifecycle hooks")
                for hook_event, count in hook_rows:
                    gate = " (can block)" if hook_event in _hooks.GATING_EVENTS else ""
                    detail = f"{count} handler{'s' if count != 1 else ''}{gate}"
                    ui.field(hook_event, detail if count else f"—{gate}")
                    for hook_line in _hooks.listed(cfg, hook_event):
                        ui.meta(f"  {hook_line}")
                for problem in _hooks.problems(cfg):
                    ui.warn(f"never runs: {problem}")
                if not configured:
                    print()
                    ui.meta('none configured. Add them under "hooks" in config.json:')
                    ui.code_block(
                        '"hooks": {"PreToolUse": [{"command": "./check.sh", "timeout": 10}]}'
                    )
                    ui.meta("exit 0 allow · 1 allow with a note · 2 block")
                continue
            if cmd == "diag":
                from .diagnostics import about
                from .tools import DEFAULT_GROUPS

                groups = (
                    agent.state.tool_groups
                    if agent.state.tool_groups is not None
                    else DEFAULT_GROUPS
                )

                def _row(label: str, value: str, warn: bool = False) -> None:
                    ui.field(label, value, warning=warn)

                print()
                ui.heading("Diagnostics")
                print()
                _row("version", about())
                _row("model", agent.model)
                _row("name", agent.state.user_name or "(not set — /name <your name>)")
                _row("workspace", str(agent.state.workspace))
                files = ", ".join(agent.engine.instruction_labels())
                _row("instructions", files or "no AGENTS.md or CLAUDE.md here")
                _row("home", str(Path.home()))
                _row("tools", "on" if agent.tools_enabled else "described to the model in words")
                _row("groups", ", ".join(sorted(groups)))
                _row("stream", "on" if agent.engine.stream else "off")
                if isinstance(agent.client, OllamaClient):
                    _row("host", agent.client.host)
                    _row("num_ctx", str(agent.client.num_ctx))
                    memory_error = ""
                    try:
                        status = agent.client.model_vram_status(agent.model)
                    except Exception as exc:
                        logger.warning("could not read model memory status", exc_info=True)
                        status = None
                        memory_error = type(exc).__name__
                    mac = _is_apple_silicon()
                    label = "memory" if mac else "vram"
                    if memory_error:
                        _row(label, f"unavailable ({memory_error})", warn=True)
                    elif status is None:
                        _row(label, "model not currently loaded")
                    elif status["fully_gpu"]:
                        place = "in Metal buffer (unified)" if mac else "fully on GPU ✓"
                        _row(label, f"{status['size_vram'] / (1024**3):.1f} GB · {place}")
                    else:
                        size_gb = status["size"] / (1024**3)
                        cpu_gb = status["cpu_bytes"] / (1024**3)
                        pct = status["cpu_percent"]
                        _row(
                            label,
                            f"{cpu_gb:.1f}/{size_gb:.1f} GB on CPU ({pct:.0f}% offloaded — slow)",
                            warn=True,
                        )
                else:
                    _row(
                        "provider", f"{_client_provider(agent.client)} (cloud — no local VRAM info)"
                    )
                mcp_servers = list(mcp_config.servers_in(cfg))
                _row("mcp", f"{len(mcp_servers)} configured ({', '.join(mcp_servers) or 'none'})")
                notes_n = len(_notes.list_all())
                rems_n = len(_reminders.list_all())
                known_n = len(_memory.list_memories(everything=True))
                _row("data", f"{known_n} memories · {notes_n} notes · {rems_n} active reminders")
                _row("github", "logged in" if agent.state.github_token else "no token")
                from . import sandbox as _sandbox

                if str(config.get_value(cfg, "shell.sandbox", "auto")).lower() == "off":
                    _row("shell", "UNCONFINED (shell.sandbox=off)")
                else:
                    _row(
                        "shell",
                        f"{_sandbox.describe(cfg)} · network "
                        f"{config.get_value(cfg, 'shell.network', 'deny')}",
                    )
                _row("input", prompt.backend)
                print()
                continue
            if cmd == "stream":
                stream_enabled = command_utils.switch_value(arg1, agent.engine.stream)
                if stream_enabled is None:
                    ui.warn("usage: /stream [on|off]")
                    continue
                _apply_live_setting("ollama.stream", stream_enabled)
                config.set_value(cfg, "ollama.stream", agent.engine.stream)
                if not _persist_config("ollama.stream"):
                    continue
                ui.info(f"streaming: {'on' if agent.engine.stream else 'off'} (saved)")
                continue
            if cmd == "model":
                if not full_arg and not ui.keyboard_attached():
                    # The next line of a script is its next command, not the answer.
                    ui.info(f"current model: {_active_name()}")
                    ui.meta("use /models, then /model <number|unique words>")
                    continue
                picked = _pick_model(full_arg) if full_arg else _choose_model()
                if picked is None:
                    continue
                if not full_arg and model_choice.same(picked.spec, _active_spec()):
                    ui.info(f"{picked.name} stays")
                    continue
                try:
                    _activate_live_model(picked.spec)
                except RuntimeError as exc:
                    ui.error(str(exc))
                    continue
                cfg["model"] = picked.spec
                if not _persist_config("model"):
                    continue
                agent.tools_enabled = bool(_tools_supported(cfg, _active_spec()))
                _refresh_live_prompts()
                ui.info(f"switched to {picked.name}, and saved")
                continue
            if cmd == "models":
                provider, _name = _parse_model_provider(_active_spec())
                try:
                    # Somebody who talks to one of Ollama's models needs it running anyway.
                    models, troubles = model_choice.everything(cfg, wake=provider == "ollama")
                except KeyboardInterrupt:
                    print()
                    continue
                print()
                ui.heading("Models")
                shown_models = model_choice.show(models, _active_spec(), cfg)
                print()
                for trouble in troubles:
                    ui.warn(str(trouble))
                    if trouble.in_chat:
                        ui.meta(trouble.in_chat)
                here = provider in ("ollama", "magnitude") and not troubles
                if here and not any(model_choice.same(m.spec, _active_spec()) for m in models):
                    ui.warn(f"{_active_name()}, the current model, isn't installed.")
                if models:
                    ui.meta("switch with /model <number or name>")
                continue
            if cmd == "pull":
                try:
                    fetched = model_choice.pull(full_arg, cfg)
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
                if fetched and not model_choice.same(fetched.spec, _active_spec()):
                    ui.meta(f"/model {terminal_models.name_to_type(fetched.spec)} switches to it")
                continue
            if cmd in ("load", "unload"):
                engines = terminal_models.engines(cfg)
                if cmd == "unload":
                    try:
                        engines.unload(
                            full_arg and model_choice.in_memory(full_arg, cfg, shown=shown_models)
                        )
                    except model_choice.Unusable as exc:
                        ui.warn(str(exc))
                        ui.meta(exc.in_chat)
                    continue
                picked = _pick_model(full_arg) if full_arg else None
                if full_arg and picked is None:
                    continue
                spec = picked.spec if picked else _active_spec()
                if engines.load(spec) and not model_choice.same(spec, _active_spec()):
                    ui.meta(f"/model {terminal_models.name_to_type(spec)} switches to it")
                continue
            if cmd == "host":
                if not arg1:
                    ui.info(f"Ollama's address is {_ollama_host(cfg)}")
                    if _OLLAMA_HOST and _OLLAMA_HOST == os.environ.get("OLLAMA_HOST"):
                        ui.meta("it comes from OLLAMA_HOST, not from your settings")
                    continue
                try:
                    host = terminal_models.move_ollama(cfg, arg1)
                except ValueError:
                    ui.warn(_NOT_AN_ADDRESS)
                    continue
                # Also with a cloud model in use: a wrong address is what keeps somebody there.
                if isinstance(agent.client, OllamaClient):
                    agent.client.host = host
                shown_models = None
                saved = _persist_config("host")
                ui.info(f"Ollama's address is {host} now" + (", and saved" if saved else ""))
                if saved and _OLLAMA_HOST:
                    ui.meta("OLLAMA_HOST is set, too, and counts again at the next start")
                try:
                    _say_what_is_there()
                except KeyboardInterrupt:
                    print()
                continue
            if cmd == "config":
                import json as _json

                print()
                ui.heading("Configuration")
                print()
                ui.code_block(_json.dumps(_redact(cfg), indent=2, ensure_ascii=False))
                ui.meta(f"file · {config.config_path()}")
                continue
            if cmd == "set":
                if not arg1:
                    ui.warn("usage: /set <key> <value>")
                    continue
                key_error = command_utils.validate_config_key(arg1)
                if key_error:
                    ui.warn(key_error)
                    continue
                meant = command_utils.meant_key(arg1)
                if meant:
                    ui.warn(f"There is no setting {arg1}. Did you mean {meant}?")
                    continue
                if not arg2:
                    now = config.get_value(_redact(cfg), arg1)
                    ui.info(f"{arg1} isn't set" if now is None else f"{arg1} = {now}")
                    ui.meta(f"/set {arg1} <value> changes it")
                    continue
                v = command_utils.parse_config_value(arg2)
                value_error = command_utils.validate_config_value(arg1, v, cfg)
                if value_error:
                    ui.warn(value_error)
                    continue
                if arg1 in providers.ACCESS:
                    try:
                        if arg1.endswith("base_url"):
                            providers.save_cloud(
                                cfg, {"openai.base_url": providers.cloud_address(str(v or ""))}
                            )
                            written = [arg1, "providers.openai.key_for"]
                        else:
                            written = _put_credential(
                                cfg, arg1.split(".")[1], str(v or ""), "/login"
                            )
                    except ValueError as exc:
                        ui.warn(str(exc))
                        continue
                    if _persist_config(*written):
                        _use_new_access(arg1.split(".")[1])
                    continue
                if arg1 == "tool_groups" and v is not None:
                    from .tools import TOOL_GROUPS

                    unknown_groups = sorted(set(v) - set(TOOL_GROUPS))
                    if unknown_groups:
                        ui.warn(f"unknown tool group(s): {', '.join(unknown_groups)}")
                        continue
                config.set_value(cfg, arg1, v)
                if not _persist_config(arg1):
                    continue
                applied = _apply_live_setting(arg1, v)
                if arg1.startswith("search."):
                    _try_search(cfg)
                    continue
                shown = "••••" if config.is_secret_key(arg1) else v
                ui.info(
                    f"set {arg1} = {shown}"
                    + ("  → applied live" if applied else "  → saved for the next start")
                )
                continue
            if cmd == "name":
                if not arg1:
                    ui.info(f"I'm calling you: {agent.state.user_name or '(no name set)'}")
                    continue
                full = (arg1 + (" " + arg2 if arg2 else "")).strip()
                _apply_live_setting("user_name", full)
                config.set_value(cfg, "user_name", full)
                if not _persist_config("user_name"):
                    continue
                ui.info(f"got it — I'll call you {full}.")
                continue
            if cmd == "login":
                svc = arg1.lower() if arg1 else ""
                if svc not in _SERVICES:
                    ui.warn(f"usage: /login {'|'.join(_SERVICES)}")
                    continue
                if arg2:
                    ui.warn(
                        "for security, don't put keys on the command line; "
                        f"run /login {svc} and enter it at the hidden prompt"
                    )
                    continue
                try:
                    import getpass

                    secret = getpass.getpass(f"{svc} key: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    ui.warn("login cancelled")
                    continue
                if not secret:
                    ui.warn("login cancelled: key was empty")
                    continue
                try:
                    written = _put_credential(cfg, svc, secret, "/login")
                except ValueError as exc:
                    ui.warn(str(exc))
                    continue
                if not _persist_config(*written):
                    continue
                if svc == "github":
                    _apply_to_agent(agent, cfg)
                    ui.info("GitHub token saved.")
                elif svc in search_services.BY_ID:
                    _try_search(cfg)
                else:
                    _use_new_access(svc)
                _warn_credential_environment(svc, login=True)
                continue
            if cmd == "logout":
                svc = arg1.lower() if arg1 else ""
                if svc == "github":
                    config.set_value(cfg, "github.token", None)
                    if not _persist_config("github.token"):
                        continue
                    _apply_to_agent(agent, cfg)
                    ui.info("GitHub token removed.")
                elif svc in CLOUD:
                    config.set_value(cfg, _CREDENTIAL_KEYS[svc], None)
                    if not _persist_config(_CREDENTIAL_KEYS[svc]):
                        continue
                    live = _set_live_provider_key(agent, svc, None)
                    ui.info(
                        f"{service_name(cfg, svc)} key removed"
                        + ("; the current client is signed out." if live else ".")
                    )
                elif svc in search_services.BY_ID:
                    config.set_value(cfg, _CREDENTIAL_KEYS[svc], None)
                    written = [_CREDENTIAL_KEYS[svc]]
                    if config.get_value(cfg, "search.service") == svc:
                        config.set_value(cfg, "search.service", "")
                        written.append("search.service")
                    if not _persist_config(*written):
                        continue
                    ui.info(
                        f"{search_services.BY_ID[svc].name} key removed. Searches go to "
                        f"{getattr(search_services.chosen(cfg), 'name', 'DuckDuckGo and Bing')}."
                    )
                else:
                    ui.warn(f"usage: /logout {'|'.join(_SERVICES)}")
                    continue
                _warn_credential_environment(svc, login=False)
                continue
            if cmd == "whoami":
                from .github import t_gh_whoami

                identity = t_gh_whoami({}, agent.ctx)
                if identity.startswith("ERROR:"):
                    ui.error(identity.removeprefix("ERROR:").strip())
                else:
                    print()
                    ui.heading("GitHub")
                    print()
                    ui.code_block(identity)
                continue
            if cmd == "clear":
                # The saved chat is emptied with it, in the app as well.
                if len(agent.messages) > 1 and not _agreed(
                    "Delete everything in this chat? /new starts another one and keeps it"
                ):
                    ui.meta("kept")
                    continue
                background.end_quietly(background.started_for(session["id"]))
                agent.reset()
                if not _persist_session():
                    continue
                last_user_input = ""
                ui.info("this chat is empty now")
                continue
            if cmd == "diff":
                hist = list(agent.state.edit_history or [])
                if not hist:
                    ui.info("(no edits this session)")
                    continue
                if arg1 and not arg1.isdigit():
                    ui.warn("usage: /diff [N]")
                    continue
                limit = int(arg1) if arg1 else len(hist)
                for entry in hist[-limit:]:
                    path = _in_workspace(agent, str(entry.get("path") or "?"))
                    before, after = entry.get("before", ""), entry.get("after", "")
                    print()
                    print(_diff.title(path, before, after))
                    if rendered := _diff.render(before, after, path, max_lines=20):
                        print(rendered)
                continue
            if cmd == "undo":
                hist = list(agent.state.edit_history or [])
                if not hist:
                    ui.info("(no edits to undo)")
                    continue
                entry = hist[-1]
                reverted, problems = _revert_edits([entry])
                for problem in problems:
                    ui.error(f"not undone: {problem}")
                if not reverted:
                    continue
                agent.state.update(edit_history=hist[:-1])
                was_new = entry.get("op") == "create"
                name = _in_workspace(agent, str(entry["path"]))
                ui.info(f"{name} {'was new, and is gone again' if was_new else 'is as it was'}")
                continue
            if cmd == "rewind":
                hist = list(agent.state.edit_history or [])
                turns = _turn_summary(agent, hist, turn_of)
                if not arg1:
                    if not turns:
                        ui.info("(nothing to rewind — no turns in this session yet)")
                        continue
                    ui.heading("Rewind points")
                    print()
                    for number, prompt_text, edits in turns:
                        detail = f"{edits} edit{'s' if edits != 1 else ''}" if edits else "no edits"
                        ui.list_item(f"turn {number}: {prompt_text}", detail=detail, marker="·")
                    print()
                    ui.meta("/rewind <n> undoes turn n and everything after it")
                    continue
                try:
                    rewind_to = int(arg1)
                except ValueError:
                    ui.warn("usage: /rewind [n] — n is a turn number from /rewind")
                    continue
                if not any(number == rewind_to for number, _t, _e in turns):
                    ui.warn(f"no turn {rewind_to} in this session; run /rewind to list them")
                    continue
                # Newest first: a later edit to the same file must be undone
                # before an earlier one, or the earlier "before" text gets
                # clobbered by the later restore.
                undone = _edits_by_turn(agent, hist, turn_of)[rewind_to - 1 :]
                doomed = [edit for edits_of_turn in undone for edit in edits_of_turn]
                _reverted, problems = _revert_edits(list(reversed(doomed)))
                for problem in problems:
                    ui.error(f"rewind refused: {problem}")
                if problems:
                    ui.warn("no files were reverted; resolve the conflicts above and retry")
                    continue
                agent.state.update(edit_history=[e for e in hist if e not in doomed])
                _truncate_to_turn(agent, rewind_to)
                changed = {e.get("path") for e in doomed}
                put_back = f"{len(changed)} file{'s' if len(changed) != 1 else ''} put back"
                ui.info(
                    f"back to before turn {rewind_to}: "
                    f"{put_back if changed else 'no files were changed'}, "
                    "and the chat goes on from there"
                )
                _persist_session()
                continue
            if cmd == "new":
                title = full_arg or None
                if agent.messages and len(agent.messages) > 1:
                    if not _persist_session():
                        continue
                    ui.info(f"saved {session['id']}")
                session.clear()
                session.update(
                    sessions.make(agent.state.active_model_spec or agent.model, title=title)
                )
                agent.reset()
                agent.state.update(todos=[])
                agent.on_turn_complete = _on_turn
                agent.engine.session_id = session["id"]
                last_user_input = ""
                ui.info("fresh start — clean slate. (Notes and reminders are still with me.)")
                continue
            if cmd == "resume":
                if not arg1:
                    shown_chats = _print_sessions(active_id=session.get("id"))
                    if shown_chats:
                        ui.meta("/resume <number> opens one")
                    continue
                session_target = _saved_chat(arg1)
                if not session_target:
                    continue
                data = sessions.load(session_target["id"])
                if not data:
                    ui.error(f"could not load {session_target['id']}")
                    continue
                # Save the current chat while its own model is still active.
                # Switching first mislabeled the old chat with the resumed
                # chat's model during _autosave().
                if len(agent.messages) > 1:
                    if not _persist_session():
                        continue
                _use_model_of(agent, cfg, data)
                session.clear()
                session.update(data)
                _open_stored(session, agent)
                agent.on_turn_complete = _on_turn
                agent.engine.session_id = session["id"]
                last_user_input = ""
                ui.info(f"resumed {session['id']} — {session.get('title', '')}")
                if folder := _chat_folder(agent, session):
                    _change_folder(agent, cfg, folder)
                _replay_conversation(session["messages"])
                continue
            if cmd == "sessions":
                shown_chats = _print_sessions(active_id=session.get("id"))
                if shown_chats:
                    ui.meta("/resume <number> opens one, /delete <number> deletes it")
                continue
            if cmd == "search":
                query = (arg1 + (" " + arg2 if arg2 else "")).strip()
                if not query:
                    ui.warn("usage: /search <text>")
                    continue
                found = _search_sessions(query)
                if not found:
                    ui.info("no matching sessions")
                else:
                    print()
                    ui.heading("Search results")
                    print()
                    for row, item in enumerate(found, start=1):
                        ui.list_item(f"{row}  {item['title']}", detail=item["id"])
                    ui.meta("/resume <number> opens one")
                    shown_chats = found
                continue
            if cmd == "context":
                # The engine's own figures, for the model actually in play. Counting the
                # messages here left out the tool definitions, more than half of a new chat.
                usage = agent.engine.context_usage()
                used, limit, parts = usage["used"], usage["limit"], usage["parts"]
                ui.info(f"context: {used:,} / {limit:,} tokens ({used / max(1, limit):.0%})")
                ui.meta(
                    f"instructions {parts['instructions']:,} · tools {parts['tools']:,} · "
                    f"files and tool results {parts['results']:,} · "
                    f"conversation {parts['conversation']:,}"
                )
                if usage["files"]:
                    ui.meta(f"the instructions include {', '.join(usage['files'])}")
                if usage["shorten_at"]:
                    ui.meta(
                        f"older messages are summed up for the model from "
                        f"{usage['shorten_at'] / max(1, limit):.0%}"
                    )
                continue
            if cmd == "cost":
                _report_cost(agent)
                continue
            if cmd == "compact":
                before = agent.engine.context_usage()["used"]
                if not agent.engine.condense():
                    ui.info("nothing to sum up yet: this chat only has a few messages")
                    continue
                if not _persist_session():
                    continue
                after = agent.engine.context_usage()["used"]
                ui.info(
                    f"older messages are summed up for the model: {before:,} → {after:,} tokens"
                )
                ui.meta("the chat itself keeps every message")
                continue
            if cmd == "save":
                if arg1 or arg2:
                    session["title"] = (arg1 + (" " + arg2 if arg2 else "")).strip()
                if not _persist_session():
                    continue
                ui.info(f"saved {session['id']} — {session.get('title', '')}")
                continue
            if cmd == "rename":
                new_title = (arg1 + (" " + arg2 if arg2 else "")).strip()
                if not new_title:
                    ui.warn("usage: /rename <new title>")
                    continue
                session["title"] = new_title
                if not _persist_session():
                    continue
                ui.info(f"renamed to '{new_title}'")
                continue
            if cmd == "delete":
                if not arg1:
                    ui.warn("usage: /delete <id|number>")
                    continue
                session_target = _saved_chat(arg1)
                if not session_target:
                    continue
                if session_target["id"] == session.get("id"):
                    ui.warn("can't delete the active session — use /new first")
                    continue
                title = ui.truncate(str(session_target.get("title") or "untitled"), 40)
                if not _agreed(f"Delete “{title}” for good?"):
                    ui.meta("kept")
                    continue
                try:
                    if sessions.delete(session_target["id"]):
                        background.end_quietly(background.started_for(session_target["id"]))
                        ui.info(f"deleted “{title}”")
                    else:
                        ui.warn("delete failed")
                except OSError as exc:
                    ui.error(f"could not delete {session_target['id']}: {exc}")
                continue
            if cmd == "accept":
                on = command_utils.switch_value(arg1, agent.state.approval_mode == "accept_edits")
                if on is None:
                    ui.warn("usage: /accept [on|off]")
                    continue
                agent.state.update(approval_mode="accept_edits" if on else "ask")
                if on:
                    ui.info("accept-edits: ON — file changes inside the workspace apply")
                    ui.meta("shell, browser and network calls still ask")
                else:
                    ui.info("accept-edits: OFF — every change asks again")
                continue
            if cmd == "rules":
                if _change_rules(agent, cfg, arg1.lower(), arg2.strip()):
                    _persist_config("permissions")
                continue
            if cmd == "yolo":
                yolo_enabled = command_utils.switch_value(arg1, agent.state.yolo)
                if yolo_enabled is None:
                    ui.warn("usage: /yolo [on|off]")
                    continue
                agent.state.update(yolo=yolo_enabled)
                cfg["yolo"] = yolo_enabled
                if not _persist_config("yolo"):
                    continue
                ui.info(f"yolo: {'ON' if yolo_enabled else 'OFF'} (saved)")
                continue
            if cmd == "retry":
                if _catch_up(session, agent) or not last_user_input:
                    last_user_input, asked_before = _last_question(agent)
                if not last_user_input:
                    ui.warn("nothing to retry yet")
                    continue
                ui.info(f"retrying: {last_user_input[:80]}")
                # Not there when a hook had refused it.
                if asked := _user_message_indices(agent.messages)[asked_before:]:
                    replaced = agent.messages, asked[0]
                    agent.engine.messages = agent.messages[: asked[0]]
                line = last_user_input
            elif cmd == "research":
                if not full_arg:
                    ui.warn("usage: /research <question>")
                    continue
                # The engine knows what to do with it, like everywhere else.
            else:
                import difflib

                from .prompt import SLASH_COMMANDS

                names = [name.lstrip("/") for name, _hint in SLASH_COMMANDS]
                suggestion = difflib.get_close_matches(cmd, names, n=1, cutoff=0.5)
                hint = f" Did you mean /{suggestion[0]}?" if suggestion else ""
                ui.warn(f"unknown command: /{cmd}.{hint}")
                continue

        if not replaced:
            _catch_up(session, agent)
            asked_before = len(_user_message_indices(agent.messages))
        last_user_input = line
        try:
            agent.turn(line, typeahead=typeahead)
        except KeyboardInterrupt:
            ui.warn("interrupted")
            continue
        queued = agent.pending_input
        carried = agent.pending_partial or carried


def _document_in(reply: str) -> str:
    """The document in a reply that was asked to be nothing else. Models put it in a code block
    all the same, often with a sentence before it, and all of that ended up in the file."""
    lines = reply.strip().splitlines()
    fences = [i for i, line in enumerate(lines) if line.lstrip().startswith("```")]
    if len(fences) > 1:
        first, last = fences[0], fences[-1]
        inside = "\n".join(lines[first + 1 : last]).strip()
        around = "\n".join(lines[:first] + lines[last + 1 :])
        language = lines[first].strip().strip("`").strip().lower()
        # Not a document that only has some commands in a code block.
        if language in ("", "md", "markdown") and "#" not in around and len(around) < len(inside):
            return inside
    return "\n".join(lines)


def _project_facts(workspace: Path, limit: int = 60) -> str:
    """A short, factual sketch of the repo for /init to write against.

    Deliberately shallow and bounded: the point is to anchor the model in this
    project's real shape (build files, entry points, test layout) without
    spending the turn's context on a full tree walk.
    """
    interesting = (
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "Pipfile",
        "package.json",
        "tsconfig.json",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "Gemfile",
        "composer.json",
        "Makefile",
        "Justfile",
        "Dockerfile",
        "docker-compose.yml",
        ".pre-commit-config.yaml",
        "README.md",
        "CONTRIBUTING.md",
    )
    lines: list[str] = []
    try:
        present = [n for n in interesting if (workspace / n).is_file()]
        if present:
            lines.append("Build/config files: " + ", ".join(present))
        entries = sorted(p for p in workspace.iterdir() if not p.name.startswith("."))[:limit]
        dirs = [p.name + "/" for p in entries if p.is_dir()]
        files = [p.name for p in entries if p.is_file()]
        if dirs:
            lines.append("Top-level directories: " + ", ".join(dirs))
        if files:
            lines.append("Top-level files: " + ", ".join(files))
        # Test layout is the single most useful thing to get right, and the
        # convention differs enough between projects to be worth stating.
        for candidate in ("tests", "test", "spec", "__tests__"):
            d = workspace / candidate
            if d.is_dir():
                names = sorted(p.name for p in d.iterdir() if p.is_file())[:12]
                lines.append(f"{candidate}/ contains: " + ", ".join(names))
                break
    except OSError as exc:
        lines.append(f"(could not fully inspect the workspace: {exc})")
    return "\n".join(lines) or "(empty workspace)"


# Built-in slash commands, derived from the one catalog so a project command
# can never shadow /quit or /yolo — and so this can't drift as commands are
# added. `reminders` is the documented alias the catalog carries separately.
_BUILTIN_COMMAND_NAMES = frozenset(name.lstrip("/") for name in ALL_COMMANDS)


def _branch_label(workspace: Path) -> str:
    """Git branch (with `*` when dirty) for the prompt toolbar, or ""."""
    try:
        from .gitignore import branch_label

        return branch_label(workspace)
    except Exception:
        # The toolbar must never be the thing that breaks the prompt.
        return ""


def _user_message_indices(messages: list[dict]) -> list[int]:
    """Positions of the real user turns, skipping tool results and injections.

    Tool results are stored with role "tool", but background notifications (and,
    for models without native tools, the results too) are plain user messages —
    those aren't turns the user typed, and counting them would make /rewind's
    numbering drift from what it printed.
    """
    from .services.compact import is_turn_start

    return [i for i, m in enumerate(messages) if is_turn_start(m)]


def _edits_by_turn(
    agent: Agent, history: list[dict], turn_of: dict[str, int] | None = None
) -> list[list[dict]]:
    """The file edits of each turn of this chat, oldest turn first.

    An edit's own number counts every turn since the program started. Taken for the turn of
    this chat, /rewind 1 after /new put back the files of the chat before, and in a chat that
    was taken up again it said "undone" and left every file as it was. `turn_of` has the number
    of the turn that each message began, by the message's id."""
    out = []
    for position, index in enumerate(_user_message_indices(agent.messages), start=1):
        began = str(agent.messages[index].get("_id") or "")
        number = position if turn_of is None else turn_of.get(began)
        out.append([e for e in history if number and int(e.get("turn", 0)) == number])
    return out


def _turn_summary(
    agent: Agent, history: list[dict], turn_of: dict[str, int] | None = None
) -> list[tuple[int, str, int]]:
    """(turn number, prompt preview, edit count) for each turn of this chat."""
    out: list[tuple[int, str, int]] = []
    edits = _edits_by_turn(agent, history, turn_of)
    for number, index in enumerate(_user_message_indices(agent.messages), start=1):
        preview = ui.single_line(_typed(agent.messages[index]).split("\n\n")[0])
        out.append((number, ui.truncate(preview, 60), len(edits[number - 1])))
    return out


def _truncate_to_turn(agent: Agent, target: int) -> int:
    """Drop the conversation from turn `target` onward. Returns messages removed."""
    indices = _user_message_indices(agent.messages)
    if target < 1 or target > len(indices):
        return 0
    cut = indices[target - 1]
    dropped = len(agent.messages) - cut
    background.end_quietly(background.started_in(agent.messages[cut:]))
    agent.load_messages(agent.messages[:cut])
    return dropped


def _split_rules(text: str | None) -> list[str]:
    """Parse a comma-separated --allowed-tools / --disallowed-tools value."""
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def _apply_automation_options(agent: Agent, args: RuntimeOptions) -> None:
    """Apply the non-interactive flags: permission mode, rules, prompt, resume.

    These exist so Cagentic can be driven from a script or CI, where there is
    nobody to answer a y/n prompt — which is why `--permission-mode` has to be
    able to reach the same states the slash commands set interactively.
    """
    from .engine import EFFORT_LEVELS

    # What `/effort` saved. The gateway reads it back for the app; here nothing did.
    effort = str((agent.engine.config or {}).get("effort") or "").strip().lower()
    if effort in EFFORT_LEVELS:
        agent.state.update(effort=effort)
        agent.engine.refresh_system_prompt()

    mode = (args.permission_mode or "").lower()
    if mode == "yolo":
        agent.state.update(yolo=True)
    elif mode == "accept-edits":
        agent.state.update(approval_mode="accept_edits")
    elif mode == "plan":
        agent.state.update(plan_mode=True)
    elif mode == "ask":
        agent.state.update(approval_mode="ask", yolo=False)

    allow = _split_rules(args.allowed_tools)
    deny = _split_rules(args.disallowed_tools)
    if allow or deny:
        rules = copy.deepcopy(agent.state.permission_rules or {})
        rules["allow"] = list(rules.get("allow") or []) + allow
        rules["deny"] = list(rules.get("deny") or []) + deny
        agent.state.update(permission_rules=rules)
        agent.rules_for_this_run = {"allow": allow, "deny": deny}

    if args.append_system_prompt:
        # Appended rather than replacing: the base prompt carries the tool
        # contracts the model needs to function at all.
        suffix = agent.engine.system_suffix or ""
        agent.engine.system_suffix = (
            suffix + "\n\n" + args.append_system_prompt if suffix else args.append_system_prompt
        )
        agent.engine.refresh_system_prompt()


def _resume_session(agent: Agent, args: RuntimeOptions) -> dict | None:
    """Load the session named by --continue/--resume, or None.

    Returns the session record so the caller keeps saving into it rather than
    starting a fresh one — resuming into a new session would silently fork the
    conversation the user asked to continue.
    """
    if not (args.continue_last or args.resume_id):
        return None
    listed = sessions.list_all()
    if not listed:
        ui.warn("no saved conversations to resume")
        return None
    target: dict | None
    if args.continue_last:
        # list_all() sorts by updated_at descending, so [0] is the newest.
        target = listed[0]
    else:
        target = _resolve_session_arg(args.resume_id or "", listed)
    if target is None:
        ui.error(_session_miss(args.resume_id or "", listed))
        ui.meta("`cagentic --sessions` lists them")
        return None
    loaded = sessions.load(target["id"])
    if loaded is None:
        ui.error(f"could not load session {target['id']}")
        return None
    if not args.model:
        _use_model_of(agent, agent.engine.config or {}, loaded)
    _open_stored(loaded, agent)
    agent.engine.session_id = loaded["id"]
    if folder := _chat_folder(agent, loaded, stay=args.cwd is not None):
        agent.state.update(workspace=folder)
        agent.engine.refresh_system_prompt()
    return loaded


def _settings_put_right(cfg: dict, *, damaged: bool) -> list[str]:
    """Replace what the app can't use in its settings, and say what that was, in sentences.

    What had to be replaced is saved at once, so it is said at one start and not at every one.
    """

    said = []
    if wrong := command_utils.put_right(cfg):
        names = ", ".join(wrong[:3]) + (f" and {len(wrong) - 3} more" if len(wrong) > 3 else "")
        said.append(
            f"A setting couldn't be used and is back to its standard value: {names}."
            if len(wrong) == 1
            else f"Some settings couldn't be used and are back to their standard values: {names}."
        )
    if damaged or wrong:
        try:
            config.save(cfg)
        except (OSError, TypeError, ValueError):
            logger.warning("could not save the repaired settings", exc_info=True)
    from_environment = os.environ.get("OLLAMA_HOST")
    address = from_environment or cfg.get("host") or ""
    try:
        _normalize_host(address)
    except ValueError:
        said.append(
            f"OLLAMA_HOST is set to {address}, which isn't an address Cagentic can use. It looks "
            "for Ollama on this computer."
            if from_environment
            else f"The address {address} for Ollama can't be used, so Cagentic looks for it on "
            "this computer. Correct it in Settings > Models."
        )
    return said


# How long the end of a run may take, all of it together. Every part has a shorter limit of its own;
# this is for one that hangs all the same, like an MCP server that doesn't listen. With what comes
# after it, it has to stay below the 15 s an update's installer waits for the app to be gone.
SHUTDOWN_PATIENCE = 9.0


def _side_by_side(steps: Mapping[str, Callable[[], Any]], patience: float) -> None:
    """Do all of *steps* at the same time, and wait for them no longer than *patience*.

    One after the other, a frozen Ollama kept the clean-up of a download waiting, and the window's
    process lived on for as long as its slowest part. What isn't done by then ends with it.
    """

    def run(name: str, step: Callable[[], Any]) -> None:
        try:
            step()
        except Exception:
            logger.warning("shutdown: %s failed", name, exc_info=True)

    end = time.monotonic() + patience
    threads = {
        name: threading.Thread(target=run, args=(name, step), name=f"end-{name}", daemon=True)
        for name, step in steps.items()
    }
    for thread in threads.values():
        thread.start()
    with contextlib.suppress(KeyboardInterrupt):  # a second Ctrl-C: they don't want to wait
        for thread in threads.values():
            thread.join(max(0.0, end - time.monotonic()))
    if late := [name for name, thread in threads.items() if thread.is_alive()]:
        logger.warning("shutdown: not waiting any longer for: %s", ", ".join(late))


def _free_used_models(patience: float = 4.0) -> None:
    """Free the memory of every model this run had Ollama load, and of no other one.

    It used to be the chosen model, asked of the client the run had begun with. The one used before
    a switch stayed in memory for half an hour then, and a model this run had only chosen was taken
    from under another program that was working with it. So was one that both had used: closing the
    app took it from the terminal beside it, and closing the terminal from the app.
    """
    from .ollama_client import models_asked_for

    free = {
        f"{name} on {host}": partial(OllamaClient(host).let_go, name, patience)
        for host, name in models_asked_for()
    }
    _side_by_side(free, patience)


_console_handlers: list[Any] = []  # Windows calls them, and ctypes doesn't keep them alive


def _when_window_closes(clean_up: Callable[[], None]) -> None:
    """Have Windows wait for *clean_up* when the window this program runs in is closed.

    It ends a program there about five seconds after telling it, or as soon as that returns.
    Python's own handler returns at once and leaves a note for the main thread, which was never
    read: the model stayed in memory, and a Magnitude started here ran on with nobody to stop it.
    """
    if os.name != "nt":
        return  # a signal there, and the program decides when it ends
    import ctypes

    def told(event: int) -> int:
        if event >= 2:  # closed, signed out, shut down; Ctrl-C and Ctrl-Break are handled elsewhere
            clean_up()
        return 0  # not the last word: the others are told, too

    handler = getattr(ctypes, "WINFUNCTYPE")(ctypes.c_int, ctypes.c_uint)(told)
    _console_handlers.append(handler)
    getattr(ctypes, "windll").kernel32.SetConsoleCtrlHandler(handler, 1)


def _window_closed(agent: Agent, shutdown: Callable[[], None]) -> None:
    """What there is still time for: end the reply and its commands, and keep what there is."""
    agent.engine.stop_asked = lambda: True
    shutdown()
    until = time.monotonic() + 2.0
    while agent.answering and time.monotonic() < until:
        time.sleep(0.02)


def _say_that_it_asks_again() -> None:
    """Told once ever, to somebody who had left "Act without asking" on.

    An older version kept the switch from one start to the next. Now it ends with the app, so after
    the update the first command waited for a yes, and nothing said why.
    """
    from . import proactive

    try:
        proactive.create_notification(
            "Cagentic asks before it acts",
            '"Act without asking" now ends when you quit Cagentic. You can turn it on again in '
            "Settings.",
            fingerprint="yolo-ends-with-the-app",
            kind="notice",
            expires_at=time.time() + 7 * 86400,
        )
    except Exception:  # a note must not keep the app from opening
        logging.getLogger(__name__).warning("could not leave the note", exc_info=True)


def _run_runtime(args: RuntimeOptions) -> int:
    """Run chat, one-shot, or the desktop app's backend after Click has validated syntax."""
    clean_up: list[Callable[[], None]] = []
    try:
        return _run_until_over(args, clean_up)
    finally:
        # Not through `atexit`: no thread can be started any more by then (Python 3.12 and later).
        for step in clean_up:
            step()


def _run_until_over(args: RuntimeOptions, clean_up: list[Callable[[], None]]) -> int:
    # "desktop" is reached only from desktop.py, never from the command line:
    # the gateway lives in the desktop app (window or tray), not as its own mode.
    desktop_mode = args.mode == "desktop"
    if desktop_mode and args.on_gateway is None:
        raise ValueError("desktop mode needs the window that hosts it (on_gateway)")
    cfg = config.load()
    damage = config.file_problem()
    problems = [damage] if damage else []  # what the app says about its settings once it is open

    # Runtime overrides are ephemeral. Persistent identity/model changes belong
    # to the explicit `setup` command. Set for this run only: `-m` "for this session"
    # used to become the default as soon as any other setting was saved.
    if args.host:
        config.set_for_this_run(cfg, "host", args.host)
    if args.model:
        config.set_for_this_run(cfg, "model", args.model)
    if args.name:
        config.set_value(cfg, "user_name", args.name)
    if damage:
        ui.warn(damage)
    if desktop_mode:
        problems += _settings_put_right(cfg, damaged=bool(damage))

    raw_workspace = args.cwd or Path(".")
    if desktop_mode:
        raw_workspace, gone = workspaces.at_start(cfg, raw_workspace)
        problems += [gone] if gone else []
    root = raw_workspace.expanduser().resolve()
    if not root.is_dir():
        ui.error(f"workspace not a directory: {root}")
        return 2

    # A packaged launch from the source checkout should open in the user's
    # home, but an explicit `-C .` always means exactly what the user requested.
    if args.cwd is None:
        cagentic_root = Path(__file__).resolve().parent.parent
        inside_install = root == cagentic_root or cagentic_root in root.parents
        if inside_install:
            root = Path.home()

    model_raw = args.model or os.environ.get("CAGENTIC_MODEL") or cfg.get("model")
    provider = "ollama"

    if model_raw is not None and not isinstance(model_raw, str):
        ui.warn(f"ignoring invalid configured model={model_raw!r}")
        model_raw = None
    if isinstance(model_raw, str):
        model_raw = local_models.as_run(model_raw.strip())
        provider, parsed_model = _parse_model_provider(model_raw)
        if not parsed_model:
            ui.warn(f"ignoring invalid configured model={model_raw!r}; model name is missing")
            model_raw = None
            provider = "ollama"
        else:
            model_raw = parsed_model

    # Build initial client (Ollama by default; cloud if model has prefix).
    try:
        client = _build_client(cfg, provider)
    except (RuntimeError, ValueError) as exc:
        if not desktop_mode:
            if isinstance(exc, RuntimeError):
                ui.error(str(exc))
            else:
                ui.error(f"invalid provider configuration: {exc}")
                ui.warn("Pass a valid --host URL or correct the saved host setting, then retry.")
            return 1
        # In the app a key is added and an address corrected in Settings, so it has to open. The
        # choice stays as it is saved: with the key the model is there again.
        from .gateway import client_problem

        problems.append(client_problem(provider, exc, cfg))
        ui.warn(f"starting without {model_raw}: {problems[-1]}")
        model_raw, provider = None, "ollama"
        client = _build_client(cfg, provider)

    # /config shows the address as it is used. The app leaves it as it is saved: Settings has to
    # show what there is to correct.
    if isinstance(client, OllamaClient) and not desktop_mode:
        config.set_for_this_run(cfg, "host", client.host)

    # The app opens without a model, too: the first one is chosen in there.
    model = model_raw or ""
    if not model and not desktop_mode:
        ui.error("No model is chosen yet. Choose one with: cagentic --setup, or name one with -m")
        return 1

    if args.temperature is not None:
        temperature = args.temperature
    else:
        configured_temperature = cfg.get("temperature")
        if command_utils.validate_config_value("temperature", configured_temperature):
            ui.warn(
                f"ignoring invalid temperature={configured_temperature!r}; using the model's own"
            )
            temperature = None
        else:
            temperature = None if configured_temperature is None else float(configured_temperature)
    configured_yolo = cfg.get("yolo", False)
    if not isinstance(configured_yolo, bool):
        ui.warn(f"ignoring invalid yolo={configured_yolo!r}; using false")
        configured_yolo = False
    yolo = configured_yolo if args.yolo is None else args.yolo
    # In the app acting without asking ends when it quits (`Gateway._act_without_asking`), so a
    # saved one, from an older version or the terminal, doesn't count there.
    if args.dry_run or desktop_mode:
        yolo = False
    configured_name = cfg.get("user_name")
    user_name = configured_name if isinstance(configured_name, str) else None

    active_model_spec = f"{provider}:{model}" if provider != "ollama" else model
    tools_supported = _tools_supported(cfg, active_model_spec)
    if tools_supported is False:
        name = terminal_models.display_name(active_model_spec)
        ui.meta(f"{name} can't use tools by itself, so Cagentic describes them to it in words")

    def _remember_no_tools(spec):
        # Persist under the CURRENT model, not the startup `model` this
        # closure captured — otherwise switching to a tool-less model B records
        # the flag against model A and penalizes the wrong one next launch.
        if args.dry_run:
            return
        _remember_tools_unsupported(cfg, spec)
        try:
            _save_settings(cfg, "models")
        except (OSError, TypeError, ValueError) as exc:
            ui.warn(f"could not save model capability: {exc}")

    agent = Agent(
        client=client,
        model=model,
        root=root,
        yolo=yolo,
        temperature=temperature,
        tools_enabled=bool(tools_supported),
        on_tools_disabled=_remember_no_tools,
        stream=_configured_bool(cfg, "ollama.stream", True),
        config=cfg,
        user_name=user_name,
        dry_run=args.dry_run,
    )
    agent.state.update(
        active_model_spec=active_model_spec,
        github_token=config.get_value(cfg, "github.token"),
        insecure_ssl=_configured_bool(cfg, "insecure_ssl", False),
        dry_run=args.dry_run,
        plan_mode=args.dry_run,
        # Copy, so /rules edits mutate the config dict and the state together
        # only where we intend to (via an explicit state.update).
        permission_rules=copy.deepcopy(config.get_value(cfg, "permissions", {}) or {}),
    )
    _apply_automation_options(agent, args)
    if not args.dry_run:
        background.catch_up()
        if desktop_mode and configured_yolo:
            _say_that_it_asks_again()
    resumed_session = _resume_session(agent, args)
    if args.resume_id and resumed_session is None:
        return 1  # it used to answer in an empty chat instead

    from . import hooks as _hooks

    started = {
        "event": "SessionStart",
        "model": active_model_spec,
        "workspace": str(agent.state.workspace),
        "resumed": bool(resumed_session),
    }
    if desktop_mode:
        # Each handler may take its ten seconds, and nobody sees why the window is empty.
        threading.Thread(
            target=_hooks.emit,
            args=("SessionStart", started, cfg),
            name="cagentic-session-start",
            daemon=True,
        ).start()
    else:
        trouble: list[str] = []
        _hooks.emit("SessionStart", started, cfg, None, trouble)
        for said in trouble:
            ui.warn(said)

    _use_saved_tools(agent, cfg)

    # After the user's own config, so a repo that declares what it needs wins
    # for the directory you are actually in.
    from .project_scope import apply_project_settings

    for _line in apply_project_settings(agent.state, cfg):
        logging.getLogger(__name__).info("project settings: %s", _line)

    # One for the whole program, also when no server is set up yet. The chats share this state's:
    # each would otherwise start copies of its own later, and nobody stopped those on the way out.
    from .mcp_client import MCPManager

    agent.state.update(mcp=MCPManager(cfg))

    # Start the browser bridge so the Chrome extension can connect.
    configured_browser = cfg.get("browser")
    br_cfg = configured_browser if isinstance(configured_browser, dict) else {}
    if not args.dry_run and command_utils.boolean_value(br_cfg.get("enabled", True), True):
        from .browser import BrowserBridge

        bridge = BrowserBridge(
            port=_configured_port(cfg, "browser", 8765),
            site_rules=config.get_value(cfg, "browser.sites"),
        )
        if bridge.start():
            bridge.set_status(model=model, activity="idle")
            agent.state.update(browser=bridge)
        else:
            # Mostly the app that is open, too, so this stood above every terminal and every
            # one-shot question. /browser and the browser tools try again and say it.
            logger.info("browser bridge: %s", bridge.error)

    # The gateway, when this run is the desktop app (it is the gateway).
    gateway_holder: dict = {"server": None}

    import signal

    _shutdown_done = {"flag": False}

    def _shutdown(*_):
        """Free the used models, let the replies be saved, stop the servers this run started."""
        if _shutdown_done["flag"]:
            return
        _shutdown_done["flag"] = True
        from . import magnitude

        gateway = gateway_holder["server"]
        steps: dict[str, Callable[[], Any] | None] = {
            "models": None if args.dry_run else _free_used_models,
            "replies": getattr(gateway, "end_replies", None),
            "work in the background": None if gateway else background.close_all,
            "gateway": getattr(gateway, "stop", None),  # it ends our Magnitude, too
            "downloads": terminal_models.close,
            "Magnitude": None if gateway else magnitude.engine.stop,
            "MCP servers": getattr(agent.state.mcp, "shutdown", None),
            "browser bridge": getattr(agent.state.browser, "stop", None),
        }
        _side_by_side({k: v for k, v in steps.items() if callable(v)}, SHUTDOWN_PATIENCE)
        if not args.dry_run:
            _free_used_models(2.0)  # what a reply or a chat's title asked for on its way out

    clean_up.append(_shutdown)

    ending = {"flag": False}

    def _end(*_):
        """The window was closed, or the system says to stop. `clean_up` does the rest."""
        if ending["flag"]:
            return
        ending["flag"] = True
        # Nobody sees this program any more, so whatever hangs from here on must not keep it: a
        # terminal that stays behind also holds up every update of the app.
        last_resort = threading.Timer(SHUTDOWN_PATIENCE + 3.0, os._exit, (0,))
        last_resort.daemon = True
        last_resort.start()
        if not leave_open_prompt():
            sys.exit(0)

    # signal.signal() only works on the main thread. The desktop app runs this
    # whole function on a worker so its GUI can own the main thread, and every
    # attempt here used to log a ValueError traceback per signal.
    on_main_thread = threading.current_thread() is threading.main_thread()
    for sig_name in ("SIGTERM", "SIGBREAK", "SIGHUP") if on_main_thread else ():
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _end)
        except (ValueError, OSError):
            logger.warning("could not install handler for %s", sig_name, exc_info=True)
    if on_main_thread:
        _when_window_closes(partial(_window_closed, agent, _shutdown))

    if desktop_mode:
        from .gateway import Gateway

        gw = Gateway(agent, cfg, port=_configured_port(cfg, "gateway", 8700))
        gw.start_problem = " ".join(problems)
        if args.before_gateway is not None:
            args.before_gateway(gw)
        if not gw.start():
            ui.error(f"the gateway couldn't start: {gw.error}")
            if args.result is not None:
                args.result["error"] = gw.error
            return 1
        gateway_holder["server"] = gw
        from .browser import BrowserBridge

        if isinstance(agent.state.browser, BrowserBridge):
            agent.state.browser.page_is_at(gw.port)  # the side panel in Chrome shows it
        if gw.start_notice:
            ui.warn(gw.start_notice)
        args.on_gateway(gw)

        try:
            # Poll with a short timeout rather than an unbounded wait: on
            # Windows an unbounded Event.wait() blocks in a non-interruptible
            # C call, so Ctrl-C (from a source-tree launch) never lands.
            stop = args.stop_event or threading.Event()
            while not stop.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        return 0

    agent.engine.get_ready = lambda: terminal_models.engines(cfg).get_ready(agent.engine)
    agent.engine.executor.picture_room = terminal_models.engines(cfg).picture_room
    if args.prompt is not None:
        agent.engine.background.closed_to_new = _ENDS_WITH_ITS_ANSWER

    def _keep(a: Agent) -> None:
        """What is said with -p in a chat that is continued belongs into that chat."""
        if resumed_session is not None and not args.dry_run:
            _autosave(resumed_session, a)

    piped = ""
    if args.prompt is not None and args.piped is not None:
        try:
            piped = args.piped.text()
        except ValueError as exc:
            ui.error(str(exc))
            if args.stream_json:
                print(json.dumps({"kind": "error", "text": str(exc)}), file=args.stream_sink)
            return 1
        if piped:
            lines = piped.count("\n") + 1
            ui.meta(f"{lines} line{'' if lines == 1 else 's'} came through the pipe")

    if args.prompt is not None and args.stream_json:
        # One JSON object per engine event, newline-delimited — what lets
        # another program consume the run as it happens. `event_payload` is
        # shared with the gateway's SSE mapping so the two can't drift.
        from .engine import event_payload

        sink = args.stream_sink or sys.stdout
        failed = False
        try:
            for event in agent.engine.submit_message(args.prompt, piped=piped):
                payload = event_payload(event)
                if event.kind in ("warn", "error"):  # the app's pages aren't here
                    payload["text"] = ui._said_here(payload["text"])
                print(json.dumps(payload, default=str), file=sink, flush=True)
                if event.kind == "error":
                    failed = True
        except (OllamaError, OSError) as exc:
            text = ui._said_here(str(exc))
            print(json.dumps({"kind": "error", "text": text}), file=sink, flush=True)
            return 1
        finally:
            _keep(agent)
        return 1 if failed else 0

    if args.prompt is not None:
        agent.on_turn_complete = _keep
        agent.answer_apart = args.answer_apart
        agent.prompt_follows = False
        response = agent.turn(args.prompt, piped=piped)
        if args.result is not None:
            args.result.update(
                {
                    "ok": not agent.last_turn_failed,
                    "response": response,
                    "dry_run": args.dry_run,
                    "model": agent.state.active_model_spec or agent.model,
                    "workspace": str(agent.state.workspace),
                }
            )
        return 1 if agent.last_turn_failed else 0
    return repl(agent, cfg, resumed=resumed_session)


def _format_option(function: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--format",
        "output_format",
        type=OUTPUT_FORMAT,
        default="text",
        show_default=True,
        help="Output format for humans or automation.",
    )(function)


def _dry_run_option(function: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--dry-run",
        is_flag=True,
        help="Preview the operation without persistent or external mutations.",
    )(function)


def _runtime_options(function: Callable[..., Any]) -> Callable[..., Any]:
    decorators = [
        click.option(
            "-m",
            "--model",
            callback=_model_value,
            metavar="MODEL",
            help="Model name or provider:model override.",
        ),
        click.option(
            "--host",
            callback=_host_value,
            metavar="URL",
            help="Ollama host override.",
        ),
        click.option(
            "-C",
            "--cwd",
            type=click.Path(
                exists=True,
                file_okay=False,
                dir_okay=True,
                readable=True,
                resolve_path=True,
                path_type=Path,
            ),
            metavar="DIR",
            help="Workspace directory.",
        ),
        click.option(
            "-t",
            "--temperature",
            type=click.FloatRange(0.0, 2.0),
            metavar="0..2",
            help="Sampling temperature. Without it, the model's own.",
        ),
        click.option(
            "--name",
            callback=_nonempty,
            metavar="NAME",
            help="Save the name Cagentic should use for you.",
        ),
        click.option(
            "--yolo/--no-yolo",
            default=None,
            help="Enable or disable automatic tool approval for this run.",
        ),
        click.option(
            "-c",
            "--continue",
            "continue_last",
            is_flag=True,
            help="Resume the most recent conversation.",
        ),
        click.option(
            "--resume",
            "resume_id",
            metavar="SESSION",
            callback=_nonempty,
            help="Resume a saved conversation by id or list number.",
        ),
        click.option(
            "--allowed-tools",
            metavar="RULES",
            callback=_nonempty,
            help=(
                "Comma-separated permission rules to allow for this run, e.g. "
                "'run_bash(git status*),read_file'. Same syntax as /rules."
            ),
        ),
        click.option(
            "--disallowed-tools",
            metavar="RULES",
            callback=_nonempty,
            help="Comma-separated rules to deny for this run. Deny beats everything.",
        ),
        click.option(
            "--permission-mode",
            type=PERMISSION_MODE,
            help="ask (default), accept-edits, plan, or yolo.",
        ),
        click.option(
            "--append-system-prompt",
            metavar="TEXT",
            callback=_nonempty,
            help="Extra instructions appended to the system prompt for this run.",
        ),
    ]
    for decorator in reversed(decorators):
        function = decorator(function)
    return function


def _json(data: dict[str, Any]) -> None:
    click.echo(json.dumps(data, indent=2, sort_keys=True))


@contextlib.contextmanager
def _environment(name: str, value: str) -> Iterator[None]:
    before = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before


# The sign and the indent of a message, which are for the eye.
_MESSAGE_SIGN = re.compile(r"^ {2}[·!×→✓●] +")


def _capture_operation(operation: Callable[[], int]) -> tuple[int, list[str], list[str]]:
    """Run it for another program: what would be shown comes back, one message an entry."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    with _environment("NO_COLOR", "1"), ui.unwrapped():
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = operation()
    said, wrong = (
        [_MESSAGE_SIGN.sub("", x).rstrip() for x in shown.getvalue().splitlines() if x.strip()]
        for shown in (stdout, stderr)
    )
    return code, said, wrong


def _run_text(options: RuntimeOptions) -> int:
    """Ask one question. If the answer goes into a file or to another program, that gets the
    text as the model wrote it, and what is shown while working on it goes to the error output.

    Everything used to land in the file: the signs, the indent, the line breaks that were made
    for a window, and the figures below the reply."""
    if options.prompt is None or (sys.stdout and sys.stdout.isatty()):
        return _run_terminal(options)
    sink = sys.stdout
    result: dict[str, Any] = {}
    options.result, options.answer_apart = result, True
    # No status line: the other program may be one that draws on the same screen, like a pager.
    with _environment("CAGENTIC_CURSOR_CONTROL", "never"), contextlib.redirect_stdout(sys.stderr):
        code = _run_terminal(options)
    if answer := result.get("response"):
        print(answer, file=sink)
    return code


# How long a pipe that nobody writes to is waited for. A script that starts Cagentic often leaves
# one open, and closes it only when Cagentic has ended.
_PIPE_PATIENCE = 3.0


class _Piped:
    """The text that comes through the pipe with a question: `git diff | cagentic -p "…"`.

    It was left alone, without a word, so the model answered about a diff it had never seen. Read
    from the start on, while the model is being looked for, so that waiting costs little.
    """

    def __init__(self) -> None:
        self._began = time.monotonic()
        self._caught = processes.Capture()
        self._begun, self._over = threading.Event(), threading.Event()
        self._text = True  # until a piece comes that is none
        try:
            source = None if ui.keyboard_attached() or sys.stdin is None else sys.stdin.fileno()
        except (OSError, ValueError):
            source = None  # closed, or not one to read from
        if source is None:
            self._begun.set()
            self._over.set()
        else:
            threading.Thread(target=self._read, args=(source,), daemon=True).start()

    def _read(self, source: int) -> None:
        # Not through sys.stdin: a thread that still waits in there at the end crashes Python.
        try:
            while block := os.read(source, 65536):
                self._text = self._text and b"\0" not in block
                self._caught.add(block)
                self._begun.set()
        except OSError:
            pass  # the other program is gone; what it wrote counts
        self._begun.set()
        self._over.set()

    def text(self) -> str:
        """All of it, "" if there is none. Raises ValueError when it isn't text."""
        if not self._begun.wait(max(0.0, self._began + _PIPE_PATIENCE - time.monotonic())):
            # Somebody at a terminal typed that pipe, and tests or a build take their time. In a
            # script it may just as well be one that is only open.
            if not (sys.stderr and sys.stderr.isatty()):
                ui.warn(
                    f"Nothing came through the pipe within {_PIPE_PATIENCE:.0f} s, so the question "
                    f"goes without it. If there is nothing to pass on, add: < {os.devnull}"
                )
                return ""
            ui.meta("waiting for what comes through the pipe · Ctrl-C stops")
        while not self._over.wait(0.5):
            pass  # in short waits: on Windows Ctrl-C can't end a long one
        if not self._text:
            raise ValueError(
                "What came through the pipe isn't text. Name the file in the question instead, "
                "like @photo.png"
            )
        return self._caught.text().strip("\n")


def _run_terminal(options: RuntimeOptions) -> int:
    """Settle which model this run talks to and get its engine going, then run it.

    A chat used to open on any name at all, installed or not, and then every message failed. When
    nothing was running the program waited ten seconds, said "Is `ollama serve` running?" and quit.
    """
    if options.prompt is not None:
        options.piped = _Piped()
    try:
        return _choose_and_run(options)
    finally:
        terminal_models.close()


def _choose_and_run(options: RuntimeOptions) -> int:
    if options.host:
        # Everything that talks to Ollama reads the variable before the settings, so on a computer
        # that has one, --host did nothing.
        os.environ["OLLAMA_HOST"] = options.host
    cfg = config.load()
    variable = os.environ.get("CAGENTIC_MODEL", "").strip()
    ask = options.prompt is None and sys.stdin.isatty()
    workspace = (options.cwd or Path(".")).expanduser()
    try:
        spec, chosen = model_choice.prepare(
            cfg,
            named=options.model or variable,
            project=model_choice.project_model(workspace),
            ask=ask,
        )
    except model_choice.Unusable as exc:
        message = str(exc)
        if variable and not options.model:
            message += " CAGENTIC_MODEL names it."
        message = model_choice.in_one_line(message, exc.outside)
        ui.error(message)
        if options.result is not None:
            options.result["error"] = message
        if options.stream_json:
            print(json.dumps({"kind": "error", "text": message}), file=options.stream_sink)
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
        ui.info("No model chosen.")
        return 1
    if chosen and not options.dry_run:
        cfg["model"] = spec
        try:
            _save_settings(cfg, "model")
        except (OSError, TypeError, ValueError) as exc:
            ui.warn(f"The choice couldn't be saved: {exc}")
    options.model = spec
    return _run_runtime(options)


def _run_stream_json(options: RuntimeOptions) -> int:
    """Run one prompt with stdout reserved for newline-delimited JSON events.

    Start-up is chatty — a browser-bridge port clash, a model-capability
    warning — and every one of those lines used to land on stdout, where it
    corrupted the stream the caller was piping into `jq`. Human-facing output
    is redirected to stderr for the whole run; only events reach stdout.
    """
    options.stream_json = True
    options.stream_sink = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        return _run_terminal(options)


def _run_json(options: RuntimeOptions) -> int:
    result: dict[str, Any] = {}
    options.result, options.answer_apart = result, True
    code, events, errors = _capture_operation(lambda: _run_terminal(options))
    result.setdefault("ok", code == 0)
    result["exit_code"] = code
    if events:
        result["events"] = events
    if errors:
        result["errors"] = errors
        if code:
            result.setdefault("error", errors[-1])
    _json(result)
    return code


def _prepare_setup(
    cfg: dict,
    *,
    model: str | None,
    name: str | None,
    workspace_roots: tuple[Path, ...],
    lan: bool | None,
) -> tuple[dict, list[str]]:
    working = copy.deepcopy(cfg)
    changes: list[str] = []
    if model is not None:
        working["model"] = model
        changes.append("model")
    if name is not None:
        working["user_name"] = name
        changes.append("user_name")
    if workspace_roots:
        config.set_value(
            working,
            "gateway.workspace_roots",
            [str(path.resolve()) for path in workspace_roots],
        )
        changes.append("gateway.workspace_roots")
    if lan is not None:
        config.set_value(working, "gateway.lan", lan)
        changes.append(
            "gateway.lan" + (" (unencrypted: anyone on the network can read it)" if lan else "")
        )
        if lan and not config.get_value(working, "gateway.token"):
            import secrets

            config.set_value(working, "gateway.token", secrets.token_urlsafe(32))
            changes.append("gateway.token (generated)")
    return working, changes


def _save_setup(
    cfg: dict,
    changes: list[str],
    *,
    dry_run: bool,
    output_format: str,
    warning: str = "",
) -> int:
    payload = {
        "ok": True,
        "dry_run": dry_run,
        "config": str(config.config_path()),
        "changes": changes,
    }
    if warning and output_format == "json":
        payload["warning"] = warning
    elif warning:
        ui.warn(warning)
    if dry_run:
        if output_format == "json":
            _json(payload)
        else:
            ui.info(
                "dry run: would update "
                + ", ".join(changes)
                + f" in {config.config_path()} · no settings changed"
            )
        return 0
    try:
        config.save(cfg)
    except (OSError, TypeError, ValueError) as exc:
        message = f"could not save setup: {exc}; no settings were changed"
        if output_format == "json":
            _json({"ok": False, "error": message})
        else:
            ui.error(message)
        return 1
    if output_format == "json":
        _json(payload)
    else:
        ui.info(f"saved {', '.join(changes)} to {config.config_path()}")
    return 0


class SuggestingGroup(click.Group):
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        import difflib

        match = difflib.get_close_matches(cmd_name, self.list_commands(ctx), n=1, cutoff=0.5)
        if match:
            ctx.fail(f"No such command '{cmd_name}'. Did you mean '{match[0]}'?")
        return None


_DEBUG_ACTIVE = False


@click.group(
    cls=SuggestingGroup,
    invoke_without_command=True,
    no_args_is_help=False,
    subcommand_metavar="[COMMAND] [ARGS]...",
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100},
    epilog=(
        "\b\nExamples:\n"
        "  cagentic\n"
        '  cagentic run "summarize @notes.md"\n'
        "  cagentic doctor --format json\n"
        "  cagentic compact SESSION --dry-run"
    ),
)
@click.option(
    "--debug",
    is_flag=True,
    help="Show Python tracebacks for unexpected internal errors.",
)
@click.version_option(
    __version__,
    "-V",
    "--version",
    prog_name="cagentic",
    message="%(prog)s %(version)s",
)
@click.option(
    "-p",
    "--prompt",
    callback=_nonempty,
    help="Send one prompt, with the text that is piped in, and exit.",
)
@_runtime_options
@click.option("--doctor", is_flag=True, help="Run diagnostics and exit.")
@click.option("--sessions", is_flag=True, help="List saved conversations and exit.")
@click.option("--search", metavar="TEXT", callback=_nonempty, help="Search saved conversations.")
@click.option("--context", "context_ref", metavar="SESSION", help="Show session token usage.")
@click.option("--compact", "compact_ref", metavar="SESSION", help="Compact a saved session.")
@click.option("--setup", is_flag=True, help="Run the guided setup wizard.")
@click.option("--login", "login_service", type=SERVICE, help="Save a service key securely.")
@click.option("--logout", "logout_service", type=SERVICE, help="Remove a saved service key.")
@click.option(
    "--token-stdin",
    is_flag=True,
    help="Read the key for --login from standard input instead of a hidden prompt.",
)
@click.option("--completion", type=SHELL, help="Print a shell completion script.")
@click.option("--reset-config", is_flag=True, help="Remove saved settings and exit.")
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    metavar="0..1",
    default=0.9,
    show_default=True,
    help="Compaction target as a fraction of the context window.",
)
@click.option(
    "--workspace-root",
    "workspace_roots",
    multiple=True,
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
        path_type=Path,
    ),
    metavar="DIR",
    help="Allowed gateway root for --setup; repeat for multiple roots.",
)
@click.option("--lan/--no-lan", default=None, help="Enable or disable LAN access in --setup.")
@click.option("--dry-run", is_flag=True, help="Preview mutations without saving changes.")
@click.option("--json", "json_output", is_flag=True, help="Emit machine-readable JSON.")
@click.option(
    "--format",
    "output_format",
    type=OUTPUT_FORMAT,
    default=None,
    help="Choose text or machine-readable JSON output.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    debug: bool,
    prompt: str | None,
    model: str | None,
    host: str | None,
    cwd: Path | None,
    temperature: float | None,
    name: str | None,
    yolo: bool | None,
    continue_last: bool,
    resume_id: str | None,
    allowed_tools: str | None,
    disallowed_tools: str | None,
    permission_mode: str | None,
    append_system_prompt: str | None,
    doctor: bool,
    sessions: bool,
    search: str | None,
    context_ref: str | None,
    compact_ref: str | None,
    setup: bool,
    login_service: str | None,
    logout_service: str | None,
    token_stdin: bool,
    completion: str | None,
    reset_config: bool,
    threshold: float,
    workspace_roots: tuple[Path, ...],
    lan: bool | None,
    dry_run: bool,
    json_output: bool,
    output_format: str | None,
) -> int | None:
    """Local-first AI assistant for terminal work, memory, and automation."""
    global _DEBUG_ACTIVE
    _DEBUG_ACTIVE = debug
    # Route package logging to a file before anything can log. Without this,
    # Python's lastResort handler prints every warning + traceback to stderr,
    # straight into the middle of the assistant's reply.
    _logs.setup(debug=debug)
    root_mode_requested = any(
        (
            prompt is not None,
            doctor,
            sessions,
            search is not None,
            context_ref is not None,
            compact_ref is not None,
            setup,
            login_service is not None,
            logout_service is not None,
            completion is not None,
            reset_config,
        )
    )
    if ctx.invoked_subcommand is not None:
        if root_mode_requested:
            raise click.UsageError("do not combine a compatibility flag with a subcommand")
        return None
    threshold_source = ctx.get_parameter_source("threshold")
    if (
        threshold_source is not None
        and threshold_source.name == "COMMANDLINE"
        and context_ref is None
        and compact_ref is None
    ):
        raise click.UsageError("--threshold requires --context SESSION or --compact SESSION")
    return _run_classic_cli(
        prompt=prompt,
        model=model,
        host=host,
        cwd=cwd,
        temperature=temperature,
        name=name,
        yolo=yolo,
        continue_last=continue_last,
        resume_id=resume_id,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        permission_mode=permission_mode,
        append_system_prompt=append_system_prompt,
        doctor=doctor,
        list_sessions=sessions,
        search=search,
        context_ref=context_ref,
        compact_ref=compact_ref,
        setup=setup,
        login_service=login_service,
        logout_service=logout_service,
        token_stdin=token_stdin,
        completion=completion,
        reset_config=reset_config,
        threshold=threshold,
        workspace_roots=workspace_roots,
        lan=lan,
        dry_run=dry_run,
        json_output=json_output,
        output_format=output_format,
    )


@cli.command("chat")
@_runtime_options
@_dry_run_option
def chat_command(
    model: str | None,
    host: str | None,
    cwd: Path | None,
    temperature: float | None,
    name: str | None,
    yolo: bool | None,
    continue_last: bool,
    resume_id: str | None,
    allowed_tools: str | None,
    disallowed_tools: str | None,
    permission_mode: str | None,
    append_system_prompt: str | None,
    dry_run: bool,
) -> int:
    """Start an explicitly interactive terminal session."""
    return _run_terminal(
        RuntimeOptions(
            mode="chat",
            model=model,
            host=host,
            cwd=cwd,
            temperature=temperature,
            name=name,
            yolo=yolo,
            dry_run=dry_run,
            continue_last=continue_last,
            resume_id=resume_id,
            allowed_tools=allowed_tools,
            disallowed_tools=disallowed_tools,
            permission_mode=permission_mode,
            append_system_prompt=append_system_prompt,
        )
    )


@cli.command("run")
@click.argument("prompt", callback=_nonempty)
@_runtime_options
@_dry_run_option
@_format_option
def run_command(
    prompt: str,
    model: str | None,
    host: str | None,
    cwd: Path | None,
    temperature: float | None,
    name: str | None,
    yolo: bool | None,
    continue_last: bool,
    resume_id: str | None,
    allowed_tools: str | None,
    disallowed_tools: str | None,
    permission_mode: str | None,
    append_system_prompt: str | None,
    dry_run: bool,
    output_format: str,
) -> int:
    """Send PROMPT once, with the text that is piped in; use -- before prompts beginning with '-'."""
    options = RuntimeOptions(
        mode="run",
        model=model,
        host=host,
        cwd=cwd,
        temperature=temperature,
        name=name,
        yolo=yolo,
        prompt=prompt,
        dry_run=dry_run,
        continue_last=continue_last,
        resume_id=resume_id,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        permission_mode=permission_mode,
        append_system_prompt=append_system_prompt,
    )
    if output_format == "stream-json":
        return _run_stream_json(options)
    return _run_json(options) if output_format == "json" else _run_text(options)


@cli.command("doctor")
@_format_option
def doctor_command(output_format: str) -> int:
    """Run installation and connectivity diagnostics."""
    from .diagnostics import run

    report = run(config.load())
    if output_format == "json":
        _json(report)
    else:
        print()
        ui.heading("Diagnostics")
        print()
        for check in report["checks"]:
            ui.list_item(
                check["name"],
                detail=check["detail"],
                marker="✓" if check["ok"] else "×",
                active=bool(check["ok"]),
            )
    return 0 if report["ok"] else 1


@cli.command("sessions")
@_format_option
def sessions_command(output_format: str) -> int:
    """List saved conversations without starting a model."""
    rows = sessions.list_all()
    if output_format == "json":
        _json({"ok": True, "sessions": rows})
    else:
        _print_sessions()
    return 0


@cli.command("search")
@click.argument("query", callback=_nonempty)
@_format_option
def search_command(query: str, output_format: str) -> int:
    """Search saved conversation titles and messages for QUERY."""
    found = _search_sessions(query)
    if output_format == "json":
        _json({"ok": True, "query": query, "sessions": found})
    elif not found:
        ui.info("no matching conversations")
    else:
        print()
        ui.heading("Search results")
        print()
        for item in found:
            ui.list_item(item["title"], detail=item["id"])
    return 0


@cli.command("context")
@click.argument("session_ref", metavar="SESSION")
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    default=0.9,
    show_default=True,
    help="Fraction of the context window used as the compaction target.",
)
@_format_option
def context_command(session_ref: str, threshold: float, output_format: str) -> int:
    """Show token usage for SESSION."""
    cfg = config.load()
    return _print_context(
        session_ref,
        threshold,
        as_json=output_format == "json",
        context_limit=command_utils.context_window(cfg),
    )


@cli.command("compact")
@click.argument("session_ref", metavar="SESSION")
@click.option(
    "--threshold",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    default=0.9,
    show_default=True,
    help="Fraction of the context window used as the compaction target.",
)
@_dry_run_option
@_format_option
def compact_command(
    session_ref: str,
    threshold: float,
    dry_run: bool,
    output_format: str,
) -> int:
    """Compact older messages in SESSION while retaining recent turns."""
    cfg = config.load()
    return _print_context(
        session_ref,
        threshold,
        compact=True,
        dry_run=dry_run,
        as_json=output_format == "json",
        context_limit=command_utils.context_window(cfg),
    )


@cli.command("setup")
@click.option("--model", callback=_model_value, metavar="MODEL", help="Model to persist.")
@click.option("--name", callback=_nonempty, metavar="NAME", help="Name to persist.")
@click.option(
    "--workspace-root",
    "workspace_roots",
    multiple=True,
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
        path_type=Path,
    ),
    metavar="DIR",
    help="Allowed gateway workspace root; repeat for multiple roots.",
)
@click.option("--lan/--no-lan", default=None, help="Enable or disable LAN gateway access.")
@click.option(
    "--interactive",
    is_flag=True,
    help="Prompt for setup values instead of requiring flags.",
)
@_dry_run_option
@_format_option
def setup_command(
    model: str | None,
    name: str | None,
    workspace_roots: tuple[Path, ...],
    lan: bool | None,
    interactive: bool,
    dry_run: bool,
    output_format: str,
) -> int:
    """Persist configuration; use --interactive to opt into prompts."""
    cfg, changes = _prepare_setup(
        config.load(),
        model=model,
        name=name,
        workspace_roots=workspace_roots,
        lan=lan,
    )
    if interactive:
        if output_format == "json":
            raise click.UsageError("--interactive cannot be combined with --format json")
        try:
            return 0 if _setup_wizard(cfg, named=model, dry_run=dry_run) else 1
        except EOFError:
            ui.error("setup input ended; no settings were changed")
            return 1
        except KeyboardInterrupt:
            print()
            ui.warn("setup cancelled; no settings were changed")
            return 1
    if not changes:
        raise click.UsageError(
            "pass at least one setup option, or use --interactive to be prompted"
        )
    warning = ""
    if model is not None:
        try:
            with contextlib.redirect_stdout(sys.stderr):  # where the look is shown
                cfg["model"], warning = model_choice.for_later(model, cfg)
        except model_choice.CannotChat as exc:
            message = f"{model_choice.in_one_line(exc, exc.outside)}. No settings were changed"
            if output_format == "json":
                _json({"ok": False, "error": message})
            else:
                ui.error(message)
            return 1
    return _save_setup(cfg, changes, dry_run=dry_run, output_format=output_format, warning=warning)


@cli.command("login")
@click.argument("service", type=SERVICE)
@click.option(
    "--prompt",
    "prompt_for_key",
    is_flag=True,
    help="Read the key from a hidden interactive prompt.",
)
@click.option(
    "--token-stdin",
    is_flag=True,
    help="Read the key from standard input for automation.",
)
@_dry_run_option
@_format_option
def login_command(
    service: str,
    prompt_for_key: bool,
    token_stdin: bool,
    dry_run: bool,
    output_format: str,
) -> int:
    """Securely save credentials for SERVICE."""
    if prompt_for_key and token_stdin:
        raise click.UsageError("choose exactly one of --prompt or --token-stdin")
    if dry_run:
        return _credential_mode(
            config.load(),
            service,
            login=True,
            secret="dry-run-placeholder",
            dry_run=True,
            as_json=output_format == "json",
        )
    if not prompt_for_key and not token_stdin:
        raise click.UsageError("choose exactly one of --prompt or --token-stdin")
    if prompt_for_key and output_format == "json":
        raise click.UsageError("--prompt cannot be combined with --format json; use --token-stdin")
    if prompt_for_key:
        import getpass

        try:
            secret = getpass.getpass(f"{service} key: ")
        except (EOFError, KeyboardInterrupt):
            ui.error("login cancelled; no settings were changed")
            return 1
    else:
        # sys.stdin, not click.get_text_stream: that helper is deprecated and
        # goes away in Click 9, and current typeshed already resolves it to
        # `object`, which fails mypy in CI.
        secret = sys.stdin.read()
    return _credential_mode(
        config.load(),
        service,
        login=True,
        secret=secret,
        dry_run=dry_run,
        as_json=output_format == "json",
    )


@cli.command("logout")
@click.argument("service", type=SERVICE)
@_dry_run_option
@_format_option
def logout_command(service: str, dry_run: bool, output_format: str) -> int:
    """Remove saved credentials for SERVICE."""
    return _credential_mode(
        config.load(),
        service,
        login=False,
        dry_run=dry_run,
        as_json=output_format == "json",
    )


@cli.command("completion")
@click.argument("shell", type=SHELL)
def completion_command(shell: str) -> int:
    """Print a parser-derived completion script for SHELL."""
    from .completion import script

    click.echo(script(shell))
    return 0


@cli.group("config", no_args_is_help=True)
def config_group() -> None:
    """Manage persistent CLI configuration."""


@config_group.command("reset")
@_dry_run_option
@_format_option
def config_reset_command(dry_run: bool, output_format: str) -> int:
    """Remove saved settings while preserving conversations and notes."""
    return _reset_config(dry_run, output_format)


def _reset_config(dry_run: bool, output_format: str) -> int:
    path = config.config_path()
    payload = {
        "ok": True,
        "dry_run": dry_run,
        "action": "reset-config",
        "path": str(path),
        "existed": path.exists(),
        "preserved": ["conversations", "notes", "reminders"],
    }
    if dry_run:
        if output_format == "json":
            _json(payload)
        else:
            ui.info(f"dry run: would remove {path} · conversations and notes remain")
        return 0
    try:
        path.unlink(missing_ok=True)
        # The copy load() falls back on: left behind, it would keep the API keys.
        config.backup_path().unlink(missing_ok=True)
    except OSError as exc:
        message = f"could not reset config: {exc}; existing settings were preserved"
        if output_format == "json":
            _json({"ok": False, "error": message})
        else:
            ui.error(message)
        return 1
    if output_format == "json":
        _json(payload)
    elif payload["existed"]:
        ui.info(f"removed {path}; conversations and notes were preserved")
    else:
        ui.info("no saved config to reset")
    return 0


def _run_classic_cli(
    *,
    prompt: str | None,
    model: str | None,
    host: str | None,
    cwd: Path | None,
    temperature: float | None,
    name: str | None,
    yolo: bool | None,
    continue_last: bool,
    resume_id: str | None,
    allowed_tools: str | None,
    disallowed_tools: str | None,
    permission_mode: str | None,
    append_system_prompt: str | None,
    doctor: bool,
    list_sessions: bool,
    search: str | None,
    context_ref: str | None,
    compact_ref: str | None,
    setup: bool,
    login_service: str | None,
    logout_service: str | None,
    token_stdin: bool,
    completion: str | None,
    reset_config: bool,
    threshold: float,
    workspace_roots: tuple[Path, ...],
    lan: bool | None,
    dry_run: bool,
    json_output: bool,
    output_format: str | None,
) -> int:
    """Dispatch the familiar flag-driven interface through validated Click options."""
    if json_output and output_format not in (None, "json"):
        raise click.UsageError("--json cannot be combined with --format text")
    selected_format = "json" if json_output else output_format or "text"

    modes = [
        ("-p/--prompt", prompt is not None),
        ("--doctor", doctor),
        ("--sessions", list_sessions),
        ("--search", search is not None),
        ("--context", context_ref is not None),
        ("--compact", compact_ref is not None),
        ("--setup", setup),
        ("--login", login_service is not None),
        ("--logout", logout_service is not None),
        ("--completion", completion is not None),
        ("--reset-config", reset_config),
    ]
    selected_modes = [label for label, enabled in modes if enabled]
    if len(selected_modes) > 1:
        raise click.UsageError("choose one mode at a time: " + ", ".join(selected_modes))
    selected_mode = selected_modes[0] if selected_modes else None

    runtime_overrides = [
        ("--model", model is not None),
        ("--host", host is not None),
        ("--cwd", cwd is not None),
        ("--temperature", temperature is not None),
        ("--name", name is not None),
        ("--yolo/--no-yolo", yolo is not None),
    ]
    if selected_mode not in (None, "-p/--prompt", "--setup"):
        incompatible = [label for label, supplied in runtime_overrides if supplied]
        if incompatible:
            raise click.UsageError(f"{', '.join(incompatible)} cannot be used with {selected_mode}")
    if setup:
        setup_incompatible = [
            label
            for label, supplied in runtime_overrides
            if supplied and label not in ("--model", "--name")
        ]
        if setup_incompatible:
            raise click.UsageError(f"{', '.join(setup_incompatible)} cannot be used with --setup")
    if dry_run and selected_mode in (
        "--doctor",
        "--sessions",
        "--search",
        "--context",
        "--completion",
    ):
        raise click.UsageError(f"--dry-run has no effect with {selected_mode}")
    if token_stdin and login_service is None:
        raise click.UsageError("--token-stdin requires --login SERVICE")
    if (workspace_roots or lan is not None) and not setup:
        raise click.UsageError("--workspace-root and --lan/--no-lan require --setup")

    if completion is not None:
        if selected_format == "json":
            raise click.UsageError("--completion emits shell source and cannot use JSON output")
        from .completion import script

        click.echo(script(completion))
        return 0

    if reset_config:
        return _reset_config(dry_run, selected_format)

    cfg = config.load()

    if setup:
        if selected_format == "json":
            raise click.UsageError("--setup is interactive; omit --json/--format json")
        prepared, _changes = _prepare_setup(
            cfg,
            model=model,
            name=name,
            workspace_roots=workspace_roots,
            lan=lan,
        )
        try:
            return 0 if _setup_wizard(prepared, named=model, dry_run=dry_run) else 1
        except EOFError:
            ui.error("setup input ended; no settings were changed")
            return 1
        except KeyboardInterrupt:
            print()
            ui.warn("setup cancelled; no settings were changed")
            return 1

    if doctor:
        from .diagnostics import run

        report = run(cfg)
        if selected_format == "json":
            _json(report)
        else:
            print()
            ui.heading("Diagnostics")
            print()
            for check in report["checks"]:
                ui.list_item(
                    check["name"],
                    detail=check["detail"],
                    marker="✓" if check["ok"] else "×",
                    active=bool(check["ok"]),
                )
        return 0 if report["ok"] else 1

    if list_sessions:
        rows = sessions.list_all()
        if selected_format == "json":
            _json({"ok": True, "sessions": rows})
        else:
            _print_sessions()
        return 0

    if search is not None:
        found = _search_sessions(search)
        if selected_format == "json":
            _json({"ok": True, "query": search, "sessions": found})
        elif not found:
            ui.info("no matching conversations")
        else:
            print()
            ui.heading("Search results")
            print()
            for item in found:
                ui.list_item(item["title"], detail=item["id"])
        return 0

    if context_ref is not None or compact_ref is not None:
        session_ref = compact_ref or context_ref or ""
        return _print_context(
            session_ref,
            threshold,
            compact=compact_ref is not None,
            dry_run=dry_run,
            as_json=selected_format == "json",
            context_limit=command_utils.context_window(cfg),
        )

    if login_service is not None:
        if dry_run:
            secret = "dry-run-placeholder"
        elif token_stdin:
            secret = sys.stdin.read()
        else:
            import getpass

            try:
                secret = getpass.getpass(f"{login_service} key: ")
            except (EOFError, KeyboardInterrupt):
                ui.error("login cancelled; no settings were changed")
                return 1
        return _credential_mode(
            cfg,
            login_service,
            login=True,
            secret=secret,
            dry_run=dry_run,
            as_json=selected_format == "json",
        )

    if logout_service is not None:
        return _credential_mode(
            cfg,
            logout_service,
            login=False,
            dry_run=dry_run,
            as_json=selected_format == "json",
        )

    if name and not dry_run:
        persisted = copy.deepcopy(cfg)
        config.set_value(persisted, "user_name", name)
        try:
            config.save(persisted)
        except (OSError, TypeError, ValueError) as exc:
            message = f"could not save name: {exc}; no settings were changed"
            if selected_format == "json":
                _json({"ok": False, "error": message})
            else:
                ui.error(message)
            return 1

    options = RuntimeOptions(
        mode="run" if prompt is not None else "chat",
        model=model,
        host=host,
        cwd=cwd,
        temperature=temperature,
        name=name,
        yolo=yolo,
        prompt=prompt,
        dry_run=dry_run,
        continue_last=continue_last,
        resume_id=resume_id,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        permission_mode=permission_mode,
        append_system_prompt=append_system_prompt,
    )
    if selected_format == "stream-json" and prompt is None:
        raise click.UsageError("--format stream-json needs -p/--prompt")
    if prompt is not None and selected_format == "stream-json":
        return _run_stream_json(options)
    if prompt is not None and selected_format == "json":
        return _run_json(options)
    if prompt is None and selected_format == "json":
        raise click.UsageError("interactive mode cannot emit JSON; use -p PROMPT")
    return _run_text(options)


def _json_requested(argv: list[str] | None) -> bool:
    """Detect an explicit JSON request without trying to parse Click's argv twice."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    for index, token in enumerate(tokens):
        if token == "--":
            break
        if token == "--json":
            return True
        if token == "--format" and index + 1 < len(tokens):
            return tokens[index + 1].casefold() == "json"
        if token.startswith("--format="):
            return token.partition("=")[2].casefold() == "json"
    return False


def _json_error(message: str, exit_code: int, context: click.Context | None = None) -> None:
    payload: dict[str, Any] = {"ok": False, "error": message, "exit_code": exit_code}
    if context is not None:
        payload["usage"] = context.get_usage().strip()
    _json(payload)


# Click grew NoArgsIsHelpError in 8.2, which dropped Python 3.9 — so on 3.9 the
# name is absent and naming it in an `except` clause raises AttributeError while
# handling some *other* error, turning every usage error into a crash. An empty
# tuple is a valid except target that matches nothing.
_NO_ARGS_IS_HELP = getattr(click.exceptions, "NoArgsIsHelpError", ())


def _nobody_reads(exc: OSError) -> bool:
    """Whether the output has nowhere to go any more: a closed window, or `| more` and then q."""
    if exc.filename is not None:
        return False  # about a file, not about the terminal
    # Windows calls writing to such a pipe an invalid argument.
    gone = {errno.EPIPE, errno.EIO, *([errno.EINVAL] if os.name == "nt" else [])}
    return exc.errno in gone


def _leave_quietly() -> int:
    """End without a word: there is nobody to say it to, and saying it fails again."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        nowhere = os.open(os.devnull, os.O_WRONLY)
        for stream in (sys.stdout, sys.stderr):
            os.dup2(nowhere, stream.fileno())
    return 1


def main(argv: list[str] | None = None) -> int:
    """Run the Click app and convert every failure into a stable exit code."""
    global _DEBUG_ACTIVE
    _DEBUG_ACTIVE = False
    # Configure logging up front too: Click can fail before cli() runs, and a
    # crash during option parsing must not dump a traceback into the terminal.
    _logs.setup(debug="--debug" in (argv if argv is not None else sys.argv[1:]))
    json_output = _json_requested(argv)
    try:
        result = cli.main(args=argv, prog_name="cagentic", standalone_mode=False)
        return int(result or 0)
    except _NO_ARGS_IS_HELP as exc:
        if exc.ctx is not None:
            click.echo(exc.ctx.get_help())
        return 2
    except click.UsageError as exc:
        if json_output:
            _json_error(exc.format_message(), 2, exc.ctx)
            return 2
        if exc.ctx is not None:
            click.echo(exc.ctx.get_usage(), err=True)
        ui.error(exc.format_message())
        click.echo("  Run the command with --help for valid syntax.", err=True)
        return 2
    except click.ClickException as exc:
        if json_output:
            _json_error(exc.format_message(), 1)
            return 1
        ui.error(exc.format_message())
        return 1
    except click.Abort:
        if json_output:
            _json_error("cancelled", 1)
            return 1
        ui.error("cancelled")
        return 1
    except KeyboardInterrupt:
        if json_output:
            _json_error("interrupted", 1)
            return 1
        ui.error("interrupted")
        return 1
    except storage.InUse as exc:  # says what to do, and there is nothing in it to debug
        if json_output:
            _json_error(str(exc), 1)
            return 1
        ui.error(str(exc))
        return 1
    except Exception as exc:
        if isinstance(exc, OSError) and _nobody_reads(exc):
            return _leave_quietly()
        if _DEBUG_ACTIVE:
            raise
        if json_output:
            _json_error(f"unexpected {type(exc).__name__}: {exc}", 1)
            return 1
        ui.error(f"unexpected {type(exc).__name__}: {exc}")
        click.echo("  Re-run with 'cagentic --debug …' to see the traceback.", err=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
