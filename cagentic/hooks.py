"""Lifecycle hooks — config-declared command handlers fired on agent events.

Mirrors the Claude Code model: each event maps to a list of handlers in
config.json under ``"hooks"``::

    {"PreToolUse": [{"command": "./check.sh", "timeout": 10, "matcher": "run_bash"}]}

A handler runs in the chat's folder and gets the event as JSON on stdin; exit
codes drive allow/deny for the gating events (``PreToolUse``,
``UserPromptSubmit``):

    0           allow   (stdout, if any, is surfaced to the model as context)
    1           allow   (stdout surfaced to the model as a warning note)
    2           deny    (stderr shown to the user; the tool call / prompt is blocked)
    other / timeout / failure   allow   (hooks must never break the agent loop)

A hook that couldn't do its work allows as well, but not silently: the caller
gets a sentence for the person. A guard that isn't there looks exactly like one
that had nothing to say.

A hook written for Claude Code works as it is: the commands in a group with a
``matcher``, its names for the tools and the fields, a ``"deny"`` printed as
JSON. That form used to be skipped without a word, so a guard that somebody had
copied over was never asked.

Only ``command`` handlers are implemented; ``problems()`` names the others.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from . import processes

logger = logging.getLogger(__name__)

# Events whose handlers can gate execution via exit code 2.
GATING_EVENTS = {"PreToolUse", "UserPromptSubmit"}

# Every recognised event — used by /hooks listing and config defaults.
EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "Notification",
)

# What Claude Code calls these tools, for a matcher and a script written for it.
_THEIRS = {
    "run_bash": "Bash",
    "bash_async": "Bash",
    "powershell": "PowerShell",
    "read_file": "Read",
    "write_file": "Write",
    "edit_file": "Edit",
    "replace_lines": "Edit",
    "multi_edit": "Edit MultiEdit",
    "notebook_edit": "NotebookEdit",
    "list_dir": "LS",
    "glob": "Glob",
    "grep": "Grep",
    "web_fetch": "WebFetch",
    "web_search": "WebSearch",
    "deep_research": "WebSearch",
    "todo_write": "TodoWrite",
    "agent_call": "Task Agent",
    "agent_call_async": "Task Agent",
}

# What a hook says goes into the chat, and one that prints a whole log filled it.
_MAX_WORDS = 4000


class Hook(NamedTuple):
    command: str
    timeout: object = 10
    matcher: str = ""


def _read(cfg: dict | None) -> tuple[dict[str, list[Hook]], list[str]]:
    """({event: its hooks}, what is wrong with the rest) of "hooks" in config.json."""
    declared = (cfg or {}).get("hooks") or {}
    found: dict[str, list[Hook]] = {event: [] for event in EVENTS}
    if not isinstance(declared, dict):
        return found, ['"hooks" must hold the events by name']
    wrong: list[str] = []
    for event, entries in declared.items():
        if event not in found:
            wrong.append(f"there is no event called {event}")
            continue
        for entry in entries if isinstance(entries, list) else [entries]:
            entry = entry if isinstance(entry, dict) else {}
            group = entry.get("hooks")
            for one in group if isinstance(group, list) else [entry]:
                command = one.get("command") if isinstance(one, dict) else None
                if command and isinstance(command, str):
                    matcher = str(entry.get("matcher") or "")
                    found[event].append(Hook(command, one.get("timeout", 10), matcher))
                else:
                    wrong.append(f'an entry under {event} has no "command"')
    if found["Notification"]:
        wrong.append("Notification hooks are not run yet")
    return found, list(dict.fromkeys(wrong))


def _names(tool: str, args: dict) -> list[str]:
    """What a matcher can call a tool: by Claude Code's name for it, or ours."""
    if tool == "mcp_call":
        return [f"mcp__{args.get('server')}__{args.get('tool')}", tool]
    return [*_THEIRS.get(tool, "").split(), tool]


def _fits(matcher: str, names: list[str]) -> bool:
    if matcher in ("", "*"):
        return True
    if re.fullmatch(r"[\w\s|-]+", matcher):
        return any(part.strip() in names for part in matcher.split("|"))
    try:
        return any(re.search(matcher, name) for name in names)
    except re.error:
        return True  # a guard that nobody can read watches everything, rather than nothing


def _the_file(path: str, folder: str) -> str:
    """Where the tool goes with that path. A guard for ~/.ssh was told of a file in the project,
    in a folder called "~"."""
    from .tools import _resolve

    try:
        return os.path.normpath(_resolve(path, Path(folder)))
    except (OSError, ValueError, RuntimeError):
        return os.path.normpath(os.path.join(folder, path))


def _told(event: str, payload: dict, names: list[str]) -> str:
    """The event as JSON: our fields, and the same under Claude Code's names."""
    folder, args = str(payload.get("workspace") or ""), payload.get("args")
    told = {**payload, "hook_event_name": event, "cwd": folder}
    if names and isinstance(args, dict):
        told["tool_name"], told["tool_input"] = names[0], dict(args)
        if isinstance(path := args.get("path"), str):
            told["tool_input"]["file_path"] = _the_file(path, folder)
        if names[-1] == "mcp_call":
            told["tool_input"] = args.get("arguments") or {}
    if "result" in payload:
        told["tool_response"] = payload["result"]
    return json.dumps(told)


def _run_command(hook: Hook, told: str, folder: str, stop: Callable[[], bool] | None) -> dict:
    """What came of one hook. `trouble` is why it couldn't do its work, or ""."""
    try:
        # Coerced in here, not at the call site. A config carrying
        # {"timeout": "ten"} used to raise ValueError out of run_event, past
        # decision() (which has no guard of its own, unlike emit), and into
        # the turn — breaking the one thing this module promises, that a hook
        # can never be the reason the agent stops working.
        seconds = float(hook.timeout)  # type: ignore[arg-type]  # any config value
    except (TypeError, ValueError):
        logger.warning("hook timeout %r is not a number; using 10s", hook.timeout)
        seconds = 10.0
    env = {**processes.child_environment(), "CLAUDE_PROJECT_DIR": folder}
    if os.name == "nt":
        # `node check.js` is not to find a node.exe that a project brought along.
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    done = {"exit": -1, "stdout": "", "stderr": "", "timed_out": False, "trouble": ""}
    try:
        # Not subprocess.run: past its time limit that ended the shell and then, on
        # Windows, waited for whatever the hook had started, so it was no limit at all.
        proc = processes.Command(hook.command, shell=True, cwd=folder, input=told, env=env).wait(
            seconds, stop
        )
        code, said = proc.returncode, proc.stderr.strip()
        done.update(exit=code, stdout=proc.stdout, stderr=proc.stderr)
        # 1 is a warning on stdout. It is also how a script that crashed ends, and in cmd.exe one
        # that isn't there.
        if code not in (0, 1, 2) or (code == 1 and said and not proc.stdout.strip()):
            why = said.splitlines()[-1][:300] if said else f"exit code {code}"
            done["trouble"] = f"ended with an error ({why})"
    except subprocess.TimeoutExpired as e:
        done.update(stdout=str(e.stdout or ""), stderr=str(e.stderr or ""), timed_out=True)
        done["trouble"] = processes.timed_out(seconds)
    except processes.Stopped:
        pass
    except Exception as e:  # never raise out of the agent loop
        logger.warning("hook command failed: %s", e, exc_info=True)
        done.update(stderr=str(e), trouble=f"could not be started ({e})")
    return done


def run_event(
    event: str, payload: dict, cfg: dict | None, stop: Callable[[], bool] | None = None
) -> list[dict]:
    """Run every command handler for ``event``. Returns one result dict per
    handler (never raises)."""
    tool, args = str(payload.get("tool") or ""), payload.get("args")
    names = _names(tool, args if isinstance(args, dict) else {}) if tool else []
    folder = str(payload.get("workspace") or "")
    if not os.path.isdir(folder):
        folder = os.getcwd()
    done = []
    for hook in _read(cfg)[0].get(event, []):
        if names and not _fits(hook.matcher, names):
            continue
        result = _run_command(hook, _told(event, payload, names), folder, stop)
        if result["trouble"]:
            result["trouble"] = f"Your hook “{hook.command[:80]}” {result['trouble']}"
            logger.warning("%s: %s", event, result["trouble"])
        done.append(result)
    return done


def _verdict(result: dict) -> tuple[str, str]:
    """What one handler of a gating event says: allow, warn or deny, and its words."""
    out, err = result["stdout"].strip(), result["stderr"].strip()
    if result["exit"] == 2:
        return "deny", err or "it gave no reason"
    if out.startswith("{"):
        # The other way to answer that Claude Code has, with an exit code of 0.
        try:
            told = json.loads(out)
        except ValueError:
            told = {}
        more = told.get("hookSpecificOutput")
        more = more if isinstance(more, dict) else {}
        if told.get("decision") == "block" or more.get("permissionDecision") == "deny":
            why = more.get("permissionDecisionReason") or told.get("reason")
            return "deny", str(why or "it gave no reason")
        if more or "decision" in told:
            out = str(more.get("additionalContext") or "")
    return {0: "allow", 1: "warn"}.get(result["exit"], "allow"), out if result["exit"] in (
        0,
        1,
    ) else ""


def decision(
    event: str,
    payload: dict,
    cfg: dict | None,
    stop: Callable[[], bool] | None = None,
    trouble: list[str] | None = None,
) -> tuple[str, str]:
    """For gating events: returns ``(decision, message)``.

    ``decision`` is ``"allow"``, ``"warn"``, or ``"deny"``. If any handler
    denies (exit 2) we deny; else if any warns (exit 1) we warn; else
    allow. ``message`` is the first handler's stdout (allow/warn) or
    stderr (deny) — surfaced to the model or user. Non-gating events
    always allow. ``trouble`` collects a sentence for each handler that
    couldn't do its work, and ``stop`` ends them.
    """
    if event not in GATING_EVENTS:
        return "allow", ""
    said = {"deny": "", "warn": "", "allow": ""}
    for result in run_event(event, payload, cfg, stop):
        verdict, words = _verdict(result)
        said[verdict] = said[verdict] or _shortened(words)
        if trouble is not None and result["trouble"]:
            trouble.append(f"{result['trouble']}, so nothing was checked.")
    return next(((kind, words) for kind, words in said.items() if words), ("allow", ""))


def _shortened(words: str) -> str:
    if len(words) <= _MAX_WORDS:
        return words
    half = _MAX_WORDS // 2
    return f"{words[:half]}\n…[{len(words) - 2 * half:,} characters left out]\n{words[-half:]}"


def emit(
    event: str,
    payload: dict,
    cfg: dict | None,
    stop: Callable[[], bool] | None = None,
    trouble: list[str] | None = None,
) -> str:
    """For the events that decide nothing (SessionStart, PostToolUse, Stop).
    Swallows all errors. What a handler that exits with 2 has to say is
    returned: after a tool, that is for the model (a linter's findings)."""
    words: list[str] = []

    def run() -> None:
        try:
            for result in run_event(event, payload, cfg, stop):
                verdict, said = _verdict(result)
                if verdict == "deny":
                    words.append(said)
                if trouble is not None and result["trouble"]:
                    trouble.append(f"{result['trouble']}.")
        except Exception:  # pragma: no cover
            logger.warning("hook event %s failed", event, exc_info=True)

    if event == "Stop":
        # The reply is over. The chat stayed busy for as long as the sound at its end was.
        if _read(cfg)[0][event]:
            threading.Thread(target=run, name="cagentic-stop-hook").start()
        return ""
    run()
    return _shortened("\n".join(words))


def problems(cfg: dict | None) -> list[str]:
    """What in config.json's "hooks" is never going to run, for ``/hooks``."""
    return _read(cfg)[1]


def describe(cfg: dict | None) -> list[tuple[str, int]]:
    """``[(event, handler_count), ...]`` for every recognised event —
    used by the ``/hooks`` slash command."""
    return [(event, len(found)) for event, found in _read(cfg)[0].items()]


def listed(cfg: dict | None, event: str) -> list[str]:
    """This event's hooks, one line each."""
    return [f"{h.command}{f'  ({h.matcher})' if h.matcher else ''}" for h in _read(cfg)[0][event]]
