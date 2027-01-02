"""can_use_tool(): formal permission gate.

Decision sources, in order (a tool called by an alias is the tool it runs):
    1. Dry-run hard gate for every mutating tool.
    2. Deny rules — beat everything below, including the cache and yolo. A
       deny list that any later source could override wouldn't be a deny list.
    3. 'never' in AppState.permissions.
    4. Plan-mode gate.
    5. 'always' in AppState.permissions: a whole tool, or one rule the person
       approved at a prompt. Neither covers a call that hands out permission
       itself (see asks_every_time).
    6. Read-only tools — always allowed without prompting.
    7. Allow rules — pattern matches like run_bash(git status*).
    8. accept_edits mode — workspace-contained file changes go through.
    9. yolo mode — always allowed.
   10. Resolver callback — interactive y/n/a prompt for the REPL,
       or auto-decide for the SDK / headless caller.
"Ask for everything" (ask_all) switches 6 to 8 off.

Rules are `tool` or `tool(glob)`, where the glob is matched against the one
argument that decides what the call actually does — the command for a shell
tool, the path for a file tool, "server/tool" for mcp_call (see _subjects).
The two halves err in opposite directions on purpose: an allow rule covers one
command and its arguments, never a second command chained to it, while a deny
rule is looked for in every part of the line.
They live under "permissions" in config, and are merged from the user's
config.json plus the workspace's .cagentic/settings.json and
.cagentic/settings.local.json — with one asymmetry: a project may *deny*
from either file, but may only *allow* from the gitignored local one. An
allow rule skips the prompt entirely, and settings.json arrives with a
clone. See _project_rules.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from . import known_folders, processes
from .state import AppState

_log = logging.getLogger(__name__)

# Tools that don't mutate anything we care about — always allowed.
READ_ONLY: set[str] = {
    # files / search / shell-less inspection
    "read_file",
    "list_dir",
    "grep",
    "glob",
    "tool_search",
    "use_tool",  # only ever an explanation: a call through it is the call it stands for
    # asking the user is interactive but not destructive — skip the
    # extra approval prompt so it just shows the question.
    "ask_user_question",
    # web
    "web_fetch",
    "web_search",
    "deep_research",
    # tasks / state inspection
    "task_get",
    "task_list",
    "task_output",
    "task_status",
    "config_get",
    "sleep",
    # coding inspection (parser-only; never executes the code under test)
    "check_syntax",
    # teams inspection
    "inbox",
    "team_list",
    "teammate_list",
    # notes / reminders read paths
    "note_get",
    "note_list",
    "note_search",
    # Hands out the steps of a skill, a file read_file may read as well.
    "skill",
    "reminder_list",
    "clock",
    "goal_list",
    "calendar_event_list",
    "personal_briefing",
    "calendar_connection_list",
    "notification_list",
    "inbox_list",
    "email_connection_list",
    "routine_list",
    # mcp inspection
    "mcp_list_servers",
    "mcp_list_tools",
    "mcp_list_prompts",
    "mcp_list_resources",
    "mcp_read_resource",
    # browser inspection (acting in the browser is gated; looking is not)
    "browser_status",
    "browser_tabs",
    "browser_read",
    "browser_screenshot",
    "browser_links",
    # presentation
    "show_widget",
    # github read
    "gh_whoami",
    "gh_list_repos",
    "gh_get_repo",
    "gh_get_file",
    "gh_list_issues",
    "gh_get_issue",
    "gh_list_pulls",
    "gh_get_pull",
    "gh_search_code",
    # Local git reads. Inspecting the work tree is exactly as harmless as
    # read_file — git_commit is the one that writes, and it is not here.
    "git_status",
    "git_diff",
    "git_log",
}


# Tools that are safe to run concurrently (no shared mutable state).
# NB: `set_workspace` mutates shared AppState (the workspace path other
# concurrent tools resolve against), so it must NOT run in the thread pool —
# keep it serial.
CONCURRENT_SAFE: set[str] = set(READ_ONLY)


# Writes to Cagentic's *own* long-term memory and its own skills, which run
# without an approval prompt. A memory that asks "may I remember that?" every
# time is not a memory that works on its own, and these writes touch nothing
# outside Cagentic's store: each shows in chat, and each can be undone (Settings,
# /memory, skills/.history). They are still not READ_ONLY — dry run blocks
# them, "ask for everything" asks, and a deny rule wins. `skill_save` qualifies
# only for the user's own folder and only for a skill Cagentic wrote (see
# skills.may_write_unasked); a skill a person wrote, or one a repository ships,
# is approved like any other change. `create_image` only ever adds a file, in a folder
# of its own, and its picture is on the screen the moment it is there.
SELF_MANAGED: set[str] = {"memory", "skill_save", "create_image"}


# A helper can do what its chat may do without asking, and nothing more (`subagent._rules`): every
# file it reads and every page it opens is judged here like the chat's own. So a yes to "Start a
# helper for this?" allowed nothing, and a job for two helpers asked twice before it began.
HELPERS: frozenset[str] = frozenset({"agent_call", "agent_call_async"})


# The model's own bookkeeping: its checklist, its list of tasks, waiting for a job it
# was allowed to start, switching to the stricter mode. None of it touches anything of
# the person's, and "Use todo write: approve or deny?" came up in the middle of every
# longer piece of work. Not READ_ONLY either: "ask for everything" asks and a deny rule
# wins, and they must not run side by side.
OWN_BOOKKEEPING: frozenset[str] = HELPERS | {
    "checklist",
    "brief",
    "task_create",
    "task_update",
    "task_wait",
    "enter_plan_mode",
}


def _self_managed_ok(name: str, args: dict, state: AppState) -> bool:
    if name in ("memory", "create_image"):
        return True
    if name == "skill_save":
        try:
            from .skills import may_write_unasked

            return may_write_unasked(
                str(args.get("name") or ""),
                str(args.get("scope") or "user"),
                getattr(state, "workspace", None),
            )
        except Exception:
            _log.debug("could not check skill ownership; asking instead", exc_info=True)
            return False
    return False


# Fetching a web address is "read-only" for the user's files, but a URL is also
# a way *out*: a page or file the model has read can tell it to put what it
# just saw into a query string and fetch it, and nobody is asked (the Dec 2026
# checklist audit, gap 1). So web_fetch stays silent only for an address that is
# already in the conversation — typed or pasted by the user, or shown by a tool
# (a search result, a link on a fetched page) — or while nothing has been read
# yet. An address the model composed after reading something is new text that
# can carry data, and that one asks. The secret it would leak can't already be
# part of an address the conversation showed it before it was read.
FETCH_TOOLS: frozenset[str] = frozenset({"web_fetch"})
NOVEL_FETCH_NOTE = (
    "This address is neither from you nor from a page in this chat: the model put it together "
    "itself. Check that there is nothing private in it."
)


def _message_text(message: object) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def _shown_as(url: str) -> re.Pattern[str]:
    """Finds `url` in a text, in any of the ways to write the one address.

    Somebody types "example.com/post" and the model opens "https://www.example.com/post#more".
    That adds nothing that could carry anything, and still it asked.
    """
    address = re.sub(r"https?://", "", _readable(url).partition("#")[0], flags=re.IGNORECASE)
    address = re.sub(r"www\.", "", address.rstrip("/"), count=1, flags=re.IGNORECASE)
    host, slash, rest = re.match(r"([^/?]*)([/?]?)(.*)", address, re.DOTALL).groups()  # type: ignore[union-attr]
    # Not a part of another name: neither "notexample.com" nor "example.com.evil.test".
    ends = re.escape(slash + rest) if slash else r"(?![\w-]|\.\w)"
    return re.compile(rf"(?<![\w.-])(?:www\.)?(?i:{re.escape(host)}){ends}")


def _readable(text: str) -> str:
    """`text` with "&amp;" and "%20" read, which is how a page and a person write one address."""
    from html import unescape
    from urllib.parse import unquote

    text = unescape(text) if "&" in text else text
    return unquote(text) if "%" in text else text


def fetch_is_novel(args: dict, messages: list | None) -> bool:
    """True when a web_fetch should ask because its address is new text.

    `messages` is the engine's conversation. Only user and tool messages count
    as sources: an assistant message is the model's own writing, and that is
    exactly where a composed exfiltration URL would first appear. Nor does a tool that only
    says after the model what it was given: a to-do list with the address in it.
    """
    from . import web
    from .services.compact import is_result

    if not messages:
        return False
    try:
        shown = _shown_as(web.address(str(args.get("url") or "")))
    except web.WebError:
        return False  # not an address, and the tool says so without opening anything
    read_something = wrote = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        role, text = message.get("role"), _readable(_message_text(message))
        if role == "assistant":
            calls = _readable(json.dumps(message.get("tool_calls") or [], ensure_ascii=False))
            wrote = wrote or bool(shown.search(text) or shown.search(calls))
        elif is_result(message):
            read_something = True
            if shown.search(text) and (not wrote or _opened(message, text)):
                return False
        elif role == "user":
            if shown.search(text):
                return False
            # A file or a page that came with it is something read as well.
            # Our own list of tools behind it is not.
            came_with = "_display_content" in message and not message.get("_nothing_read")
            read_something = read_something or came_with
    # Nothing has been read yet, so nothing in the context came from anyone but
    # the user and the system prompt: there is nothing for a URL to smuggle.
    return read_something


def _opened(message: dict, text: str) -> bool:
    """Whether this is a page that was opened, so that its address has been through all this."""
    header, _, rest = text.partition("\n")
    if message.get("role") == "user":  # the result as a model without tool calls gets it
        name, text = header.removeprefix("Tool result for ").rstrip(":"), rest
    else:
        name = str(message.get("name") or "")
    return name in FETCH_TOOLS and not text.startswith("ERROR")


# Resolver: (tool_name, args, state) -> 'yes' | 'always' | 'rule' | 'no' | 'never' | 'unanswered'
# 'rule' is "yes, and always allow what suggest_rule() names for this call".
Resolver = Callable[[str, dict, AppState], str]


def auto_deny_resolver(name: str, args: dict, state: AppState) -> str:
    """Default for headless / SDK use: never prompt, deny mutating ops."""
    return "unanswered"


# Tools allowed in plan mode even though they aren't strictly read-only —
# things the model needs to organize its thinking without touching the world.
PLAN_MODE_EXTRAS = {
    "enter_plan_mode",
    "ask_user_question",
    "checklist",
    # Remembering what the user just said changes nothing they are planning.
    "memory",
    "tool_search",
    "use_tool",
    "task_get",
    "task_list",
    "task_output",
    "config_get",
}


# Project-level rule files, most general first — a later file wins, and
# settings.local.json is the gitignored personal layer on top of the shared one.
PROJECT_SETTINGS_FILES = ("settings.json", "settings.local.json")
# The gitignored half. Anything that *grants* rather than restricts may only
# come from here, because the other file arrives with a clone.
LOCAL_SETTINGS_FILES = frozenset({"settings.local.json"})
PROJECT_SETTINGS_DIR = ".cagentic"

# Tools whose only real effect is a file change inside the workspace. These are
# what accept_edits mode waves through; shell/network/browser deliberately are
# not, because their blast radius isn't bounded by the workspace.
EDIT_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "replace_lines", "multi_edit", "notebook_edit"}
)

# (path, mtime) -> parsed rules, so the gate doesn't re-read and re-parse two
# JSON files on every single tool call.
_PROJECT_CACHE: dict[str, tuple[float, dict]] = {}

# The three tools that take a command line. run_bash and bash_async are one
# shell under two names.
SHELL_TOOLS: frozenset[str] = frozenset({"run_bash", "bash_async", "powershell"})

# What starts another command, redirects a file, or runs something inside an
# argument, in sh, cmd and PowerShell alike. Quotes are not taken into account:
# cmd doesn't know the single ones, so a quoted operator just asks once more.
# `${` and `$'` are here because bash can hide a whole command in them; a plain
# `$HOME` can't.
_SHELL_OPERATORS = re.compile(r"[;&|<>()`\r\n]|\$[{'\"\[]")

# What can stand in front of the command that really runs. A deny rule looks
# past these, or `sudo rm -rf /` would not be `rm -rf*`.
_WRAPPERS: frozenset[str] = frozenset(
    "sudo doas su env nohup time timeout nice command builtin exec eval call start xargs find "
    "sh bash zsh dash ksh cmd powershell pwsh wsl if then elif else while until do not !".split()
)


def _subjects(name: str, args: dict, workspace: Path) -> tuple[list[str], list[str]]:
    """(where this call really goes, every way of writing it), as strings a
    rule's glob is matched against: the first for an allow rule, the second for
    a deny rule.

    They only differ for paths. `src/../.env` is inside `src/*` as text and
    nowhere near it on disk, so an allow rule goes by the file itself, while a
    deny rule for `.env` has to hold whichever way the file is spelled.
    """
    if name == "mcp_call":
        subjects = [f"{args.get('server', '')}/{args.get('tool', '')}"]
        return subjects, subjects
    # Only the argument the tool acts on. A call may carry others the tool
    # ignores, and matching one of those let `name` approve any `url`.
    key = {
        "web_fetch": "url",
        "browser_open": "url",
        "browser_navigate": "url",
        "browser_download": "url",
        "browser_eval": "code",
        "github_api": "path",
    }.get(name)
    if key is None and name.startswith("browser_"):
        key = "selector"
    if key is None and name.startswith("gh_"):
        key = "repo"
    if key is not None:
        subjects = [str(args.get(key) or "")]
        return subjects, subjects
    path = args.get("path")
    if isinstance(path, str) and path:
        return _path_subjects(path, workspace)
    for key in ("name", "query", "url", "text"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return [value], [value]
    return [""], [""]


def _path_subjects(path: str, workspace: Path) -> tuple[list[str], list[str]]:
    from .tools import _resolve

    try:
        root = Path(workspace)
        written = Path(os.path.normpath(_resolve(path, root)))
        real, real_root = written.resolve(), root.resolve()
    except (OSError, ValueError, RuntimeError):
        return [], [path]
    leads_to = [str(real)]
    try:
        inside = real.relative_to(real_root).as_posix()
        # The workspace as it was opened, too: a rule for /home/me/app must hold
        # when that folder is a link to another disk.
        leads_to += [inside, str(root / inside)]
    except ValueError:
        pass
    spellings = [*leads_to, path]
    for spelling in (written, known_folders.usual(written), known_folders.usual(real)):
        spellings.append(str(spelling))
        try:
            spellings.append(spelling.relative_to(root).as_posix())
        except ValueError:
            pass
    return leads_to, spellings


# Options that turn a harmless git command into one that writes a file or runs a
# program: `git log --output=.git/hooks/pre-commit` is not looking at the log.
_GIT_DOES_MORE = re.compile(
    r"\s(--output|--ext-diff|--textconv|--upload-pack|--exec|--open-files-in-pager|-O)", re.I
)


def _command_allowed(command: str, pattern: str) -> bool:
    """Whether an allow rule's glob covers this command line and all of it.

    `*` stands for more arguments, never for more commands. As a plain glob,
    `git status*` also covered `git status && rm -rf ~`, which made every
    standing approval an approval for anything. So the operators in the line
    must be exactly the ones the rule spells out.
    """
    command = command.strip()
    if command == pattern:
        return True
    if _SHELL_OPERATORS.findall(command) != _SHELL_OPERATORS.findall(pattern):
        return False
    if (
        pattern.startswith("git ")
        and _GIT_DOES_MORE.search(command)
        and not _GIT_DOES_MORE.search(pattern)
    ):
        return False
    # "git status *" is git status with or without arguments, and not
    # "git statusx" the way "git status*" would be.
    if pattern.endswith(" *") and fnmatch.fnmatch(command, pattern[:-2]):
        return True
    return fnmatch.fnmatch(command, pattern)


def _program(word: str) -> str:
    """`/bin/rm`, `"rm"` and `RM.EXE` are all rm."""
    base = re.split(r"[/\\]", word.strip("\"'"))[-1].lower()
    return re.sub(r"\.(exe|cmd|bat|com)$", "", base)


def _command_parts(command: str) -> list[str]:
    """Every command in a shell line, for deny rules: chained, piped, in a
    subshell, or behind sudo, a variable or `bash -c`.

    This stops a model from walking past a rule in the ordinary ways. It can't
    stop one that sets out to disguise a command, which is what the sandbox and
    a deny rule for the whole tool are for.
    """
    parts = [command]
    for piece in re.split(r"[;&|<>(){}`\r\n]", command):
        words = piece.split()
        while words and re.match(r"[\"']?[A-Za-z_]\w*=", words[0]):
            words = words[1:]
        while words:
            program = _program(words[0])
            rest = words[1:]
            if program == "git":
                # `git -C other push` is a push.
                while rest and rest[0].startswith("-"):
                    rest = rest[2 if rest[0] in ("-C", "-c") else 1 :]
            parts.append(" ".join(words))
            parts.append(" ".join([program, *rest]))
            if program not in _WRAPPERS:
                break
            # The wrapped command starts somewhere in here; which of sudo's
            # options take a value isn't worth knowing.
            words = words[1:]
            while words and _program(words[0]) not in _WRAPPERS:
                parts.append(" ".join([_program(words[0]), *words[1:]]))
                words = words[1:]
    return parts


def _command_denied(command: str, pattern: str) -> bool:
    pattern = " ".join(pattern.lower().split())
    parts = _command_parts(command)
    if "^" in command:
        # cmd drops its escape character first: `r^m` is rm there.
        parts += _command_parts(command.replace("^", ""))
    for part in parts:
        text = " ".join(part.lower().split())
        for candidate in (text, text.rstrip("\"'")):
            if fnmatch.fnmatchcase(candidate, pattern):
                return True
            if pattern.endswith(" *") and candidate == pattern[:-2]:
                return True
    return False


def _split_rule(rule: str) -> tuple[str, str]:
    """("tool", "glob") — the glob is "" when the rule is for the whole tool."""
    from .tools import canonical_name

    rule = (rule or "").strip()
    if "(" not in rule or not rule.endswith(")"):
        return canonical_name(rule), ""
    tool, _, pattern = rule[:-1].partition("(")
    pattern = pattern.strip()
    return canonical_name(tool.strip()), "" if pattern == "*" else pattern


def _path_pattern(pattern: str) -> str:
    if pattern.startswith("~"):
        pattern = os.path.expanduser(pattern)
    return pattern[2:] if pattern.startswith("./") else pattern


def _allow_rule_covers(rule: str, name: str, args: dict, workspace: Path) -> bool:
    """Does `rule` ("tool" or "tool(glob)") approve this call?"""
    tool, pattern = _split_rule(rule)
    if not tool or tool != name:
        return False
    if not pattern:
        return True
    if name in SHELL_TOOLS:
        return _command_allowed(str(args.get("command") or ""), pattern)
    if name in FETCH_TOOLS:
        # Not fnmatch(): on Windows it turns "/" into "\\" on both sides, and
        # "https://ok.example\\@other.example" is a different site.
        return fnmatch.fnmatchcase(str(args.get("url") or ""), pattern)
    # fnmatch, not re: a glob is what a user can write correctly in a config
    # file, and '*' spanning '/' is the behaviour people expect from `src/*`.
    pattern = _path_pattern(pattern)
    leads_to, _spellings = _subjects(name, args, workspace)
    if pattern.endswith("/*") and any(s.startswith(pattern[:-1]) for s in leads_to):
        # A folder can be called `[id]`, which as a glob is one letter, i or d.
        return True
    return any(fnmatch.fnmatch(subject, pattern) for subject in leads_to)


def _deny_rule_covers(rule: str, name: str, args: dict, workspace: Path) -> bool:
    """Does `rule` ("tool" or "tool(glob)") forbid this call?"""
    tool, pattern = _split_rule(rule)
    if not tool:
        return False
    if name in SHELL_TOOLS and tool in SHELL_TOOLS:
        if not pattern:
            return tool == name or (tool == "run_bash" and name == "bash_async")
        # A glob names a command, and the command is just as unwanted from the
        # shell next door.
        return _command_denied(str(args.get("command") or ""), pattern)
    if tool != name:
        return False
    if not pattern:
        return True
    pattern = _path_pattern(pattern).replace("\\", "/").lower()
    _leads_to, spellings = _subjects(name, args, workspace)
    return any(fnmatch.fnmatchcase(s.replace("\\", "/").lower(), pattern) for s in spellings)


def _read_rules(blob: object) -> dict[str, list[str]]:
    """Pull {"allow": [...], "deny": [...]} out of an untrusted config blob."""
    out: dict[str, list[str]] = {"allow": [], "deny": []}
    if not isinstance(blob, dict):
        return out
    for key in ("allow", "deny"):
        entries = blob.get(key)
        if isinstance(entries, list):
            out[key] = [e for e in entries if isinstance(e, str) and e.strip()]
    return out


def project_settings(workspace: Path | None) -> list[tuple[str, dict]]:
    """[(filename, document)] for each project settings file that exists.

    Kept as a list rather than one merged dict because the two files are not
    equally trusted: `settings.json` is committed and arrives with `git clone`,
    `settings.local.json` is the developer's own and gitignored. Callers that
    honour a setting which can run code must only honour it from the local one.
    """
    out: list[tuple[str, dict]] = []
    if workspace is None:
        return out
    for filename in PROJECT_SETTINGS_FILES:
        path = workspace / PROJECT_SETTINGS_DIR / filename
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        key = str(path)
        cached = _PROJECT_CACHE.get(key)
        if cached is None or cached[0] != mtime:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # A malformed project settings file must not break the agent;
                # it just contributes nothing.
                _log.warning("ignoring unreadable %s", path)
                data = {}
            cached = (mtime, data if isinstance(data, dict) else {})
            _PROJECT_CACHE[key] = cached
        out.append((filename, cached[1] or {}))
    return out


# settings file -> (when it was checked, whether git tracks it)
_TRACKED_CACHE: dict[str, tuple[float, bool]] = {}
_TRACKED_TTL = 30.0


def is_own_settings(filename: str, workspace: Path) -> bool:
    """Whether a project settings file is the person's own, and so may grant.

    Being called settings.local.json doesn't make it so: a repository can commit
    one all the same, and its `run_bash(*)` then arrived with the clone, exactly
    what keeping grants out of settings.json was meant to prevent.
    """
    if filename not in LOCAL_SETTINGS_FILES:
        return False
    path = Path(workspace) / PROJECT_SETTINGS_DIR / filename
    if not any((folder / ".git").exists() for folder in path.parents):
        return True
    now = time.monotonic()
    cached = _TRACKED_CACHE.get(str(path))
    if cached is None or now - cached[0] > _TRACKED_TTL:
        # Only an exit code of 1 is "not one of ours". Anything else is git not being able to
        # say, and then asking once too often is the better mistake.
        tracked, git = True, processes.program("git")
        if git is not None:
            try:
                proc = subprocess.run(
                    # No fsmonitor: that is a command the folder's own git config names.
                    [git, "-c", "core.fsmonitor=false", "ls-files", "--error-unmatch", filename],
                    cwd=str(path.parent),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10,
                    creationflags=processes.NO_WINDOW,
                )
                tracked = proc.returncode != 1
            except (OSError, subprocess.SubprocessError):
                pass
        cached = (now, tracked)
        _TRACKED_CACHE[str(path)] = cached
    return not cached[1]


def _project_rules(workspace: Path | None) -> dict[str, list[str]]:
    """Rules declared by the workspace itself, if any.

    The two files are not equally trusted, and the asymmetry matters more here
    than anywhere else: an allow rule returns True *above* yolo and *above* the
    resolver, so it grants execution with no prompt at all. Taking one from
    `settings.json` — the committed file, the one that arrives with `git clone`
    — would mean a repository could ship

        {"permissions": {"allow": ["run_bash(*)"]}}

    and get unattended shell the moment somebody opened the directory. That is
    the same reasoning `project_scope.apply_project_settings` uses to refuse
    `mcp.servers` from the committed file; it applies verbatim to allow rules
    and was not applied here.

    Deny rules are safe from either file: they can only ever restrict.
    """
    merged: dict[str, list[str]] = {"allow": [], "deny": []}
    for filename, data in project_settings(workspace):
        rules = _read_rules(data.get("permissions"))
        merged["deny"].extend(rules["deny"])
        if not rules["allow"] or workspace is None:
            continue
        if is_own_settings(filename, workspace):
            merged["allow"].extend(rules["allow"])
        else:
            _log.warning(
                "ignoring %d allow rule(s) in %s: a committed file cannot grant "
                "permissions — move them to a settings.local.json that git ignores",
                len(rules["allow"]),
                filename,
            )
    return merged


def effective_rules(state: AppState) -> dict[str, list[str]]:
    """Rules in force right now: session-set ones plus the workspace's own.

    Resolved per call rather than cached on the state so that changing
    directory (or editing .cagentic/settings.json) takes effect immediately,
    without every call site having to remember to refresh.
    """
    session = _read_rules(getattr(state, "permission_rules", None))
    project = _project_rules(getattr(state, "workspace", None))
    return {
        "allow": session["allow"] + project["allow"],
        "deny": session["deny"] + project["deny"],
    }


def session_rules(state: AppState) -> list[str]:
    """The narrow rules the person approved at a prompt since the app started.

    They sit in the same cache as "always allow this tool", not among the
    configured rules: they are answers given just now, so they hold in "ask for
    everything" too, which the configured ones do not.
    """
    cache = getattr(state, "permissions", None) or {}
    return [key for key, answer in cache.items() if "(" in key and answer == "always"]


def standing_answers(state: AppState) -> list[dict]:
    """What runs, or never runs, without asking: the answers given at a prompt since the
    app started and the saved rules. For a list the person can take them back from."""
    out: list[dict] = []
    for key, answer in (getattr(state, "permissions", None) or {}).items():
        if answer in ("always", "never"):
            out.append({"key": key, "allowed": answer == "always", "saved": False})
    saved = _read_rules(getattr(state, "permission_rules", None))
    for bucket in ("allow", "deny"):
        for rule in saved[bucket]:
            out.append({"key": rule, "allowed": bucket == "allow", "saved": True})
    for entry in out:
        tool, pattern = _split_rule(entry["key"])
        if pattern or tool not in SHELL_TOOLS:
            entry["text"] = rule_title(entry["key"])
        else:
            entry["text"] = "any PowerShell command" if tool == "powershell" else "any command"
    return out


EVERY_TIME_NOTE = (
    "This can change what Cagentic may do without asking, so you are asked every time."
)


def asks_every_time(name: str, args: dict, state: AppState) -> bool:
    """True for the few calls that hand out permission themselves, which no
    standing approval covers.

    "Always allow write_file" is a yes to files being written. It is not a yes
    to the model adding `run_bash(*)` to .cagentic/settings.local.json, or a
    hook to git's own config, and never having to ask again. The same goes for
    approving a plan: the next plan is a different one.
    """
    if name in ("exit_plan_mode", "mcp_connect"):  # each service is another question
        return True
    if name == "config_set":
        return str(args.get("key") or "").strip() == "yolo"
    if name in ("routine_create", "routine_update") and (args.get("web") or args.get("prompt")):
        # What it does later, on the web, with nobody there. "Always allow" was given for another
        # one, and an address written into the task would count as shown by the user.
        return name == "routine_update" or bool(args.get("web"))
    path = args.get("path")
    if name in READ_ONLY or not isinstance(path, str) or not path:
        return False
    from .config import config_dir
    from .tools import _resolve

    try:
        real = _resolve(path, Path(state.workspace)).resolve()
        folders = [part.lower() for part in real.parts[:-1]]
        return (
            real.is_relative_to(config_dir().resolve())
            or ".git" in folders
            or (
                folders[-1:] == [PROJECT_SETTINGS_DIR]
                and real.name.lower() in PROJECT_SETTINGS_FILES
            )
        )
    except (OSError, ValueError, RuntimeError):
        return True


def _is_workspace_edit(name: str, args: dict, state: AppState) -> bool:
    """True when this call only rewrites a file inside the workspace."""
    if name not in EDIT_TOOLS:
        return False
    path = args.get("path")
    if not isinstance(path, str) or not path:
        return False
    try:
        from .tools import _resolve_contained

        # Raises PathEscapeError when the path leaves the workspace — which is
        # exactly the case accept_edits must not wave through.
        _resolve_contained(path, state.workspace)
    except Exception:
        return False
    return True


# Named approval modes, for surfaces that want to offer one choice instead of four
# switches. They are a *view* over the flags below, not a replacement: `dry_run`,
# deny rules and plan mode all still outrank whatever mode is set, which is what
# keeps "unrestricted" from being a way to disarm a standing "never run rm -rf".
#
#   restricted    the default. Reading is silent; writing, shell and network ask.
#   ask_all       every tool asks, reading included.
#   unrestricted  nothing asks.
CHAT_MODES: dict[str, dict[str, bool]] = {
    "restricted": {"yolo": False, "ask_all": False},
    "ask_all": {"yolo": False, "ask_all": True},
    "unrestricted": {"yolo": True, "ask_all": False},
}
DEFAULT_CHAT_MODE = "restricted"

MODE_TITLES: dict[str, str] = {
    "restricted": "Restricted",
    "ask_all": "Ask for everything",
    "unrestricted": "Unrestricted",
}


def normalize_mode(name: str | None) -> str:
    """The mode a caller asked for, or the default if it is not one we have."""
    candidate = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return candidate if candidate in CHAT_MODES else DEFAULT_CHAT_MODE


def mode_flags(name: str | None) -> dict[str, bool]:
    """The state switches a mode stands for."""
    return dict(CHAT_MODES[normalize_mode(name)])


def current_mode(state: AppState) -> str:
    """Which named mode a state is currently in."""
    if getattr(state, "yolo", False):
        return "unrestricted"
    if getattr(state, "ask_all", False):
        return "ask_all"
    return "restricted"


def tool_is_enabled(name: str, state: AppState) -> bool:
    """Whether `name` is in a tool group this agent actually has.

    The groups used to be a *presentation* filter — they decided which schemas
    the model was shown and nothing else. Neither the executor nor `dispatch`
    consulted them, so a sub-agent forked with `tools=["files"]` was merely not
    *told* about `run_bash`; emitting the name anyway ran it, and under an
    inherited yolo it was approved. The restriction has to hold at the gate or
    it is documentation, not a restriction.

    Aliases resolve first, or `bash` walks straight past a check on `run_bash`.
    """
    from .tools import TOOL_GROUPS, active_groups, canonical_name

    groups = active_groups(state.tool_groups)
    canonical = canonical_name(name)
    allowlist = getattr(state, "tool_allowlist", None)
    if allowlist is not None and canonical not in allowlist:
        return False
    return any(canonical in TOOL_GROUPS.get(group, ()) for group in groups)


def can_use_tool(
    name: str,
    args: dict,
    state: AppState,
    resolver: Resolver = auto_deny_resolver,
    messages: list | None = None,
) -> tuple[bool, str]:
    """Returns (allowed, reason).

    `messages` is the conversation so far, when the caller has one; it only
    decides whether a web_fetch is to an address the conversation already
    showed (see fetch_is_novel).
    """
    from .tools import canonical_name

    # Everything below goes by the tool that will run. dispatch() resolves
    # aliases by itself, so a rule or a "never" for run_bash used to be skipped
    # by a model that simply called it `bash`.
    name = canonical_name(name)
    if name.startswith("gh_"):
        from .github import with_repository

        args = with_repository(args, state)

    # Before any permission question: is this tool even available to this agent?
    # A group the caller does not have is not a thing to approve or deny, it is
    # a thing that does not exist for them.
    if not tool_is_enabled(name, state):
        if state.unattended:
            # It isn't switched off, as the line for a chat says: this agent just hasn't got it.
            there = tool_is_enabled(name, replace(state, tool_allowlist=None))
            return False, NOBODY_TO_ASK if there else NOT_GIVEN
        return False, f"tool '{name}' is not in an enabled tool group"

    # Dry-run is stronger than every cached/session permission and cannot be
    # bypassed by yolo mode or by leaving plan mode.
    if getattr(state, "dry_run", False) and name not in READ_ONLY:
        return False, DRY_RUN

    rules = effective_rules(state)
    workspace = Path(getattr(state, "workspace", None) or ".")

    # Deny rules outrank everything below, including the session cache and
    # yolo. A "never run rm -rf" that yolo could switch off would be useless.
    for rule in rules["deny"]:
        if _deny_rule_covers(rule, name, args, workspace):
            return False, f"denied by rule {rule}"

    cached = state.permissions.get(name)
    if _never(name, state):
        return False, NEVER_ALLOWED

    # Plan-mode gate: only read-only tools are allowed. Above every kind of
    # approval deliberately — plan mode is an explicit "not right now", and
    # neither a project's allow rule nor an "always" from earlier in the session
    # may quietly override it.
    if getattr(state, "plan_mode", False) and name != "exit_plan_mode":
        looks = name == "mcp_call" and _only_looks(args, state, messages)
        if name not in READ_ONLY and name not in PLAN_MODE_EXTRAS and not looks:
            return False, PLAN_MODE
    # exit_plan_mode deliberately falls through to the resolver rather than
    # being waved past here. Leaving plan mode is the moment the agent stops
    # proposing and starts changing things, so it is the one decision that
    # should be the user's — the plan itself is rendered at the prompt.

    every_time = asks_every_time(name, args, state)
    if not every_time:
        if cached == "always":
            return True, "permission cache: always"
        for rule in session_rules(state):
            same = _split_rule(rule)[0] if _same_tool(rule, name) else name
            if _allow_rule_covers(rule, same, args, workspace):
                return True, f"approved earlier: {rule}"

    # Reading is normally silent — a turn can open a dozen files and prompting for
    # each would make approval meaningless through sheer volume. "Ask for
    # everything" is the deliberate opt-out, for watching exactly what a model
    # touches. Configured allow rules and accept-edits don't apply in it either:
    # a standing approval must not quietly switch it back off.
    ask_all = bool(getattr(state, "ask_all", False))
    novel_fetch = name in FETCH_TOOLS and fetch_is_novel(args, messages)
    if name in READ_ONLY and not ask_all and not novel_fetch:
        return True, "read-only tool"
    # With "ask for everything" a helper says itself that it can't be sent (`why_no_helper`). A
    # question came first, and a yes to it changed nothing.
    if name == "mcp_call" and not ask_all and _only_looks(args, state, messages):
        return True, "looks something up in a connected service"
    if name in OWN_BOOKKEEPING and (not ask_all or name in HELPERS):
        return True, "the model's own bookkeeping"

    if (
        name in SELF_MANAGED
        and not ask_all
        # Headless agents (sub-agents) answer every question "no"; they don't
        # get to write the user's memory or skills behind that either.
        and resolver is not auto_deny_resolver
        and _self_managed_ok(name, args, state)
    ):
        return True, "Cagentic's own memory and skills"

    if not every_time and not ask_all:
        for rule in rules["allow"]:
            if _allow_rule_covers(rule, name, args, workspace):
                return True, f"allowed by rule {rule}"

        if getattr(state, "approval_mode", "ask") == "accept_edits" and _is_workspace_edit(
            name, args, state
        ):
            return True, "accept-edits mode (workspace file change)"

    if state.yolo:
        return True, "yolo mode"

    answer = resolver(name, args, state) or "no"
    if answer in ("always", "rule") and every_time:
        # Neither is offered for these; an older client may still send one.
        return True, "user approved"
    if answer == "rule":
        # The same rule the prompt showed, worked out again here rather than
        # taken from the answer, so a front end can't install another one.
        rule = suggest_rule(name, args, workspace)
        if rule:
            state.permissions[rule] = "always"
            return True, f"user approved (always: {rule})"
        return True, "user approved"
    if answer == "always":
        state.permissions[name] = "always"
        return True, "user approved (always)"
    if answer == "never":
        state.permissions[name] = "never"
        return False, NEVER_ALLOWED
    if answer == "yes":
        return True, "user approved"
    if answer == "unanswered":
        return False, NOBODY_TO_ASK if state.unattended else NOT_ANSWERED
    return False, USER_DENIED


_ADDRESS_IN_IT = re.compile(r"https?://[^\s\"'<>]+", re.I)


def _only_looks(args: dict, state: AppState, messages: list | None) -> bool:
    """Whether a call to a connected service only looks something up there, and so isn't asked.

    Every search in one's own Notion was a question, five of them for one answer, and "always" for
    all of Notion was the way out, deleting included. The service itself says which of its tools
    change nothing. That is believed of those we know, at their own address (see `mcp_catalog`).

    Not when there is a web address in it that the model made up: a tool that opens pages would
    carry what was read out of the computer, as web_fetch would.
    """
    looks = getattr(state.mcp, "only_looks", None)
    if looks is None or not looks(str(args.get("server") or ""), str(args.get("tool") or "")):
        return False
    said = json.dumps(args.get("arguments") or {}, ensure_ascii=False, default=str)
    return not any(fetch_is_novel({"url": url}, messages) for url in _ADDRESS_IN_IT.findall(said))


def runs_unasked(name: str, state: AppState) -> bool:
    """Whether a call of this tool can go through `can_use_tool` with nobody to ask. Some of them,
    at least: a rule can name one command or one folder.

    A helper is only given these. It used to be shown every tool of the chat, and a small model
    spent its steps on calls that could not be approved.
    """
    rules = effective_rules(state)
    if not tool_is_enabled(name, state) or _never(name, state):
        return False
    if any(_deny_rule_covers(rule, name, {}, state.workspace) for rule in rules["deny"]):
        return False
    if state.dry_run or state.plan_mode:
        return name in READ_ONLY and not state.ask_all
    if state.permissions.get(name) == "always":
        return True
    if any(_same_tool(rule, name) for rule in session_rules(state)):
        return True
    if state.ask_all:
        return False
    return (
        name in READ_ONLY
        or name in OWN_BOOKKEEPING
        or state.yolo
        or any(_split_rule(rule)[0] == name for rule in rules["allow"])
        or (state.approval_mode == "accept_edits" and name in EDIT_TOOLS)
    )


def _never(name: str, state: AppState) -> bool:
    answers = state.permissions
    return answers.get(name) == "never" or (
        name == "bash_async" and answers.get("run_bash") == "never"
    )


def _same_tool(rule: str, name: str) -> bool:
    """ "Changes to files in src" is what the button said, whichever of the editing tools makes the
    next one."""
    tool = _split_rule(rule)[0]
    return tool == name or (tool in EDIT_TOOLS and name in EDIT_TOOLS)


# Reasons people see, in a tool row or after "permission denied:".
USER_DENIED = "denied by the user"
NEVER_ALLOWED = "denied by the user, who said never"
ALREADY_DENIED = "denied by the user a moment ago"
NOT_ANSWERED = "not approved, because nobody answered"
NOBODY_TO_ASK = "not approved, because nobody can be asked here"
NOT_GIVEN = "this is not one of the tools you were given"
PLAN_MODE = "plan mode is on, so nothing can be changed yet"
DRY_RUN = "dry run is on, so nothing is changed"


def denial_text(reason: str, tool: str = "") -> str:
    """The result a refused call gets: what happened on the first line, which is
    also the one people see, and below it what the model should do about it.

    "permission denied (user denied)" alone reads like a passing failure, and
    small models answered it by making the same call again, prompt and all.
    """
    if tool == "exit_plan_mode" and reason in (USER_DENIED, ALREADY_DENIED):
        # A no to a plan is not a no to planning.
        reason = "the user did not approve this plan"
        advice = "Ask what should be different. You are still in plan mode: change nothing yet."
    elif reason in (USER_DENIED, NEVER_ALLOWED, ALREADY_DENIED):
        advice = (
            "Do not try this again, and do not get the same effect another way. Carry on "
            "without it, or say what you wanted to do and ask the user what they prefer."
        )
    elif reason == NOT_ANSWERED:
        advice = (
            "Do not try this again now. Say what you wanted to do and why, and let the user decide."
        )
    elif reason in (NOBODY_TO_ASK, NOT_GIVEN):
        advice = "Do not try it another way. Go on without it, and say in your answer what is left."
    elif reason == PLAN_MODE:
        advice = (
            "Read what you need, then call exit_plan_mode with your plan for the user to approve."
        )
    else:
        advice = "The same call will be refused again. Carry on without it, or tell the user."
    return f"ERROR: {reason}\n{advice}"


# Tools whose effect is a file change we can show as a diff before approving.
DIFFABLE: frozenset[str] = frozenset({"write_file", "edit_file", "replace_lines", "multi_edit"})

# Keep the approval preview short enough to stay on one screen next to the
# prompt — the full change is always available afterwards via /diff.
PREVIEW_MAX_LINES = 24


def describe_change(
    name: str,
    args: dict,
    state: AppState,
    *,
    colorize: bool = True,
    max_lines: int = PREVIEW_MAX_LINES,
) -> str:
    """Rendered diff for a pending file change, or "" when there isn't one.

    Deliberately returns "" rather than raising or guessing: the approval
    prompt must still work when the file is unreadable, the match would fail,
    or the tool isn't a file mutation at all.
    """
    if name not in DIFFABLE:
        return ""
    try:
        from . import diff as _diff
        from .tools import preview_change

        planned = preview_change(name, args, state.workspace)
        if planned is None:
            return ""
        path, before, after = planned
        if before == after:
            return "  (no change — the file already matches)"
        body = _diff.render(before, after, path, max_lines=max_lines, colorize=colorize)
        if not body:
            return ""
        if colorize:
            return _diff.title(path, before, after) + "\n" + body
        adds, dels = _diff.stats(before, after)
        header = f"  {path}  +{adds} -{dels}"
        return header + "\n" + body
    except Exception:
        # A broken preview must never block the approval it is only annotating.
        return ""


def change_target(name: str, args: dict, workspace: Path) -> dict[str, str]:
    """The file a call would change: its name, its folder in short, and its whole path.

    "notes.md" is relative to a folder nobody has in mind while chatting, so the card asked for a
    yes to a file without saying where it would be.
    """
    path = args.get("path")
    if name not in EDIT_TOOLS or not isinstance(path, str) or not path:
        return {}
    from .tools import _resolve

    try:
        full = Path(os.path.normpath(_resolve(path, workspace)))
    except (OSError, ValueError, RuntimeError):
        return {}
    parts = full.parent.parts
    folder = Path(*parts[-2:]) if len(parts) > 2 else full.parent
    return {"file": full.name, "folder": str(folder), "path": str(full)}


# Longest request shown whole at a prompt. The middle is what goes, never the end:
# that is where a long command would hide its last step.
REQUEST_MAX_CHARS = 4000

# Alone, one of these needs no name in front: "Open this page?", then the address.
_SAYS_IT_ALL = frozenset("url path text title message name query content question prompt".split())
_SECRET_ARG = re.compile(r"password|passwd|secret|token|api_?key", re.IGNORECASE)
# Direction marks and zero-width characters can make a command read as another one.
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def _in_words(name: str, args: dict) -> dict:
    """The arguments the way a person can check them: "id: rc3e8f7b5" deletes which reminder?"""
    from .tools import times_and_names

    try:
        return times_and_names(name, args)
    except Exception:  # a store that can't be read must not keep the prompt from being asked
        _log.debug("could not look up what %s is about", name, exc_info=True)
        return args


# What happens on a page that is open already. The others name an address themselves.
_ON_A_PAGE: frozenset[str] = frozenset(
    ("browser_click", "browser_fill", "browser_eval", "browser_close")
)


def _page_for(args: dict, state: AppState | None) -> str:
    bridge = getattr(state, "browser", None)
    if bridge is None or not hasattr(bridge, "page_for"):
        return ""
    try:
        return bridge.page_for(state, args.get("tab_id"))
    except Exception:  # Chrome that has gone meanwhile must not keep the prompt from being asked
        _log.debug("could not look up the page", exc_info=True)
        return ""


def _mcp_request(args: dict, state: AppState | None) -> str:
    """A call to a connected tool: which one, what its server says it does, and what is sent there.

    It was a line of JSON under two names, for something that can delete a page or write to a
    colleague.
    """
    server, tool = str(args.get("server") or "?"), str(args.get("tool") or "?")
    lines = [f"{tool} in {server}"]
    about = getattr(getattr(state, "mcp", None), "about", None)
    if about is not None and (said := about(server, tool)):
        lines.append(f"What {server} says it does: {said}")
    given = args.get("arguments")
    if isinstance(given, dict) and given:
        # What is empty too: an empty text can be what empties a page.
        lines += ["", *_lines({k: '""' if v == "" else v for k, v in given.items()}.items())]
    return "\n".join(lines)


def _connect_request(args: dict) -> str:
    from . import mcp_catalog

    service = mcp_catalog.find(str(args.get("service") or ""))
    if service is None:
        return str(args.get("service") or "")
    if service.id == "github":
        return "GitHub\nCagentic will use the account that Git on this computer is signed in to."
    return (
        f"{service.name}\nIts sign-in page opens in your browser. You decide there what to allow."
    )


def _lines(items: Iterable[tuple[str, Any]]) -> list[str]:
    lines = []
    for key, value in items:
        if _SECRET_ARG.search(str(key)):
            value = "••••"
        elif not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, default=str)
        lines.append(f"{str(key).replace('_', ' ')}: {value}")
    return lines


def _to_be_committed(args: dict, state: AppState) -> str:
    """The files a commit takes. "all: true" and a message were all there was to say yes to."""
    from .git_tools import commit_preview

    return commit_preview(args, state.workspace)


def describe_request(name: str, args: dict, state: AppState | None = None) -> str:
    """Everything the call would do, in full, for an approval prompt.

    The one-line summary stops at 77 characters and is empty for a dozen tools,
    so "Run a PowerShell command", "Commit" or "Change a setting" was all there
    was to say yes to, without the command, the message or the setting.
    """
    if name in SHELL_TOOLS:
        text = str(args.get("command") or "")
    elif name == "exit_plan_mode":
        text = str(args.get("plan") or "")
    elif name == "mcp_call":
        text = _mcp_request(args, state)
    elif name == "mcp_connect":
        text = _connect_request(args)
    elif name == "github_api":
        from .github import in_words

        what, sent = in_words(args)
        text = "\n".join([what, *_lines(sent.items())])
    elif name == "git_commit" and state is not None and (files := _to_be_committed(args, state)):
        text = f"{args.get('message') or ''}\n\n{files}"
    else:
        if name in ("agent_call", "agent_call_async") and args.get("prompt"):
            # A name for the job and a narrower set of tools give nobody more to decide.
            args = {k: v for k, v in args.items() if k not in ("title", "tools")}
        said = {k: v for k, v in _in_words(name, args).items() if v not in (None, "", [], {})}
        key = next(iter(said), "")
        text = "\n".join(_lines(said.items()))
        if len(said) == 1 and key in _SAYS_IT_ALL:
            text = text.partition(": ")[2]
        if name in _ON_A_PAGE and (page := _page_for(args, state)):
            text = f"on: {page}\n{text}"
    text = _INVISIBLE.sub(lambda m: f"\\u{ord(m.group()):04x}", text).strip()
    if len(text) > REQUEST_MAX_CHARS:
        keep = REQUEST_MAX_CHARS // 2
        hidden = len(text) - 2 * keep
        text = f"{text[:keep]}\n… {hidden:,} more characters …\n{text[-keep:]}"
    return text


# Where "always allow anything that starts like this" is not a small thing to
# agree to: commands that run whatever they are handed, delete, overwrite, or
# send something out. For these the exact command is offered, nothing broader.
_EXACT_ONLY: frozenset[str] = _WRAPPERS | frozenset(
    "rm rmdir rd del erase ri remove-item unlink shred dd format mkfs diskpart "
    "cp mv ln tee sed awk copy move ren rename xcopy robocopy copy-item move-item set-content "
    "add-content out-file chmod chown icacls reg curl wget iwr irm invoke-webrequest "
    "invoke-restmethod scp sftp rsync ssh nc kill killall pkill taskkill stop-process shutdown "
    "reboot iex invoke-expression start-process source".split()
)
_EXACT_ONLY_GIT: frozenset[str] = frozenset(
    "push clean reset checkout restore rebase rm branch stash config".split()
)
# Here the arguments only say what to look at, so "ls src" is a yes to ls. With
# the second word in the rule, `ls tests` asked all over again.
_ONLY_LOOKS: frozenset[str] = frozenset(
    "ls dir tree pwd echo wc which where whoami hostname date du df stat ps get-childitem "
    "get-location get-date get-process test-path".split()
)
_INTERPRETERS: frozenset[str] = frozenset("python python3 py node deno bun perl ruby php".split())
_SUBCOMMANDS: frozenset[str] = frozenset(
    "git gh npm pnpm yarn docker kubectl cargo go dotnet pip uv poetry conda winget choco".split()
)
# Here the second word says nothing yet: "npm run" is every script there is.
_THIRD_WORD: frozenset[tuple[str, str]] = frozenset(
    {(tool, "run") for tool in ("npm", "pnpm", "yarn", "bun")}
    | {(tool, "dlx") for tool in ("pnpm", "yarn")}
    | {(tool, "-m") for tool in ("python", "python3", "py")}
    | {("npm", "exec"), ("deno", "task"), ("docker", "compose")}
)
_RUNS_A_PROGRAM: frozenset[tuple[str, str]] = frozenset(
    (tool, "run") for tool in ("uv", "poetry", "pipenv", "pdm", "hatch")
)


def _command_head(words: list[str]) -> list[str]:
    """The leading words that say what a command does: "git status", "npm run
    build". [] when no such prefix is safe to approve in general."""
    program = _program(words[0])
    second = words[1] if len(words) > 1 else ""
    if program in _EXACT_ONLY or (program == "git" and second in _EXACT_ONLY_GIT):
        return []
    if program in _ONLY_LOOKS:
        return words[:1]
    if (program, second) in _RUNS_A_PROGRAM:
        inner = _command_head(words[2:]) if len(words) > 2 else []
        return [*words[:2], *inner] if inner else []
    if (program, second) in _THIRD_WORD:
        return words[:3] if len(words) > 2 and not words[2].startswith("-") else []
    if program in _INTERPRETERS | _SUBCOMMANDS and (not second or second.startswith("-")):
        return []
    return words[:2]


def suggest_rule(name: str, args: dict, workspace: Path | None = None) -> str:
    """A narrow allow-rule covering this call, or "" if none reads naturally.

    Offered at the prompt so approving `git status` grants `git status`, not
    every shell command the model ever wants to run.
    """
    if name in SHELL_TOOLS:
        command = str(args.get("command") or "").strip()
        # Anything with a shell operator is too varied to generalise safely, so
        # don't offer a rule at all. A line break is one too.
        if not command or _SHELL_OPERATORS.search(command):
            return ""
        words = command.split()
        head = _command_head(words)
        # Quotes and wildcards would mean something else inside a rule.
        if head and re.fullmatch(r"[\w./\\:@%+=, -]+", " ".join(head)):
            return f"{name}({' '.join(head)} *)"
        if len(command) <= 80 and not re.search(r"[*?\[]", command):
            return f"{name}({command})"
        return ""
    if name == "mcp_call":
        server = str(args.get("server") or "").strip()
        return f"mcp_call({server}/*)" if server else ""
    if name in FETCH_TOOLS:
        from urllib.parse import urlparse

        try:
            parsed = urlparse(str(args.get("url") or ""))
            port = f":{parsed.port}" if parsed.port else ""
        except ValueError:
            return ""
        if parsed.scheme in ("http", "https") and parsed.hostname:
            return f"{name}({parsed.scheme}://{parsed.hostname}{port}/*)"
        return ""
    if name in EDIT_TOOLS or name == "read_file":
        path = args.get("path")
        if isinstance(path, str) and path:
            if workspace is not None:
                # Where the file really is; a folder outside the workspace is
                # refused by the tool anyway, so a rule for one would be noise.
                inside = [s for s in _path_subjects(path, workspace)[0] if not _is_absolute(s)]
                path = inside[0] if inside else ""
            parent = str(Path(path).parent).replace(os.sep, "/")
            if parent and parent != "." and not _is_absolute(parent) and ".." not in parent:
                return f"{name}({parent}/*)"
    return ""


def _is_absolute(path: str) -> bool:
    return path.startswith(("/", "\\", "~")) or bool(re.match(r"[A-Za-z]:", path))


def rule_title(rule: str) -> str:
    """A rule in words, for a button or a list: "git status …", not
    "run_bash(git status *)"."""
    tool, pattern = _split_rule(rule)
    if not pattern:
        from .tool_labels import permission_label

        return permission_label(tool).lower()
    if tool in SHELL_TOOLS:
        return f"{pattern[:-2]} …" if pattern.endswith(" *") else pattern
    place = pattern[:-2] if pattern.endswith("/*") else pattern
    if tool in EDIT_TOOLS or tool == "read_file":
        what = "reading" if tool == "read_file" else "changes to"
        folder = place.replace("/", os.sep)  # as the rest of the card writes it on Windows
        return f"{what} files in {folder}"
    if tool in FETCH_TOOLS:
        return f"pages on {place.split('://')[-1]}"
    if tool == "mcp_call":
        return f"everything in {place}"
    return f"{tool.replace('_', ' ')}: {pattern}"


def terminal_resolver(name: str, args: dict, state: AppState) -> str:
    """Ask at the terminal, with the words and the choices of the app's card.

    Ctrl-C stops the whole reply, like the Stop button next to that card. It used to count as a
    no, and the model went on without the call.
    """
    from . import ui
    from .tool_labels import always_label, permission_label

    ui.prepare_for_input()
    every_time = asks_every_time(name, args, state)
    planned = name == "exit_plan_mode"
    # The narrow standing approval comes before the blanket one: "always allow every command" is
    # a much bigger grant than a person usually means when they approve `git status`.
    rule = "" if every_time else suggest_rule(name, args, state.workspace)
    covers = "any command" if name in SHELL_TOOLS else always_label(name)

    print()
    ui.heading(f"Approval needed · {permission_label(name)}")
    # The actual patch, not just "replace 1 occurrence(s)": approving a change you can't see was
    # the biggest trust gap in the REPL. As much of it as leaves the question on the screen.
    rows = shutil.get_terminal_size((80, 24)).lines
    patch = describe_change(name, args, state, max_lines=min(PREVIEW_MAX_LINES, max(8, rows - 10)))
    request = "" if patch else describe_request(name, args, state)
    if patch:
        print(patch)
    elif planned and request:
        print()
        print(ui.render_markdown(request))
        print()
    elif request:
        ui.code_block(request)
    if name in SHELL_TOOLS and args.get("network"):
        # The sandbox denies the network by default, so a call that asks for it is another thing.
        ui.warn("It asks for the network.")
    if name in FETCH_TOOLS:
        ui.meta(NOVEL_FETCH_NOTE)
    elif every_time and not planned:
        ui.meta(EVERY_TIME_NOTE)

    choices = {"y": "approve", "n": "keep planning" if planned else "deny"}
    if rule:
        choices["r"] = f"always allow {rule_title(rule)}"
    if not every_time:
        choices["a"] = f"always allow {covers}"
    line = ""
    for part in [*(f"{key} {does}" for key, does in choices.items()), "? explains"]:
        if line and ui._vlen(f"{line} · {part}") > ui.width() - 4:
            ui.meta(line)
            line = ""
        line = f"{line} · {part}" if line else part
    ui.meta(line)
    hint = "/".join([*(key for key in choices if key != "n"), "N"])
    known = {"": "n", "no": "n", "yes": "y", "rule": "r", "always": "a", "all": "yolo"}
    for _attempt in range(3):
        try:
            answer = ui.input_prompt("Approve?", hint).strip().lower()
        except EOFError:
            print()
            if ui.keyboard_attached():
                return "no"
            ui.meta("nobody can answer here; --allowed-tools or --yolo approve beforehand")
            return "unanswered"
        except KeyboardInterrupt:
            print()
            raise
        answer = known.get(answer, answer)
        if answer in choices or answer in ("never", "yolo"):
            break
        if answer != "?":
            # A slip of the finger used to count as "no", and the model was told that the user had
            # refused.
            ui.warn(f"{ui.truncate(ui.single_line(answer), 30)!r} is not one of the choices")
            continue
        explained = {
            "y": "approve this once",
            "n": "deny this once, like Enter; the model goes on without it",
            "r": f"approve, and don't ask again for {rule_title(rule)} until you quit"
            if rule
            else "",
            "a": f"approve, and don't ask again for {covers} until you quit",
            "never": f"deny {covers} until you quit",
            "yolo": "approve everything until you quit",
            "Ctrl-C": "stop the reply",
        }
        for key, does in explained.items():
            if key in choices or len(key) > 1:
                ui.field(key, does, label_width=8)
    else:
        ui.warn("that was none of the choices, so it was denied")
        return "no"

    if answer == "r":
        ui.info(f"won't ask again for {rule_title(rule)} until you quit")
        ui.meta(f"/rules allow {rule} keeps it for good")
    elif answer == "a":
        ui.info(f"won't ask again for {covers} until you quit · /rules takes it back")
    elif answer == "never":
        ui.info(f"{covers} is denied until you quit · /rules takes it back")
    elif answer == "yolo":
        state.update(yolo=True)
        ui.warn("everything is approved until you quit · /yolo off ends it")
    return {"y": "yes", "yolo": "yes", "r": "rule", "a": "always", "n": "no"}.get(answer, answer)
