"""can_use_tool(): formal permission gate.

Decision sources, in order:
    1. Dry-run hard gate for every mutating tool.
    2. Deny rules — beat everything below, including the cache and yolo. A
       deny list that any later source could override wouldn't be a deny list.
    3. Per-tool cache in AppState.permissions ('always'/'never').
    4. Plan-mode gate.
    5. Read-only tools — always allowed without prompting.
    6. Allow rules — pattern matches like run_bash(git status*).
    7. accept_edits mode — workspace-contained file changes go through.
    8. yolo mode — always allowed.
    9. Resolver callback — interactive y/n/a prompt for the REPL,
       or auto-decide for the SDK / headless caller.

Rules are `tool` or `tool(glob)`, where the glob is matched against the one
argument that decides what the call actually does — the command for a shell
tool, the path for a file tool, "server/tool" for mcp_call (see _subjects).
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
from pathlib import Path
from typing import Callable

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
    # asking the user is interactive but not destructive — skip the
    # extra approval prompt so it just shows the question.
    "ask_user_question",
    # web
    "web_fetch",
    "web_search",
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
    "reminder_list",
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
# is approved like any other change.
SELF_MANAGED: set[str] = {"memory", "skill_save"}


def _self_managed_ok(name: str, args: dict, state: AppState) -> bool:
    if name == "memory":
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
    "The model wrote this address itself after reading something. "
    "Check it doesn't carry anything private."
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


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/")


def fetch_is_novel(args: dict, messages: list | None) -> bool:
    """True when a web_fetch should ask because its address is new text.

    `messages` is the engine's conversation. Only user and tool messages count
    as sources: an assistant message is the model's own writing, and that is
    exactly where a composed exfiltration URL would first appear.
    """
    if not messages:
        return False
    url = _normalize_url(str(args.get("url") or ""))
    if not url:
        return False
    read_something = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "tool":
            read_something = True
        if role not in ("user", "tool"):
            continue
        if url in _message_text(message):
            return False
    # Nothing has been read yet, so nothing in the context came from anyone but
    # the user and the system prompt: there is nothing for a URL to smuggle.
    return read_something


# Resolver: (tool_name, args, state) -> 'yes' | 'always' | 'no' | 'never'
Resolver = Callable[[str, dict, AppState], str]


def auto_deny_resolver(name: str, args: dict, state: AppState) -> str:
    """Default for headless / SDK use: never prompt, deny mutating ops."""
    return "no"


# Tools allowed in plan mode even though they aren't strictly read-only —
# things the model needs to organize its thinking without touching the world.
PLAN_MODE_EXTRAS = {
    "enter_plan_mode",
    "ask_user_question",
    "todo_write",
    # Remembering what the user just said changes nothing they are planning.
    "memory",
    "tool_search",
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


def _subjects(name: str, args: dict) -> list[str]:
    """The strings a rule's glob is matched against for this call.

    More than one because a path is worth matching both as the model wrote it
    and as an absolute path — a rule saying `edit_file(src/*)` should hold
    whether the model passed "src/a.py" or "/home/me/proj/src/a.py".
    """
    if name in ("run_bash", "bash_async", "powershell"):
        return [str(args.get("command") or "")]
    if name == "mcp_call":
        return [f"{args.get('server', '')}/{args.get('tool', '')}"]
    if name.startswith("browser_"):
        return [str(args.get("url") or args.get("selector") or "")]
    if name.startswith("gh_") or name == "github_api":
        return [str(args.get("repo") or args.get("repository") or "")]
    path = args.get("path")
    if isinstance(path, str) and path:
        subjects = [path]
        try:
            resolved = str(Path(path).expanduser())
        except (OSError, ValueError, RuntimeError):
            resolved = ""
        if resolved and resolved != path:
            subjects.append(resolved)
        return subjects
    for key in ("name", "query", "url", "text"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return [value]
    return [""]


def _rule_matches(rule: str, name: str, args: dict) -> bool:
    """Does `rule` (either "tool" or "tool(glob)") cover this call?"""
    rule = (rule or "").strip()
    if not rule:
        return False
    if "(" not in rule or not rule.endswith(")"):
        return rule == name
    tool, _, pattern = rule[:-1].partition("(")
    if tool.strip() != name:
        return False
    pattern = pattern.strip()
    if not pattern or pattern == "*":
        return True
    for subject in _subjects(name, args):
        # fnmatch, not re: a glob is what a user can write correctly in a
        # config file, and '*' spanning '/' is the behaviour people expect
        # from `src/*`.
        if fnmatch.fnmatch(subject, pattern):
            return True
    return False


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
        if filename in LOCAL_SETTINGS_FILES:
            merged["allow"].extend(rules["allow"])
        elif rules["allow"]:
            _log.warning(
                "ignoring %d allow rule(s) in %s: a committed file cannot grant "
                "permissions — move them to settings.local.json",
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


def _matching_rule(rules: list[str], name: str, args: dict) -> str | None:
    for rule in rules:
        if _rule_matches(rule, name, args):
            return rule
    return None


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
    from .tools import DEFAULT_GROUPS, TOOL_ALIASES, TOOL_GROUPS, resolve_groups

    groups = state.tool_groups
    groups = resolve_groups(groups) if groups else set(DEFAULT_GROUPS)
    canonical = TOOL_ALIASES.get(name, name)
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
    # Before any permission question: is this tool even available to this agent?
    # A group the caller does not have is not a thing to approve or deny, it is
    # a thing that does not exist for them.
    if not tool_is_enabled(name, state):
        return False, f"tool '{name}' is not in an enabled tool group"

    # Dry-run is stronger than every cached/session permission and cannot be
    # bypassed by yolo mode or by leaving plan mode.
    if getattr(state, "dry_run", False) and name not in READ_ONLY:
        return False, "dry run active — mutating tools blocked"

    rules = effective_rules(state)

    # Deny rules outrank everything below, including the session cache and
    # yolo. A "never run rm -rf" that yolo could switch off would be useless.
    denied = _matching_rule(rules["deny"], name, args)
    if denied is not None:
        return False, f"denied by rule {denied}"

    cached = state.permissions.get(name)
    if cached == "always":
        return True, "permission cache: always"
    if cached == "never":
        return False, "permission cache: never"

    # Plan-mode gate: only read-only tools are allowed. Above the allow rules
    # deliberately — plan mode is an explicit "not right now" and a standing
    # project approval must not quietly override it.
    if getattr(state, "plan_mode", False) and name != "exit_plan_mode":
        if name not in READ_ONLY and name not in PLAN_MODE_EXTRAS:
            return False, "plan mode active — mutating tools blocked"
    # exit_plan_mode deliberately falls through to the resolver rather than
    # being waved past here. Leaving plan mode is the moment the agent stops
    # proposing and starts changing things, so it is the one decision that
    # should be the user's — the plan itself is rendered at the prompt.

    # Reading is normally silent — a turn can open a dozen files and prompting for
    # each would make approval meaningless through sheer volume. "Ask for
    # everything" is the deliberate opt-out, for watching exactly what a model
    # touches. It sits above the allow rules so a standing approval cannot quietly
    # switch it back off, the same way plan mode does.
    novel_fetch = name in FETCH_TOOLS and fetch_is_novel(args, messages)
    if name in READ_ONLY and not getattr(state, "ask_all", False) and not novel_fetch:
        return True, "read-only tool"

    if (
        name in SELF_MANAGED
        and not getattr(state, "ask_all", False)
        # Headless agents (sub-agents) answer every question "no"; they don't
        # get to write the user's memory or skills behind that either.
        and resolver is not auto_deny_resolver
        and _self_managed_ok(name, args, state)
    ):
        return True, "Cagentic's own memory and skills"

    allowed = _matching_rule(rules["allow"], name, args)
    if allowed is not None:
        return True, f"allowed by rule {allowed}"

    if getattr(state, "approval_mode", "ask") == "accept_edits" and _is_workspace_edit(
        name, args, state
    ):
        return True, "accept-edits mode (workspace file change)"

    if state.yolo:
        return True, "yolo mode"

    answer = resolver(name, args, state) or "no"
    if answer == "always":
        state.permissions[name] = "always"
        return True, "user approved (always)"
    if answer == "never":
        state.permissions[name] = "never"
        return False, "user denied (never)"
    if answer == "yes":
        return True, "user approved"
    return False, "user denied"


# Tools whose effect is a file change we can show as a diff before approving.
DIFFABLE: frozenset[str] = frozenset({"write_file", "edit_file", "replace_lines", "multi_edit"})

# Keep the approval preview short enough to stay on one screen next to the
# prompt — the full change is always available afterwards via /diff.
PREVIEW_MAX_LINES = 24


def describe_change(name: str, args: dict, state: AppState, *, colorize: bool = True) -> str:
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
        body = _diff.render(before, after, path, max_lines=PREVIEW_MAX_LINES, colorize=colorize)
        if not body:
            return ""
        adds, dels = _diff.stats(before, after)
        header = f"  {path}  +{adds} -{dels}"
        return header + "\n" + body
    except Exception:
        # A broken preview must never block the approval it is only annotating.
        return ""


def suggest_rule(name: str, args: dict) -> str:
    """A narrow allow-rule covering this call, or "" if none reads naturally.

    Offered at the prompt so approving `git status` grants `git status`, not
    every shell command the model ever wants to run.
    """
    if name in ("run_bash", "bash_async", "powershell"):
        command = str(args.get("command") or "").strip()
        if not command:
            return ""
        # First two words is the useful granularity: "git status", "npm test",
        # "pytest -q" → "pytest". Anything with a shell operator is too varied
        # to generalise safely, so don't offer a rule at all.
        if any(ch in command for ch in "|;&><$`"):
            return ""
        head = " ".join(command.split()[:2])
        return f"{name}({head}*)" if head else ""
    if name == "mcp_call":
        server = str(args.get("server") or "").strip()
        return f"mcp_call({server}/*)" if server else ""
    if name in FETCH_TOOLS:
        from urllib.parse import urlparse

        try:
            parsed = urlparse(str(args.get("url") or ""))
        except ValueError:
            return ""
        if parsed.scheme in ("http", "https") and parsed.hostname:
            return f"{name}({parsed.scheme}://{parsed.hostname}/*)"
        return ""
    if name in EDIT_TOOLS or name == "read_file":
        path = args.get("path")
        if isinstance(path, str) and path:
            parent = str(Path(path).parent).replace(os.sep, "/")
            if parent and parent not in (".", "/"):
                return f"{name}({parent}/*)"
    return ""


def terminal_resolver(name: str, args: dict, state: AppState) -> str:
    """Interactive REPL resolver.

    Choices (case-insensitive):
        y, yes          → allow this one call
        n, no, <Enter>  → deny this one call
        a, always       → always allow THIS tool
        yolo, all       → flip yolo mode ON: allow EVERYTHING this session
        never           → never allow THIS tool again
    """
    from . import ui

    ui.prepare_for_input()

    action = "Run tool"
    detail: object = ""
    command: object | None = None
    if name in ("run_bash", "bash_async", "powershell"):
        action = "Run shell command"
        command = args.get("command", "")
        if args.get("network"):
            # The sandbox denies network by default, so a call asking for it is
            # materially different from a normal command and must say so.
            action = "Run shell command WITH NETWORK ACCESS"
    elif name == "write_file":
        action = "Write file"
        detail = args.get("path", "")
    elif name == "edit_file":
        action = "Edit file"
        detail = args.get("path", "")
    elif name == "note_write":
        action = "Save persistent note"
        detail = args.get("name", "")
    elif name == "reminder_add":
        action = "Create reminder"
        detail = str(args.get("text", ""))[:80]
    elif name == "mcp_call":
        action = "Call connected service"
        detail = f"{args.get('server', '?')}/{args.get('tool', '?')}"
    elif name.startswith("browser_"):
        action = "Control browser"
        detail = args.get("url") or args.get("selector") or name.removeprefix("browser_")
    elif name.startswith("gh_") or name == "github_api":
        action = "Change GitHub data"
        detail = args.get("repo") or args.get("repository") or name
    elif name == "git_commit":
        action = "Commit to git"
        detail = str(args.get("message", "")).splitlines()[0][:80]
    elif name == "exit_plan_mode":
        action = "Approve this plan and start making changes"
        detail = ""
    elif name in FETCH_TOOLS:
        action = "Fetch a web address that isn't in this chat"
        detail = args.get("url", "")

    print()
    ui.heading("Approval required")
    print()
    ui.list_item(action, detail=f"tool: {name}", marker="!")
    if command is not None:
        print()
        ui.code_block(str(command))
    # Show the actual patch, not just "replace 1 occurrence(s)" — approving a
    # change you can't see was the biggest trust gap in the REPL.
    patch = describe_change(name, args, state)
    if patch:
        print()
        print(patch)
    if name == "exit_plan_mode":
        # The plan is the thing being approved, so it goes on screen the same
        # way a patch does — approving a plan you cannot see is the same trust
        # gap that put the diff here.
        plan_text = str(args.get("plan") or "").strip()
        if plan_text:
            print()
            print(ui.render_markdown(plan_text))
    if detail:
        ui.field("target", detail)
    ui.field("workspace", ui._short_path(str(state.workspace)))
    if name in FETCH_TOOLS:
        ui.meta(NOVEL_FETCH_NOTE)
    print()
    ui.meta(f"Enter or n deny · y allow once · a always allow {name}")
    rule = suggest_rule(name, args)
    if rule:
        # Offer the narrow standing approval before the blanket one — "always
        # allow every shell command" is a much bigger grant than the user
        # usually means when they approve `git status`.
        ui.meta(f"rule: allow just {rule}")
    ui.meta("advanced: never deny this tool going forward · yolo auto-approves all changes")
    try:
        prompt_hint = "y/N/a/rule" if rule else "y/N/a"
        ans = ui.input_prompt("Decision", prompt_hint).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        ui.meta("approval cancelled · denied")
        return "no"

    if ans == "rule" and rule:
        rules = dict(getattr(state, "permission_rules", None) or {})
        allow = list(rules.get("allow") or [])
        if rule not in allow:
            allow.append(rule)
        rules["allow"] = allow
        state.update(permission_rules=rules)
        ui.info(f"rule added: {rule} · session only, persist it with /rules allow {rule}")
        return "yes"
    if ans in ("yolo", "all"):
        state.update(yolo=True)
        ui.warn("yolo mode enabled for this session · disable with /yolo off")
        return "yes"
    if ans in ("a", "always"):
        return "always"
    if ans == "never":
        return "never"
    if ans in ("y", "yes"):
        return "yes"
    if ans not in ("", "n", "no"):
        ui.warn(f"unknown approval choice {ans!r} · denied")
    return "no"
