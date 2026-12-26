"""Centralized runtime state — AppState store with subscriber notifications.

Mirrors the React `useAppState` pattern in plain Python: a single mutable
record, observers register a callback and get notified on every update.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


Listener = Callable[["AppState", str, Any], None]


@dataclass
class AppState:
    # core paths / identity
    workspace: Path
    home: Path

    # how the assistant addresses you, e.g. "Sam".
    user_name: str | None = None

    # service auth
    github_token: str | None = None
    default_repository: str | None = None
    workspace_boundary: Path | None = None
    active_model_spec: str | None = None

    # behavior switches
    yolo: bool = False  # auto-approve all tool calls
    insecure_ssl: bool = False  # turn off TLS verify (school MITM)
    tools_enabled: bool = True  # native ollama tool calls vs text-protocol
    # Whether the model may draw charts and tables into the page. Only the web UI
    # renders them, so when it is off the tool is withheld rather than offered and
    # ignored — which also keeps its schema out of the context budget.
    #
    # Off by default because the default front end is the terminal, which draws
    # nothing: the gateway is the one surface that can, and it says so explicitly
    # (Gateway._rebuild_suffix / _chat_settings_applied). Defaulting this on meant
    # every REPL session paid for a tool whose output it could not render.
    panels_enabled: bool = False
    dry_run: bool = False  # hard safety gate: external mutations are blocked

    # Effort dial — how much effort/thoroughness the model applies. One of
    # "low" | "medium" | "high". Injected into the system prompt; higher means
    # more exploration before acting and more verification after.
    effort: str = "medium"

    # per-tool permission cache: name -> "always"|"once"|"never"|None
    permissions: dict[str, str] = field(default_factory=dict)

    # Approval mode between "prompt for everything" and yolo:
    #   "ask"          — prompt for every mutating tool (the default)
    #   "accept_edits" — file changes inside the workspace go through without a
    #                    prompt; shell, network and browser still ask.
    # yolo stays a separate switch because it means "approve literally
    # everything", including shell commands, and several call sites read it.
    approval_mode: str = "ask"

    # Ask before *every* tool, including the read-only ones that normally go
    # through silently. Its own switch rather than a third `approval_mode` value
    # for the same reason yolo is: it sits at a different point in the ordering —
    # above the read-only allowance rather than below it — and reads as a mode of
    # its own to anyone looking at the toolbar.
    ask_all: bool = False

    # Pattern permission rules, {"allow": [...], "deny": [...]}, merged from
    # user config and the workspace's .cagentic/settings*.json. Empty means
    # "none configured" — resolved lazily so a /cd picks up the new project's
    # rules without every caller having to remember to refresh them.
    permission_rules: dict[str, list[str]] = field(default_factory=dict)

    # files we've read/edited this session (relative paths, in order)
    file_history: list[str] = field(default_factory=list)

    # worktree stack — entered worktree dirs we'll pop back to.
    worktree_stack: list[str] = field(default_factory=list)

    # Plan mode: read-only, no mutating tools.
    plan_mode: bool = False

    # Lightweight per-session todo list (TodoWrite). Separate from persistent
    # reminders (cagentic.reminders) — these are scratch for the current turn.
    todos: list[dict] = field(default_factory=list)

    # In-memory briefs (BriefTool): name -> markdown.
    briefs: dict[str, str] = field(default_factory=dict)

    # Enabled tool groups — controls which tool schemas are sent to the model.
    # None means "use tools.DEFAULT_GROUPS".
    tool_groups: set[str] | None = None

    # When set, the ONLY tools this agent has — a narrower cut than tool_groups,
    # for an agent that must not hold a whole group. Built for unattended
    # routines (routine_agent.py): `life` holds routine_delete and
    # email_connection_create next to the harmless reads, and a group filter
    # cannot take the one without the others. Enforced at the gate
    # (permissions.tool_is_enabled), not just in the schemas offered.
    tool_allowlist: frozenset[str] | None = None

    # Nobody reads along or can answer: a routine, or a helper of another agent. Its prompt then
    # doesn't speak of a chat, and doesn't send the user to Settings for what only it lacks.
    unattended: bool = False

    # Edit history for /undo, /diff and /rewind, and for Undo in the app: list of
    #   {"id", "ts", "path", "before", "after", "op", "turn"}
    # `turn` groups edits by the user turn that caused them, which is what
    # makes /rewind able to undo "everything since turn N" as one unit.
    edit_history: list[dict] = field(default_factory=list)

    # Monotonic counter of user turns this session. Incremented by the engine
    # at the start of each turn; edits recorded during it carry this value.
    turn_index: int = 0

    # Per-turn map of {absolute_path: failed_edit_count}. Reset by the engine.
    edit_fails: dict = field(default_factory=dict)

    # Per-turn set of absolute paths the model has already read this turn.
    files_read: set[str] = field(default_factory=set)

    # {absolute_path: "mtime_ns:size"} as of the last time we read or wrote it.
    # Deliberately NOT reset per turn: the point is to notice that a file changed
    # underneath a long session — someone editing in their editor while a turn
    # runs — before an edit writes the whole file back and discards their work.
    file_versions: dict[str, str] = field(default_factory=dict)

    # per-model facts learned at runtime (e.g. tools_supported)
    models: dict[str, dict] = field(default_factory=dict)

    # Live MCP client (cagentic.mcp_client.MCPManager). Created lazily on first
    # mcp_* tool call.
    mcp: object | None = None

    # Live browser bridge (cagentic.browser.BrowserBridge) — the localhost
    # channel to the companion Chrome extension. Started at launch or lazily.
    browser: object | None = None

    _listeners: list[Listener] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def update(self, **changes: Any) -> None:
        for key, value in changes.items():
            if not hasattr(self, key):
                raise AttributeError(f"AppState has no field '{key}'")
            old = getattr(self, key)
            if old == value:
                continue
            setattr(self, key, value)
            for fn in list(self._listeners):
                try:
                    fn(self, key, value)
                except Exception:
                    # A listener failing (e.g. a silent autosave) must not
                    # abort the update or the other listeners — but it should
                    # be visible in the logs rather than vanishing.
                    logger.warning("AppState listener failed on update of %r", key, exc_info=True)

    def push_file(self, path: str) -> None:
        if path in self.file_history:
            self.file_history.remove(path)
        self.file_history.append(path)
        del self.file_history[:-50]  # cap

    # convenience: turn the state into the dict ToolContext-shaped objects expect
    def to_tool_ctx_kwargs(self) -> dict[str, Any]:
        return {
            "root": self.workspace,
            "yolo": self.yolo,
            "github_token": self.github_token,
            "default_repository": self.default_repository,
            "workspace_boundary": self.workspace_boundary,
            "insecure_ssl": self.insecure_ssl,
        }


# What is the same in every chat of the app: who the person is, what they allow, which tools there
# are, and the connections that are open.
_THE_APPS = (
    *("home", "user_name", "github_token", "insecure_ssl", "dry_run", "approval_mode"),
    *("permissions", "permission_rules", "tool_groups", "models", "mcp", "browser"),
)
# The same as well, unless a chat has an answer of its own for the length of a reply.
_UNLESS_ITS_OWN = ("yolo", "ask_all", "effort", "panels_enabled")


class ChatState(AppState):
    """The state of one chat in the app, where several can be answered at once.

    Its folder, its model, its to-dos and what was read and changed in it are its own. With one
    state for all of them, a chat that was opened during a reply took the folder away from it.
    What the chats have in common is read from the app's state and written there, so a setting
    counts in all of them from the moment it is changed.
    """

    def __init__(self, app: AppState, workspace: Path) -> None:
        self._app = app
        self._own: dict[str, Any] = {}
        for each in fields(AppState):
            if each.name in _THE_APPS + _UNLESS_ITS_OWN:
                continue
            if each.default_factory is not MISSING:
                setattr(self, each.name, each.default_factory())
            elif each.default is not MISSING:
                setattr(self, each.name, each.default)
        self.workspace = workspace
        self.plan_mode, self.tools_enabled = app.plan_mode, app.tools_enabled
        self._listeners = app._listeners

    @contextmanager
    def own(self, **answers: Any) -> Iterator[None]:
        """Have this chat go by *answers* for now, whatever the app's are or become meanwhile."""
        before, self._own = self._own, {**self._own, **answers}
        try:
            yield
        finally:
            self._own = before


def _shared(name: str) -> property:
    def read(chat: ChatState) -> Any:
        own = chat._own  # another thread can end them in between
        return own[name] if name in own else getattr(chat._app, name)

    return property(read, lambda chat, value: setattr(chat._app, name, value))


for _name in _THE_APPS + _UNLESS_ITS_OWN:
    setattr(ChatState, _name, _shared(_name))
