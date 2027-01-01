"""Interactive input with command and workspace-file completion.

Uses prompt_toolkit if available — giving a real popup for slash commands and
``@path`` attachments, persistent history, and an explicit multiline binding.
Falls back to readline tab-completion, then plain input().
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

from . import ui
from .config import is_secret_key
from .text_files import decode

logger = logging.getLogger(__name__)

# The one command catalog: (name, argument-spec, hint), grouped for /help.
#
# Both the completion popup and `/help` are built from this, so they can't drift
# apart the way two hand-maintained lists did. Keep a command's entry next to
# the others in its section; the REPL dispatches on the name in cli.repl().
COMMAND_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "conversation",
        [
            ("/new", "[title]", "start a fresh conversation"),
            ("/resume", "[id|number]", "list or resume a saved conversation"),
            ("/sessions", "", "list saved conversations"),
            ("/search", "<text>", "search saved conversations"),
            ("/save", "[title]", "force-save the current conversation"),
            ("/rename", "<new title>", "rename the current conversation"),
            ("/delete", "<id|number>", "delete a saved conversation"),
            ("/clear", "", "delete what was said in this chat (/new keeps it)"),
            ("/retry", "", "write the last reply anew (the app keeps both)"),
            ("/research", "<question>", "read many pages and write a report with sources"),
            ("/background", "[stop <n>|all]", "what is still at work, and end it"),
        ],
    ),
    (
        "context",
        [
            ("/context", "", "show context token usage"),
            ("/cost", "", "show token spend and cost for this session"),
            ("/compact", "", "summarize older turns, keep recent ones"),
            ("/effort", "[low|medium|high]", "show or set reasoning effort"),
        ],
    ),
    (
        "what I remember",
        [
            (
                "/memory",
                "[all|edit <id> <text>|forget <id>|undo|learn on|off|clear]",
                "what I've learned about you",
            ),
            ("/notes", "", "list saved notes (my knowledge base)"),
            ("/note", "<name>", "show a single note"),
            ("/remind", "[all|add|done|delete|clear]", "your reminders and to-dos"),
            ("/todo", "[add <text>|done <n>|clear]", "the checklist of this chat"),
            ("/name", "[your name]", "show or set what to call you"),
        ],
    ),
    (
        "files",
        [
            ("/cd", "[path]", "show or change the workspace directory"),
            ("/init", "[force]", "write an AGENTS.md describing this project"),
            ("/diff", "[N]", "show file edits from this session"),
            ("/undo", "", "revert the most recent file edit"),
            ("/rewind", "[n]", "undo a whole turn — files and conversation"),
        ],
    ),
    (
        "tools & permissions",
        [
            ("/tools", "", "list the tools I can call"),
            ("/groups", "[enable|disable <g>]", "which tool groups I'm given"),
            ("/plan", "[on|off]", "plan mode — read-only, no changes"),
            ("/accept", "[on|off]", "auto-approve file edits in the workspace"),
            ("/yolo", "[on|off]", "auto-approve tool calls"),
            (
                "/rules",
                "[allow|deny <rule>|remove <n>]",
                "what runs, or never runs, without asking",
            ),
        ],
    ),
    (
        "connections",
        [
            ("/mcp", "[connect|disconnect] [name]", "connect Notion, GitHub and others"),
            ("/browser", "", "Chrome extension status + setup"),
            ("/token", "[off]", "pair a phone with the desktop app (paused for now)"),
            ("/login", "<service>", "save a key, also of a search service, at a hidden prompt"),
            ("/logout", "<service>", "remove a saved key"),
            ("/whoami", "", "show the authenticated GitHub user"),
        ],
    ),
    (
        "models",
        [
            ("/model", "[name|number]", "choose another model"),
            ("/models", "", "list the models there are"),
            ("/pull", "[name]", "download a model, or see which suit this computer"),
            ("/load", "[name]", "put a model in memory now, so its first reply is quick"),
            ("/unload", "[name]", "free the memory that models take up"),
            ("/host", "[address]", "show or change where Ollama runs"),
        ],
    ),
    (
        "system",
        [
            ("/stream", "[on|off]", "toggle live token streaming"),
            ("/config", "", "show current config (tokens redacted)"),
            ("/set", "<key> <value>", "set a config value"),
            ("/skill", "[name]", "list project and user skills, or load one"),
            ("/hooks", "", "lifecycle hooks configured for this install"),
            ("/diag", "", "model / workspace / tools / data status"),
            ("/help", "", "show this list"),
            ("/quit", "", "leave Cagentic (or press Ctrl-D)"),
        ],
    ),
]

# Flat (name, hint) pairs for the completion popup, derived from the catalog.
SLASH_COMMANDS: list[tuple[str, str]] = [
    (name, f"{args}  —  {hint}" if args else hint)
    for _section, entries in COMMAND_GROUPS
    for name, args, hint in entries
]

# On a line of their own: somebody on the way out, not a message.
LEAVE_WORDS = frozenset({"exit", "quit", "exit()", "quit()", ":q", ":q!", ":wq", ":x"})

# Every command name the REPL knows, for the "did you mean" hint.
ALL_COMMANDS: list[str] = [
    *(name for name, _ in SLASH_COMMANDS),
    "/reminders",
    "/skills",
    "/learn",
    "/exit",
    "/bye",
    "/q",
]


def _toolbar_clean(value: object) -> str:
    """Collapse untrusted runtime labels into one terminal-safe line."""
    return " ".join(
        "".join(char for char in str(value) if ord(char) >= 32 and ord(char) != 127).split()
    )


def _toolbar_path(value: object) -> str:
    text = _toolbar_clean(value)
    try:
        home = str(Path.home())
        if text == home:
            return "~"
        if text.startswith(home + os.sep):
            return "~" + text[len(home) :]
    except (OSError, RuntimeError):
        pass
    return text


def _toolbar_text(context: dict[str, object], columns: int) -> str:
    """Compose a responsive, information-first prompt footer.

    Runtime state wins space over shortcut hints. This keeps safety modes
    visible even in a narrow split pane, while wider terminals also advertise
    the highest-value keyboard interactions.
    """
    columns = max(1, columns)
    model = _toolbar_clean(context.get("model", "model")) or "model"
    workspace = _toolbar_path(context.get("workspace", "~")) or "~"
    mode = _toolbar_clean(context.get("mode", "act")) or "act"
    approval = _toolbar_clean(context.get("approval", "ask")) or "ask"
    tools = _toolbar_clean(context.get("tools", "tools on")) or "tools on"
    beside = [_toolbar_clean(context["beside"])] if context.get("beside") else []
    # Empty outside a git work tree, so a non-repo workspace shows nothing
    # rather than a confusing placeholder.
    branch = _toolbar_clean(context.get("branch", ""))
    if len(branch) > 20:
        branch = branch[:19] + "…"

    # A model's file can have any name at all.
    if len(model) > 40:
        model = model[:39] + "…"
    # Where there is no room for the way to a folder: its own name.
    last = max(workspace.rfind("/"), workspace.rfind(os.sep))
    folder = "…" + workspace[last:] if last > 1 and len(workspace) - last > 1 else workspace
    if len(folder) > 28:
        folder = "…" + folder[-27:]

    # Branch sits next to the workspace: together they answer "where am I?",
    # which is what people get wrong when several sessions are open.
    places = [f"{place} ({branch})" if branch else place for place in (workspace, folder)]
    separator = "  |  "
    # The fullest of these that has room. It went by the width alone: "Qwen3 0.6B (Q4_K_M, uns…"
    # at 120 columns with room for all of it, and a folder that ended before its own name at 80.
    room = columns - len(separator) - len("/ · @") - 2
    for parts in (
        [mode, approval, tools, *beside, model, places[0]],
        [mode, approval, *beside, model, places[0]],
        [mode, approval, *beside, model, places[1]],
        [mode, approval, *beside, places[1]],
        [mode, approval, *beside],
    ):
        status = " · ".join(parts)
        if len(status) <= room:
            break
    # The longest hints that leave the state whole. They took their room first, and all that was
    # left of the folder at 110 columns was "…".
    for controls in (
        "Enter send · Esc+Enter newline · / commands · @ files",
        "/ commands · @ files",
    ):
        status_budget = columns - len(separator) - len(controls) - 2
        if len(status) <= status_budget:
            break
    else:
        controls = "/ · @"
        status_budget = max(1, columns - len(separator) - len(controls) - 2)
    if len(status) > status_budget:
        status = status[: max(0, status_budget - 1)] + "…"
    text = " " + status + separator + controls + " "
    if len(text) <= columns:
        return text
    if columns == 1:
        return "…"
    return text[: columns - 1] + "…"


def _attachment_fragment(text: str) -> tuple[str, str, str | None] | None:
    """Return ``(raw, path, quote)`` for an unfinished ``@path`` token.

    ``@`` inside an email address is ignored. Quoted paths deliberately stay
    open while a directory is being completed, so users can drill into names
    containing spaces without escaping each segment.
    """
    at = text.rfind("@")
    if at < 0 or (at > 0 and not text[at - 1].isspace()):
        return None
    raw = text[at + 1 :]
    if not raw:
        return raw, raw, None
    if raw[0] in {'"', "'"}:
        quote = raw[0]
        fragment = raw[1:]
        if quote in fragment:
            return None
        return raw, fragment, quote
    if any(char.isspace() for char in raw):
        return None
    return raw, raw, None


def _attachment_completions(
    text: str,
    workspace: Path,
    *,
    limit: int = 80,
) -> list[tuple[str, str, str, int]]:
    """Build deterministic completion rows for the active ``@path`` token.

    Each row is ``(replacement, display, detail, replace_length)``. Keeping
    filesystem work in this small pure helper makes the prompt behavior easy
    to regression-test without starting a terminal application.
    """
    parsed = _attachment_fragment(text)
    if parsed is None:
        return []
    raw, fragment, quote = parsed
    expanded = os.path.expandvars(fragment)
    fragment_path = Path(expanded).expanduser()
    ends_with_separator = bool(fragment) and fragment.endswith(("/", "\\"))
    if ends_with_separator:
        literal_parent = fragment
        name_prefix = ""
        scan_parent = fragment_path
    else:
        literal_parent_path = Path(fragment).parent
        literal_parent = "" if str(literal_parent_path) == "." else str(literal_parent_path)
        name_prefix = Path(fragment).name
        scan_parent = fragment_path.parent

    if not scan_parent.is_absolute():
        scan_parent = workspace / scan_parent
    try:
        entries = list(scan_parent.iterdir())
    except (OSError, ValueError):
        return []

    def _is_dir(path: Path) -> bool:
        try:
            return path.is_dir()
        except OSError:
            return False

    entries.sort(key=lambda path: (not _is_dir(path), path.name.casefold()))
    rows: list[tuple[str, str, str, int]] = []
    for entry in entries:
        if len(rows) >= limit:
            break
        if not entry.name.casefold().startswith(name_prefix.casefold()):
            continue
        if entry.name.startswith(".") and not name_prefix.startswith("."):
            continue
        candidate = str(Path(literal_parent) / entry.name) if literal_parent else entry.name
        directory = _is_dir(entry)
        if directory:
            candidate += os.sep
        needs_quote = re.fullmatch(r"[~\w./\\-]+", candidate) is None
        if quote:
            if quote in candidate:
                continue
            replacement = quote + candidate + ("" if directory else quote)
        elif needs_quote:
            chosen_quote = '"' if '"' not in candidate else "'"
            if chosen_quote in candidate:
                continue
            replacement = chosen_quote + candidate + ("" if directory else chosen_quote)
        else:
            replacement = candidate
        display = entry.name + (os.sep if directory else "")
        rows.append((replacement, display, "directory" if directory else "file", len(raw)))
    return rows


def _safe_for_history(text: str) -> bool:
    """Keep credentials out of prompt_toolkit/readline history."""
    parts = text.strip().split(maxsplit=2)
    if not parts:
        return True
    command = parts[0].lower()
    if command == "/login":
        return False
    if command == "/set" and len(parts) >= 2 and is_secret_key(parts[1]):
        return False
    return True


def _build_pt_session(
    *,
    persist_history: bool = True,
    workspace_provider: Callable[[], Path] | None = None,
    context_provider: Callable[[], dict[str, object]] | None = None,
):
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application.current import get_app
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.history import FileHistory, InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.shortcuts import CompleteStyle
        from prompt_toolkit.styles import Style
    except ImportError as e:
        return None, f"prompt_toolkit not installed ({e}). Run: pip install prompt_toolkit"
    except Exception as e:
        return None, f"prompt_toolkit import failed: {type(e).__name__}: {e}"

    from .config import config_dir

    def _project_commands() -> dict[str, str]:
        """Slash commands this repo defines, name -> summary. Never raises."""
        try:
            from .project_scope import command_summaries

            workspace = workspace_provider() if workspace_provider else Path.cwd()
            return command_summaries(workspace)
        except Exception:
            # The popup repaints on every keystroke; a broken .cagentic/ must
            # degrade to "no project commands", never to a traceback mid-typing.
            return {}

    class InputCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if text.startswith("/") and " " not in text:
                also = [] if text in ("/", "/e") else [("/exit", "leave Cagentic")]
                for name, hint in SLASH_COMMANDS + also:
                    if name.startswith(text):
                        yield Completion(
                            name,
                            start_position=-len(text),
                            display=name,
                            display_meta=hint,
                        )
                # A repo's own commands were reachable and listed in /help, but
                # absent from the one place people look for what they can type.
                # Built-ins are offered first and cannot be shadowed — the
                # dispatcher checks them first too — so a project name that
                # collides is simply not reachable, and not offered either.
                builtin = {name for name, _hint in SLASH_COMMANDS}
                for name, summary in _project_commands().items():
                    slash = f"/{name}"
                    if slash in builtin or not slash.startswith(text):
                        continue
                    yield Completion(
                        slash,
                        start_position=-len(text),
                        display=slash,
                        display_meta=f"{summary}  (this project)" if summary else "(this project)",
                    )
                return
            try:
                workspace = workspace_provider() if workspace_provider else Path.cwd()
            except (OSError, RuntimeError):
                workspace = Path.cwd()
            for replacement, display, detail, replace_length in _attachment_completions(
                text,
                workspace,
            ):
                yield Completion(
                    replacement,
                    start_position=-replace_length,
                    display=display,
                    display_meta=detail,
                )

    class SafeFileHistory(FileHistory):
        def store_string(self, string: str) -> None:
            if _safe_for_history(string):
                super().store_string(string)

    # Restrained black-and-white completion menu matching the desktop app.
    style = Style.from_dict(
        {
            "completion-menu": "bg:#0a0a0a #a1a1a1",
            "completion-menu.completion": "bg:#0a0a0a #a1a1a1",
            "completion-menu.completion.current": "bg:#ededed #000000 bold",
            "completion-menu.meta": "bg:#0a0a0a #858585",
            "completion-menu.meta.current": "bg:#ededed #4d4d4d",
            "scrollbar.background": "bg:#0a0a0a",
            "scrollbar.button": "bg:#262626",
            "bottom-toolbar": "bg:#000000 #858585",
        }
    )

    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _insert_newline(event) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("c-o")
    def _show_result(event) -> None:
        from prompt_toolkit.application import run_in_terminal

        run_in_terminal(show_step_result)

    history: Any
    if persist_history:
        history_path = config_dir() / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history = SafeFileHistory(str(history_path))
    else:
        history = InMemoryHistory()

    try:

        def _bottom_toolbar() -> str:
            try:
                context = context_provider() if context_provider else {}
            except (OSError, RuntimeError):
                context = {}
            columns = shutil.get_terminal_size((80, 24)).columns
            return _toolbar_text(context, columns)

        @Condition
        def _writes_a_message() -> bool:
            """Neither a command nor an @path: here the up key looks for how a line began."""
            text = get_app().current_buffer.document.text_before_cursor
            command = text.startswith("/") and " " not in text
            return not command and _attachment_fragment(text) is None

        session: Any = PromptSession(
            completer=InputCompleter(),
            complete_while_typing=True,
            complete_in_thread=True,
            complete_style=CompleteStyle.COLUMN,
            reserve_space_for_menu=10,
            history=history,
            auto_suggest=AutoSuggestFromHistory(),
            # prompt_toolkit opens no menu while typing as long as this is on. It was on always,
            # so "/ commands" in the toolbar was a promise that only Tab kept.
            enable_history_search=_writes_a_message,
            search_ignore_case=True,
            key_bindings=bindings,
            prompt_continuation="  ",  # a second line stands below the first, not below the "›"
            bottom_toolbar=_bottom_toolbar,
            style=style,
        )
    except Exception as e:
        return None, f"prompt_toolkit session build failed: {type(e).__name__}: {e}"
    return session, None


def _install_readline_fallback() -> bool:
    try:
        import readline
    except ImportError:
        return False

    names = [c[0] for c in SLASH_COMMANDS]

    def completer(text, state):
        if not text.startswith("/"):
            return None
        matches = [n for n in names if n.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(completer)
    readline.parse_and_bind("tab: complete")
    readline.set_completer_delims(" \t\n")
    return True


class Prompt:
    _piped = False  # nobody types here: the input is a file, a pipe or nothing

    def __init__(self, *, persist_history: bool = True) -> None:
        self._workspace_provider: Callable[[], Path] = Path.cwd
        self._context_provider: Callable[[], dict[str, object]] = lambda: {}
        self._piped = not ui.keyboard_attached()
        self._pt: Any = None
        self._pt_error: str | None = None
        if self._piped:
            self._readline = False
            return
        self._pt, self._pt_error = _build_pt_session(
            persist_history=persist_history,
            workspace_provider=lambda: self._workspace_provider(),
            context_provider=lambda: self._context_provider(),
        )
        if self._pt is None:
            self._readline = _install_readline_fallback()
        else:
            self._readline = False

    @property
    def backend(self) -> str:
        if self._pt is not None:
            return "prompt_toolkit"
        if self._readline:
            return "readline"
        return "plain"

    @property
    def status_note(self) -> str | None:
        if self._pt is not None or self._piped:
            return None
        reason = self._pt_error or "prompt_toolkit unavailable"
        if self._readline:
            return f"command menu unavailable — {reason}. Tab completion is still active."
        return f"command menu unavailable — {reason}."

    def set_workspace_provider(self, provider: Callable[[], Path]) -> None:
        """Keep ``@path`` completion aligned with the REPL's live ``/cd`` state."""
        self._workspace_provider = provider

    def set_context_provider(self, provider: Callable[[], dict[str, object]]) -> None:
        """Supply live mode/model data for the responsive bottom toolbar."""
        self._context_provider = provider

    def ask(self, prompt: str, default: str = "") -> str:
        """`default` pre-fills the input line, editable and with the cursor at
        its end. Used to hand back text the user was mid-typing when a turn
        finished under them (see `typeahead.partial_buffer`)."""
        if self._piped:
            return self._next_line(prompt)
        if self._pt is not None:
            rendered_prompt: Any
            try:
                from prompt_toolkit.formatted_text import ANSI

                rendered_prompt = ANSI(prompt)
            except Exception:
                rendered_prompt = prompt
            return self._pt.prompt(rendered_prompt, default=default)
        if default and self._readline:
            # input() has no pre-fill; readline's startup hook is the only way,
            # and it must be cleared afterwards or it re-inserts the same text
            # on every later prompt.
            try:
                import readline

                readline.set_startup_hook(lambda: readline.insert_text(default))
                try:
                    result = input(prompt)
                finally:
                    readline.set_startup_hook()
            except (ImportError, OSError):
                result = input(prompt)
        else:
            result = input(prompt)
        if self._readline and not _safe_for_history(result):
            try:
                import readline

                index = readline.get_current_history_length() - 1
                if index >= 0:
                    readline.remove_history_item(index)
            except (ImportError, OSError, ValueError):
                pass
        return result

    def remember(self, line: str) -> None:
        """What was typed while a reply was written belongs into the history like the rest."""
        if self._pt is not None and _safe_for_history(line):
            self._pt.history.append_string(line)

    @staticmethod
    def _next_line(prompt: str) -> str:
        """The next line of the file or pipe the program was given. Raises EOFError at its end."""
        stdin = sys.stdin
        if stdin is None:
            raise EOFError
        # Its bytes: read as text, a file in UTF-8 came in as cp1254 on a Turkish Windows.
        try:
            raw = getattr(stdin, "buffer", stdin).readline()
        except (OSError, ValueError):  # closed, or not one to read from
            raise EOFError from None
        if not raw:
            raise EOFError
        line = decode(raw) if isinstance(raw, bytes) else raw
        print(prompt + ui.sanitize(line).rstrip("\n"))
        return line.lstrip("\ufeff")


_looked_at: dict[str, Any] = {"newest": None, "back": 0}


def show_step_result() -> None:
    """Ctrl-O: all that came back from the last call; pressed again, from the one before it.

    It only knew results that had been too long for the model. What an ordinary command had
    printed could not be seen anywhere: "nothing truncated to expand".
    """
    from .agent import step_results

    results = list(step_results)
    if not results:
        ui.meta("nothing to show yet: no command or tool has run")
        return
    if _looked_at["newest"] is not results[-1]:
        _looked_at.update(newest=results[-1], back=0)
    _looked_at["back"] = _looked_at["back"] % len(results) + 1
    title, text = results[-_looked_at["back"]]
    print()
    ui.heading(title)
    print(ui.sanitize(text).rstrip() or "(no output)")
    if len(results) > _looked_at["back"]:
        ui.meta("Ctrl-O again shows the one before it")


class Closed(EOFError):
    """The prompt has ended because Cagentic ends, not because somebody pressed Ctrl-D."""


def leave_open_prompt() -> bool:
    """End the question that is on the screen, the way Ctrl-D does. False when there is none.

    For a signal, which arrives in the middle of whatever runs. An exception out of its handler
    tore through prompt_toolkit's event loop, and one time in three that waited for ever: the
    window was closed and the program stayed behind.
    """
    return _where_the_prompt_waits(lambda app: app.is_done or app.exit(exception=Closed()))


def above_the_prompt(show: Callable[[], object]) -> bool:
    """Have *show* print above the question that is on the screen, on the thread that waits there.
    What was typed stands below it afterwards, as it was. False when no question is open.

    Printed from any other thread it stood in the middle of the line that somebody was typing.
    """

    def print_it(app: Any) -> None:
        from prompt_toolkit.application import run_in_terminal

        def shown() -> None:
            try:
                show()
            except Exception:  # prompt_toolkit would print it and wait for Enter
                logger.warning("could not print above the prompt", exc_info=True)

        if not app.is_done:
            run_in_terminal(shown)

    return _where_the_prompt_waits(print_it)


def _where_the_prompt_waits(do: Callable[[Any], object]) -> bool:
    """Run *do(app)* in the event loop of the prompt that is open. Can be called from anywhere."""
    try:
        from prompt_toolkit.application.current import get_app_or_none
    except ImportError:
        return False
    app = get_app_or_none()
    loop = getattr(app, "loop", None)
    if app is None or loop is None or not app.is_running:
        return False
    try:
        loop.call_soon_threadsafe(do, app)
    except RuntimeError:  # it was answered just now
        return False
    return True
