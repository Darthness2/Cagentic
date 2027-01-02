"""Tool implementations the model can call.

Every tool receives a dict of arguments and returns a string result that gets
fed back to the model as the tool's output.
"""

from __future__ import annotations

import base64
import contextlib
import errno
import functools
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Callable, cast
from urllib.parse import unquote, urlsplit

from . import diff as _diff
from . import documents as _documents
from . import inbox as _inbox
from . import integrations as _integrations
from . import known_folders, mcp_catalog, text_files, ui, web_text, when
from . import made_files as _made_files
from . import notes as _notes
from . import personal_os as _personal_os
from . import proactive as _proactive
from . import reminders as _reminders
from . import routines as _routines
from . import search as _search
from . import tasks as _task_store
from . import web as _web
from .config import config_dir, config_path, get_value
from .fmt import fmt_bytes

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 16000
# The steps of a skill. Half of them are worse than none, and Cagentic itself writes up to 16 KB.
MAX_SKILL_CHARS = 32000

# For subprocess calls: the desktop app has no console, so without this Windows flashes a black
# window on the screen every time the model looks at git or searches a folder.
NO_WINDOW: dict[str, Any] = (
    {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if sys.platform == "win32" else {}
)


# Ctrl-O reprints the most recent truncated tool result. Only the newest is
# kept, and only up to this many characters: the point is to recover one result
# you just watched get cut off, not to hold a whole session in memory.
_EXPAND_CAP = 400_000
_last_truncated: dict[str, object] = {}


def _remember_truncated(full: str) -> None:
    """Stash the untruncated text so the REPL can print it back on demand."""
    _last_truncated.clear()
    _last_truncated["text"] = full[:_EXPAND_CAP]
    _last_truncated["total"] = len(full)
    _last_truncated["clipped"] = len(full) > _EXPAND_CAP


def last_truncated() -> dict | None:
    """The most recent truncated tool output, or None if nothing was cut."""
    return dict(_last_truncated) if _last_truncated else None


_ASK_FOR_LESS = "ask for a smaller part if you need them"


def was_cut(result: str) -> bool:
    """Whether part of this tool result was left out, so the terminal can offer the rest."""
    return _ASK_FOR_LESS in result


def _truncate(s: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(s) <= limit:
        return s
    _remember_truncated(s)
    # Written for the model, which can't press Ctrl-O. The terminal names the key on its own line.
    return s[:limit] + f"\n…[{len(s) - limit:,} more characters left out; {_ASK_FOR_LESS}]"


def _truncate_ends(s: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head AND the tail of long output, dropping the middle.

    Head-only truncation is the wrong shape for a command: a failing build
    prints thousands of lines and then the one line that says what broke, and
    cutting from the front throws that away — the model then retries blind.
    Two thirds head, one third tail: the head carries what ran, the tail
    carries how it ended.
    """
    if len(s) <= limit:
        return s
    _remember_truncated(s)
    head = (limit * 2) // 3
    tail = limit - head
    dropped = len(s) - head - tail
    return (
        s[:head]
        + f"\n\n…[{dropped:,} characters omitted from the middle; {_ASK_FOR_LESS}]\n\n"
        + s[-tail:]
    )


class PathEscapeError(Exception):
    """Raised when a resolved path would escape the workspace root."""


class ToolError(Exception):
    """Why a tool can't do what it was asked, in words the model can act on."""


def _is_within(child: Path, root: Path) -> bool:
    """True if `child` is `root` or lives somewhere underneath it.

    Both arguments must already be resolved (real, absolute) paths. We avoid
    Path.is_relative_to (3.9+ and historically buggy on some builds) and use a
    normalized string-prefix check that is robust across platforms.
    """
    root_s = str(root)
    child_s = str(child)
    if child_s == root_s:
        return True
    # Ensure we compare on a path-component boundary so that e.g.
    # /home/user/work-evil is not considered inside /home/user/work.
    prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    return child_s.startswith(prefix)


def _contain(p: Path, root: Path) -> Path:
    """Resolve `p` and require the real path stays inside `root`.

    Resolves symlinks (Path.resolve(strict=False)) so a symlink that points
    outside the workspace is rejected even if the link itself sits inside.
    Raises PathEscapeError when the target escapes `root`.
    """
    root_real = root.resolve()
    target_real = p.resolve()
    if not _is_within(target_real, root_real):
        leads = "" if str(p) == str(target_real) else f" leads to {target_real}, which"
        raise PathEscapeError(
            f"path escapes workspace: {p}{leads} is outside {root_real}, and only files in there "
            "can be used. If the person means that file, set_workspace switches to its folder."
        )
    return target_real


def _from_git_bash(path: str) -> str:
    """``/c/Users/Ada`` as Windows writes it.

    That is what `pwd` and `ls` say in Git Bash, and a model takes it from there to the file tools:
    "path escapes workspace: C:\\c\\Users\\Ada".
    """
    drive = re.match(r"/(?:mnt/|cygdrive/)?([A-Za-z])(?=/|$)", path)
    if not drive or os.path.isdir(drive[0]):
        return path
    return f"{drive[1].upper()}:/{path[drive.end() + 1 :]}"


def _resolve(path: str, root: Path) -> Path:
    expanded = os.path.expanduser(os.path.expandvars(path))
    expanded = _from_git_bash(expanded) if _WINDOWS else expanded
    p = Path(expanded)
    if not p.is_absolute():
        p = root / p
    if _from_the_top(expanded) and not os.path.exists(p):
        # Small models take the folder they work in for the top of everything.
        inside = root / expanded.lstrip("/\\")
        p = inside if os.path.exists(inside) else p
    return known_folders.really(p, root)


def _from_the_top(path: str) -> bool:
    """ "/src/app.py", which names no drive on Windows and no other computer."""
    return path[:1] in ("/", "\\") and path[1:2] not in ("/", "\\")


def _resolve_contained(path: str, root: Path) -> Path:
    """_resolve + containment check. Raises PathEscapeError on escape.

    Returns the resolved (real) path, which callers may use directly.
    """
    p = _resolve(path, root)
    try:
        return _contain(p, root)
    except PathEscapeError as exc:
        if not _from_the_top(path) or os.path.exists(p):
            raise
        inside = path.lstrip("/\\")
        raise PathEscapeError(f"{exc} For a file in this folder write {inside}, without the slash.")


@dataclass
class ToolContext:
    root: Path
    yolo: bool = False
    github_token: str | None = None
    default_repository: str | None = None
    workspace_boundary: Path | None = None
    insecure_ssl: bool = False
    # Plumbing populated by the QueryEngine.
    state: object | None = None
    engine: object | None = None
    background: object | None = None
    tasks: object | None = None
    teams: object | None = None
    read_cache: dict | None = None
    widget_action: Callable[[str, str, dict], str | None] | None = None
    # Put a question to whoever is watching and block for the answer. Present only on front ends
    # that can prompt without stdin — the gateway supplies it; the terminal reads the tty instead.
    ask_user: Callable[[str, list[str]], str] | None = None
    # A tool that produces an image (e.g. browser_screenshot) appends raw
    # base64 PNG data here; the engine attaches it to the tool result
    # message so vision-capable models actually see the picture.
    pending_images: list = field(default_factory=list)
    # What the call did to a memory or a skill (memory.change), for the Undo beside it in the chat.
    undo: dict | None = None
    # Which entry of the edit history the call made, for the Undo beside a changed file.
    edit: str = ""
    # Says what a long call is at, to whoever waits for it.
    progress: Callable[[str], None] | None = None
    # Frees the graphics card for as long as a picture is made: see image_engine.Room.
    picture_room: Any = None

    def confirm(self, action: str, detail: str) -> bool:
        """Approval hook for inside a tool.

        Every tool is already gated by can_use_tool() + the permission
        resolver BEFORE it runs — the terminal resolver prompts in the
        REPL, the gateway resolver prompts in the web UI. So by the time a
        tool body calls confirm(), the action is approved; this returns
        True rather than prompting again (a second input() prompt would
        double-ask in the REPL and block the thread in the web gateway).
        """
        return True


# ============================================================================
# Files: read, write, edit, replace_lines, list_dir, grep, glob, set_workspace
# ============================================================================

# Bigger files are read from the front, line by line, and no further than the page needs: a log of
# a few gigabytes must not push the model out of memory.
_STREAM_BYTES = 50_000_000

_PICTURES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff"})

# Names that promise a format plain text can't be, and what to write instead. A model asked for
# "my essay as a Word file" wrote its text into essay.docx, and then Word refused to open it. The
# formats in `made_files.KINDS` are made from that text now; these can't be.
_NOT_FROM_TEXT = {
    **dict.fromkeys((".doc", ".odt", ".rtf"), "Save it as .docx"),
    **dict.fromkeys((".xls", ".ods", ".xlsm"), "Save it as .xlsx"),
    **dict.fromkeys((".ppt", ".odp"), "Save it as .pptx"),
    **dict.fromkeys(_PICTURES, "A drawing can be saved as .svg"),
    **dict.fromkeys(
        (".zip", ".gz", ".tar", ".7z", ".rar", ".exe", ".dll", ".msi"), "Make it with a command"
    ),
    **dict.fromkeys((".mp3", ".wav", ".ogg", ".mp4", ".mov", ".avi"), "Make it with a command"),
}

_WINDOWS = sys.platform == "win32"


def _as_line(value: Any, name: str) -> int | None:
    """A line number the model gave, or None when it left it out."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a line number, got {value!r}") from None


def _size(count: float) -> str:
    """12 bytes, 3.4 KB, 1.2 GB."""
    if count < 1000:
        return f"{int(count)} bytes"
    for unit in ("KB", "MB"):
        count /= 1000
        if count < 1000:
            return f"{count:.1f} {unit}" if count < 10 else f"{count:.0f} {unit}"
    return f"{count / 1000:.1f} GB"


def _shown(p: Path, root: Path) -> str:
    """A path the way the model should write it: from the workspace, with forward slashes."""
    try:
        return p.relative_to(root.resolve()).as_posix() or "."
    except ValueError:
        return str(p)


def _not_found(path: str, p: Path, root: Path, *, folder: bool = False) -> str:
    """ "Not found", with what was probably meant.

    A small model that gets a bare "file not found" tries the same path again, or decides that the
    file doesn't exist and tells the person so.
    """
    import difflib

    close = [_shown(hit, root) for hit in _search.named(root.resolve(), p.name, folder=folder)]
    if not close and p.parent.is_dir():
        try:
            names = [e.name for e in os.scandir(p.parent) if e.is_dir() == folder]
        except OSError:
            names = []
        lower = {name.lower(): name for name in names}
        near = difflib.get_close_matches(p.name.lower(), list(lower), n=3, cutoff=0.6)
        close = [_shown(p.parent / lower[name], root) for name in near]
    what = "folder" if folder else "file"
    if close:
        return f"{what} not found: {path}. Did you mean {' or '.join(close)}?"
    return f"{what} not found: {path}. glob with **/part-of-the-name* finds {what}s by name."


def _find_file(path: Any, root: Path) -> Path:
    """The existing file a tool was asked about. Raises ToolError or PathEscapeError."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path is empty. Give the file's path, for example src/main.py")
    p = _resolve_contained(path, root)
    try:
        if p.is_dir():
            raise ToolError(f"{path} is a folder, not a file. list_dir shows what is in it.")
        if p.is_file():
            return p
        # A pipe or a device is no file: opening one waits for ever.
        if p.exists():
            raise ToolError(f"{path} is not a file that can be opened.")
    except OSError as exc:
        raise ToolError(_blocked(path, exc)) from exc
    raise ToolError(_not_found(path, p, root))


_ALLOWED_IN = (
    "The user can allow it in System Settings > Privacy & Security > {}, for Cagentic or for the "
    "terminal it runs in."
)


def _blocked(path: str, exc: OSError) -> str:
    """Why the system refused, in words that say what to do about it."""
    with contextlib.suppress(OSError, TypeError, ValueError):
        if text_files.elsewhere(os.stat(exc.filename)):
            return (
                f"{path} is only online (OneDrive or iCloud) and could not be downloaded now. Ask "
                "the person to check the internet connection, and that OneDrive or iCloud is on."
            )
    if sys.platform == "darwin" and exc.errno == errno.EPERM:
        # Not "access denied" (EACCES), which is about whose file it is. This is the answer when
        # the person said "Don't Allow" once: macOS never asks again.
        return f"macOS keeps {path} back. {_ALLOWED_IN.format('Files and Folders')}"
    if isinstance(exc, PermissionError):
        # What Windows answers for a file that Word or Excel has open, as well as for one that
        # is read-only or somebody else's.
        return (
            f"the system does not allow it for {path}. It may be open in another program, "
            "read-only, or belong to another user. Ask the person to check that."
        )
    return f"could not open {path}: {exc.strerror or exc}"


def _not_saved(path: str, p: Path, exc: OSError) -> str:
    """Why a file could not be written. Windows calls two things "not found" that are something
    else, and a model then looked for a folder that was there all along."""
    if _WINDOWS and isinstance(exc, FileNotFoundError):
        if len(str(p)) > 259:
            return (
                f"{path} is too long for Windows: {len(str(p))} characters with all its folders, "
                "and it takes 259. Use shorter names."
            )
        if p.parent.is_dir():
            return (
                f'Windows did not let {path} be saved. "Controlled folder access" may be on, in '
                "Windows Security under Ransomware protection. Ask the person to allow Cagentic "
                "there, or save it outside Documents, Desktop and Pictures."
            )
    return _blocked(path, exc)


def _numbered(lines: list[str], first: int) -> tuple[str, int]:
    """As many whole lines as fit, numbered, and the number of the last one shown."""
    rows: list[str] = []
    room = MAX_OUTPUT_CHARS
    for number, line in enumerate(lines, first):
        row = f"{number:>5}  {line}"
        if len(row) > room:
            if rows:
                break
            row = f"{row[:room]} …[{len(row) - room:,} more characters on this line]"
        rows.append(row)
        room -= len(row) + 1
    return "\n".join(rows), first + len(rows) - 1


def t_read_file(args: dict, ctx: ToolContext) -> str:
    path = args["path"]
    try:
        start = max(1, _as_line(args.get("start_line"), "start_line") or 1)
        end = _as_line(args.get("end_line"), "end_line")
        if end == -1:  # the last line, as in many other tools
            end = None
        if end is not None and end < start:
            return f"ERROR: end_line ({end}) is before start_line ({start})"
        p = _find_file(path, ctx.root)
    except (PathEscapeError, ToolError) as e:
        return f"ERROR: {e}"
    if p.suffix.lower() in _PICTURES:
        return (
            f"ERROR: {path} is a picture, and read_file reads only text. If the person wants you "
            "to look at it, they can attach it to a message."
        )

    # Taken before the file is read. Taken after it, a save that lands in between would count
    # as something we have seen, and the next edit would throw it away.
    version = _fingerprint(p)
    # The cache key includes the requested range: re-reading the SAME slice is
    # the wasteful repeat we want to suppress, but asking for a different range
    # (paging through a long file, or fetching the tail after a truncated read)
    # is legitimate — keying on the path alone made those later pages
    # unreachable, since every one came back as "[CACHED]". It includes the version too: a file
    # that a command or the person changed since answers "[CACHED]" otherwise, while every edit
    # of it answers "it changed, read it again".
    range_key = f"{p}::{start}-{'' if end is None else end}::{version}"
    cache = ctx.read_cache if isinstance(ctx.read_cache, dict) else None
    state = getattr(ctx, "state", None)
    files_read = set(getattr(state, "files_read", set()) or set())
    # Look the cache up by the SAME key it is written with. The lookup was left
    # keyed on abs_path while the write used range_key, so nothing ever matched
    # and the re-read guard silently did nothing.
    if (cache is not None and range_key in cache) or range_key in files_read:
        # Said once. A model that asks again has lost the text (long turns are shortened to fit
        # its window), and "scroll back" would then be a dead end.
        if cache is not None:
            cache.pop(range_key, None)
        if state is not None:
            state.update(files_read=files_read - {range_key})
        return (
            f"[CACHED — you already read {path} (lines "
            f"{start}-{end if end is not None else 'end'}) earlier in "
            f"this turn, and it has not changed. Use what you have, or request a different line "
            f"range.]"
        )

    # PDF and Office files get their text extracted; everything else is read as text.
    kind = p.suffix.lower().lstrip(".") if _documents.is_document(p) else None
    source = _made_files.source(p) if kind else None
    try:
        if source is not None:
            lines = text_files.split_lines(source)
        elif kind:
            lines = text_files.split_lines(_documents.whole_text(p, version or ""))
        elif p.stat().st_size > _STREAM_BYTES:
            return _read_big(path, p, start, end)
        else:
            lines = text_files.split_lines(text_files.load(p)[0])
    except _documents.DocumentError as exc:
        # Open in Word or Excel, for instance: only the system's own refusal names the file.
        why = exc.__cause__
        if isinstance(why, OSError) and why.filename:
            return f"ERROR: {_blocked(path, why)}"
        return f"ERROR: {exc}"
    except text_files.NotTextError:
        size = _size(p.stat().st_size)
        return f"ERROR: {path} is not a text file ({size}). {_documents.instead(p)}"
    except OSError as exc:
        return f"ERROR: {_blocked(path, exc)}"
    except Exception as exc:
        return f"ERROR: could not read {path}: {type(exc).__name__}: {exc}"

    total = len(lines)
    if start > total and total:
        return f"ERROR: {path} has only {_count(total, 'line')}, so there is no line {start}."
    chosen = [line.rstrip("\r\n") for line in lines[start - 1 : end]]
    body, last = _numbered(chosen, start)
    if not total:
        header = f"{path}  (empty file)"
    elif len(chosen) == total and last == total:
        header = f"{path}  ({_count(total, 'line')})"
    else:
        header = f"{path}  (lines {start}-{last} of {total})"
    if source is not None:
        header += f"  the Markdown this {kind} was made from; change it with edit_file"
    elif kind:
        header += f"  text taken out of the {kind}"
    out = f"{header}\n{body}"
    if source is not None and last == total and (sums := _made_files.worked_out(p, source)):
        out += f"\n{sums}"
    if last < start + len(chosen) - 1:
        _remember_truncated(
            f"{header}\n" + "\n".join(f"{n:>5}  {ln}" for n, ln in enumerate(chosen, start))
        )
        out += f"\n[There is more. Read on with start_line={last + 1}.]"
    if cache is not None:
        cache[range_key] = out
    if state is not None:
        state.update(files_read=files_read | {range_key})
    _note_file_version(ctx, p, version)
    return out


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _read_big(path: str, p: Path, start: int, end: int | None) -> str:
    """A page of a file that is too big to load."""
    from itertools import islice

    # More lines than a page of the shortest ones can hold; `_numbered` stops where it is full.
    stop = start - 1 + MAX_OUTPUT_CHARS // 8
    stop = stop if end is None else min(stop, end)
    page = [line.rstrip("\r\n") for line in islice(text_files.stream_lines(p), start - 1, stop)]
    if not page:
        return f"ERROR: {path} has no line {start}."
    body, last = _numbered(page, start)
    header = f"{path}  (lines {start}-{last} of a {_size(p.stat().st_size)} file)"
    more = "" if last == end else f"\n[Read on with start_line={last + 1}, or search it with grep.]"
    return f"{header}\n{body}{more}"


MAX_EDIT_HISTORY = 50

# read_file runs in parallel when a model asks for several files at once, and each run adds its
# file to a set the others are adding to. Without this, reading four files left the assistant
# "not having read" one or more of them, and the next edit was refused.
_seen_lock = threading.Lock()


def _fingerprint(p: Path) -> str | None:
    """Cheap identity for a file's current contents, or None if it isn't there."""
    try:
        st = p.stat()
    except OSError:
        return None
    return f"{st.st_mtime_ns}:{st.st_size}"


def _note_file_version(ctx: ToolContext, p: Path, version: str | None = None) -> None:
    """Remember the file as it was when we read or wrote it: now, or at `version`."""
    state = getattr(ctx, "state", None)
    if state is None:
        return
    fp = version or _fingerprint(p)
    if fp is None:
        return
    key = str(p.resolve())
    with _seen_lock:
        versions = dict(getattr(state, "file_versions", {}) or {})
        versions[key] = fp
        state.update(file_versions=versions)


def mark_file_seen(ctx: ToolContext, p: Path) -> None:
    """Record that the caller knows this file's current contents.

    Public because tests and front ends sometimes hand the agent a file it did
    not open itself; everything inside the tools goes through read_file or an
    edit, both of which call this already.
    """
    _note_file_version(ctx, p)


def _edit_precondition(ctx: ToolContext, p: Path, path: str) -> str | None:
    """Why this file must not be edited right now, or None.

    Two refusals, both about the same thing — whether we actually know what the
    file says:

    * never read. Every edit path rewrites the file from text the model is
      holding, so editing one it has not opened means editing from a guess.
      `replace_lines` is the sharp case: it splices by line number and cannot
      notice that the numbers refer to a file it never saw.
    * read, but changed since. Somebody saved it in their editor while the turn
      was running, and writing now discards their work.

    Creating a new file is neither, and is not blocked.
    """
    state = getattr(ctx, "state", None)
    if state is None:
        return None
    try:
        exists = p.is_file()
    except OSError:
        exists = False
    if not exists:
        return None

    known = (getattr(state, "file_versions", {}) or {}).get(str(p.resolve()))
    if known is None:
        return (
            f"ERROR: read {path} before editing it. Every edit rewrites the file "
            f"from what you are holding, so editing one you have not opened "
            f"means editing from a guess."
        )
    current = _fingerprint(p)
    if current is None or current == known:
        return None
    return (
        f"ERROR: {path} changed on disk since you last read it — someone else "
        f"has edited it. Read it again before writing, or your edit will "
        f"discard their change."
    )


# The old name, kept because it reads better at the write_file call site, where
# the "stale" half is the only one that applies to an overwrite.
_stale_file_error = _edit_precondition


def _record_edit(
    ctx: ToolContext,
    path: Path,
    before: str,
    after: str,
    op: str,
    encoding: text_files.Encoding | None = None,
    made: tuple[bytes | None, bytes] | None = None,
) -> None:
    """Note a change, so that it can be undone. *made* is the file before and after it where
    `before` and `after` are only what it was made from."""
    state = getattr(ctx, "state", None)
    if state is not None:
        import time as _t

        hist: list = getattr(state, "edit_history", None) or []
        ctx.edit = uuid.uuid4().hex
        hist.append(
            {
                "id": ctx.edit,
                "ts": _t.time(),
                "path": str(path.resolve()),
                "before": before,
                "after": after,
                "op": op,
                # What the file was in, for the undo. Take the last accented letter out of a
                # Windows-1252 file and nothing in it says so any more.
                "encoding": encoding,
                "made": made,
                # Which user turn produced this edit — /rewind restores whole
                # turns, not individual writes.
                "turn": int(getattr(state, "turn_index", 0)),
            }
        )
        del hist[:-MAX_EDIT_HISTORY]
        state.update(edit_history=hist)
    # Editing the file invalidates EVERY cached range of it, not just the one
    # keyed by the whole file — read_file caches per requested line range.
    rp = str(path.resolve())
    prefix = rp + "::"

    def _stale(key: str) -> bool:
        return key == rp or key.startswith(prefix)

    cache = getattr(ctx, "read_cache", None)
    if isinstance(cache, dict):
        for key in [k for k in cache if _stale(k)]:
            cache.pop(key, None)
    if state is not None:
        files_read = set(getattr(state, "files_read", set()) or set())
        remaining = {k for k in files_read if not _stale(k)}
        if remaining != files_read:
            state.update(files_read=remaining)
    # We wrote it, so we know what it says now: re-baseline rather than
    # leaving the pre-edit fingerprint to trip the staleness guard on our
    # own next write.
    _note_file_version(ctx, path)


def revert_edits(entries: list[dict]) -> tuple[int, list[str]]:
    """Restore the given edit-history entries. Returns (reverted, problems).

    Shared by /undo, /rewind and Undo in the app so that all enforce the same guard: never
    revert a file the user has touched since Cagentic wrote it. Entries must already be
    ordered newest-first, because two edits to one file only unwind correctly
    in reverse.

    All or nothing: with a problem anywhere, no file is touched. /rewind says
    that it reverted nothing, and with some files already put back the next try
    found those "changed after Cagentic's edit", so it could never succeed.
    """
    problems: list[str] = []
    now: dict[Path, str | bytes | None] = {}
    for entry in entries:
        path = Path(entry["path"])
        created = entry.get("op", "edit") == "create"
        was, is_now = entry.get("made") or (entry.get("before", ""), entry.get("after", ""))
        try:
            if path not in now:
                read = (
                    path.read_bytes if entry.get("made") else lambda at=path: _read_text_robust(at)
                )
                now[path] = read() if path.exists() else None
        except (OSError, ValueError) as exc:
            problems.append(f"{path} couldn't be read: {getattr(exc, 'strerror', None) or exc}")
            now[path] = None
            continue
        if now[path] is None and not created:
            problems.append(f"{path} no longer exists")
        elif now[path] not in (None, is_now):
            problems.append(f"{path} changed after Cagentic's edit, so it was left as it is")
        now[path] = None if created else was
    if problems:
        return 0, list(dict.fromkeys(problems))

    reverted = 0
    held: dict[Path, bytes | None] = {}
    for entry in entries:
        path = Path(entry["path"])
        try:
            if path not in held:
                held[path] = path.read_bytes() if path.exists() else None
            if entry.get("op", "edit") == "create":
                path.unlink(missing_ok=True)
            elif entry.get("made"):
                text_files._put(path, entry["made"][0], path.exists())
            else:
                # Same raw write the edit tools use: Path.write_text would
                # translate "\n" to os.linesep and turn an LF file into CRLF
                # on Windows, so a revert would leave a whole-file diff behind.
                _write_text_raw(path, entry.get("before", ""), entry.get("encoding"))
            reverted += 1
        except OSError as exc:
            # A file that another program holds open on Windows: the ones before it go back too.
            problems.append(f"{path} couldn't be written: {exc.strerror or exc}")
            for done, data in held.items():
                try:
                    if data is not None:
                        text_files._put(done, data, done.exists())
                except OSError as again:
                    problems.append(f"{done}: {again}")
            return 0, list(dict.fromkeys(problems))
    return reverted, problems


def _syntax_note(p: Path, before: str, after: str) -> str:
    """Flag an edit that left the file unparseable. Never raises."""
    try:
        from .coding_tools import syntax_warning_for

        warning = syntax_warning_for(p, after)
        if warning and before.strip() and syntax_warning_for(p, before):
            # A settings.json with comments, a template with placeholders: never strict, and
            # not this edit's doing. Blaming the edit sent the model off to "repair" it.
            return ""
        return warning
    except Exception:
        return ""


def _norm_eol(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


def _restore_eol(original: str, normalized: str) -> str:
    """Put `normalized` (all-LF) back onto the line endings `original` used.

    The whitespace-tolerant edit paths work on an EOL-normalized copy of the
    file. Writing that copy back verbatim rewrites EVERY line of a CRLF file to
    LF — a one-line edit lands as a whole-file diff. Restore the dominant ending
    so only the edited region actually changes.
    """
    crlf = original.count("\r\n")
    bare_lf = original.count("\n") - crlf
    if crlf and crlf >= bare_lf:
        return normalized.replace("\n", "\r\n")
    # Classic Mac (CR-only) files: no "\n" at all, but "\r" line breaks.
    if "\r" in original and "\n" not in original:
        return normalized.replace("\n", "\r")
    return normalized


def _read_text_robust(p: Path) -> str:
    """Read a file for editing WITHOUT newline translation.

    Path.read_text opens in universal-newline mode, which turns every "\\r\\n"
    into "\\n" in the returned string. Paired with _write_text_raw (which writes
    verbatim), that quietly converted every CRLF file to LF on the first edit —
    a one-line change landed as a whole-file diff. Reading verbatim keeps
    the real line endings, so the edit tools can preserve them. The encoding is
    kept the same way, see text_files. Raises text_files.NotTextError for a
    file that holds no text.
    """
    return text_files.load(p)[0]


def _write_text_raw(p: Path, text: str, encoding: text_files.Encoding | None = None) -> str:
    """Write with NO newline translation, in the encoding the file already has.

    Path.write_text defaults to newline=None, which translates "\\n"→
    os.linesep ("\\r\\n" on Windows). That silently turns every LF file into
    CRLF after an edit (noisy git diffs, broken LF-only repos) and corrupts
    already-CRLF content into "\\r\\r\\n". Pair it with _read_text_robust, which
    reads verbatim too — the two together are what keep a CRLF file CRLF across
    an edit. Returns a sentence when the encoding had to change, "" otherwise.
    """
    return text_files.save(p, text, encoding)


def _without_line_numbers(text: str, first: int | None = None) -> str | None:
    """`text` without the line numbers that read_file prints, or None if it has none.

    Small models copy them along with the text. Then it matches nothing in the file, or worse,
    the numbers are written into it. With `first`, the text is about to be written and nothing
    checks it against the file, so only read_file's exact layout counts: "1  Introduction" can
    be the first line of somebody's table of contents.
    """
    rows = _norm_eol(text).split("\n")
    ended = len(rows) > 1 and rows[-1] == ""
    plain: list[str] = []
    number = first
    for row in rows[:-1] if ended else rows:
        numbered = re.match(r" *(\d+)(?:  (.*))?$", row)
        if not numbered or (number is not None and int(numbered[1]) != number):
            return None
        if first is not None and plain and not row.startswith(f"{number:>5}"):
            return None
        plain.append(numbered[2] or "")
        number = int(numbered[1]) + 1
    if first is not None and len(plain) == 1 and not rows[0].startswith(f"{first:>5}  "):
        return None
    return "\n".join(plain + [""] if ended else plain)


def _find_text(raw: str, old: str) -> list[tuple[int, int]]:
    """Every place `old` occurs, whatever line endings either of them uses.

    The model writes LF, and most files on Windows are CRLF: a plain search for two lines of
    such a file finds nothing.
    """
    lines = [re.escape(line) for line in _norm_eol(old).split("\n")]
    return [m.span() for m in re.finditer(r"(?:\r\n|\r|\n)".join(lines), raw)]


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _indents(region: list[str], want: list[str]) -> dict[str, str] | None:
    """What stands in front of the lines in the file, by what stands in front of them in `want`.

    None when the lines differ in more than that, or when one indentation would have to be two.
    """
    pairs: dict[str, str] = {}
    for have, line in zip(region, want):
        if have.strip() != line.strip():
            return None
        if line.strip() and pairs.setdefault(_indent(line), _indent(have)) != _indent(have):
            return None
    return pairs


def _indent_there(lead: str, pairs: dict[str, str]) -> str:
    """The indentation a new line gets in the file, where the model has given it `lead`."""
    if lead in pairs or not lead or not pairs:
        return pairs.get(lead, lead)
    known = sorted((len(k), len(v)) for k, v in pairs.items())
    (first, there), (last, there_too) = known[0], known[-1]
    signs = "".join(pairs.values())
    sign = "\t" if "\t" in signs else " " if signs else lead[0]
    # How far one of its spaces goes: half as far where it writes two and the file has four.
    if last > first and there_too > there:
        far = (there_too - there) / (last - first)
    elif sign == lead[0]:
        far = 1.0
    else:
        far = there / first if first and there else 1 / 4 if sign == "\t" else 4.0
    near = max((k for k in known if k[0] <= len(lead)), default=known[0])
    return sign * max(0, round(near[1] + (len(lead) - near[0]) * far))


def _loose_edit(rows: list[str], old: str, new: str) -> tuple[int, int, list[str], str] | None:
    """Where `old` fits apart from the spaces in front of its lines and behind them, and what to
    put there.

    Only when there is exactly one such place. Lines the edit doesn't change keep the file's own
    spaces, and new ones get the file's indentation. Anything looser is a guess.
    """
    want = old.strip("\n").split("\n")
    found = []
    for i in range(len(rows) - len(want) + 1):
        if rows[i].strip() == want[0].strip():
            pairs = _indents(rows[i : i + len(want)], want)
            if pairs is not None:
                found.append((i, pairs))
    if len(found) != 1:
        return None
    i, pairs = found[0]
    kept = {line.rstrip(): row for line, row in zip(want, rows[i : i + len(want)])}
    put = new.strip("\n").split("\n") if new.strip("\n") else []
    put = [
        kept.get(line.rstrip())
        or (_indent_there(_indent(line), pairs) + line.lstrip() if line.strip() else line)
        for line in put
    ]
    return i, i + len(want), put, "" if all(k == v for k, v in pairs.items()) else "indented"


_ESCAPES = re.compile(r"\\([nrt\"'\\])")


def _unescaped(text: str) -> str:
    return _ESCAPES.sub(lambda m: {"n": "\n", "t": "\t", "r": ""}.get(m[1], m[1]), text)


def _escaped_twice(text: str, suffix: str) -> bool:
    """Whether the line breaks of a text for a file came as a backslash and an n.

    Some small models send all of them that way, and the file was one long line. Only when there
    is no real one, and not between quotes: a script of one line that prints "a\\nb" means it.
    """
    first = text.find("\\n")
    if first < 0 or "\n" in text.strip() or re.search(r"[A-Za-z]:\\", text):
        return False
    if suffix in (".tex", ".bat", ".cmd", ".ps1", ".reg"):  # \newcommand, src\new
        return False
    before = re.sub(r"\w'\w", "", text[:first])
    return not any(before.count(quote) % 2 for quote in "\"'`") and (
        text.count("\\n") > 1 or text.endswith("\\n")
    )


def _text_meant(text: str, suffix: str) -> str:
    """What a file is to say, without what small models do to it on the way."""
    if _escaped_twice(text, suffix):
        text = _unescaped(text)
    if suffix not in ("", ".md", ".markdown", ".mdx", ".rst", ".txt"):
        # A whole answer in a code block. In a .py file the first line was "```python".
        fenced = re.fullmatch(r"\s*```[\w+.#-]*[ \t]*\r?\n(.*?\n)[ \t]*```\s*", text, re.DOTALL)
        if fenced and not re.search(r"(?m)^[ \t]*```", fenced[1]):
            text = fenced[1]
    return text


def _closest_region(text: str, old: str) -> str:
    import difflib

    first = ""
    for ln in old.split("\n"):
        if ln.strip():
            first = ln.strip()
            break
    if not first:
        return ""
    text_lines = text.split("\n")
    matcher = difflib.SequenceMatcher(None, b=first)
    best_i, best = 0, 0.0
    for i, ln in enumerate(text_lines):
        # A minified file is one line of a million characters, and comparing that takes minutes.
        ln = ln.strip()[:500]
        matcher.set_seq1(ln)
        if matcher.real_quick_ratio() > best and matcher.quick_ratio() > best:
            score = matcher.ratio()
            if score > best:
                best, best_i = score, i
    if best < 0.4:
        return ""
    lo, hi = max(0, best_i - 2), min(len(text_lines), best_i + 6)
    return "\n".join(f"{j + 1:>5}  {text_lines[j][:500]}" for j in range(lo, hi))


# Sentinel for the one _plan_edit failure the caller must handle itself: the
# "old_string not found" message needs the per-file failure counter in AppState
# to decide whether to suggest replace_lines, which a pure function can't see.
_EDIT_NOT_FOUND = "\x00edit-not-found"


def _plan_edit(raw: str, old: str, new: str, replace_all: bool) -> tuple[str | None, str, str]:
    """Pure core of t_edit_file — returns (new_text, label, error).

    Split out of the tool so the approval prompt can render the *exact* diff
    that would be applied. Computing the preview separately would mean two
    copies of this match logic, and a preview that drifts from the tool shows
    the user a diff they didn't actually approve — worse than showing none.

    Never touches the filesystem. Exactly one of new_text / error is set, and
    the returned text already has the file's original line endings restored.
    """
    if _norm_eol(old) == _norm_eol(new):
        return None, "", "ERROR: old_string and new_string are the same, so nothing would change"
    if not old:
        if not raw:
            return new, "fill the empty file", ""
        # Python finds "" between every two characters, and replace_all put new_string there.
        return (
            None,
            "",
            "ERROR: old_string is empty. Copy the text to change from the file, or use "
            "replace_lines or write_file",
        )
    tries = [(old, new, "exact")]
    if (plain := _without_line_numbers(old) or "").strip():
        tries.append((plain, re.sub(r"(?m)^ *\d+(?:  |$)", "", _norm_eol(new)), "numbered"))
    if (plain := _unescaped(old)) != old and plain.strip():
        tries.append((plain, new if "\n" in new.strip() else _unescaped(new), "escaped"))
    spans: list[tuple[int, int]] = []
    label = ""
    for sent, put, label in tries:
        if spans := _find_text(raw, sent):
            new = put
            break

    if len(spans) == 1 or (spans and replace_all):
        # The model writes LF; splicing that into a CRLF file would leave mixed
        # endings on the new lines. Match the replacement to the file.
        spliced = _restore_eol(raw, _norm_eol(new))
        parts, at = [], 0
        for begin, end in spans:
            parts += [raw[at:begin], spliced]
            at = end
        return "".join([*parts, raw[at:]]), label, ""

    if spans:
        numbers = [raw.count("\n", 0, begin) + 1 for begin, _ in spans]
        where = ", ".join(map(str, numbers[:10])) + (", …" if len(numbers) > 10 else "")
        return (
            None,
            "",
            f"ERROR: old_string matches {len(spans)} times (lines {where}). Add the lines around "
            f"the one you mean, or pass replace_all=true to change them all",
        )

    rows = text_files.split_lines(raw)
    plain_rows = [row.rstrip("\r\n") for row in rows]
    fits = (_loose_edit(plain_rows, _norm_eol(sent), _norm_eol(put)) for sent, put, _ in tries)
    loose = next((found for found in fits if found), None)
    if loose is None:
        return None, "", _EDIT_NOT_FOUND
    i, j, lines, indent = loose
    label = f"lines {i + 1}-{j}, indented" if indent else "spaces at the line ends"
    return "".join(rows[:i] + _as_rows(lines, rows, i, j) + rows[j:]), label, ""


def _as_rows(lines: list[str], rows: list[str], i: int, j: int) -> list[str]:
    """`lines` with the endings of the rows i..j they replace.

    A file whose last line has no line ending keeps it that way when that line is replaced.
    """
    if not lines:
        return []
    had = rows[i] if i < len(rows) else rows[-1] if rows else "\n"
    end = had[len(had.rstrip("\r\n")) :] or ("\r\n" if rows[0].endswith("\r\n") else "\n")
    out = [line + end for line in lines]
    if j == len(rows) and rows and rows[-1] == rows[-1].rstrip("\r\n"):
        out[-1] = lines[-1]
    return out


def _plan_replace_lines(
    raw: str, start: int, end: int, new_content: str
) -> tuple[str | None, int, int, str]:
    """Pure core of t_replace_lines — (new_text, s, e, error). See _plan_edit."""
    rows = text_files.split_lines(raw)
    total = len(rows)
    s, e = start - 1, min(total, end)
    if start < 1:
        return None, s, e, "ERROR: lines are numbered from 1, the way read_file shows them"
    if end < start:
        return None, s, e, f"ERROR: end_line ({end}) must be >= start_line ({start})"
    if start > total + 1:
        return None, s, e, f"ERROR: start_line {start} is past end of file ({total} lines)"
    content = _norm_eol(_without_line_numbers(new_content, start) or new_content)
    # Empty new_content means "delete these lines". Appending an EOL to it
    # instead left a stray blank line behind, so the range could never
    # actually be removed.
    lines = content.removesuffix("\n").split("\n") if content else []
    if start == total + 1:
        # One past the end adds lines there. The last line may have to get its line ending first.
        body = raw if not raw or raw.endswith(("\n", "\r")) else raw + _restore_eol(raw, "\n")
        return body + "".join(_as_rows(lines, rows, s, total + 1)), s, total + len(lines), ""
    put = _as_rows(lines, rows, s, e)
    if put and content.endswith("\n") and put[-1] == lines[-1]:
        put[-1] += _restore_eol(raw, "\n")
    return "".join(rows[:s] + put + rows[e:]), s, e, ""


@dataclass
class Change:
    """What a tool is about to do to one file, worked out before anything is touched."""

    path: str  # the way the model wrote it
    file: Path
    before: str
    after: str
    op: str
    done: str  # what the tool answers once it is written
    note: str = ""
    encoding: text_files.Encoding | None = None
    make: bool = False  # `after` is what a Word, Excel, PowerPoint or PDF file is made from


def _text_to_edit(path: str, p: Path) -> tuple[str, text_files.Encoding]:
    """The text of a file that is about to be changed. Raises ToolError when that can't work."""
    if _documents.is_document(p):
        if (source := _made_files.source(p)) is not None:
            return source, text_files.UTF8
        kind = p.suffix.lower()
        raise ToolError(
            f"{path} is a {kind} document that was made or changed with another program. "
            "read_file shows its text, but writing that back would lose its design, pictures and "
            f"comments. Save the new version as another {kind if kind in _made_files.KINDS else '.docx'} "
            "file with write_file, and say so."
        )
    try:
        return text_files.load(p)
    except text_files.NotTextError:
        raise ToolError(
            f"{path} is not a text file, and writing text into it would destroy it. "
            "Save the result under another name."
        ) from None
    except OSError as exc:
        raise ToolError(_blocked(path, exc)) from exc


def _check_new_name(path: str, p: Path, content: str) -> None:
    """Refuse a file name that can't become what it says."""
    suffix = p.suffix.lower()
    instead = _NOT_FROM_TEXT.get(suffix)
    if instead:
        raise ToolError(
            f"write_file writes plain text, and no program would open that as a {suffix} file. "
            f"{instead}."
        )
    bad = sorted(set(p.name) & set('<>:"|?*'))
    if _WINDOWS and bad:
        # "Meeting 10:30.md" is the worst of these: Windows makes an empty file "Meeting 10" and
        # hides the text in a stream that nothing shows.
        raise ToolError(f"Windows does not allow {' '.join(bad)} in a file name. Pick another one.")


def _plan_write(args: dict, root: Path, ctx: ToolContext | None) -> Change:
    path, content = args.get("path"), args.get("content")
    if content is None:
        raise ToolError("missing argument 'content': the whole text of the file")
    if isinstance(content, (dict, list)) and str(path).lower().endswith(".json"):
        # The object itself, where its text was asked for. There is one way to write it down.
        content = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    kind = Path(str(path)).suffix.lower()
    # A PDF that comes as its own source code is a text like any other.
    make = kind in _made_files.KINDS and not str(content).startswith("%PDF-")
    if make:
        try:
            content = _made_files.as_text(content, kind)
        except _made_files.MakeError as exc:
            raise ToolError(str(exc)) from exc
    if not isinstance(content, str):
        raise ToolError(f"'content' must be a string, got {type(content).__name__}")
    if not isinstance(path, str) or not path.strip():
        raise ToolError("missing argument 'path': where to save it, for example notes/todo.md")
    p = _resolve_contained(path, root)
    if path.endswith(("/", "\\")) or p.is_dir():
        raise ToolError(f"{path} is a folder. Add the name of the file to write in it.")
    existed = p.is_file()
    if p.exists() and not existed:
        raise ToolError(f"not a file: {path}")
    if not existed:
        parent = next((q for q in p.parents if q.exists()), p.parent)
        if not parent.is_dir():
            raise ToolError(f"{_shown(parent, root)} is a file, so nothing can be saved in it.")
    blocked = _stale_file_error(ctx, p, path) if ctx is not None and existed else None
    if blocked:
        raise ToolError(blocked.removeprefix("ERROR: "))
    # Read verbatim so the undo snapshot restores the original bytes, line
    # endings included.
    before: str
    encoding: text_files.Encoding | None
    if existed and make and _made_files.source(p) is None and _made_files.is_ours(p):
        # Made here, on another computer or long ago. Nothing is lost with a new one.
        before, encoding = "", text_files.UTF8
    else:
        before, encoding = _text_to_edit(path, p) if existed else ("", None)
    if not existed:
        _check_new_name(path, p, content)
    if before.strip() and not content.strip() and not args.get("allow_empty"):
        raise ToolError(
            f"refusing to write empty content to existing file {path}. "
            f"If you really meant to empty it, pass allow_empty=true."
        )
    plain = _without_line_numbers(content, 1)
    content = _text_meant(content if plain is None else plain, p.suffix.lower())
    if existed:
        # Overwriting a CRLF file with the model's LF text would flip every
        # line ending in it; keep the file's own convention.
        content = _restore_eol(before, _norm_eol(content))
    elif p.suffix.lower() in (".bat", ".cmd"):
        # cmd.exe loses its place in a script with bare LF endings and then "cannot find the
        # batch label specified".
        content = _norm_eol(content).replace("\n", "\r\n")
    op = "write" if existed else "create"
    _check_made(make, path, content)
    return Change(path, p, before, content, op, f"wrote {path}", encoding=encoding, make=make)


def _check_made(make: bool, path: str, text: str) -> None:
    if why := make and _made_files.problem(Path(path).suffix.lower(), text):
        raise ToolError(f"{path} can't be made from that: {why}.")


def _plan_edit_file(args: dict, path: str, p: Path, before: str) -> Change:
    old, new = args.get("old_string"), args.get("new_string")
    if old is None and args.get("edits"):  # several at once, the way multi_edit takes them
        return _plan_batch(args, path, p, before)
    if not isinstance(old, str) or not isinstance(new, str):
        missing = "old_string" if not isinstance(old, str) else "new_string"
        raise ToolError(
            f"missing argument '{missing}'. edit_file needs path, old_string (text copied from "
            "the file) and new_string (what to put there)"
        )
    after, label, error = _plan_edit(before, old, new, bool(args.get("replace_all", False)))
    if error == _EDIT_NOT_FOUND:
        raise ToolError(_edit_not_found(path, before, old))
    if error or after is None:
        # The pure planner doesn't know the path; name it here so the model
        # still gets the file in the message it has to act on.
        raise ToolError(f"in {path}: {error.removeprefix('ERROR: ')}")
    note = _loose_note(label)
    if _syntax_note(p, before, after) and (fitting := _indented_like(p, before, old, new)):
        again = _plan_edit(before, old, fitting, False)[0]
        if again is not None and not _syntax_note(p, before, again):
            after, note = again, _INDENT_NOTE
    return Change(path, p, before, after, "edit", f"edited {path}", note)


def _with_indent(text: str, by: str, *, after_first: bool = False) -> str:
    """`text` with `by` in front of its lines, or of all but the first."""
    head, _, rest = text.partition("\n") if after_first else ("", "", text)
    rest = re.sub(r"(?m)^(?=[^\n]*\S)", by, rest)
    return f"{head}\n{rest}" if after_first and "\n" in text else head or rest


def _indented_like(p: Path, before: str, old: str, new: str) -> str:
    """The replacement with the indentation of the line it goes into, "" when that isn't it.

    Small models leave it out of the new text, or give it to the first line alone, and the file
    no longer ran. Python itself says whether that was all that was wrong.
    """
    spans = _find_text(before, old)
    if p.suffix.lower() != ".py" or len(spans) != 1:
        return ""
    at = spans[0][0]
    line = before[max(before.rfind("\n", 0, at), before.rfind("\r", 0, at)) + 1 :]
    lead = _indent(line.splitlines()[0]) if line else ""
    inside = at > 0 and before[at - 1] not in "\r\n"
    fitting = _with_indent(_norm_eol(new), lead, after_first=inside) if lead else ""
    return fitting if fitting != _norm_eol(new) else ""


_INDENT_NOTE = "NOTE: the new text came without its indentation, so it was given that of the file."


def _loose_note(label: str) -> str:
    if not label.endswith("indented"):
        return ""
    return (
        f"NOTE: old_string had another indentation than {label.removesuffix(', indented')}, so the "
        "new text was given the file's."
    )


def _edit_not_found(path: str, before: str, old: str) -> str:
    text = _norm_eol(before)
    lines = len(text_files.split_lines(text))
    message = (
        f"old_string not found in {path} (file has {lines} lines). "
        f"old_string must match the file EXACTLY, including indentation."
    )
    near = _closest_region(text, _norm_eol(old))
    if near:
        message += (
            f"\n\nClosest region:\n{near}\n\nCopy the text from there without the line numbers, "
            "or change those lines with replace_lines(path, start_line, end_line, new_content)."
        )
    return message


def _plan_line_range(args: dict, path: str, p: Path, before: str) -> Change:
    start = _as_line(args.get("start_line"), "start_line")
    end = _as_line(args.get("end_line"), "end_line")
    new_content = args.get("new_content")
    if start is None or end is None:
        raise ToolError("replace_lines requires start_line and end_line (1-indexed, inclusive)")
    if not isinstance(new_content, str):
        # Left out, it used to count as "", which means "delete these lines".
        raise ToolError(
            f"missing argument 'new_content': the text for lines {start}-{end}. "
            'To delete them, pass new_content="".'
        )
    new_content = _text_meant(new_content, p.suffix.lower())
    after, s, e, error = _plan_replace_lines(before, start, end, new_content)
    if error or after is None:
        raise ToolError(f"{path}: {error.removeprefix('ERROR: ')}")
    said = ""
    if p.suffix.lower() == ".py" and _syntax_note(p, before, after):
        there = next((row for row in text_files.split_lines(before)[s:e] if row.strip()), "")
        short = _indent(there)[len(_indent(new_content.splitlines()[0])) :] if new_content else ""
        again = _plan_replace_lines(before, start, end, _with_indent(new_content, short))[0]
        if short and again is not None and not _syntax_note(p, before, again):
            after, said = again, _INDENT_NOTE
    moved = len(text_files.split_lines(after)) - len(text_files.split_lines(before))
    note = ""
    if moved and e < len(text_files.split_lines(before)):
        # The next call of a batch still has the numbers from before this one.
        note = f"NOTE: what was line {e + 1} is now line {e + 1 + moved}."
    note = "\n".join(filter(None, (said, note)))
    return Change(path, p, before, after, "replace_lines", f"replaced {path}:{s + 1}-{e}", note)


def _plan_batch(args: dict, path: str, p: Path, before: str) -> Change:
    from .coding_tools import plan_multi_edit

    edits = args.get("edits")
    if not edits and args.get("old_string"):  # a single one, the way edit_file takes it
        edits = [args]
    after, error, notes = plan_multi_edit(before, edits if isinstance(edits, list) else [])
    if error or after is None:
        raise ToolError(error.removeprefix("ERROR: "))
    done = f"applied {_count(len(notes), 'edit')} to {path}"
    return Change(path, p, before, after, "edit", done, next((n for n in notes if n), ""))


_EDIT_PLANS = {
    "edit_file": _plan_edit_file,
    "replace_lines": _plan_line_range,
    "multi_edit": _plan_batch,
}


def plan_change(name: str, args: dict, root: Path, ctx: ToolContext | None = None) -> Change:
    """What a file tool would do with these arguments, without doing it.

    The tools, the diff in the approval prompt and the check before that prompt all come through
    here, so what the person approves is what gets written. Raises ToolError or PathEscapeError
    when it can't be done. With `ctx` that includes a file the model has not read as it is now.
    """
    if name == "write_file":
        return _plan_write(args, root, ctx)
    path = args.get("path")
    p = _find_file(path, root)
    assert isinstance(path, str)
    blocked = _stale_file_error(ctx, p, path) if ctx is not None else None
    known = str(p.resolve()) in (getattr(getattr(ctx, "state", None), "file_versions", None) or {})
    if blocked and (known or name == "replace_lines"):
        raise ToolError(blocked.removeprefix("ERROR: "))
    before, encoding = _text_to_edit(path, p)
    change = _EDIT_PLANS[name](args, path, p, before)
    if blocked and change.note:
        # Never read. Text that is in the file word for word is no guess, though: it was in a
        # search, or in the part of the chat from before a restart. Refusing it cost a round for
        # nothing, and stood in the chat as a failure.
        raise ToolError(blocked.removeprefix("ERROR: "))
    change.encoding = encoding
    change.make = _documents.is_document(p)  # and its text was known, or there was no edit
    _check_made(change.make, path, change.after)
    if change.after == before:
        raise ToolError(f"{path} already says that, so nothing would change")
    if before.strip() and not change.after.strip() and not args.get("allow_empty"):
        raise ToolError(f"refusing to empty {path}. Pass allow_empty=true to confirm.")
    return change


def change_problem(name: str, args: dict, ctx: ToolContext) -> str:
    """What the tool would answer if this change to a file can't be made, "" when it can."""
    name = TOOL_ALIASES.get(name.lower(), name)
    if name != "write_file" and name not in _EDIT_PLANS:
        return ""
    try:
        plan_change(name, args, ctx.root, ctx)
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"
    except Exception:  # whatever it is, the tool itself reports it
        return ""
    return ""


def _for_windows_programs(change: Change) -> tuple[text_files.Encoding | None, str]:
    """How to save a text that has just got its first letters beyond ASCII, and what to say of it.

    Windows PowerShell, Excel and cmd.exe take UTF-8 for the computer's old code page unless they
    are told. A "–" ends in a quotation mark then, so a script with one in it broke off with
    "unexpected token", a folder was called "Åžubat" and Excel, where we send every table, showed
    "MÃ¼ller". The first two read the mark that says UTF-8. A project's tables are for its programs,
    which stumble over that mark.
    """
    kind, text, encoding = change.file.suffix.lower(), change.after, change.encoding
    if encoding not in (None, text_files.UTF8) or not change.before.isascii() or text.isascii():
        return encoding, ""
    if kind in (".ps1", ".psm1", ".psd1") and not text.startswith("#!"):
        return text_files.MARKED, ""
    if kind == ".csv" and not any((folder / ".git").exists() for folder in change.file.parents):
        return text_files.MARKED, (
            "NOTE: It starts with a byte order mark, for Excel. In Python read it with "
            "encoding='utf-8-sig'."
        )
    if kind in (".bat", ".cmd") and "65001" not in text:
        return encoding, (
            "NOTE: Opened with a double click it shows the wrong letters for some of its text. "
            "The line `chcp 65001 >nul` at the top prevents that."
        )
    return encoding, ""


def apply_change(name: str, args: dict, ctx: ToolContext) -> str:
    """The body of every tool that changes one text file."""
    try:
        change = plan_change(name, args, ctx.root, ctx)
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"
    p, before, after = change.file, change.before, change.after
    if change.op == "write" and after == before:
        return f"OK: {change.path} already has exactly this text, so it was left alone"
    if not ctx.confirm("file change", change.done):
        return "ERROR: user denied edit"
    if change.make:
        return _make_file(change, ctx)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        encoding, letters = _for_windows_programs(change)
        recoded = _write_text_raw(p, after, encoding)
    except OSError as exc:
        return f"ERROR: {_not_saved(change.path, p, exc)}"
    _record_edit(ctx, p, before, after, change.op, change.encoding)
    adds, dels = _diff.stats(before, after)
    said = (change.note, recoded and f"NOTE: {recoded}", letters)
    notes = "".join(f"\n{note}" for note in said if note)
    return f"OK: {change.done} +{adds} -{dels}{notes}" + _syntax_note(p, before, after)


def _make_file(change: Change, ctx: ToolContext) -> str:
    """Write a Word, Excel, PowerPoint or PDF file, made from the text that was approved."""
    p = change.file
    try:
        data, about, notes = _made_files.make(p, change.after)
    except _made_files.MakeError as exc:
        return f"ERROR: {change.path} can't be made from that: {exc}."
    try:
        held = p.read_bytes() if p.exists() else None
        p.parent.mkdir(parents=True, exist_ok=True)
        text_files._put(p, data, held is not None)
    except OSError as exc:
        return f"ERROR: {_not_saved(change.path, p, exc)}"
    _record_edit(ctx, p, change.before, change.after, change.op, made=(held, data))
    said = (change.note, *(f"NOTE: {note}" for note in notes))
    return f"OK: {change.done}  ({about})" + "".join(f"\n{note}" for note in said if note)


def t_write_file(args: dict, ctx: ToolContext) -> str:
    return apply_change("write_file", args, ctx)


def t_edit_file(args: dict, ctx: ToolContext) -> str:
    return apply_change("edit_file", args, ctx)


def t_replace_lines(args: dict, ctx: ToolContext) -> str:
    return apply_change("replace_lines", args, ctx)


def preview_change(name: str, args: dict, root: Path) -> tuple[str, str, str] | None:
    """Predict a mutating file tool's result as (path, before, after).

    Called from the permission gate so the approval prompt can show the actual
    patch instead of "edit_file · replace 1 occurrence(s)". Approving a change
    you can't see is the thing this exists to fix.

    It is the tool's own plan, so a previewed diff cannot disagree with what
    gets written. Returns None when the change can't be predicted (unknown tool,
    unreadable file, a match that would fail anyway) — the caller falls back to
    the plain summary rather than guessing, since a *wrong* diff is worse than
    no diff.
    """
    if name != "write_file" and name not in _EDIT_PLANS:
        return None
    try:
        change = plan_change(name, args, root)
    except (PathEscapeError, ToolError, OSError, ValueError, TypeError):
        # A preview must never be able to break the approval prompt itself.
        return None
    return change.path, change.before, change.after


def _find_folder(path: Any, root: Path) -> Path:
    """The existing folder a tool was asked about. Raises ToolError or PathEscapeError."""
    path = str(path or ".")
    p = _resolve_contained(path, root)
    if p.is_file():
        raise ToolError(f"{path} is a file, not a folder. read_file shows what is in it.")
    if not p.is_dir():
        raise ToolError(_not_found(path, p, root, folder=True))
    return p


def t_list_dir(args: dict, ctx: ToolContext) -> str:
    path = args.get("path") or "."
    try:
        p = _find_folder(path, ctx.root)
        entries = sorted(os.scandir(p), key=lambda e: (not e.is_dir(), e.name.lower()))
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"
    except OSError as exc:
        return f"ERROR: {_blocked(path, exc)}"
    rows, hidden = [], []
    for entry in entries:
        name = f"{entry.name}/" if entry.is_dir() else entry.name
        if entry.name.startswith("."):
            hidden.append(name)
            continue
        try:
            size = _size(entry.stat().st_size) if entry.is_file() else ""
        except OSError:
            size = ""
        rows.append(f"  {'dir ' if entry.is_dir() else 'file'}  {size:>9}  {name}")
    shown, more = _whole_rows(rows)
    out = f"{path}  ({_count(len(rows), 'item')})\n" + ("\n".join(shown) or "(empty)")
    if more:
        out += f"\n[{more:,} more. glob finds files here by name, for example *.pdf]"
    if hidden:
        out += f"\n[Hidden: {', '.join(hidden[:20])}{', …' if len(hidden) > 20 else ''}]"
    return out


def _whole_rows(rows: list[str], most: int | None = None) -> tuple[list[str], int]:
    """The rows that fit in one answer, and how many are left out.

    Cut between two rows: half a path at the end of a list is a file that doesn't exist.
    """
    room = MAX_OUTPUT_CHARS
    shown: list[str] = []
    for row in rows[:most]:
        room -= len(row) + 1
        if room < 0 and shown:
            break
        shown.append(row)
    if len(shown) < len(rows):
        _remember_truncated("\n".join(rows))
    return shown, len(rows) - len(shown)


def _grep_options(args: dict) -> tuple[int, int, str, str]:
    """(before, after, file_glob, mode) from the caller's arguments."""

    def count(*keys: str) -> int:
        for key in keys:
            if args.get(key) is not None:
                try:
                    return max(0, min(int(args[key]), 20))
                except (TypeError, ValueError):
                    return 0
        return 0

    both = count("context", "C")
    before = count("before", "B") or both
    after = count("after", "A") or both
    file_glob = str(args.get("glob") or args.get("file_pattern") or "")
    mode = str(args.get("mode") or "content").lower()
    if mode not in ("content", "files_with_matches", "count"):
        mode = "content"
    return before, after, file_glob, mode


# How long a search may take. It says so when it had to stop there.
_GREP_SECONDS = 20.0
_GLOB_SECONDS = 10.0
_MOST_HITS = 200
_MOST_PATHS = 500


def _around(line: str, start: int, width: int = 300) -> str:
    """The part of a long line that the match is in. A minified file is one line of a megabyte."""
    if len(line) <= width:
        return line.rstrip()
    at = max(0, min(start - width // 3, len(line) - width))
    return ("…" if at else "") + line[at : at + width] + ("…" if at + width < len(line) else "")


def t_grep(args: dict, ctx: ToolContext) -> str:
    pattern = str(args.get("pattern") or args.get("query") or args.get("regex") or "")
    if not pattern:
        return "ERROR: missing argument 'pattern'"
    # `.*word` finds the lines `word` finds, but Python tries it from every letter of a line. On
    # a minified file, one line of a megabyte, that stopped the whole app.
    pattern = re.sub(r"^(?:\.\*\??)+(?!\+)", "", pattern)
    path = str(args.get("path") or ".")
    before, after, file_glob, mode = _grep_options(args)
    root = ctx.root.resolve()
    try:
        if not file_glob and set(path) & set("*?{") and not _resolve(path, root).exists():
            # "src/**/*.py" as the place to look in: that is a folder and a filter.
            path, wanted = _split_glob(path)
            within = _shown(_resolve_contained(path, root), root)
            file_glob = wanted if within == "." else f"{within}/{wanted}"
        base = _resolve_contained(path, root)
        if not base.is_dir():
            named = base.exists() or base.suffix
            base = _find_file(path, root) if named else _find_folder(path, root)
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"

    notes = []
    flags = re.IGNORECASE if args.get("case_insensitive") else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        # "foo(" and "C:\\Users": somebody who writes that is looking for that.
        rx = re.compile(re.escape(pattern), flags)
        notes.append(f"[Not a regular expression ({exc}), so searched for exactly this text.]")

    clock, skipped = _search.Clock(_GREP_SECONDS), _search.Skipped()
    content = mode == "content"
    hits = _search.hits(
        root,
        base,
        rx,
        file_glob,
        (before, after) if content else (0, 0),
        mode == "files_with_matches",
        clock,
        skipped,
        NO_WINDOW,
    )
    rows: list[str] = []
    found: dict[str, int] = {}
    room, full = MAX_OUTPUT_CHARS, False
    for hit in hits:
        if hit.start >= 0:
            full = sum(found.values()) >= _MOST_HITS if content else len(found) > _MOST_HITS
            if full:
                break
            found[hit.path] = found.get(hit.path, 0) + 1
        if content:
            # ':' both sides for a match, '-' both sides for context: grep's own convention.
            sep = ":" if hit.start >= 0 else "-"
            row = f"{hit.path}{sep}{hit.number}{sep} {_around(hit.text, hit.start)}"
            room -= len(row) + 1
            if room < 0:
                full = True
                break
            rows.append(row)
    if mode == "files_with_matches":
        rows = list(found)[:_MOST_HITS]
    elif mode == "count":
        rows = [f"{name}:{count}" for name, count in list(found.items())[:_MOST_HITS]]
    if full:
        notes.append("[There are more. Narrow it with path= or glob=.]")
    if clock.stopped:
        notes.append(
            f"[Stopped after {clock.seconds:.0f} seconds, so not every file was searched. "
            "Narrow it with path= or glob=.]"
        )
    if skipped.big:
        notes.append(f"[Not searched, too big: {', '.join(skipped.big[:5])}]")
    if skipped.elsewhere:
        names = ", ".join(skipped.elsewhere[:5])
        more = len(skipped.elsewhere) - 5
        notes.append(
            f"[Not searched, because they are only online (OneDrive, iCloud): {names}"
            f"{f' and {more:,} more' if more > 0 else ''}. read_file on one downloads it.]"
        )
    return "\n".join([*(rows or ["(no matches)"]), *notes])


def _split_glob(pattern: str) -> tuple[str, str]:
    """("src", "**/*.py"): the folders that are written out, and what is searched for in there."""
    parts = pattern.replace("\\", "/").split("/")
    fixed = next(
        (i for i, part in enumerate(parts[:-1]) if set(part) & set("*?[{")), len(parts) - 1
    )
    return "/".join(parts[:fixed]), "/".join(parts[fixed:])


def t_glob(args: dict, ctx: ToolContext) -> str:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        return "ERROR: missing argument 'pattern', for example **/*.md"
    root = ctx.root.resolve()
    # The folders that are written out are walked to, not searched for. That takes no time, and
    # it is the only way into one that searches leave out, such as node_modules.
    folder, wanted = _split_glob(pattern)
    try:
        inside = _contain(_resolve(folder or ".", _find_folder(args.get("path"), root)), root)
    except (PathEscapeError, ToolError) as exc:
        return f"ERROR: {exc}"
    if not inside.is_dir():
        return f"(no matches: there is no folder {folder})"
    if not wanted:  # "src/"
        wanted = "*"

    clock = _search.Clock(_GLOB_SECONDS)
    deep = "/" in wanted or "**" in wanted
    top = "" if inside == root else inside.relative_to(root).as_posix() + "/"

    def matching(regex: re.Pattern[str], deep: bool) -> list[str]:
        return [
            f"{rel}/" if is_dir else rel
            for rel, is_dir in _search.walk(root, inside, clock, deep)
            if regex.fullmatch(rel[len(top) :])
        ]

    matches = matching(_search.glob_regex(wanted), deep)
    if not matches and not deep:
        below = matching(_search.glob_regex(f"**/{wanted}"), True)
        if below:
            count = _count(len(below), "match") if len(below) == 1 else f"{len(below):,} matches"
            return (
                f"(no matches in this folder itself, but {count} in the folders below it: "
                f"use {folder + '/' if folder else ''}**/{wanted})"
            )
    if str(args.get("sort", "name")).lower() == "mtime":
        # Newest first. Alphabetical order cannot answer "what did I touch
        # recently", which is most of why an agent globs a directory at all.
        def _mtime(rel: str) -> float:
            try:
                return (root / rel).stat().st_mtime
            except OSError:
                return 0.0

        matches.sort(key=_mtime, reverse=True)
    else:
        matches.sort()
    shown, more = _whole_rows(matches, _MOST_PATHS)
    if more:
        shown.append(f"[{more:,} more. Narrow the pattern or pass a more specific path=.]")
    if clock.stopped:
        shown.append(
            f"[Stopped after {clock.seconds:.0f} seconds, so not every folder was searched. "
            "Narrow the pattern or pass a more specific path=.]"
        )
    return "\n".join(shown) if shown else "(no matches)"


def folder_to_open(args: dict, ctx: ToolContext) -> Path:
    """The folder that set_workspace or push_workspace switches to. Raises ToolError."""
    p = _resolve(args["path"], ctx.root)
    if ctx.workspace_boundary is not None:
        try:
            p = _contain(p, ctx.workspace_boundary)
        except PathEscapeError:
            raise ToolError(
                "pinned project boundary: this chat belongs to a project and stays in its folder, "
                f"{ctx.workspace_boundary}. Tell the person: they can copy the file there, or ask "
                "in a chat outside the project."
            ) from None
    if p.is_file():
        p = p.parent  # the file that is wanted, where its folder is asked for
    if not p.exists():
        if not args.get("create", False):
            raise ToolError(f"directory does not exist: {p}. Pass create=true to mkdir it.")
        p.mkdir(parents=True, exist_ok=True)
    elif not p.is_dir():
        raise ToolError(f"not a directory: {p}")
    return p.resolve()


def t_set_workspace(args: dict, ctx: ToolContext) -> str:
    try:
        ctx.root = folder_to_open(args, ctx)
    except ToolError as exc:
        return f"ERROR: {exc}"
    return f"OK: workspace set to {ctx.root}"


# ============================================================================
# Notes — persistent knowledge base
# ============================================================================


def t_note_write(args: dict, ctx: ToolContext) -> str:
    name = str(args.get("name") or "").strip()
    body = args.get("body") or args.get("content")
    append = bool(args.get("append", False))
    if not name or body is None:
        return "ERROR: note_write requires 'name' and 'body'"
    there = _notes.get(name)
    if there and there.body.strip() and not append and not args.get("overwrite"):
        # "Add milk to my shopping list" came as the word milk, and that was the list then.
        return (
            f"ERROR: there is a note '{there.name}' already ({len(there.body):,} characters). Give "
            "append=true to add to it, or overwrite=true to put this in its place."
        )
    if not ctx.confirm(
        "save note", f"{name} ({len(body)} chars, {'append' if append else 'overwrite'})"
    ):
        return "ERROR: user denied"
    note = _notes.write(name, str(body), append=append)
    did = "saved" if there is None else "added to" if append else "replaced"
    return f"OK: {did} note '{note.name}' ({len(note.body)} chars) at {note.path}"


def t_note_get(args: dict, ctx: ToolContext) -> str:
    name = args.get("name")
    if not name:
        return "ERROR: note_get requires 'name'"
    note = _notes.get(name)
    if not note:
        return f"(no note named '{name}'){_the_notes()}"
    return _truncate(f"--- {note.name} ({note.path}) ---\n{note.body}")


def _the_notes() -> str:
    """The names there are, for a model that has made one up from what the person said."""
    there = [n.name for n in _notes.list_all()]
    more = f" and {len(there) - 30} more" if there[30:] else ""
    return (
        f"\n[The notes there are: {', '.join(there[:30])}{more}. note_search finds one by a word "
        "that is in it.]"
        if there
        else "\n[There are no notes at all so far.]"
    )


def t_note_list(args: dict, ctx: ToolContext) -> str:
    items = _notes.list_all()
    if not items:
        return "(no notes saved yet)"
    more = [f"({len(items) - 80} more; note_search finds them)"] if len(items) > 80 else []
    return "\n".join([n.short() for n in items[:80]] + more)


def t_note_search(args: dict, ctx: ToolContext) -> str:
    query = args.get("query") or args.get("q")
    if not query:
        return "ERROR: note_search requires 'query'"
    hits = _notes.search(query)
    if not hits:
        return f"(no notes match '{query}')"
    out: list[str] = []
    for note, lines in hits[:20]:
        out.append(f"--- {note.name} ---")
        for ln in lines:
            out.append(f"  {ln}")
    return _truncate("\n".join(out))


def t_note_delete(args: dict, ctx: ToolContext) -> str:
    name = args.get("name")
    if not name:
        return "ERROR: note_delete requires 'name'"
    if not ctx.confirm("delete note", name):
        return "ERROR: user denied"
    note = _notes.get(name)
    if note is None or not _notes.delete(name):
        return f"ERROR: no note named '{name}'{_the_notes()}"
    return f"OK: deleted note '{note.name}'"


def t_chat_search(args: dict, ctx: ToolContext) -> str:
    """Search the user's previous conversations for a phrase."""
    from . import sessions as _sessions

    query = (args.get("query") or args.get("q") or "").strip()
    if not query:
        return "ERROR: chat_search requires 'query'"
    out: list[str] = []
    for chat in _sessions.search(query, limit=20):
        out.append(
            f"--- chat '{chat['title']}' "
            f"({_sessions.fmt_time(chat['updated_at'])}, id {chat['id']}) ---"
        )
        around = _sessions.snippets(
            chat["said"], query, before=80, after=160, most=3, title=chat["title"]
        )
        out.extend(f"  [{role}] {text}" for role, text in around)
        if len(out) >= 40:
            break
    if not out:
        return f"(no previous chats mention '{query}')"
    return _truncate("\n".join(out))


def t_chat_get(args: dict, ctx: ToolContext) -> str:
    """Read one previous conversation in full (by id from chat_search)."""
    from . import sessions as _sessions

    sid = (args.get("id") or "").strip()
    if not sid:
        return "ERROR: chat_get requires 'id' (from chat_search results)"
    data = _sessions.load(sid)
    if not data:
        return f"ERROR: no chat with id '{sid}'"
    lines = [f"# {data.get('title') or 'untitled'}"]
    lines += [f"[{role}] {text[:600]}" for role, text in _sessions.spoken(data["messages"])]
    return _truncate("\n".join(lines))


# ============================================================================
# Reminders — persistent to-do across sessions
# ============================================================================


def _which(kind: str, args: dict, items: _Items | None = None) -> tuple[str, str]:
    """The id of the one thing a call is about, or "" and what to tell the model instead.

    A small model passes on what the person said, "the dentist one", where an id belongs, and "no
    such reminder" was all it got to work with. What is open comes before what is done or over.
    """
    asked = str(args.get("id") or args.get("text") or args.get("title") or args.get("name") or "")
    asked = " ".join(asked.casefold().split())
    if not asked:
        return "", f"ERROR: give the 'id' of the {kind}"
    items = _KINDS[kind]() if items is None else items
    if any(i == asked for i, *_ in items):
        return asked, ""
    # A prefix, or words, can mean several, and acting on the first of them changed the wrong one.
    hits = [i for i, *_ in items if i.startswith(asked)]
    hits = hits or [i for i, name, _, current in items if current and name.casefold() == asked]
    hits = hits or [i for i, name, _, current in items if current and _named_by(asked, name)]
    hits = hits or [i for i, name, *_ in items if _named_by(asked, name)]
    every = not hits and bool(_EVERY_ONE.fullmatch(asked))
    if not hits and not every:  # "the dentist one", "my dentist reminder"
        words = [w for w in re.split(r"[\s,.]+", asked) if w not in {*_POINTING, *kind.split()}]
        for some in (True, False):
            hits = hits or [
                i
                for i, name, _, current in items
                if words and (current or not some) and all(_named_by(w, name) for w in words)
            ]
    if len(hits) == 1:
        return hits[0], ""
    lines = [f"{i}  {line}" for i, _, line, current in items if (i in hits if hits else current)]
    listed = "\n".join(lines[:15]) or "(there is none)"
    if every:
        return "", f"ERROR: one {kind} at a time, each by its id:\n{listed}"
    if hits:
        return "", f"ERROR: '{asked}' matches {len(hits)}, use the full id:\n{listed}"
    return "", f"ERROR: no {kind} '{asked}'. There is:\n{listed}"


# What stands around the name of a thing when somebody points at it.
_POINTING = frozenset("the a an my this that one to about for of on event appointment item".split())
_EVERY_ONE = re.compile(r"\*|(?:all|every|everything|every one|both|alle|hepsi)\b.*")


def _named_by(asked: str, name: str) -> bool:
    """Whether *asked* stands in *name*, from the beginning of a word on. "Delete all my reminders"
    came as the id "all", and that is in "Call Ben"."""
    name = name.casefold()
    at = name.find(asked)
    while at > 0 and asked[0].isascii() and name[at - 1].isascii() and name[at - 1].isalnum():
        at = name.find(asked, at + 1)
    return at >= 0


# (id, name, the line that shows it, whether it can still be meant by its name)
_Items = list[tuple[str, str, str, bool]]


def _reminder_items() -> _Items:
    return [
        (
            r.id,
            r.text,
            f"{r.text}{f'  ({r.due()})' if r.due() else ''}",
            r.status in _reminders.OPEN,
        )
        for r in _reminders.list_all(include_done=True)
    ]


def _goal_items() -> _Items:
    goals = _personal_os.list_goals()
    return [(g["id"], g["title"], _goal_line(g), g.get("status") == "active") for g in goals]


def _event_items() -> _Items:
    since, copied = time.time() - 7 * 86400, _integrations.names()
    return [
        (
            e["id"],
            e["title"],
            _event_line(e, copied),
            # A copy of another calendar's event can't be changed here, so it isn't what is meant.
            float(e.get("end_at") or 0) > since and e.get("source") not in copied,
        )
        for e in _personal_os.list_events(include_cancelled=True)
    ]


def _routine_items() -> _Items:
    return [(r["id"], r["name"], _routine_line(r), True) for r in _routines.list_routines()]


def _calendar_items() -> _Items:
    return [
        (c["id"], c["name"], f"{c['name']} (from {c['endpoint']})", True)
        for c in _integrations.list_connections()
    ]


def _mailbox_items() -> _Items:
    return [
        (c["id"], c["name"], f"{c['name']} (at {c['endpoint']})", True)
        for c in _inbox.list_email_connections()
    ]


def _inbox_items() -> _Items:
    return [
        (
            item["id"],
            str(item.get("title") or ""),
            _inbox_line(item).partition("  ")[2],
            item.get("status") in _inbox.OPEN,
        )
        for item in _inbox.every_item()
    ]


def _task_items(graph: _task_store.TaskGraph | None = None) -> _Items:
    listed = (graph or _task_store.TaskGraph()).list()
    return [(t.id, t.title, t.line(), t.status in _task_store.OPEN) for t in listed]


def _job_items(work: Any = None) -> _Items:
    from . import background

    jobs = [job for one in ([work] if work else background.executors()) for job in one.list()]
    return [
        (j.id, j.label, f"{j.label}  ({_JOB_IS[j.status]})", j.status == "running") for j in jobs
    ]


_JOB_IS = {
    "running": "still running",
    "done": "it has ended",
    "failed": "it ended with an error",
    "cancelled": "it was stopped",
    "closed": "it ended when Cagentic was closed",
}
_KINDS: dict[str, Callable[[], _Items]] = {
    "reminder": _reminder_items,
    "task": _task_items,
    "background job": _job_items,
    "goal": _goal_items,
    "event": _event_items,
    "routine": _routine_items,
    "calendar": _calendar_items,
    "mailbox": _mailbox_items,
    "inbox item": _inbox_items,
}


def _kind_of(tool: str) -> str:
    """What a tool is about, as `_KINDS` has it."""
    if tool.startswith("calendar_connection_"):
        return "calendar"
    if tool.startswith("email_connection_"):
        return "mailbox"
    if tool.startswith("inbox_"):
        return "inbox item"
    if tool in ("task_stop", "task_wait", "task_status", "task_output"):
        return "background job"
    return tool.removeprefix("calendar_").split("_")[0]


def times_and_names(tool: str, args: dict) -> dict:
    """The arguments of a call about a reminder, goal, event or routine, as a person can check them.

    The card before "Delete a reminder" said "id: rc3e8f7b5", and the one before adding an event
    "start: friday", without the day that was going to be.
    """
    kind = _kind_of(tool)
    if kind not in _KINDS or tool.endswith("_list"):
        return args
    shown, found = dict(args), ""
    if not tool.endswith(("_add", "_create")):
        found, _ = _which(kind, args)
        line = next((line for i, _, line, _ in _KINDS[kind]() if i == found), "")
        if line:
            if not shown.pop("id", None):
                shown = {k: v for k, v in shown.items() if k not in ("text", "title", "name")}
            shown = {kind: line, **shown}
    try:
        if kind == "reminder" and tool.endswith(("_add", "_update")):
            text, said = _reminders.apart(
                str(shown.get("text") or ""), str(shown.get("when") or "")
            )
            if said:
                shown["when"] = said
            else:
                shown.pop("when", None)
            if text:
                shown["text"] = text if found else _reminders.thing(text)
            known, moment = _reminders.get(found), when.parse(said)
            from_the_yes = moment and moment.kind == "offset"  # "in 20 minutes"
            if known and known.due_at and when.shifted(said, known.due_at):
                from_the_yes = False  # "an hour later" counts from the time it has
            if found and said.lower() in ("", "never", *_NOTHING):
                shown |= {"when": "without a time"} if "when" in args else {}
            elif said and not from_the_yes:
                at, repeat = _reminders.moved(known, said) if known else _reminders.time_of(said)
                shown["when"] = (
                    when.say_repeat(repeat["days"], repeat["time"]) if repeat else when.say(at)
                )
        if kind == "event" and (times := _event_times(shown)):
            event = _personal_os.get_event(found)
            span = (
                _personal_os.moved_span(event, times) if event else _personal_os.event_span(**times)
            )
            for key in ("start", "end", "all_day", "duration", "duration_minutes"):
                shown.pop(key, None)
            shown["when"] = _personal_os.say_span(
                dict(zip(("start_at", "end_at", "all_day"), span))
            )
        if kind == "routine":
            if times := _routine_times(shown, _routines.get_routine(found)):
                shown["when"] = when.say_repeat(times["days"], times["schedule_time"])
            if shown.pop("web", None):
                shown["web"] = (
                    "it searches the web by itself, and doesn't see your calendar or notes"
                )
        if shown.get("target"):
            target = _personal_os.target_day(shown["target"])
            shown["target"] = when.say(target or 0, timed=False)
    except ValueError:
        pass  # shown as it came; the tool says what is wrong with it
    return shown


def _as_tag_list(raw) -> list[str]:
    """Coerce a 'tags' argument into a list of strings.

    Models routinely send a bare string ("work") or a comma-separated one
    ("work, home") where the schema asks for an array. list("work") would
    explode that into ['w','o','r','k'] and store four one-letter tags.
    """
    if not raw:
        return []
    # A lone string is in a list by now (`tidy_arguments`), and "work, home" was one tag again.
    given = raw if isinstance(raw, (list, tuple, set)) else [raw]
    return [t.strip() for each in given for t in str(each).split(",") if t.strip()]


def _unclear(problem: Exception | str) -> str:
    """An error about a time. The model isn't told the hour, so it can't count from it."""
    return f"ERROR: nothing was saved: {problem}. It is now {when.say_now()}."


def t_reminder_add(args: dict, ctx: ToolContext) -> str:
    text = str(args.get("text") or "").strip()
    if not text:
        return "ERROR: reminder_add requires 'text': what to remind the user of"
    try:
        r = _reminders.add_said(
            text, str(args.get("when") or "").strip(), tags=_as_tag_list(args.get("tags"))
        )
    except ValueError as e:
        return _unclear(e)
    if not r.due_at:
        return f"OK: {r.id}  {r.text}  (without a time, so it will not ring)"
    return f"OK: {r.id}  {r.text}  ({r.due()}){_kept_silent(ctx)}"


def _kept_silent(ctx: ToolContext) -> str:
    """What keeps a reminder from being heard, so that nobody counts on one that stays silent."""
    from .config import get_value

    cfg = getattr(getattr(ctx, "engine", None), "config", None) or {}
    if get_value(cfg, "proactive.enabled", True) is False:
        return (
            '\nIt will NOT ring: "Reminders, deadlines and routines" is off in Settings > '
            "Notifications. Tell the user."
        )
    if get_value(cfg, "proactive.desktop_notifications", True) is False:
        return (
            "\nIt only shows inside Cagentic: desktop notifications are off in Settings > "
            "Notifications. Tell the user."
        )
    return ""


def _reminder_status(raw: Any) -> str | None:
    return _reminders.STATUSES.get(str(raw or "").strip().lower())


def t_clock(args: dict, ctx: ToolContext) -> str:
    """ "Is it too late to call?" ended in a guess, or in a question to allow the command `date`."""
    zone = time.strftime("%z")
    return f"It is {when.say_now()} (UTC{zone[:3]}:{zone[3:]})."


def t_reminder_list(args: dict, ctx: ToolContext) -> str:
    status = _reminder_status(args.get("status"))
    every = bool(args.get("include_done")) or args.get("status") == "all"
    rems = _reminders.list_all(status=status, include_done=every)
    lines = [r.short() for r in rems[:80]] or ["(no reminders)"]
    if len(rems) > 80:
        lines.append(f"  … {len(rems) - 80} more")
    # Asked for those that are done, "(no reminders)" was passed on as "you have none", with three
    # of them open.
    if status not in (None, "pending") and (left := len(_reminders.list_all())):
        lines[0] = f"(none are {status})" if not rems else lines[0]
        lines.append(f"[{left} are open: reminder_list without a status lists them.]")
    return "\n".join(lines + _elsewhere(ctx, "reminder_list"))


def t_reminder_done(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    r = _reminders.done(rid)
    if r is None:
        return problem or f"ERROR: no reminder {rid}"
    if r.status == "done":
        return f"OK: done: {r.text}"
    return f"OK: done for this time: {r.text}  ({r.due()})\n[reminder_delete ends it for good]"


def t_reminder_delete(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    r = _reminders.get(rid)
    if r is None or not _reminders.delete(rid):
        return problem or f"ERROR: no reminder {rid}"
    return f"OK: deleted: {r.text}"


def t_reminder_update(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    known = _reminders.get(rid)
    if problem or known is None:
        return problem or f"ERROR: no reminder {rid}"
    changes: dict = {}
    if args.get("id") and str(args.get("text") or "").strip():
        changes["text"] = str(args["text"]).strip()
    if "when" in args:
        said = str(args["when"] or "").strip()
        if said.lower() in ("", "never", *_NOTHING):
            changes.update(due_at=None, repeat=None)
        else:
            try:
                changes["due_at"], repeat = _reminders.moved(known, said)
            except ValueError as e:
                # It went on without its time, and never rang again.
                return _unclear(e)
            if repeat:
                changes["repeat"] = repeat
            changes["status"] = "pending"  # a new time is asked for so that it rings
    if args.get("status"):
        status = _reminder_status(args["status"])
        if status is None:
            return f"ERROR: status is one of {', '.join(sorted(set(_reminders.STATUSES.values())))}"
        if status == "snoozed" and not changes.get("due_at"):
            return "ERROR: to snooze it, give the new time in 'when', like 'in 1 hour'"
        changes["status"] = status
    if "tags" in args:
        changes["tags"] = _as_tag_list(args["tags"])
    if not changes:
        return "ERROR: nothing to update: give 'text', 'when', 'status' or 'tags'"
    r = _reminders.update(rid, **changes)
    return f"OK: {r.short().strip()}" if r else f"ERROR: no reminder {rid}"


# ============================================================================
# Personal OS — goals, calendar, and proactive planning context
# ============================================================================


def _goal_line(goal: dict, note: str = "") -> str:
    done, target = goal.get("progress"), goal.get("target_at")
    status = goal.get("status", "active")
    said = [
        f"{done}%" if done else "",
        f"by {when.say(target, timed=False).removeprefix('on ')}" if target else "",
        status if status != "active" else "",
        note,
    ]
    return goal["title"] + (f"  ({', '.join(filter(None, said))})" if any(said) else "")


def _same_goal(goal: dict, title: str) -> bool:
    return goal.get("status") == "active" and goal["title"].casefold() == title.casefold()


def t_goal_create(args: dict, ctx: ToolContext) -> str:
    if not args.get("title"):
        return "ERROR: goal_create requires 'title'"
    try:
        target = _personal_os.target_day(args.get("target"))
        if target and target < time.time() - 86400:
            raise ValueError(f"the target '{args['target']}' is over")
        title = str(args["title"]).strip()
        again = next((g for g in _personal_os.list_goals() if _same_goal(g, title)), None)
        if again:
            changes = {
                key: args[key] for key in ("description", "category", "progress") if args.get(key)
            }
            if target:
                changes["target_at"] = args["target"]
            goal = _personal_os.update_goal(again["id"], **changes) or again
            return f"OK: {goal['id']}  {_goal_line(goal, 'it was there already')}"
        goal = _personal_os.create_goal(
            title,
            description=args.get("description", ""),
            target_at=target,
            category=args.get("category", "personal"),
            progress=args.get("progress", 0),
        )
    except ValueError as e:
        return _unclear(e)
    return f"OK: {goal['id']}  {_goal_line(goal)}"


def t_goal_list(args: dict, ctx: ToolContext) -> str:
    goals = _personal_os.list_goals(include_completed=bool(args.get("include_completed", True)))
    if not goals:
        return "(no goals)"
    return "\n".join(f"{g['id']}  {_goal_line(g)}" for g in goals[:80])


def t_goal_update(args: dict, ctx: ToolContext) -> str:
    goal_id, problem = _which("goal", args)
    if problem:
        return problem
    changes = {
        key: args[key] for key in ("description", "category", "progress", "status") if key in args
    }
    if args.get("id") and args.get("title"):  # without an id, the title says which one
        changes["title"] = args["title"]
    if "target" in args:
        changes["target_at"] = args["target"]
    if not changes:
        return "ERROR: nothing to change: give a progress, status, title, target or description"
    try:
        goal = _personal_os.update_goal(goal_id, **changes)
    except ValueError as e:
        return _unclear(e)
    return f"OK: {goal_id}  {_goal_line(goal)}" if goal else f"ERROR: no goal {goal_id}"


def t_goal_delete(args: dict, ctx: ToolContext) -> str:
    goal_id, problem = _which("goal", args)
    goal = _personal_os.get_goal(goal_id)
    if goal is None or not _personal_os.delete_goal(goal_id):
        return problem or f"ERROR: no goal {goal_id}"
    return f"OK: deleted: {goal['title']}"


def _event_line(event: dict, calendars: dict[str, str] | None = None, note: str = "") -> str:
    """An event in one line. *calendars* names those whose events are copies (`names`)."""
    status = str(event.get("status") or "confirmed")
    more = [event.get("location"), status if status != "confirmed" else "", note]
    if name := (calendars or {}).get(str(event.get("source"))):
        more.append(f"in {name}")
    said = ", ".join(str(part) for part in (_personal_os.say_span(event), *more) if part)
    return f"{event['title']}  ({said})"


def _saved_event(event: dict, note: str = "") -> str:
    # A model writes the year it was trained in. Yesterday is a slip as well, more often than not.
    over = float(event.get("end_at") or 0) < time.time()
    return f"OK: {event['id']}  {_event_line(event, _integrations.names(), note)}" + (
        f"\n[That is in the past, it is now {when.say_now()}. Unless the user meant that, "
        "correct it with calendar_event_update]"
        if over
        else ""
    )


def _event_times(args: dict) -> dict:
    names = {
        "start": "start_at",
        "end": "end_at",
        "duration": "length",
        "duration_minutes": "length",
        "all_day": "all_day",
    }
    times = {name: args[key] for key, name in names.items() if args.get(key) not in (None, "")}
    if isinstance(start := times.get("start_at"), str) and not {"end_at", "length"} & times.keys():
        if both := when.from_to(start):  # "Thursday 14:00-15:00"
            times["start_at"], times["end_at"] = both
    return times


def _only_once(args: dict) -> str:
    """What a model hears that asked for an event every week: it was saved once, under an "OK", and
    the person was told that it comes back."""
    asked = [args.get(key) for key in ("recurrence", "repeat", "repeats", "frequency", "rrule")]
    asked += [args.get("start")]
    said = next((str(one) for one in asked if one and _comes_back(str(one))), "")
    return (
        f"an event here is once, and doesn't come back ('{said}'). Add each date that matters, or "
        "set a reminder that comes back: reminder_add, when 'every monday at 18:00'"
        if said
        else ""
    )


def _comes_back(said: str) -> bool:
    return when.repeats(said) or bool(
        re.search(r"\b(?:yearly|annual|every|freq=|biweekly|fortnight|true)", said, re.I)
    )


def t_calendar_event_add(args: dict, ctx: ToolContext) -> str:
    if not args.get("title") or not args.get("start"):
        return "ERROR: calendar_event_add requires 'title' and 'start'"
    once = _only_once(args)
    if once and when.repeats(str(args["start"])):
        return f"ERROR: nothing was saved: {once}."
    title, times = str(args["title"]).strip(), _event_times(args)
    try:
        start, end, all_day = _personal_os.event_span(**times)
        # A model that repeats its call, or is asked a second time.
        again = next(
            (
                event
                for event in _personal_os.list_events(start_at=start, end_at=start)
                if event["title"].casefold() == title.casefold() and event["start_at"] == start
            ),
            None,
        )
        about = {key: args[key] for key in ("description", "location") if args.get(key)}
        if again:
            if times.keys() & {"end_at", "length"}:
                about |= {"start_at": start, "end_at": end, "all_day": all_day}
            if about and again.get("source") not in _integrations.names():
                again = _personal_os.update_event(again["id"], **about) or again
            return _saved_event(again, "it was there already")
        event = _personal_os.create_event(
            title, start_at=start, end_at=end, all_day=all_day, **about
        )
    except ValueError as e:
        return _unclear(e)
    return _saved_event(event) + (f"\n[Tell the user: {once}.]" if once else "")


def t_calendar_event_list(args: dict, ctx: ToolContext) -> str:
    try:
        # Whole days: "today" to "today" was no time at all, and never had anything in it.
        start, end = _personal_os.asked_span(
            args.get("start") or "today",
            args.get("end") or (None if args.get("start") else "in 30 days"),
        )
        other = ""
    except ValueError:  # "this week": showing more than was asked beats an error
        start, end = _personal_os.asked_span("today", "in 30 days")
        # "Last week" was answered with the month to come, as if that was it.
        other = (
            "\n[Those days weren't understood, so this is from today on, for 30 days. For others "
            "give start and end as YYYY-MM-DD.]"
        )
    events = _personal_os.list_events(start_at=start + 1, end_at=end - 1)
    behind = "".join(f"\n[{line}]" for line in _integrations.behind())
    if not args.get("start") and not args.get("end") or not events:
        # "When is my dentist appointment?" was looked up in the next 30 days, and there was none.
        if later := [e for e in _personal_os.list_events(start_at=end) if e["start_at"] >= end]:
            more = f", and {len(later) - 1} more: give start and end for those" if later[1:] else ""
            other += f"\n[After that comes {_event_line(later[0], _integrations.names())}{more}.]"
    if not events:
        span = {"start_at": start, "end_at": end, "all_day": True}
        said = _personal_os.say_span(span).removesuffix(", all day")
        if not _integrations.names():  # "nothing tomorrow" was said with a full day on the phone
            behind = (
                "\n[None of the user's own calendars is connected: this knows only what was added "
                f"here. {_join_there('calendar')}]"
            )
        return f"(no calendar events {said}){other}{behind}"
    calendars = _integrations.names()
    more = f"\n… {len(events) - 100} more" if len(events) > 100 else ""
    now = time.time()  # "this week" has the days that are over in it too
    lines = [
        f"{e['id']}  {_event_line(e, calendars, 'over' if float(e.get('end_at') or 0) < now else '')}"
        for e in events[:100]
    ]
    return "\n".join(lines) + more + other + behind


def _event_to_change(args: dict) -> tuple[str, str]:
    """The event a call may change, or "" and why it can't.

    A copy of an event from another calendar was changed with an "OK", and the next update put it
    back without a word: the meeting was said to be moved, and wasn't.
    """
    event_id, problem = _which("event", args)
    calendars = _integrations.names()
    asked = str(args.get("id") or args.get("title") or "").strip().casefold()
    if not calendars or not asked:
        return event_id, problem
    fitting = [
        event
        for event in _personal_os.list_events(include_cancelled=True)
        if (asked in event["title"].casefold() if problem else event["id"] == event_id)
    ]
    copies = [event for event in fitting if event.get("source") in calendars]
    if not copies or len(copies) < len(fitting):
        return event_id, problem
    title, name = copies[0]["title"], calendars[copies[0]["source"]]
    return "", (
        f"ERROR: '{title}' is in the calendar '{name}', and this is only a copy of it. Nothing was "
        "changed. Tell the user to change it there: the copy follows by itself."
    )


def t_calendar_event_update(args: dict, ctx: ToolContext) -> str:
    event_id, problem = _event_to_change(args)
    if problem:
        return problem
    changes = {key: args[key] for key in ("description", "location", "status") if key in args}
    if args.get("id") and args.get("title"):
        changes["title"] = args["title"]
    changes |= _event_times(args)
    if not changes:
        return "ERROR: nothing to change: give a start, end, title, location, description or status"
    try:
        event = _personal_os.update_event(event_id, **changes)
    except ValueError as e:
        return _unclear(e)
    return _saved_event(event) if event else f"ERROR: no event {event_id}"


def t_calendar_event_delete(args: dict, ctx: ToolContext) -> str:
    event_id, problem = _event_to_change(args)
    event = _personal_os.get_event(event_id)
    if event is None or not _personal_os.delete_event(event_id):
        return problem or f"ERROR: no calendar event {event_id}"
    return f"OK: deleted: {event['title']}"


def t_personal_briefing(args: dict, ctx: ToolContext) -> str:
    from . import plans  # it lists the routines, which build on more than tools do

    found = [i for i in _personal_os.briefing()["insights"] if i["id"] != "overdue"]
    lines = [f"It is {when.say_now()}.", *(f"{i['title']}: {i['body']}" for i in found)]
    lines.append(plans.overview() or "Nothing is planned and there are no active goals.")
    if new := _inbox.unread_count():
        lines.append(f"New in the inbox: {new} (inbox_list shows them)")
    return "\n".join(lines)


def _join_there(what: str) -> str:
    """A password or a private address that is typed into a chat stays in it, and a model in the
    cloud reads it. So the way that needs neither is named, instead of asking for them."""
    return (
        f"The user connects a {what} in the Cagentic app: Settings > Tools, 'Add a {what}' under "
        f"'Calendar and goals'. Tell them so, and don't ask for a password or an address here."
    )


def t_calendar_connection_create(args: dict, ctx: ToolContext) -> str:
    if not args.get("url"):
        return f"ERROR: the address of the calendar is needed\n[{_join_there('calendar')}]"
    try:
        result = _integrations.connect(
            str(args.get("name") or ""),
            str(args["url"]),
            kind=str(args.get("kind") or ""),
            username=str(args.get("username") or ""),
            password=str(args.get("password") or ""),
            direction=args.get("direction") or None,
            auto_sync=bool(args.get("auto_sync", True)),
            sync_interval=args.get("sync_interval"),
            insecure=ctx.insecure_ssl,
        )
    except ValueError as e:
        return f"ERROR: {str(e).rstrip('.')}. Nothing was connected."
    made = result["connection"]
    now = time.time()
    source = _integrations.source_of(made)
    soon = [
        event
        for event in _personal_os.list_events(start_at=now, end_at=now + 7 * 86400)
        if event.get("source") == source
    ]
    lines = [
        f"OK: connected {made['name']}: {made['detail'].split(',')[0]}, "
        f"{len(soon)} of them in the next 7 days"
    ]
    if made["auto_sync"]:
        lines.append(f"It is read again every {made['sync_interval'] // 60} minutes.")
    if result["writes_to"] or made["direction"] != "pull" and not made["note"]:
        to = f"its calendar '{result['writes_to']}'" if result["writes_to"] else "it"
        lines.append(f"Events the user adds here are added to {to} as well.")
    if made["note"]:
        lines.append(made["note"])
    return "\n".join(lines)


def t_calendar_connection_list(args: dict, ctx: ToolContext) -> str:
    connections = _integrations.list_connections()
    if not connections:
        return f"(no calendars are connected)\n[{_join_there('calendar')}]"
    return "\n".join(
        f"{item['id']}  {item['name']}  ({_calendar_words(item)}: {item['detail']})"
        + (f" {item['note']}" if item["note"] else "")
        for item in connections
    )


def _calendar_words(connection: dict) -> str:
    ways = {"pull": "only read", "push": "only written to", "both": "both ways"}
    return f"{connection['endpoint']}, {ways[connection['direction']]}"


def t_calendar_connection_sync(args: dict, ctx: ToolContext) -> str:
    connection_id, problem = _which("calendar", args)
    if problem:
        return problem
    try:
        result = _integrations.sync_connection(connection_id, insecure=ctx.insecure_ssl)
    except ValueError as e:
        return f"ERROR: {e}"
    name = result["connection"]["name"]
    if not result["ok"]:
        return f"ERROR: {result['error']}"
    counted = {"new": "imported", "changed": "updated", "gone": "removed", "sent there": "pushed"}
    said = [f"{result[key]} {word}" for word, key in counted.items() if result[key]]
    note = result["connection"]["note"]
    return f"OK: {name} is up to date ({', '.join(said) or 'nothing new'})" + (
        f"\n{note}" if note else ""
    )


def t_calendar_connection_delete(args: dict, ctx: ToolContext) -> str:
    connection_id, problem = _which("calendar", args)
    if problem:
        return problem
    # Its events stayed behind by themselves: never brought up to date again, and in every answer.
    remove = args.get("remove_imported_events") is not False
    named = {c["id"]: c["name"] for c in _integrations.list_connections()}
    if not _integrations.delete_connection(connection_id, remove_imported_events=remove):
        return f"ERROR: there is no calendar '{connection_id}'"
    what = "Its events are gone from here" if remove else "Copies of its events stay here"
    return (
        f"OK: disconnected {named.get(connection_id, connection_id)}\n"
        f"{what}. The calendar itself is as it was."
    )


def t_notification_list(args: dict, ctx: ToolContext) -> str:
    notifications = _proactive.list_notifications(
        include_dismissed=bool(args.get("include_dismissed", False))
    )
    if not notifications:
        return "(no proactive notifications)"
    return "\n".join(
        f"{item['id']}  [{'new' if not item.get('read') else 'read'}]  "
        f"{item['title']} — {item['body']}"
        for item in notifications
    )


def t_notification_update(args: dict, ctx: ToolContext) -> str:
    notification_id = str(args.get("id", ""))
    action = str(args.get("action", "read"))
    if action == "read_all":
        return f"OK: marked {_proactive.mark_all_read()} notifications read"
    if not notification_id:
        return "ERROR: notification_update requires 'id'"
    if action == "dismiss":
        return "OK: dismissed" if _proactive.dismiss(notification_id) else "ERROR: not found"
    item = _proactive.mark_read(notification_id, read=bool(args.get("read", True)))
    return "OK: updated" if item else "ERROR: not found"


def t_inbox_capture(args: dict, ctx: ToolContext) -> str:
    title = " ".join(str(args.get("title") or "").split())
    if not title:
        return "ERROR: missing argument 'title': what to put into the inbox"
    kind = str(args.get("kind") or "").strip().lower()
    more: dict[str, Any] = {
        "summary": str(args.get("summary") or ""),
        "priority": args.get("priority") or 0,
        "tags": _as_tag_list(args.get("tags")),
    }
    # Said a second time, it is still one thing.
    again = next((i for i in _inbox.put_aside() if i["title"].casefold() == title.casefold()), None)
    if again:
        _inbox.update_item(again["id"], **{key: value for key, value in more.items() if value})
        return f"OK: {again['id']}  {again['title']}  (it was in the inbox already)"
    kind = {"todo": "task", "to-do": "task", "to_do": "task", "reminder": "task"}.get(kind, kind)
    kind = kind if kind in ("message", "document", "task") else "capture"
    return f"OK: {_inbox_line(_inbox.create_item(title, kind=kind, **more))}"


def t_inbox_list(args: dict, ctx: ToolContext) -> str:
    """What is open, or what the model asks for. What was done stayed on it for good."""
    said, now = str(args.get("status") or "").strip().lower(), time.time()
    every = _inbox.list_items(include_archived=True, limit=500)
    later = [i for i in _inbox.every_item() if float(i.get("snoozed_until") or 0) > now]
    if (
        said in _inbox.ITEM_STATUSES
        or _inbox.STATUSES.get(said, "new") != "new"
        or said == "unread"
    ):
        items = [i for i in every + later if i.get("status") == _inbox.STATUSES[said]]
    elif said in ("all", "any", "every", "everything") or args.get("include_archived"):
        items = every + later
    else:
        items = [i for i in every if i.get("status") in _inbox.OPEN]
    room = max(1, min(500, int(args.get("limit") or 100)))
    lines = [_inbox_line(item) for item in items[:room]] or ["(no items in the inbox)"]
    if len(items) > room:
        lines.append(f"\u2026 {len(items) - room} more")
    left = {
        "done": sum(i.get("status") == "done" for i in every if i not in items),
        "put off": sum(i.get("status") in _inbox.OPEN for i in later if i not in items),
    }
    if hidden := ", ".join(f"{n} {what}" for what, n in left.items() if n):
        lines.append(f"[Not listed: {hidden}. status='all' lists these too.]")
    known = _inbox.about_mail()
    if not _inbox.list_email_connections():
        known.append(_join_there("mailbox"))
    lines += [f"[{line}]" for line in known]
    return "\n".join(lines + _elsewhere(ctx, "inbox_list"))


def _inbox_line(item: dict) -> str:
    """ "x1a2b3c4  Call the bank — about the card  (task, urgent)"."""
    mail, now = item.get("kind") == "email", time.time()
    said = str(item.get("sender") or "")
    said = said or textwrap.shorten(str(item.get("summary") or ""), 100, placeholder="…")
    came = f" ({when.say(float(item['received_at']))})" if mail and item.get("received_at") else ""
    state = str(item.get("status") or "new")
    until = float(item.get("snoozed_until") or 0)
    facts = (
        "" if mail or item.get("kind") == "capture" else str(item.get("kind") or ""),
        ("unread" if mail else "") if state == "new" else "" if state == "read" else state,
        ("", "medium priority", "high priority", "urgent")[
            _inbox.priority_of(item.get("priority"))
        ],
        f"put off until {when.say(until, fixed=True).removeprefix('on ')}" if until > now else "",
    )
    about = f" \u2014 {said}" if said else ""
    extra = ", ".join(fact for fact in facts if fact)
    return f"{item['id']}  {item['title']}{about}{came}" + (f"  ({extra})" if extra else "")


def t_inbox_update(args: dict, ctx: ToolContext) -> str:
    item_id, problem = _which("inbox item", args)
    if problem:
        return problem
    changes = {key: args[key] for key in ("summary", "priority") if key in args}
    if args.get("id") and args.get("title"):  # without an id, the title says which one it is
        changes["title"] = args["title"]
    if "tags" in args:
        changes["tags"] = _as_tag_list(args["tags"])
    said = str(args.get("status") or "").strip().lower()
    if said and not (said in ("snoozed", "snooze") and args.get("snoozed_until")):
        if said not in _inbox.STATUSES:
            return f"ERROR: status is one of new, read, done, archived, and not '{said}'"
        changes["status"] = _inbox.STATUSES[said]
    if "snoozed_until" in args:
        try:
            until = _personal_os.parse_timestamp(args["snoozed_until"], "snoozed_until")
        except ValueError as e:
            return _unclear(e)
        changes["snoozed_until"] = until
    if not changes:
        return "ERROR: nothing to change: give a status, title, summary, priority or snoozed_until"
    item = _inbox.update_item(item_id, **changes)
    if not item:
        return f"ERROR: no inbox item {item_id}"
    quiet = "\n[It is only listed again then. For something that rings, use reminder_add.]"
    return f"OK: {_inbox_line(item)}" + (quiet if changes.get("snoozed_until") else "")


def t_inbox_delete(args: dict, ctx: ToolContext) -> str:
    item_id, problem = _which("inbox item", args)
    title = next((name for i, name, *_ in _inbox_items() if i == item_id), "")
    if not _inbox.delete_item(item_id):
        return problem or f"ERROR: no inbox item {item_id}"
    return f"OK: deleted: {title}"


_MAILBOX = ("username", "password", "host")


def t_email_connection_create(args: dict, ctx: ToolContext) -> str:
    try:
        result = _inbox.connect(
            *(str(args.get(key) or "") for key in _MAILBOX[:2]),
            host=str(args.get("host") or ""),
            name=str(args.get("name") or ""),
            port=args.get("port"),
            folder=str(args.get("folder") or ""),
            auto_sync=bool(args.get("auto_sync", True)),
            sync_interval=args.get("sync_interval"),
            insecure=ctx.insecure_ssl,
        )
    except ValueError as e:
        return f"ERROR: {str(e).rstrip('.')}. Nothing was connected."
    made, shown = result["connection"], result["imported"] + result["updated"]
    was = "read again" if result["again"] else "connected"
    lines = [f"OK: {was} {made['name']}: {made['unread'] or 'nothing'} unread"]
    if shown < made["unread"]:
        lines.append(f"The newest {shown} are in the inbox.")
    if made["auto_sync"]:
        lines.append(f"It is read again every {made['sync_interval'] // 60} minutes.")
    lines.append("Who wrote, when and about what is read, never the text of a mail.")
    return "\n".join(lines)


def t_email_connection_list(args: dict, ctx: ToolContext) -> str:
    connections = _inbox.list_email_connections()
    if not connections:
        return f"(no mailboxes are connected)\n[{_join_there('mailbox')}]"
    return "\n".join(
        f"{item['id']}  {item['name']}  ({item['endpoint']}: {item['detail']})"
        for item in connections
    )


def t_email_connection_sync(args: dict, ctx: ToolContext) -> str:
    connection_id, problem = _which("mailbox", args)
    if problem:
        return problem
    try:
        result = _inbox.sync_email_connection(connection_id, insecure=ctx.insecure_ssl)
    except ValueError as e:
        return f"ERROR: {e}"
    if not result["ok"]:
        return f"ERROR: {result['error']}"
    made = result["connection"]
    return f"OK: {made['name']}: {result['imported'] or 'nothing'} new, {made['unread']} unread"


def t_email_connection_delete(args: dict, ctx: ToolContext) -> str:
    connection_id, problem = _which("mailbox", args)
    if problem:
        return problem
    # Its mails stayed behind by themselves: "new" for ever, with nothing to say they were read.
    remove = args.get("remove_items") is not False
    named = {c["id"]: c["name"] for c in _inbox.list_email_connections()}
    if not _inbox.delete_email_connection(connection_id, remove_items=remove):
        return f"ERROR: there is no mailbox '{connection_id}'"
    what = "Its emails are gone from the inbox here" if remove else "Its emails stay in the inbox"
    return (
        f"OK: disconnected {named.get(connection_id, connection_id)}\n"
        f"{what}. The mailbox itself is as it was."
    )


def _routine_line(routine: dict) -> str:
    off = "" if routine.get("enabled", True) else ", off"
    return f"{routine['name']}  ({_routines.say_times(routine)}{off})"


def _routine_times(args: dict, known: dict | None = None) -> dict:
    """The days and the time a call names, for a new routine or for the *known* one it changes."""
    said = str(args.get("when") or "").strip()
    if not said:
        return {}
    days, clock = _routines.times_of(said, known)
    return {"days": days, "schedule_time": clock}


def _saved_routine(routine: dict, ctx: ToolContext) -> str:
    """What is set now, and what the user has to know about it: how it runs, and what it can't."""
    from .config import get_value

    cfg = getattr(getattr(ctx, "engine", None), "config", None) or {}
    said = f"OK: {routine['id']}  {_routine_line(routine)}"
    if not routine.get("enabled", True):
        return said + "\nIt doesn't run while it is off."
    if get_value(cfg, "proactive.enabled", True) is False:
        return (
            f'{said}\nIt will NOT run: "Reminders, deadlines and routines" is off in Settings > '
            "Notifications. Tell the user."
        )
    said += (
        f"\nThe next time is {when.say(routine['next_run_at'])}, while the Cagentic app is open or in "
        "the tray. The result comes as a notification and is kept in a chat of that name."
    )
    if routine.get("web"):
        return said + " It can use the web, and doesn't see the calendar, notes or chats."
    return (
        said + "\n[It can't use the web. If the task needs that, call routine_update with web=true]"
    )


def t_routine_create(args: dict, ctx: ToolContext) -> str:
    kind = str(args.get("kind") or "").strip().lower()
    prompt = str(args.get("prompt") or "").strip()
    if not prompt and kind not in ("daily_plan", "inbox_digest", "weekly_review"):
        return "ERROR: routine_create requires 'prompt': what to do each time"
    try:
        times = _routine_times(args)
        if not times:
            return "ERROR: routine_create requires 'when', like 'every weekday at 8:00'"
        routine = _routines.create_routine(
            args.get("name") or textwrap.shorten(prompt or kind.replace("_", " "), 48),
            kind=kind if kind in _routines.KINDS else "custom",
            prompt=prompt,
            web=bool(args.get("web")),
            **times,
        )
    except ValueError as e:
        return _unclear(e)
    return _saved_routine(routine, ctx)


def t_routine_list(args: dict, ctx: ToolContext) -> str:
    items = _routines.list_routines(include_disabled=bool(args.get("include_disabled", True)))
    if not items:
        return "(no routines)"
    lines = []
    for item in items:
        parts = [f"{item['id']}  {_routine_line(item)}"]
        if item["next_run_at"]:
            parts.append(f"next {when.say(item['next_run_at'])}")
        if item.get("last_error"):
            parts.append(f"last time it didn't run: {item['last_error']}")
        elif item.get("last_run_at"):
            parts.append(f"last run {when.say(item['last_run_at'])}")
        lines.append("; ".join(parts))
    return "\n".join(lines)


def t_routine_update(args: dict, ctx: ToolContext) -> str:
    routine_id, problem = _which("routine", args)
    if problem:
        return problem
    changes = {key: args[key] for key in ("prompt", "enabled", "web") if args.get(key) is not None}
    if args.get("id") and args.get("name"):  # without an id, the name says which one
        changes["name"] = args["name"]
    try:
        changes |= _routine_times(args, _routines.get_routine(routine_id))
        if not changes:
            return "ERROR: nothing to change: give 'when', 'prompt', 'name', 'web' or 'enabled'"
        routine = _routines.update_routine(routine_id, **changes)
    except ValueError as e:
        return _unclear(e)
    return _saved_routine(routine, ctx) if routine else f"ERROR: no routine {routine_id}"


def t_routine_delete(args: dict, ctx: ToolContext) -> str:
    routine_id, problem = _which("routine", args)
    routine = _routines.get_routine(routine_id)
    if routine is None or not _routines.delete_routine(routine_id):
        return problem or f"ERROR: no routine {routine_id}"
    return f"OK: deleted: {routine['name']}"


# ============================================================================
# MCP — Model Context Protocol bridge
# ============================================================================


def _mcp_manager(ctx: ToolContext):
    """Lazy-init the MCPManager on the engine state."""
    state = getattr(ctx, "state", None)
    if state is None:
        return None
    if getattr(state, "mcp", None) is None:
        from .mcp_client import MCPManager

        engine = getattr(ctx, "engine", None)
        cfg = engine.config if engine is not None else {}
        state.update(mcp=MCPManager(cfg or {}))
    return state.mcp


def _mcp_tool(ask: Callable[..., str]) -> Callable[[dict, ToolContext], str]:
    """A tool that asks one MCP server something: `ask(server, args, ctx)`.

    What can go wrong with a server has been put into words by then, so it isn't an exception."""

    def tool(args: dict, ctx: ToolContext) -> str:
        from .mcp_client import MCPError

        manager = _mcp_manager(ctx)
        if manager is None:
            return "ERROR: MCP manager unavailable"
        name = str(args.get("server") or args.get("name") or "")
        try:
            return ask(manager.get(name), args, ctx)
        except MCPError as exc:
            return f"ERROR: {exc}"

    tool.__name__, tool.__doc__ = ask.__name__, ask.__doc__
    return tool


def _service(args: dict) -> mcp_catalog.Service | None:
    return mcp_catalog.find(str(args.get("service") or args.get("name") or ""))


def t_mcp_connect(args: dict, ctx: ToolContext) -> str:
    """Connect a service by its name. The person signs in on its own page, and the reply waits."""
    from . import connections
    from .mcp_client import MCPError

    state, config = ctx.state, getattr(getattr(ctx, "engine", None), "config", None)
    if state is None or config is None:
        return "ERROR: a service can't be connected from here"
    if (service := _service(args)) is None:
        return _no_such_service(args)
    try:
        if service.id == "github":
            login = connections.connect_github(state, config)
            return f"OK: GitHub is connected as {login}. Your gh_ tools use it from now on."
        attempt = connections.connect(state, config, service)
    except MCPError as exc:
        return f"ERROR: {exc}"
    stop = stop_requested(ctx)
    while not attempt.done.wait(0.2):
        if stop():
            attempt.cancel()
    if attempt.error:
        return f"ERROR: {service.name} isn't connected. {attempt.error}"
    manager = connections.manager_of(state, config)
    name = manager.called(service)
    if problem := manager.servers[name].problem:
        return f"ERROR: you are signed in to {service.name}, but it doesn't work yet. {problem}"
    tools = [str(tool.get("name")) for tool in manager.tools_known(name)]
    return (
        f"OK: {service.name} is connected, with {len(tools)} tools, which you have from now on. "
        f"Go on with what the user wanted.\n{_truncate(', '.join(tools))}"
    )


def _no_such_service(args: dict) -> str:
    if _service(args) is not None:
        return ""
    asked = str(args.get("service") or args.get("name") or "").strip()
    known = ", ".join(one.name for one in mcp_catalog.SERVICES)
    return (
        f"ERROR: {asked or 'that'} can't be connected by its name. These can: {known}. For another "
        "one, the user can paste the address of its MCP server into Settings > Connections in the "
        "app, if it has one."
    )


def t_mcp_list_servers(args: dict, ctx: ToolContext) -> str:
    manager = _mcp_manager(ctx)
    if manager is None:
        return "ERROR: MCP manager unavailable"
    if not (servers := manager.overview()):
        return (
            "(no service is connected yet. mcp_connect does it, or the user in Settings > "
            f"Connections, or in {config_path()} under mcpServers)"
        )
    return "\n".join(f"- {one['name']}: {one['said']}" for one in servers)


@_mcp_tool
def t_mcp_list_tools(server: Any, args: dict, ctx: ToolContext) -> str:
    from .mcp_text import describe_tools

    # Anew: a server at an address has no way to say that its tools have changed.
    tools = server.list_tools(force=True, stopping=stop_requested(ctx))
    if not tools:
        return f"(no tools: {server.name} has none)"
    return describe_tools(server.name, tools, str(args.get("query") or ""))


@_mcp_tool
def t_mcp_call(server: Any, args: dict, ctx: ToolContext) -> str:
    from .mcp_client import Refused
    from .mcp_text import as_it_takes, call_form, next_step, read_result

    if problem := _mcp_problem(server, args, ctx):
        return f"ERROR: {problem}"
    name = str(args["tool"])
    tool = next((one for one in server.tools or [] if one.get("name") == name), {"name": name})
    if not ctx.confirm("MCP call", f"{server.name}/{name}"):
        return "ERROR: user denied"
    given = as_it_takes(tool, args.get("arguments") or {}, _as_type)
    try:
        said, pictures = read_result(server.call_tool(name, given, stopping=stop_requested(ctx)))
    except Refused as exc:
        said, pictures = f"ERROR: {exc}", []
    ctx.pending_images += pictures
    if said.startswith("ERROR"):
        # Most often an argument is wrong, and now it knows which ones there are.
        return f"{_truncate(said)}\nIt takes: {call_form(tool)}"
    return _truncate(said) + next_step(server.name, server.tools or [], tool, given, said)


def _mcp_problem(server: Any, args: dict, ctx: ToolContext) -> str:
    """Why this server can't be asked this, by its own list of tools, or ""."""
    from .mcp_text import stand_in, wrong_call

    if not (name := str(args.get("tool") or "")):
        return "missing argument 'tool': which tool? mcp_list_tools names them"
    problem = ""
    for anew in (False, True):  # the list we have may be old
        tools = server.list_tools(force=anew, stopping=stop_requested(ctx))
        problem = wrong_call(server.name, tools, name, args.get("arguments") or {})
        if not problem:
            break
    given = args.get("arguments")
    for key, value in given.items() if not problem and isinstance(given, dict) else ():
        if made_up := stand_in(value, key):
            tool: dict = next((one for one in tools if one.get("name") == name), {})
            needs = (tool.get("inputSchema") or {}).get("required") or ()
            problem = f"'{made_up}' is only a stand-in, there is nothing of that name. " + (
                "Look up the real one first" if key in needs else f"Call it again without '{key}'"
            )
            break
    return problem


def _nothing_to_say_yes_to(name: str, args: dict, ctx: ToolContext) -> str:
    """What is wrong with a call about a reminder, an event, a goal, a routine or a note, as far as
    it is wrong whatever the person answers: "Delete a reminder: r12345678" was asked about one that
    isn't there, and "when: after lunch" allowed, for the answer that it isn't understood."""
    kind = _kind_of(name)
    if name == "note_delete":
        named = str(args.get("name") or "")
        return "" if _notes.get(named) else f"ERROR: no note named '{named}'{_the_notes()}"
    if kind not in _KINDS or not name.endswith(("_add", "_create", "_update", "_delete", "_done")):
        return ""
    found = ""
    if not name.endswith(("_add", "_create")):
        items = _task_items(_tasks(ctx)) if kind == "task" else None
        found, problem = _which(kind, args, items)
        if problem:
            return problem
    said = str(args.get("when") or "").strip()
    try:
        if name == "reminder_add":
            _, said = _reminders.apart(str(args.get("text") or ""), said)
            if said:
                _reminders.time_of(said)
        elif name == "reminder_update" and said and said.lower() not in ("never", *_NOTHING):
            if known := _reminders.get(found):
                _reminders.moved(known, said)
        elif kind == "routine":
            _routine_times(args, _routines.get_routine(found))
        elif kind == "goal" and args.get("target"):
            _personal_os.target_day(args["target"])
        elif (
            kind == "event" and name.endswith(("_add", "_update")) and (times := _event_times(args))
        ):
            event = _personal_os.get_event(found)
            if event:
                _personal_os.moved_span(event, times)
            elif not _only_once(args) and "start_at" in times:
                _personal_os.event_span(**times)
    except ValueError as e:
        return _unclear(e)
    return ""


def call_problem(name: str, args: dict, ctx: ToolContext) -> str:
    """What a call would come back with whatever the person answers, or "".

    Asked before they are: nobody should have to think about a change that can't be made, or a
    connected tool that doesn't exist.
    """
    name = TOOL_ALIASES.get(name.lower(), name)
    if name in ("calendar_event_update", "calendar_event_delete"):
        if problem := _event_to_change(args)[1]:
            return problem
    if problem := _nothing_to_say_yes_to(name, args, ctx):
        return problem
    if name == "email_connection_create":
        address, password, host = (str(args.get(key) or "") for key in _MAILBOX)
        if not (problem := _inbox.not_possible(address, password, host)):
            return ""
        # Outlook.com can't be connected there either.
        could = not _inbox.not_possible(address or "a@example.com", "x", host)
        return f"ERROR: {problem}" + (f"\n[{_join_there('mailbox')}]" if could else "")
    if name == "calendar_connection_create" and not args.get("url"):
        return t_calendar_connection_create(args, ctx)
    if name in ("gh_create_issue", "github_api"):
        from . import github

        return github.problem(name, args, ctx)
    if name == "config_set":
        return _setting_problem(args)
    if name == "mcp_connect":
        return _no_such_service(args)
    if name == "git_commit":
        from .git_tools import commit_problem

        return commit_problem(args, ctx)
    if name != "mcp_call":
        return change_problem(name, args, ctx)

    @_mcp_tool
    def ask(server: Any, args: dict, ctx: ToolContext) -> str:
        problem = _mcp_problem(server, args, ctx)
        return f"ERROR: {problem}" if problem else ""

    return ask(args, ctx)


@_mcp_tool
def t_mcp_list_prompts(server: Any, args: dict, ctx: ToolContext) -> str:
    """Prompt templates the server authored — its own idea of how to ask it."""
    prompts = server.list_prompts(stopping=stop_requested(ctx))
    if not prompts:
        return f"(no prompts: {server.name} has none)"
    lines = []
    for prompt in prompts:
        takes = [one for one in prompt.get("arguments") or [] if isinstance(one, dict)]
        form = ", ".join(f"{a.get('name')}{'' if a.get('required') else '?'}" for a in takes)
        about = " ".join(str(prompt.get("description") or "").split())[:200]
        lines.append(f"- {prompt.get('name')}({form})" + (f": {about}" if about else ""))
    return _truncate("\n".join(lines))


@_mcp_tool
def t_mcp_get_prompt(server: Any, args: dict, ctx: ToolContext) -> str:
    """Render one prompt template and hand back its messages as text."""
    from .mcp_text import read_result

    if not (name := args.get("name")):
        return "ERROR: missing argument 'name': which prompt? mcp_list_prompts names them"
    given = args.get("arguments")
    # The protocol has only texts here.
    given = {k: str(v) for k, v in given.items()} if isinstance(given, dict) else {}
    result = server.get_prompt(str(name), given, stopping=stop_requested(ctx))
    parts = []
    for message in result.get("messages") or []:
        if isinstance(message, dict):
            content = message.get("content")
            content = content if isinstance(content, list) else [content]
            said, pictures = read_result({"content": content})
            ctx.pending_images += pictures
            parts.append(f"{message.get('role', '?')}: {said}")
    return _truncate("\n".join(parts) or "(empty prompt)")


@_mcp_tool
def t_mcp_list_resources(server: Any, args: dict, ctx: ToolContext) -> str:
    resources = server.list_resources(stopping=stop_requested(ctx))
    if not resources:
        return f"(no resources: {server.name} has none)"
    lines = []
    for one in resources:
        name, kind = one.get("title") or one.get("name") or "", one.get("mimeType") or ""
        lines.append(f"- {one.get('uri') or one.get('uriTemplate')}  {name}  {kind}".rstrip())
    return _truncate("\n".join(lines))


@_mcp_tool
def t_mcp_read_resource(server: Any, args: dict, ctx: ToolContext) -> str:
    from .mcp_text import read_contents

    if not (uri := args.get("uri")):
        return "ERROR: missing argument 'uri': which resource? mcp_list_resources names them"
    result = server.read_resource(str(uri), stopping=stop_requested(ctx))
    said, pictures = read_contents(result.get("contents"))
    ctx.pending_images += pictures
    return _truncate(said or "(empty resource)")


@_mcp_tool
def t_mcp_restart(server: Any, args: dict, ctx: ToolContext) -> str:
    """Stop and re-spawn one configured MCP server. Handy after editing its
    environment or upgrading the server binary."""
    if not ctx.confirm("restart MCP server", server.name):
        return "ERROR: user denied"
    server.stop()
    server.start(stop_requested(ctx))
    return f"OK: restarted {server.name}"


# ============================================================================
# Browser — control Chrome through the companion extension
# ============================================================================


def _browser(ctx: ToolContext):
    """The connection to Chrome, started if there is none yet. None where there is no state."""
    from .browser import bridge_of

    state = getattr(ctx, "state", None)
    return None if state is None else bridge_of(state, getattr(ctx.engine, "config", None))


def _browser_ready(ctx: ToolContext) -> bool:
    """Whether the model has the browser tools and a browser is there for them."""
    bridge = getattr(ctx.state, "browser", None)
    groups = getattr(ctx.state, "tool_groups", None)
    return "browser" in active_groups(groups) and bridge is not None and bridge.at_hand()


def _browser_help(bridge) -> str:
    """What the model tells somebody whose browser isn't connected."""
    from .browser import OLD_KEY, OUTDATED

    if bridge.outdated():
        said = OUTDATED
    elif bridge.auth_failing():
        said = OLD_KEY
    else:
        said = "Chrome isn't connected to Cagentic, so the browser tools can't do anything yet."
    return (
        f"{said} The steps are in the app under Settings > Tools > Browser, and in the terminal "
        "with /browser. Tell the user, and don't try again before they have done it."
    )


def _browser_tool(tool: Callable[[dict, ToolContext], str]) -> Callable[[dict, ToolContext], str]:
    @functools.wraps(tool)
    def answered(args: dict, ctx: ToolContext) -> str:
        try:
            return tool(args, ctx)
        except (ToolError, _web.WebError) as exc:
            return f"ERROR: {exc}"

    return answered


def _in_browser(ctx: ToolContext, action: str, timeout: float = 30.0, **params: Any) -> dict:
    """Have the browser do something and return what came of it."""
    from .browser import NOT_CONNECTED, OUTDATED

    bridge = _browser(ctx)
    if bridge is None:
        raise ToolError("the browser can't be used here")
    # One reply stays in the tab it works in. "The active tab" is another one as soon as the
    # person looks at something else meanwhile, and the next click landed there.
    reply = (id(ctx.engine), getattr(ctx.state, "turn_index", 0))
    if bridge.last_tab[0] == reply:
        params["last_tab"] = bridge.last_tab[1]
    answer = bridge.send(action, params, timeout=timeout)
    if not answer["ok"]:
        problem = answer["error"]
        raise ToolError(_browser_help(bridge) if problem in (NOT_CONNECTED, OUTDATED) else problem)
    result = answer["result"]
    if not isinstance(result, dict):
        return {"result": result}
    if "tab" in result:
        bridge.last_tab = (reply, result["tab"])
        bridge.last_state = id(ctx.state)
    return result


def _page_now(result: dict) -> str:
    """Where the browser is after a click or a step to another page."""
    if not result.get("url"):
        return "The tab has closed."  # it was the button that does that
    title = _web._one_line(str(result.get("title") or "")) or "a page without a title"
    where = f'"{title}", {result["url"]}'
    if result.get("new_tab"):
        return f"It opened a new tab, {result.get('tab')}: {where}"
    return f"The page is now {where}"


@_browser_tool
def t_browser_status(args: dict, ctx: ToolContext) -> str:
    bridge = _browser(ctx)
    if bridge is None:
        return "ERROR: the browser can't be used here"
    if bridge.error:
        return f"ERROR: {bridge.error}"
    if not bridge.connect() or bridge.outdated():
        return _browser_help(bridge)
    return "OK: Chrome is connected."


@_browser_tool
def t_browser_tabs(args: dict, ctx: ToolContext) -> str:
    tabs = _in_browser(ctx, "tabs")["result"] or []
    if not tabs:
        return "(no tabs are open)"
    lines = ["Open tabs, by their tab_id. * is the one the user is looking at."]
    for tab in tabs[:60]:
        title = _web._one_line(str(tab.get("title") or ""), 70)
        url = _web._one_line(str(tab.get("url") or ""), 120)
        lines.append(f"{'*' if tab.get('active') else ' '} {tab.get('id')}  {title}  {url}")
    if len(tabs) > 60:
        lines.append(f"… and {len(tabs) - 60} more")
    return "\n".join(lines)


@_browser_tool
def t_browser_read(args: dict, ctx: ToolContext) -> str:
    page = _in_browser(ctx, "read", tab_id=args.get("tab_id"))
    if "pdf" in str(page.get("kind")):
        raise ToolError(
            f"this tab shows a PDF, which web_fetch can read: {page.get('url')}. If the site wants "
            "a sign-in, browser_download gets it, and read_file reads it then."
        )
    return _web.in_the_browser(
        page,
        view=str(args.get("view") or "article").strip().lower(),
        part=_whole(args.get("part"), 1),
        room=_page_room(ctx),
    )


@_browser_tool
def t_browser_open(args: dict, ctx: ToolContext) -> str:
    url = _web.address(args["url"])
    if not ctx.confirm("open a browser tab", url):
        return "ERROR: user denied"
    page = _in_browser(ctx, "open", url=url, active=args.get("active", True))
    title = _web._one_line(str(page.get("title") or "")) or "a page without a title"
    return f'OK: opened "{title}" in tab {page.get("tab")}\n{page.get("url") or url}'


@_browser_tool
def t_browser_navigate(args: dict, ctx: ToolContext) -> str:
    url = _web.address(args["url"])
    if not ctx.confirm("navigate the browser", url):
        return "ERROR: user denied"
    page = _in_browser(ctx, "navigate", url=url, tab_id=args.get("tab_id"))
    return f"OK. {_page_now(page)}"


@_browser_tool
def t_browser_click(args: dict, ctx: ToolContext) -> str:
    selector, text = args.get("selector"), args.get("text")
    if not selector and not text:
        raise ToolError('browser_click needs what to click: text="Next", or a CSS selector')
    if not ctx.confirm("click in the browser", str(selector or text)):
        return "ERROR: user denied"
    done = _in_browser(ctx, "click", selector=selector, text=text, tab_id=args.get("tab_id"))
    same = done.get("same") or 1
    others = f" ({same} here are called that, this was the first)" if same > 1 else ""
    return f"OK: clicked {done.get('clicked')}{others}. {_page_now(done)}"


@_browser_tool
def t_browser_fill(args: dict, ctx: ToolContext) -> str:
    selector, value = args.get("selector"), args.get("value")
    if not selector or value is None:
        raise ToolError("browser_fill needs 'selector', the field, and 'value', what goes in it")
    if not ctx.confirm("fill a browser field", f"{selector} = {str(value)[:60]}"):
        return "ERROR: user denied"
    submit = bool(args.get("submit"))
    done = _in_browser(
        ctx, "fill", selector=selector, value=value, submit=submit, tab_id=args.get("tab_id")
    )
    filled = f"OK: filled {done.get('filled')}"
    return f"{filled} and pressed Enter. {_page_now(done)}" if submit else filled


@_browser_tool
def t_browser_eval(args: dict, ctx: ToolContext) -> str:
    code = args["code"]
    # Show the full script in the approval detail so a dangerous tail isn't
    # hidden behind a truncation; flag very long scripts explicitly.
    if len(code) > 2000:
        detail = f"[long script — {len(code)} chars]\n{code}"
    else:
        detail = code
    if not ctx.confirm("run JavaScript in the browser", detail):
        return "ERROR: user denied"
    done = _in_browser(ctx, "eval", code=code, tab_id=args.get("tab_id"))
    return _truncate(f"OK: {done.get('value', '')}")


@_browser_tool
def t_browser_close(args: dict, ctx: ToolContext) -> str:
    tab_id = args.get("tab_id")
    if tab_id is None:
        raise ToolError("browser_close needs 'tab_id'. browser_tabs lists them")
    if not ctx.confirm("close a browser tab", f"tab {tab_id}"):
        return "ERROR: user denied"
    done = _in_browser(ctx, "close", tab_id=tab_id)
    return f'OK: closed "{_web._one_line(str(done.get("title") or f"tab {tab_id}"))}"'


@_browser_tool
def t_browser_scroll(args: dict, ctx: ToolContext) -> str:
    to, y, selector = args.get("to"), args.get("y"), args.get("selector")
    if not ctx.confirm("scroll the page", str(selector or y or to or "bottom")):
        return "ERROR: user denied"
    done = _in_browser(ctx, "scroll", to=to, y=y, selector=selector, tab_id=args.get("tab_id"))
    return f"OK: scrolled {done.get('scrolled')}"


@_browser_tool
def t_browser_screenshot(args: dict, ctx: ToolContext) -> str:
    sees = getattr(ctx.engine, "sees_pictures", None)
    if sees is not None and sees() is False:
        # It was told that a picture is attached, and described one it had never seen.
        raise ToolError(
            "this model can't see pictures. browser_read gives the text of the page, and "
            "browser_links what there is to click and to fill in."
        )
    shot = _in_browser(ctx, "screenshot", tab_id=args.get("tab_id"))
    picture = shot.get("data")
    if not picture:
        raise ToolError("the browser took no picture")
    # Hand the raw base64 to the engine so it can attach the image to the
    # tool result message — vision-capable Ollama models will see it.
    ctx.pending_images.append(picture)
    saved = ""
    try:
        folder = config_dir() / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"shot-{time.strftime('%Y%m%d-%H%M%S')}.png"
        path.write_bytes(base64.b64decode(picture))
        saved = f" It is saved as {path}."
    except (OSError, ValueError):
        logger.warning("browser_screenshot: failed saving screenshot to disk", exc_info=True)
    return (
        f"OK: this is what the tab shows, {shot.get('width')} × {shot.get('height')} pixels "
        f"(image attached). browser_click_at takes places on it, from the top left.{saved}"
    )


@_browser_tool
def t_browser_links(args: dict, ctx: ToolContext) -> str:
    contains = str(args.get("contains") or "").strip()
    found = _in_browser(ctx, "links", contains=contains, tab_id=args.get("tab_id"))
    things = found.get("links") or []
    if not things:
        about = f' that say "{contains}"' if contains else ""
        return f"(there are no links, buttons or fields{about} on this page)"
    links, buttons, fields = (
        [thing for thing in things if thing.get("kind") == kind]
        for kind in ("link", "button", "field")
    )
    lines = []
    if fields:
        lines.append("Fields: " + " · ".join(f'"{f["text"]}"' for f in fields[:60]))
    if buttons:
        lines.append("Buttons: " + " · ".join(b["text"] for b in buttons[:100]))
    if links:
        lines.append("Links:")
        lines += [f"  {link['text'] or '(picture)'}  →  {link['href']}" for link in links[:120]]
    left = (found.get("more") or 0) + max(0, len(links) - 120) + max(0, len(buttons) - 100)
    if left:
        lines.append(f"[{left} more are not listed. 'contains' narrows it down.]")
    return _truncate("\n".join(lines))


# What a server calls a file it gave no name with an ending.
_ENDINGS = {
    "pdf": ".pdf",
    "wordprocessingml": ".docx",
    "msword": ".doc",
    "spreadsheetml": ".xlsx",
    "ms-excel": ".xls",
    "presentationml": ".pptx",
    "ms-powerpoint": ".ppt",
    "csv": ".csv",
    "json": ".json",
    "html": ".html",
    "xml": ".xml",
    "zip": ".zip",
    "png": ".png",
    "jpeg": ".jpg",
    "gif": ".gif",
    "webp": ".webp",
    "text/plain": ".txt",
}


def _file_name(found: dict) -> str:
    """What to call a downloaded file: as the site calls it, or else its address does."""
    said = str(found.get("disposition") or "")
    if match := re.search(r"filename\*\s*=\s*[\w-]*'[^']*'([^;]+)", said, re.IGNORECASE):
        name = unquote(match.group(1).strip())
    elif match := re.search(r'filename\s*=\s*(?:"([^"]+)"|([^;]+))', said, re.IGNORECASE):
        name = match.group(1) or match.group(2)
    else:
        name = unquote(urlsplit(str(found.get("url") or "")).path).rstrip("/")
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]+', "_", name).strip(" .")[-120:]
    if not re.search(r"\.\w{1,8}$", name):
        kind = str(found.get("contentType") or "").lower()
        name = (name or "download") + next((e for k, e in _ENDINGS.items() if k in kind), "")
    # Windows keeps these names for devices, whatever comes after the dot.
    if re.match(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\.|$)", name):
        name = "_" + name
    return name


@_browser_tool
def t_browser_download(args: dict, ctx: ToolContext) -> str:
    url = _web.address(args["url"])
    if not ctx.confirm("download via browser", url[:80]):
        return "ERROR: user denied"
    # Signed in as the person is, which is the point of going through their browser. Left out, a
    # file behind a sign-in came as the sign-in page, saved under the name of the file.
    found = _in_browser(ctx, "download", timeout=120, url=url, credentials=True)
    raw = base64.b64decode(found.get("data") or "")
    if not raw:
        raise ToolError("the file is empty")
    name = _file_name(found)
    kind = str(found.get("contentType") or "").lower()
    if "html" in kind and _wanted_a_file(url, found):
        title = _web._one_line(web_text.parse(web_text.decode(raw, kind)).title)
        raise ToolError(
            f'the site answered with a web page, "{title or found.get("url")}", and not with a '
            "file. The user may have to sign in there first: browser_open shows them the page."
        )
    if args.get("path"):
        try:
            path = _resolve_contained(str(args["path"]), ctx.root)
        except PathEscapeError as exc:
            raise ToolError(str(exc)) from None
        if path.is_dir() or not path.suffix:  # "downloads", rather than a file without an ending
            path = path / name
    else:
        # In the workspace, where read_file can open it. It used to go into the settings folder,
        # and the next step, reading it, was refused every time.
        path = ctx.root / "downloads" / name
        number = 2
        while path.exists():
            path = path.with_name(f"{Path(name).stem} ({number}){Path(name).suffix}")
            number += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    try:
        shown = path.resolve().relative_to(ctx.root.resolve()).as_posix()
    except ValueError:
        shown = str(path)
    return f"OK: saved as {shown} ({fmt_bytes(len(raw))}). read_file can read it."


def _wanted_a_file(url: str, found: dict) -> bool:
    """Whether a web page is not what this address promised."""
    asked = urlsplit(url)
    ending = PurePosixPath(asked.path).suffix.lower()
    if ending and ending not in (".html", ".htm", ".php", ".asp", ".aspx", ".jsp"):
        return True
    return bool(
        re.search(r"export|download", f"{asked.path}?{asked.query}", re.IGNORECASE)
        or re.search(r"log-?in|sign-?in|accounts?\.|auth", str(found.get("url")), re.IGNORECASE)
    )


@_browser_tool
def t_browser_click_at(args: dict, ctx: ToolContext) -> str:
    try:
        x, y = round(float(args["x"])), round(float(args["y"]))
    except (KeyError, TypeError, ValueError):
        raise ToolError(
            "browser_click_at needs 'x' and 'y'. browser_screenshot shows where things are"
        ) from None
    if not ctx.confirm("click at coordinates", f"({x}, {y})"):
        return "ERROR: user denied"
    done = _in_browser(ctx, "click_at", x=x, y=y, tab_id=args.get("tab_id"))
    return f"OK: clicked {done.get('clicked')} at ({x}, {y}). {_page_now(done)}"


# ============================================================================
# Web — fetch + search
# ============================================================================


def t_web_fetch(args: dict, ctx: ToolContext) -> str:
    return _web.fetch(
        args["url"],
        view=str(args.get("view") or "article").strip().lower(),
        part=_whole(args.get("part"), 1),
        room=_page_room(ctx),
        verify=not ctx.insecure_ssl,
        browser=_browser_ready(ctx),
    )


def _whole(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _page_room(ctx: ToolContext) -> int:
    """How many characters of a page go into one answer: a quarter of what the model can read at
    once, so that the question and the next step still fit. More was cut out of the middle later."""
    window_of = getattr(ctx.engine, "context_window", None)
    window = int(window_of(ask=False)) if window_of else MAX_OUTPUT_CHARS
    return max(3000, min(window, MAX_OUTPUT_CHARS - 1000))


def t_web_search(args: dict, ctx: ToolContext) -> str:
    from .search_services import chosen

    return _web.search(
        str(args["query"]),
        _whole(args.get("limit"), 10),
        verify=not ctx.insecure_ssl,
        service=chosen(getattr(ctx.engine, "config", None)),
    )


def t_deep_research(args: dict, ctx: ToolContext) -> str:
    """Read up on a question; `research` has the how. What comes back is for writing a report."""
    from . import research

    if ctx.engine is None:
        raise ToolError("there is no model here to do research with")
    question = " ".join(str(args["question"]).split())
    if not question:
        raise ToolError("question must not be empty")
    try:
        return research.run(
            question,
            cast(Any, ctx.engine),
            ctx.progress or (lambda _: None),
            not ctx.insecure_ssl,
        )
    except _web.WebError as exc:
        raise ToolError(str(exc)) from exc


# ============================================================================
# Shell — run_bash (with confirmation) and async variant
# ============================================================================

_ERR_LOC_PATTERNS = [
    re.compile(r'File "([^"]+)", line (\d+)'),
    re.compile(r"-->\s+([^\s:]+):(\d+):\d+"),
    re.compile(r"\(([^()\s]+):(\d+):\d+\)"),
    re.compile(r"([\w./\\+-]+\.\w+):(\d+):\d+"),
    re.compile(r"([\w./\\+-]+\.\w+):(\d+)\b"),
]
_ERR_MSG_RX = re.compile(r"^\s*([A-Z]\w*(?:Error|Exception|Warning|Fault)): ?(.*)$", re.M)


def _analyze_failure(stdout: str, stderr: str) -> str:
    blob = (stderr or "") + "\n" + (stdout or "")
    hints: list[str] = []
    msgs = _ERR_MSG_RX.findall(blob)
    if msgs:
        kind, detail = msgs[-1]
        hints.append(f"{kind}: {detail.strip()[:200]}")
    loc = None
    for pat in _ERR_LOC_PATTERNS:
        found = pat.findall(blob)
        if found:
            loc = found[-1]
            break
    if loc:
        hints.append(f"likely at {loc[0]}:{loc[1]}")
    return ("  ↳ " + "  ·  ".join(hints)) if hints else ""


def _is_wsl_launcher(path: str) -> bool:
    """True if `path` is one of Windows' WSL stubs rather than a real shell.

    Windows ships launchers named `bash` that hand the command to WSL: the
    App Execution Alias under WindowsApps, and the legacy System32 stub. Both
    sit early on PATH, so shutil.which("bash") finds them *ahead* of Git Bash.
    On a machine with no WSL distribution installed every command then dies
    with "Windows Subsystem for Linux has no installed distributions" — which
    arrives as UTF-16 mojibake — even though Git Bash is sitting right there.
    Neither stub is ever a usable POSIX shell, so never pick one.
    """
    low = path.replace("/", "\\").lower()
    if "\\windowsapps\\" in low or "\\system32\\" in low:
        return True
    try:
        # App Execution Aliases are zero-byte reparse points.
        return os.path.getsize(path) == 0
    except OSError:
        return False


def _git_bash_roots() -> list[Path]:
    """Directories that might contain a Git-for-Windows install."""
    roots: list[Path] = []
    git = shutil.which("git")
    if git:
        # git.exe lives in <install>\cmd or <install>\bin — the shell is a
        # sibling of that directory.
        roots.append(Path(git).resolve().parent.parent)
    for var in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        base = os.environ.get(var)
        if base:
            roots.append(Path(base) / "Git")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "Programs" / "Git")
    return roots


@lru_cache(maxsize=1)
def windows_posix_shell() -> str | None:
    """Absolute path to a real POSIX shell on Windows, or None if there is
    none. Cached — this stats the disk and runs before every shell command."""
    for name in ("bash", "sh"):
        found = shutil.which(name)
        # Not one in the folder we stand in, where Windows looks first: at the terminal that is
        # the project, and it would get to run every command.
        if found and os.path.isabs(found) and not _is_wsl_launcher(found):
            return found
    # Git for Windows ships bash but frequently isn't on PATH under that name
    # (only <install>\cmd is added, which holds git.exe but not bash.exe).
    for root in _git_bash_roots():
        for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
            candidate = root / rel
            try:
                if candidate.is_file() and not _is_wsl_launcher(str(candidate)):
                    return str(candidate)
            except OSError:
                continue
    return None


# Git Bash takes the command line that starts it apart by rules of its own, in which "\\" is one
# backslash: `sed 's/\\/\//g'` reached it broken. What it finds in a variable it takes as it is.
_BASH_COMMAND = "CAGENTIC_COMMAND"
_RUN_IT = f'eval "unset {_BASH_COMMAND}; ${_BASH_COMMAND}"'


def _shell_run_invocation(cmd: str) -> "tuple[str | list[str], bool, dict[str, str]]":
    """Return (args, shell, variables) for subprocess to execute `cmd` under a shell.

    On POSIX, shell=True uses /bin/sh. On Windows, shell=True uses cmd.exe,
    which rejects the Unix shell syntax the model often emits (&&, $VAR,
    pipes, redirects) — so a command like `grep foo file | head` fails. When
    a real POSIX shell (bash from Git Bash, or sh) can be found, route through
    it so those commands work; otherwise fall back to cmd.exe (basic commands
    still run, Unix syntax won't).

    "Real" is load-bearing: see _is_wsl_launcher. Picking Windows' WSL stub
    sends every command into a subsystem that may have no distribution
    installed, which fails 100% of shell calls on an otherwise fine machine.
    """
    if os.name == "nt":
        posix_shell = windows_posix_shell()
        if posix_shell:
            variables = {_BASH_COMMAND: cmd}
            if _SLASH_OPTIONS.search(cmd) and not re.search(r"\s//[A-Za-z?]", cmd):
                variables |= {"MSYS_NO_PATHCONV": "1", "MSYS2_ARG_CONV_EXCL": "*"}
            return [posix_shell, "-c", _RUN_IT], False, variables
        return _cmd_line(cmd), False, {}
    return cmd, True, {}


# Programs of Windows whose options begin with a slash. Git Bash takes those for paths:
# `taskkill /F /PID 12` arrived as "taskkill F:/ C:/Program Files/Git/PID 12", and failed. What says
# "//F" has thought of that.
_SLASH_OPTIONS = re.compile(
    r"(?:^|[;&|(\n])\s*(?:attrib|chkdsk|cmd|dism|driverquery|explorer|findstr|getmac|gpresult|gpupdate"
    r"|icacls|ipconfig|msiexec|net|netsh|powercfg|reg|regedit|robocopy|sc|schtasks|sfc|shutdown"
    r"|systeminfo|takeown|taskkill|tasklist|tree|where|wmic|xcopy)(?:\.exe|\.com)?"
    r"\s(?:[^;&|\n]*\s)?/[A-Za-z?]",
    re.IGNORECASE,
)
# Two that don't end with 0 when all went well. The model read "FAIL", said it couldn't, or did it
# again: Explorer opens the window and ends with 1, whatever happens, and Robocopy counts what it did.
_EXPLORER = re.compile(r"(?:^|[;&|\n])\s*explorer(?:\.exe)?(?:\s[^;&|\n]*)?$", re.IGNORECASE)
_ROBOCOPY = re.compile(r"(?:^|[;&|\n])\s*robocopy(?:\.exe)?\s(?:[^;&|\n]|>&)*$", re.IGNORECASE)

# What models write for Windows, and what there is instead. wmic is gone since Windows 11 24H2.
_START = "On Windows it is `start`, for example `start report.html`."
_WINGET = (
    "Windows has winget for programs, for example `winget install -e --id VideoLAN.VLC "
    "--accept-package-agreements --accept-source-agreements`."
)
_INSTEAD = {
    "wmic": "Windows 11 has no wmic any more. PowerShell answers the same questions, for example "
    "`Get-CimInstance Win32_Battery`.",
    "zip": "Windows has no `zip`. PowerShell does it: "
    "`Compress-Archive -Path folder -DestinationPath folder.zip`.",
    "sudo": "Windows has no `sudo`. What needs an administrator, the user has to run in a terminal "
    'that they opened with "Run as administrator".',
    **dict.fromkeys(("open", "xdg-open"), _START),
    **dict.fromkeys(("apt", "apt-get", "brew"), _WINGET),
}


def python_here() -> str:
    """The command that starts Python on this computer, "" when there is none.

    Its installer leaves `python` off the PATH unless asked, and Windows has links of that name to
    its own Store. So the `python script.py` that every model writes failed on a PC with Python.
    """
    from . import processes

    if sys.platform == "darwin" and processes.program("python3") in (None, "/usr/bin/python3"):
        # Apple's own opens a window that offers the developer tools, as long as they aren't there.
        its = ("/Library/Developer/CommandLineTools", "/Applications/Xcode.app")
        return "python3" if any(map(os.path.isdir, its)) else ""
    if os.name != "nt":
        return "python3"
    found = processes.program("python")
    folder = Path(found).parent if found else None
    # The Store's own Python has its links there too, and beside them a folder with its name.
    if folder and (folder.name != "WindowsApps" or any(folder.glob("PythonSoftwareFoundation*"))):
        return "python"
    return "py" if processes.program("py") else ""


def _where_python_is() -> str:
    here = python_here()
    if here:
        return f"Python is `{here}` here: `{here} script.py`, `{here} -m pip install name`."
    return (
        "Python isn't installed on this PC. Do it with PowerShell, or ask the user to install "
        "Python from python.org."
    )


def end_on_windows(cmd: str, code: int, printed: str) -> tuple[int, list[str]]:
    """The exit code to believe, and what a person who knows Windows would say about it."""
    cmd = cmd.strip()
    if os.name != "nt" or code == 0:
        return code, []
    if code == 1 and not printed.strip() and _EXPLORER.search(cmd):
        return 0, ["NOTE: explorer ended with 1, as it always does. The window should be open."]
    if 0 < code < 8 and _ROBOCOPY.search(cmd):
        return 0, [f"NOTE: robocopy ended with {code}. Up to 7 it worked; from 8 on it didn't."]
    if "about_Execution_Policies" in printed or "PSSecurityException" in printed:
        return code, [
            "NOTE: this PC is set to run no script files. This one can be allowed by itself: "
            "`powershell -ExecutionPolicy Bypass -File script.ps1`."
        ]
    python = dict.fromkeys(("python", "python3", "pip", "pip3"), "")
    for name, instead in {**_INSTEAD, **python}.items():
        # The system's own sentence about it is in the language of the PC.
        missing = f"{name}: command not found" in printed or re.search(
            rf"['\"]{name}['\"]", printed
        )
        if missing and re.search(rf"(?:^|[;&|\n(])\s*{name}(?:\s|$)", cmd):
            return code, [f"NOTE: {instead or _where_python_is()}"]
    return code, []


def _cmd_line(cmd: str) -> str:
    """The command line that makes cmd.exe run `cmd` as it was written.

    One string, not a list: subprocess escapes quotes in a list as \\", which cmd
    doesn't know, so `type "My notes.txt"` looked for a file with the quotes in its
    name. /s takes off the outer pair and leaves the rest alone. chcp makes cmd's
    own output UTF-8, or ş and ğ in `dir` come in the console's old code page. A cmd
    keeps the code page it started with for that, so the command gets a second one:
    each character that means something is escaped once, for the first. And cmd stops
    at the first line break, so further lines are chained to it.
    """
    line = " & ".join(part.strip() for part in cmd.splitlines() if part.strip())
    inner = re.sub(r'[()%!^"<>&|]', r"^\g<0>", f'"{line}"')
    return f'cmd /d /s /c "chcp 65001 >nul 2>&1 & cmd /d /s /c {inner}"'


def shell_description(config: object = None, commands: bool = True) -> str:
    """The system and what run_bash really is on it, for the system prompt.

    The tool's own description is the same everywhere and speaks of a sandbox and a
    persistent shell. On Windows neither holds, and the model wasn't told it was on
    Windows at all: it sent Unix commands to cmd.exe and lost every `cd`.
    """
    from . import sandbox

    windows = os.name == "nt"
    system = "Windows" if windows else "macOS" if sys.platform == "darwin" else "Linux"
    if not commands:
        return system
    if not windows:
        text = f"{system}. run_bash is sh."
        if not python_here():
            text += " There is no Python on this Mac."
    elif windows_posix_shell():
        text = "Windows. run_bash is Git Bash: Unix commands, paths like /c/Users."
    else:
        text = (
            "Windows. run_bash is cmd.exe: dir, type and findstr, not ls, cat and grep. "
            "For anything more, use the powershell tool."
        )
    if windows:
        text += " Every command starts in the working dir, so write `cd folder && ...`."
        python = python_here()
        text += f" Python is `{python}`." if python else " There is no Python on this PC."
    if sandbox.unconfined(config):
        text += " Commands are not sandboxed here, and always have the network."
    elif windows:
        text += " Commands write only in the working dir, and have no network without network=true."
    return text


def shell_goes_on(config: object = None) -> bool:
    """Whether `cd` and exported variables last from one run_bash to the next."""
    from .shell_session import POOL

    shell = config.get("shell") if isinstance(config, dict) else None
    session = shell.get("session", "auto") if isinstance(shell, dict) else "auto"
    return POOL.supported() and str(session).lower() != "off"


def shell_sandbox_settings(ctx: ToolContext, args: dict) -> tuple[bool, bool]:
    """(sandbox_enabled, network_allowed) for a shell call.

    Config: `shell.sandbox` (auto|off) and `shell.network` (deny|allow), both
    defaulting to the confined option. A call opts into the network per-call
    with network=true, which shows up at the approval prompt.
    """
    engine = getattr(ctx, "engine", None)
    cfg = getattr(engine, "config", None) or {}
    shell_cfg = cfg.get("shell") if isinstance(cfg, dict) else None
    shell_cfg = shell_cfg if isinstance(shell_cfg, dict) else {}
    enabled = str(shell_cfg.get("sandbox", "auto")).lower() != "off"
    network = str(shell_cfg.get("network", "deny")).lower() == "allow"
    if args.get("network"):
        network = True
    return enabled, network


def stop_requested(ctx: ToolContext) -> Callable[[], bool]:
    """Whether the person has pressed Stop, for a tool that is waiting on something."""
    return getattr(getattr(ctx, "engine", None), "stopping", None) or (lambda: False)


def seconds_argument(args: dict, default: float, most: float = 3600.0) -> float:
    """A tool call's `timeout` in seconds, whatever the model wrote there."""
    try:
        value = float(str(args.get("timeout")).lower().rstrip("s "))
    except ValueError:
        return default
    if value > 3 * most:
        value /= 1000  # milliseconds, which other agents count in
    return min(value, most) if value > 0 else default


# What a command prints when it asked something and got no answer.
_WANTED_INPUT = re.compile(
    r"EOFError|EOF when reading|not a (?:tty|terminal)|no tty present|terminal is required|"
    r"stdin is not|could not read (?:Username|Password)|\[y/n\]|\(y(?:es)?/n(?:o)?\)|"
    r"NonInteractive mode|PSInvalidOperationException",  # PowerShell
    re.IGNORECASE,
)


def _refused(network: bool, confined: bool) -> list[str]:
    """Why the system may have said no to a command. `mkdir` outside the workspace was told on a
    Mac that it had no network, asked for it, and failed again."""
    said = ""
    if confined:
        said = " A command may only change files inside the workspace"
        said += "." if network else ", and has no network unless you pass network=true."
        said += " set_workspace switches to another folder."
    if sys.platform == "darwin":
        said += f" macOS also keeps some folders back. {_ALLOWED_IN.format('Files and Folders')}"
    return [f"NOTE:{said}"] if said else []


def command_result(
    code: int,
    streams: list[tuple[str, str]],
    *,
    ended: str = "",
    network: bool = True,
    confined: bool = False,
    notes: "list[str] | None" = None,
) -> str:
    """What the model, and the person who opens the row, reads about a command.

    `ended` says why it was cut off, if it was. What it printed until then is kept:
    "timed out after 60s" alone told nobody that the server had been up all along.
    `network` and `confined` say what it was allowed: to connect, and to change files anywhere.
    """
    from . import sandbox as _sandbox

    printed = "\n".join(text for _name, text in streams)
    if ended:
        parts = [f"ERROR: {ended}"]
    else:
        parts = [f"{'PASS' if code == 0 else 'FAIL'} (exit code {code})"]
    for name, text in streams:
        if text.strip():
            parts.append(f"--- {name}{' so far' if ended else ''} ---\n{text}")
    if not printed.strip():
        parts.append("(no output)")
    if code != 0 and not ended:
        if not network and _sandbox.looks_like_network_denial(printed):
            # The most confusing sandbox failure by far: the command looks
            # broken when it was only offline. Name the fix in the result the
            # model reads, so it can re-request rather than flailing.
            parts.append(
                "NOTE: the shell sandbox denies network access by default. If this "
                "command genuinely needs the network, call run_bash again with "
                "network=true — the user will be shown that it wants network access."
            )
        elif any(word in printed.lower() for word in _sandbox.REFUSALS):
            parts.extend(_refused(network, confined))
        if _WANTED_INPUT.search(printed):
            parts.append(
                "NOTE: nobody can type into a command here. Put the answer in the command "
                "itself, for example with -y, -Force or `echo y | …`."
            )
        if sys.platform == "darwin":
            # The text is in the language of the Mac, the numbers are not.
            for sign, where in (("(-1743)", "Automation"), ("(-25211)", "Accessibility")):
                if sign in printed:
                    parts.append(f"NOTE: macOS doesn't let it. {_ALLOWED_IN.format(where)}")
        if re.search(r"\bPython\b.{0,200}Microsoft Store", printed, re.DOTALL):
            # In the language of the PC, too: "Python was not found; run without arguments to …".
            parts.append(
                "NOTE: this name is only Windows' link to its Microsoft Store. "
                + _where_python_is()
            )
        hint = _analyze_failure(printed, "")
        if hint:
            parts.append(hint)
    parts.extend(notes or [])
    return _truncate_ends("\n".join(parts))


TIMED_OUT_NOTE = (
    "NOTE: it was ended, with everything it started. Pass a longer timeout if it needs one. "
    "A server, a watcher or a program with a window never finishes: use bash_async for that. "
    "If it was waiting for input, it can't get any here."
)


def _confinement_note(ctx: ToolContext) -> list[str]:
    # Never let a missing sandbox be silent: the user's safety expectation
    # depends on knowing whether one is actually in place. Once in a chat, though: under
    # every single result people stopped seeing it, and the model kept repeating it.
    from . import sandbox

    engine = getattr(ctx, "engine", None)
    note = sandbox.unconfined(getattr(engine, "config", None) or {})
    chat = getattr(engine, "session_id", "")
    if not note or getattr(engine, "unconfined_told", None) == chat:
        return []
    if engine is not None:
        engine.unconfined_told = chat
    return [f"NOTE: {note}"]


def _session_result(cmd: str, ctx: ToolContext, args: dict, timeout: float) -> str | None:
    """Run `cmd` in the workspace's persistent shell, or None to fall back.

    None (rather than an error) whenever there is no shell to run it in: a session
    is an optimisation, and a user whose shell can't start should still get their
    command run. Once it has been handed the command there is no falling back,
    because that would run it a second time.
    """
    from . import sandbox as _sandbox
    from .shell_session import EXITED, NOT_RUNNING, POOL, STOPPED

    engine = getattr(ctx, "engine", None)
    cfg = getattr(engine, "config", None) or {}
    if not shell_goes_on(cfg):
        return None
    enabled, network = shell_sandbox_settings(ctx, args)
    confined = enabled and _sandbox.backend(cfg) != "none"
    network = network or not confined  # nothing takes it away
    # The sandbox profile is baked into the shell at launch, so a call whose
    # confinement differs from the session's cannot reuse it.
    # A chat has a shell of its own, or one chat's `cd` moved the next one's commands.
    chat = getattr(engine, "session_id", "")
    key = f"{Path(ctx.root).resolve()}|{enabled}|{network}|{chat}"
    argv, use_shell, _note = _sandbox.wrap(
        ["/bin/sh"], False, workspace=Path(ctx.root), network=network, enabled=enabled
    )
    if use_shell or not isinstance(argv, list):
        return None
    session = POOL.get(key, Path(ctx.root), argv)
    if session is None:
        return None

    with session.lock:
        code, output, error = session.run(cmd, timeout, stop_requested(ctx))
    if error == NOT_RUNNING:
        return None
    ended = ""
    notes = []
    if error and error != EXITED:
        ended = error
        if error != STOPPED:
            notes.append(TIMED_OUT_NOTE)
    if error:
        notes.append(
            "NOTE: the shell was started again, so any `cd` or variable is back to the start."
        )
    # Session mode merges stderr into stdout — one stream is what makes the
    # single-reader design deadlock-free. Label it honestly.
    return command_result(
        code,
        [("output", output)],
        ended=ended,
        network=network,
        confined=confined,
        notes=[*notes, *_confinement_note(ctx)],
    )


def t_run_bash(args: dict, ctx: ToolContext) -> str:
    from . import processes
    from . import sandbox as _sandbox

    cmd = args["command"]
    timeout = seconds_argument(args, 120)
    if not ctx.confirm("shell command", cmd):
        return "ERROR: user denied command"

    # A persistent shell keeps `cd` and exported vars alive between calls,
    # which is what the model assumes when it "cd"s once and then runs a build.
    # Opt out per call with session=false.
    if args.get("session", True):
        via_session = _session_result(cmd, ctx, args, timeout)
        if via_session is not None:
            return via_session

    run_cmd, use_shell, variables = _shell_run_invocation(cmd)
    enabled, network = shell_sandbox_settings(ctx, args)
    config = getattr(getattr(ctx, "engine", None), "config", None)
    confined = enabled and _sandbox.backend(config) != "none"
    try:
        # sandbox.run picks the mechanism: a wrapped argv (Seatbelt,
        # bubblewrap) or a launch inside the Windows AppContainer.
        proc, _note = _sandbox.run(
            run_cmd,
            use_shell,
            cwd=Path(ctx.root),
            timeout=timeout,
            network=network,
            enabled=enabled,
            config=config,
            stop=stop_requested(ctx),
            variables=variables,
            leave_windows=True,
        )
    except (subprocess.TimeoutExpired, processes.Stopped) as exc:
        return ended_result(exc)
    except OSError as exc:
        return not_started(
            exc, cmd, Path(ctx.root), _sandbox.backend(config) if enabled else "none"
        )
    code, said = end_on_windows(cmd, proc.returncode, proc.stdout + proc.stderr)
    return command_result(
        code,
        [("stdout", proc.stdout), ("stderr", proc.stderr)],
        # Without a sandbox there is a network. A server that wasn't up yet was "the shell sandbox
        # denies network access" on Windows, and the model asked for what it had.
        network=network or not confined,
        confined=confined,
        notes=[*said, *left_open(proc), *_confinement_note(ctx)],
    )


def left_open(done: subprocess.CompletedProcess) -> list[str]:
    """What to say when a command wasn't waited for, because it opened a window."""
    window = getattr(done, "window", "")
    if not window:
        return []
    return [
        f"NOTE: {window} has a window open, so it wasn't waited for. It goes on until the user "
        "closes it, or until it is done. Whatever follows it in the command runs after that."
    ]


def not_started(exc: OSError, cmd: str, folder: Path, sandbox: str = "none") -> str:
    """Why a command never ran. `sandbox` is the one it was to run in.

    Whatever it was, this used to blame the sandbox: with the project's folder renamed, or its
    drive unplugged, the advice was to let commands out of a sandbox that wasn't even on.
    """
    if not folder.is_dir():
        return (
            f"ERROR: the working dir {folder} isn't there any more. It was moved, renamed or "
            "deleted, or its drive isn't connected. Ask the user which folder to use."
        )
    if getattr(exc, "winerror", None) == 206:
        return (
            f"ERROR: this command is too long for Windows ({len(cmd):,} characters). Write long "
            "text into a file with write_file first."
        )
    # Never fall back to running unconfined behind the user's back: they turned the sandbox on.
    if sandbox == "appcontainer":
        return (
            f"ERROR: could not start the Windows sandbox ({exc}). Turn off "
            '"Confine commands" in Settings > Tools to run commands unconfined.'
        )
    if sandbox != "none":
        return (
            f"ERROR: could not start the sandbox ({exc}). Set shell.sandbox=off to run unconfined."
        )
    return f"ERROR: the command could not be started ({exc})."


def ended_result(exc: Exception) -> str:
    """The result of a command that ran out of time or was stopped."""
    from . import processes

    streams = [(name, str(getattr(exc, name, None) or "")) for name in ("stdout", "stderr")]
    seconds = getattr(exc, "timeout", None)
    if seconds is None:
        return command_result(-1, streams, ended=str(exc))
    return command_result(-1, streams, ended=processes.timed_out(seconds), notes=[TIMED_OUT_NOTE])


def t_bash_async(args: dict, ctx: ToolContext) -> str:
    bg = getattr(ctx, "background", None)
    if bg is None:
        return "ERROR: background executor not available"
    cmd = args["command"]
    # No limit unless asked: ten minutes ended every dev server in the middle of the work.
    timeout = seconds_argument(args, float("inf"), most=86_400)
    if not ctx.confirm("background shell command", cmd):
        return "ERROR: user denied command"
    enabled, network = shell_sandbox_settings(ctx, args)
    job_id = bg.submit_bash(
        cmd,
        ctx.root,
        timeout=timeout,
        sandbox=enabled,
        network=network,
        config=getattr(getattr(ctx, "engine", None), "config", None),
        chat=getattr(getattr(ctx, "engine", None), "session_id", None) or "",
    )
    started = f"OK: started {job_id}  (task_status shows its output, task_stop ends it)"
    return "\n".join([started, *_confinement_note(ctx)])


# ============================================================================
# Tasks (light, kept for background-job tracking)
# ============================================================================


def _tasks(ctx: ToolContext):
    return getattr(ctx, "tasks", None)


def t_task_get(args: dict, ctx: ToolContext) -> str:
    tg = _tasks(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    tid, problem = _which("task", args, _task_items(tg))
    task = tg.get(tid)
    if not task:
        return problem or f"ERROR: no task {tid}"
    after = [other.title for dep in task.deps if (other := tg.get(dep)) and other.id != tid]
    facts = {
        "Details": task.description,
        "Result": task.result,
        "Comes after": ", ".join(after),
        "Folder": task.worktree or "",
    }
    return "\n".join([task.short(about=False), *(f"{k}: {v}" for k, v in facts.items() if v)])


def t_task_list(args: dict, ctx: ToolContext) -> str:
    """What is still to be done, or what the model asks for.

    The finished ones used to come along for good, and a list of the "open" ones, which is no state
    a task can be in, was empty: "you have no open tasks", with five of them on it.
    """
    tg = _tasks(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    said = str(args.get("status") or "").strip().lower()
    wanted = _task_store.status_of(said)
    # In the order they were written down: they are the steps of something.
    every = sorted(tg.list(), key=lambda t: t.created_at)
    opened = [t for state in _task_store.OPEN for t in every if t.status == state]
    shown, notes = opened, []
    if said in ("all", "any", "every", "everything"):
        shown = opened + [t for t in reversed(every) if t.status not in _task_store.OPEN]
    elif said and (wanted == said or wanted not in ("", "pending")):  # "open" is all that is left
        shown = [t for t in every if t.status == wanted]
        if not shown and opened and wanted in _task_store.OPEN:
            shown, notes = opened, [f"None of them is {wanted}. These are all that are open."]
    if over := len(every) - len(opened) if shown is opened else 0:
        notes.append(f"{over} finished or given up, which status='all' lists too.")
    lines = [t.short() for t in shown[:60]] or ["(no tasks)"]
    if len(shown) > 60:
        lines.append(f"\u2026 {len(shown) - 60} more")
    return "\n".join([*lines, *(f"[{note}]" for note in notes), *_elsewhere(ctx, "task_list")])


def _elsewhere(ctx: ToolContext, asked: str) -> list[str]:
    """Where else the things to do stand, for a model that has looked into one list.

    "Put it on my list" ends up as a reminder, a task, an inbox item or a line of the checklist,
    whichever tool a model takes. The next day it looked into another one: "your list is empty".
    """
    from .permissions import tool_is_enabled

    state, there = getattr(ctx, "state", None), []
    if state is None:
        return []
    count = {
        "reminder_list": lambda: len(_reminders.list_all()),
        "task_list": lambda: sum(current for *_, current in _task_items(_tasks(ctx))),
        "inbox_list": lambda: len(_inbox.put_aside()),
    }
    for tool, open_ones in count.items():
        if tool != asked and tool_is_enabled(tool, state) and (n := open_ones()):
            there.append(f"{n} in {tool}")
    if todos := [t["text"] for t in state.todos if t.get("status") in _task_store.OPEN]:
        said = "; ".join(todos).translate(str.maketrans("[]", "()"))
        there.append(f"on this chat's checklist: {said}")
    return [f"[Also open: {', '.join(there)}.]"] if there else []


def _job_text(job) -> str:
    """What a background job has printed, also while it is running."""
    if job.command is not None:
        # The last of it: that is where a server says it is ready, or why it isn't.
        out = "\n".join(text.rstrip() for text in job.command.output() if text.strip())
        return f"--- output so far ---\n{out[-4000:]}" if out else "(no output so far)"
    return job.result


def job_meant(args: dict, ctx: ToolContext) -> tuple[Any, str]:
    """The background job a call means, by its number or a part of its command, or what to say."""
    bg = getattr(ctx, "background", None)
    if bg is None:
        return None, "ERROR: background executor not available"
    found, problem = _which("background job", args, _job_items(bg))
    return bg.status(found), problem


def job_told(job, said: str = "") -> str:
    """What a call about a background job answers: which one, how it is, and what it printed."""
    return (
        f"OK: {job.id}  {textwrap.shorten(job.label, 80, placeholder='…')}"
        f"  ({said or _JOB_IS[job.status]})\n[a background job, status={job.status}]\n"
        f"{_job_text(job)}"
    ).rstrip()


def t_task_status(args: dict, ctx: ToolContext) -> str:
    job, problem = job_meant({"id": args["task_id"]}, ctx)
    return job_told(job) if job else problem


def t_task_wait(args: dict, ctx: ToolContext) -> str:
    job, problem = job_meant({"id": args["task_id"]}, ctx)
    if job is None:
        return problem
    bg: Any = ctx.background
    timeout = seconds_argument(args, 60)
    job = bg.wait(job.id, timeout=timeout, stop=stop_requested(ctx))
    if job.status == "running":
        return job_told(job, f"still running after {timeout:g} seconds")
    bg.heard(job.id)
    return _truncate_ends(job_told(job))


def t_task_output(args: dict, ctx: ToolContext) -> str:
    job, problem = job_meant({"id": args["id"]}, ctx)
    if job:
        bg: Any = ctx.background
        if job.status != "running":
            bg.heard(job.id)
        return _truncate_ends(job_told(job))
    tg = _tasks(ctx)
    task = tg.get(_which("task", {"id": args["id"]}, _task_items(tg))[0]) if tg else None
    if task:
        return _truncate(f"OK: {task.short(about=False)}\n{task.result or '(no result noted)'}")
    return problem


# ============================================================================
# Interaction, planning, todo, config, sleep
# ============================================================================


def ask_at_the_terminal(question: str, options: list[str]) -> str:
    """The question in the terminal, and what was typed or chosen there."""
    ui.prepare_for_input()
    print()
    ui.heading("Question")
    ui.info(question)
    for i, opt in enumerate(options, 1):
        ui.list_item(opt, marker=str(i))
    hint = f"1-{len(options)}, or your own words" if len(options) > 1 else ""
    while True:
        try:
            ans = ui.input_prompt("Answer", hint).strip()
        except EOFError:
            return "ERROR: nobody answered. Ask in your reply instead, and end it there."
        if ans:
            break
        # Enter alone was sent as the answer "(empty)", and the model guessed what that meant.
        ui.meta("type an answer, or press Ctrl-C to stop")
    return options[int(ans) - 1] if ans.isdigit() and 0 < int(ans) <= len(options) else ans


def t_ask_user_question(args: dict, ctx: ToolContext) -> str:
    question = args.get("question") or args.get("prompt") or args.get("q")
    if not question:
        return "ERROR: missing argument 'question'"
    options = [str(o) for o in args.get("options") or []]
    # The front end's way to ask, which blocks this turn until somebody answers, exactly as an
    # approval prompt does. The terminal's own reads its input, which only belongs to the REPL: the
    # web gateway runs its engine in the same process on an HTTP worker thread, where input() would
    # steal the line the REPL user is typing or block the request for ever.
    asker = getattr(ctx, "ask_user", None)
    engine = getattr(ctx, "engine", None)
    if asker is None and engine is not None:
        opts = ("  Options: " + " / ".join(options)) if options else ""
        return (
            "ERROR: no terminal to prompt on. Ask the user directly in your "
            f"reply and wait for their answer.\n  Question: {question}{opts}"
        )
    # Yolo mode skips APPROVAL prompts, but asking a question is a separate channel (the model
    # needs information, not permission), so it's allowed regardless.
    return str((asker or ask_at_the_terminal)(str(question), options)).strip() or "(empty)"


def t_enter_plan_mode(args: dict, ctx: ToolContext) -> str:
    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: state not available"
    state.update(plan_mode=True)
    engine = getattr(ctx, "engine", None)
    if engine is not None:
        try:
            engine.refresh_system_prompt()
        except Exception:
            logger.warning("enter_plan_mode: refresh_system_prompt failed", exc_info=True)
    return "OK: PLAN MODE entered. Mutating tools blocked. Use exit_plan_mode to resume."


def t_exit_plan_mode(args: dict, ctx: ToolContext) -> str:
    """Ask to leave plan mode, presenting the plan that earns it.

    This used to take no argument and gate on nothing: the model called it and
    plan mode was simply off, which made "plan mode" a note to the model rather
    than a promise to the user. It now goes through the permission gate like any
    other change, so the answer is the user's and a refusal leaves plan mode on.
    """
    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: state not available"
    plan = str(args.get("plan") or "").strip()
    if not plan:
        return (
            "ERROR: missing argument 'plan'. Summarise what you intend to do "
            "and call exit_plan_mode again — the user approves the plan, not "
            "the exit."
        )
    state.update(plan_mode=False)
    engine = getattr(ctx, "engine", None)
    if engine is not None:
        try:
            engine.refresh_system_prompt()
        except Exception:
            logger.warning("exit_plan_mode: refresh_system_prompt failed", exc_info=True)
    return "OK: plan mode OFF."


def t_checklist(args: dict, ctx: ToolContext) -> str:
    from .permissions import tool_is_enabled

    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: state not available"
    if args.get("items") is None:
        return "ERROR: missing argument 'items': the whole list, each item {text, status}"
    try:
        todos = _task_store.checklist(args["items"])
    except ValueError as e:
        return f"ERROR: nothing was changed, because it can't be read: {e}"
    # What the person has put on it with /todo is theirs. The next list of the model, which had
    # never heard of it, took it away.
    theirs = {t["text"].casefold(): t for t in state.todos if t.get("by") == "user"}
    for todo in todos:
        if theirs.pop(todo["text"].casefold(), None):
            todo["by"] = "user"
    kept = [t for t in theirs.values() if t.get("status") in _task_store.OPEN]
    said = [f"OK: {len(todos)} on the checklist:"]
    said += [f"  [{t['status']}] {t['text']}" for t in todos + kept]
    if not state.todos and len(todos) in (1, 2) and tool_is_enabled("reminder_add", state):
        # Hardly a job with several steps, so it may be the user's: in the next chat it is gone.
        said.append(
            "[This checklist is for your own steps and stays in this chat. If it is the user who "
            "has to do this, put it on their to-do list now: reminder_add, without when.]"
        )
    if kept:
        theirs_too = "; ".join(t["text"] for t in kept)
        said.append(f"[The user put on this list themselves: {theirs_too}]")
    state.update(todos=todos + kept)
    return "\n".join(said)


# What a request for a tool says besides the thing that it is about.
_SAID_ANYWAY = frozenset(
    "all and any are can for from get give how into make need please set show some that the this "
    "tool tools use using want what which with you".split()
)
_TOOLS_AT_ONCE = 6


def _same_word(a: str, b: str) -> bool:
    """charts and chart, searching and search. "fun" isn't the start of "function"."""
    if min(len(a), len(b)) > 3:
        return a.startswith(b) or b.startswith(a)
    return a.removesuffix("s") == b.removesuffix("s")


def _spelled_out(fn: dict) -> str:
    """The same with what each argument is, for a model that calls the tool by this alone."""
    takes = fn.get("parameters") or {}
    needs, out = takes.get("required") or [], []
    props = takes.get("properties") or {}
    for name in sorted(props, key=lambda name: name not in needs):
        spec = props[name]
        kind = "|".join(map(str, spec.get("enum") or ())) or str(spec.get("type") or "any")
        said = str(spec.get("description") or "")
        more = f" ({said})" if said and len(said) <= _SHORT_ARGUMENT else ""
        out.append(f"{name if name in needs else name + '?'}: {kind}{more}")
    return f"{fn.get('name', '')}({', '.join(out)})"


def _call_form(fn: dict) -> str:
    """name(what it needs, what it takes?): enough to call a tool that the model was not shown."""
    takes = fn.get("parameters") or {}
    needs = takes.get("required") or []
    names = [n if n in needs else f"{n}?" for n in takes.get("properties") or {}]
    return f"{fn.get('name', '')}({', '.join(sorted(names, key=lambda n: n.endswith('?')))})"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{3,}", text.lower()))


def _best_of(
    known: dict[str, dict], wanted: set[str], group_of: dict[str, str]
) -> tuple[list[str], bool]:
    """Which of these tools the *wanted* words describe best, and whether all of them fit the first."""
    from .tool_labels import GROUP_LABELS

    hits: dict[str, dict[str, int]] = {}
    for name, fn in known.items():
        named = _words(name)
        said = _words(f"{fn.get('description')} {GROUP_LABELS.get(group_of[name], ('',))[0]}")
        for word in wanted:
            if any(_same_word(word, w) for w in named):
                hits.setdefault(name, {})[word] = 2
            elif any(_same_word(word, w) for w in said):
                hits.setdefault(name, {})[word] = 1
    # A word that few tools know says more than one that many do.
    knows = {word: sum(word in found for found in hits.values()) for word in wanted}
    score = {name: sum(n / knows[w] for w, n in found.items()) for name, found in hits.items()}
    best = sorted(score, key=lambda name: -score[name])[:_TOOLS_AT_ONCE]
    best = [name for name in best if score[name] * 2 >= score[best[0]]]
    return best, bool(best) and len(hits[best[0]]) >= len(wanted)


def best_tools(text: str, names: list[str], most: int) -> list[str]:
    """Which of the tools in *names* the words of a message are about, the likeliest first."""
    known = {n: fn for n, fn in _known_tools().items() if n in names}
    group_of = {name: group for group, tools in TOOL_GROUPS.items() for name in tools}
    return _best_of(known, _words(text) - _SAID_ANYWAY, group_of)[0][:most]


def in_full(name: str) -> str:
    """A tool in one line, for a model that doesn't have its definition."""
    fn = _known_tools()[name]
    return f"{_spelled_out(fn)}: {_in_short(fn.get('description') or '')}"


def _known_tools() -> dict[str, dict]:
    schemas = all_tool_schemas(set(TOOL_GROUPS), compact=False)
    return {s["function"]["name"]: s["function"] for s in schemas}


def t_tool_search(args: dict, ctx: ToolContext) -> str:
    """Which tool does this? The best few, for words in any order.

    It compared the whole request with the descriptions, so "bar chart with rent 900" found nothing.
    The way out that it offered was the list of all hundred tools, five thousand tokens of it, and
    those that are switched off stood among them as if they could be called.
    """
    from .engine import _PANEL_TOOLS
    from .permissions import tool_is_enabled
    from .tool_labels import GROUP_LABELS

    state: Any = ctx.state
    # Optional coding and GitHub tools too: this is the tool meant to find them.
    known = {
        fn["name"]: fn
        for fn in (s["function"] for s in all_tool_schemas(set(TOOL_GROUPS), compact=False))
        if fn["name"] not in _PANEL_TOOLS or getattr(state, "panels_enabled", False)
    }
    have = {name for name in known if state is None or tool_is_enabled(name, state)}
    engine: Any = getattr(ctx, "engine", None)
    held = engine.held_back_names() if hasattr(engine, "held_back_names") else set()
    group_of = {name: group for group, names in TOOL_GROUPS.items() for name in names}

    def label(group: str) -> str:
        return GROUP_LABELS.get(group, (group,))[0]

    def switched_off(groups: list[str]) -> str:
        return (
            "Switched off, so you can't call these. Only the user can switch them on: "
            f"{', '.join(label(g) for g in groups)} in Settings > Tools, or in the terminal "
            + ", ".join(f"/groups enable {g}" for g in groups)
        )

    def listed(names: list[str]) -> list[str]:
        """Tools of the user's own choice. Those that are held back come with all it takes."""
        given = [n for n in names if n not in held]
        more = [n for n in names if n in held]
        out = [
            f"{_call_form(known[n])}: {_in_short(known[n].get('description') or '')}" for n in given
        ]
        if given:
            out.insert(0, "You have these, call them directly:")
        if more:
            out.append("Call these with use_tool (? can be left out):")
            out += [
                f"{_spelled_out(known[n])}: {_in_short(known[n].get('description') or '')}"
                for n in more
            ]
        return out

    asked = str(args.get("query") or "").strip().lower()
    if whole := [n for n in TOOL_GROUPS.get(asked, ()) if n in held & known.keys()]:
        return "\n".join(listed(whole))

    if not (wanted := _words(str(args.get("query") or "")) - _SAID_ANYWAY):
        off = [g for g, names in TOOL_GROUPS.items() if set(names) & (known.keys() - have)]
        out = [
            f"{g}: {', '.join(n for n in names if n in have)}" for g, names in TOOL_GROUPS.items()
        ]
        out = [line for line in out if not line.endswith(": ")]
        return "\n".join(["You have:", *out, *([switched_off(off)] if off else [])])

    best, all_fit = _best_of(known, wanted, group_of)
    if not best:
        return (
            "No tool is described in these words. Try others, in English, or do it with the tools "
            "you were given."
        )
    out = listed([name for name in best if name in have])
    if missing := [name for name in best if name not in have]:
        out.append(switched_off(list(dict.fromkeys(group_of[name] for name in missing))) + ":")
        out += [
            f"{_call_form(known[name])}: {_in_short(known[name].get('description') or '')}"
            for name in missing
        ]
    if not all_fit:
        out.insert(0, "Not all of these words fit one tool. The nearest there are:")
    return "\n".join(out)


def t_use_tool(args: dict, ctx: ToolContext) -> str:
    """Only a call that names no tool gets here: see held_back.meant."""
    return (
        "ERROR: use_tool takes the name of a tool and its arguments, like this: "
        '{"name": "goal_create", "arguments": {"title": "Run 10 km"}}. tool_search shows you which '
        "tools there are and what they take."
    )


def t_config_get(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    if engine is None or engine.config is None:
        return "ERROR: config not available"
    from .config import get_value, redact_secrets

    key = args["key"]
    if key == "model":
        # The configured default can differ from the model activated for the
        # current session. Report what will actually handle this turn, which
        # is also what the gateway badge displays.
        state = getattr(engine, "state", None) or getattr(ctx, "state", None)
        active = getattr(state, "active_model_spec", None) or getattr(engine, "model", None)
        if active:
            return f"model = {active}"
    # Without the keys, and by what each value is: only the name that was asked for used to count,
    # so "github.token" was masked, and "github" had the token in it.
    v = get_value(redact_secrets(engine.config), key, None)
    if v is None:
        return f"(unset: {key})"
    return f"{key} = {v}"


# All that the model itself may change: it counts from the next message on, in every chat, and gives
# no permission away. "theme", "editor" and "yolo" were among eight more. Nothing reads some of
# them, and the others count from the next start only: "dark mode is on now", said the model, and
# the page stayed light.
_CONFIG_SET_ALLOWLIST = frozenset({"user_name"})
# Where the user finds the others, by the words a model may ask with.
_SETTING_PLACES = {
    "theme appearance dark light color colour font text_size": "in Settings > Appearance",
    "keep_alive num_ctx temperature top_ think tuning token": "in Settings > Tuning",
    "effort": "in Settings > Models, or in the terminal with /effort",
    "model provider api_key": "in the model menu and in Settings > Models, or in the terminal with /model",
    "prompt instruction style tone language memory": "in Settings > Personalization",
    "yolo approv permission sandbox tool mcp github": "in Settings > Tools",
    "notif proactive sound": "in Settings > Notifications",
    "voice speech": "in Settings > Voice",
    "workspace folder director": "in Settings > General",
}


def _setting_problem(args: dict) -> str:
    """Why the model can't make this change, "" when it can."""
    key = str(args.get("key") or "").strip()
    if key in _CONFIG_SET_ALLOWLIST:
        name = args.get("value")
        name = name.strip() if isinstance(name, str) else name
        if name is not None and (not isinstance(name, str) or len(name) > 60 or "\n" in name):
            return f"ERROR: {key} is a name, on one short line."
        return ""
    asked = key.casefold()
    place = next(
        (at for words, at in _SETTING_PLACES.items() if any(w in asked for w in words.split())),
        "in Settings",
    )
    return f"ERROR: nothing was changed. '{key}' is for the user to change, {place}."


def t_config_set(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    if engine is None or engine.config is None:
        return "ERROR: config not available"
    from .config import save, set_value

    if problem := _setting_problem(args):
        return problem
    name = str(args.get("value") or "").strip() or None
    if not ctx.confirm("config set", f"user_name = {name}"):
        return "ERROR: user denied"
    set_value(engine.config, "user_name", name)
    save(engine.config)
    # The next message is asked with it. Building the prompt anew right here would make a local
    # model read the whole chat again in the middle of its answer.
    engine.state.update(user_name=name)
    return (
        f"OK: the user is called {name} from now on" if name else "OK: the user's name is removed"
    )


def t_sleep(args: dict, ctx: ToolContext) -> str:
    import time as _time

    secs = float(args.get("seconds", 1))
    secs = max(0.0, min(60.0, secs))
    stop, until = stop_requested(ctx), _time.monotonic() + secs
    while (left := until - _time.monotonic()) > 0 and not stop():
        _time.sleep(min(left, 0.1))
    return f"OK: slept {secs}s"


def t_skill(args: dict, ctx: ToolContext) -> str:
    """List the skills, or hand out the steps of one.

    Skills come from the project first (`.cagentic/skills/<name>.md` in the
    workspace) and the user's own directory second, so a repo can ship its
    review process and have it beat whatever the individual developer happens
    to have installed globally.

    The steps are the result of the call. They used to be put into the system
    prompt: a local model then read everything from the start again, minutes in
    a long chat, and the skill stayed there for every other chat until the app
    was closed.
    """
    from .config import config_dir
    from .project_scope import describe_skills, find_skill, parse_front_matter, project_dir

    op = args.get("op", "use")
    name = str(args.get("name") or "").strip()
    found = describe_skills(ctx.root)
    bases = (project_dir(ctx.root) / "skills", config_dir() / "skills")
    if op == "list":
        if not found:
            return (
                f"(no skills installed; drop *.md files in {bases[0]} for this project, "
                f"or {bases[1]} for every project)"
            )
        return "\n".join(
            f"- {skill_name}  ({origin})" + (f" — {summary}" if summary else "")
            for skill_name, origin, summary in found
        )
    if op not in ("get", "use"):
        return f"ERROR: unknown op '{op}' (use, get or list)"
    path = find_skill(ctx.root, name)
    if path is None:
        names = ", ".join(skill_name for skill_name, _origin, _summary in found)
        problem = f"no skill '{name}'" if name else "skill name required"
        return f"ERROR: {problem}; " + (f"there are: {names}" if names else "there are none")
    folder = path.parent if path.parent not in bases else None
    if folder and args.get("file"):
        return _truncate(text_files.load(_resolve_contained(str(args["file"]), folder))[0])
    text = text_files.decode(path.read_bytes())
    if op == "get":
        return _truncate(text, MAX_SKILL_CHARS)
    out = f"OK: these are the steps of '{name}'. Follow them for this task.\n\n"
    out += _truncate(parse_front_matter(text)[1].strip(), MAX_SKILL_CHARS)
    if folder:
        files = (f.relative_to(folder) for f in folder.rglob("*") if f != path and f.is_file())
        shown = (f.as_posix() for f in files if not any(p[0] in "._" for p in f.parts))
        if others := sorted(itertools.islice(shown, 40)):
            out += (
                f"\n\nThis skill also has these files in {folder.as_posix()} (read one with "
                f"op=get and file=): {', '.join(others)}"
            )
    return out


def _memory_scope(args: dict, ctx: ToolContext):
    """The workspace a memory belongs to, or None for "everywhere"."""
    scope = str(args.get("scope") or "everywhere").strip().lower()
    return ctx.root if scope in {"this_folder", "folder", "workspace", "project"} else None


def _in_profile(about: str) -> str:
    """The lines of the person's profile note about the same thing, for an answer of `memory`.

    It goes along with every message like the memories do. "Forgot that Mete lives in Berlin"
    isn't true while the profile still says so."""
    from . import memory as _mem

    wanted = _mem.content_words(about) - _mem.content_words(_mem._subject(about))
    wanted = wanted or _mem.content_words(about)
    try:
        note = _notes.profile()
    except OSError:
        note = None
    if note is None or not wanted:
        return ""
    lines = [ln.strip() for ln in note.body.splitlines()]
    hits = [ln for ln in lines if 2 * len(wanted & _mem.content_words(ln)) >= len(wanted)]
    if not hits:
        return ""
    return f"Their profile ({note.path}) says:\n" + "\n".join(f"  {ln[:300]}" for ln in hits[:5])


def t_memory(args: dict, ctx: ToolContext) -> str:
    """Cagentic's long-term memory of the user (see memory.py).

    Approval-free on purpose (permissions.SELF_MANAGED): asking "may I remember
    that?" every time defeats a memory that is meant to work on its own, and a
    write here touches nothing but Cagentic's own store, is shown in chat, and
    can be undone from Settings or /memory.
    """
    from . import memory as _mem

    op = str(args.get("op") or "remember").strip().lower()
    if op in {"save", "add", "store"}:
        op = "remember"
    if op in {"delete", "remove"}:
        op = "forget"
    if op in {"edit", "replace", "correct"}:
        op = "update"
    try:
        # Copies from before, because remember() and update() change the record itself.
        old = {m.id: m for m in _mem.list_memories(everything=True)}
        if op == "remember":
            text = str(args.get("text") or "")
            if text.strip() and _mem.says_nothing(text):
                return "(there is nothing to remember in that, so nothing was saved)"
            m, action = _mem.remember(
                text,
                str(args.get("kind") or "about"),
                workspace=_memory_scope(args, ctx),
                source="told",
            )
            where = " (this folder only)" if m.scope else ""
            if action == "unchanged":
                return f"OK: already remembered [{m.id}] {m.text}"
            ctx.undo = _mem.change(old.get(m.id), m)
            if action == "updated":
                return f"OK: updated memory [{m.id}]{where}: {m.text}\nBefore: {old[m.id].text}"
            return f"OK: remembered [{m.id}]{where}: {m.text}"
        if op == "update":
            text, kind = str(args.get("text") or ""), args.get("kind")
            m = _mem.update(str(args.get("id") or ""), text, kind, source="told")
            ctx.undo = _mem.change(old.get(m.id), m)
            return f"OK: updated memory [{m.id}]: {m.text}\nBefore: {old[m.id].text}"
        if op == "forget":
            _mem.unlearn()  # even if it isn't saved yet
            target = str(args.get("id") or "").strip()
            about = str(args.get("text") or args.get("query") or "").strip()
            if not target:
                # Only the one that says all of it. "Mete's sister likes tea" took "Mete likes
                # tea" away, as the nearest there was.
                near = _mem.search(about, ctx.root, limit=5)
                wanted = _mem.content_words(about)
                same = [m for m in near if _mem.content_words(m.text) == wanted]
                same = same or [m for m in near if wanted <= _mem.content_words(m.text)]
                if len(same) != 1:
                    lines = "\n".join(_mem.format_line(m) for m in near)
                    if lines:
                        return f"ERROR: which of these? Give its id.\n{lines}"
                    if found := _in_profile(about):
                        return (
                            f"ERROR: that isn't a memory. {found}\nTo forget it, change that file."
                        )
                    return f"ERROR: nothing is remembered about '{about}' (op=list shows it all)"
                target = same[0].id
            gone = _mem.forget(target)
            if gone is None:
                return f"ERROR: no memory '{target}'"
            ctx.undo = _mem.change(gone, None)
            out = f"OK: forgot [{gone.id}] {gone.text}"
            if still := _in_profile(gone.text):
                out += f"\n{still}\nIf that is the same thing, it has to go from that file too."
            return out
        if op == "search":
            query = str(args.get("query") or args.get("text") or "")
            hits = _mem.search(query, ctx.root)
            shown = [_mem.format_line(m) for m in hits]
            if said := _in_profile(query):
                shown.append(said)
            return "\n".join(shown) or f"(no memories match '{query}')"
        if op == "list":
            items = _mem.list_memories(ctx.root)
            if not items:
                return "(no memories yet)"
            return _truncate("\n".join(_mem.format_line(m) for m in items))
    except _mem.MemoryRefused as exc:
        return f"ERROR: {exc}"
    return f"ERROR: unknown op '{op}' (use remember, update, forget, search or list)"


def t_skill_save(args: dict, ctx: ToolContext) -> str:
    """Write, rewrite or retire a skill (see skills.py)."""
    from . import skills as _skills

    op = str(args.get("op") or "save").strip().lower()
    scope = "project" if str(args.get("scope") or "user").strip().lower() == "project" else "user"
    try:
        if op in {"delete", "remove", "retire"}:
            name = _skills.clean_name(args.get("name"))
            where = _skills.delete_skill(name, workspace=ctx.root, scope=scope)
            if scope == "user":
                ctx.undo = _skills.change(name, 0)
            return f"OK: removed skill '{name}'\nA copy is kept in {where}"
        if op not in {"save", "create", "update"}:
            return f"ERROR: unknown op '{op}' (use save or delete)"
        path, action = _skills.save_skill(
            args.get("name"),
            args.get("description"),
            args.get("instructions"),
            workspace=ctx.root,
            scope=scope,
            replace_similar=bool(args.get("replace_similar")),
        )
    except _skills.SkillRefused as exc:
        return f"ERROR: {exc}"
    name = _skills.clean_name(args.get("name"))
    if action == "unchanged":
        return f"OK: skill '{name}' is already up to date"
    saved = _skills.read_info(path, name, scope)
    if scope == "user":
        ctx.undo = _skills.change(name, saved.version)
    verb = "saved new" if action == "created" else "updated"
    # The first line is what the person sees in the chat.
    return (
        f"OK: {verb} skill '{name}': {saved.description}\n"
        f"It is at {path}, and is listed in every chat that starts from now on."
    )


# ============================================================================
# Widgets — rich cards rendered by the gateway web UI
# ============================================================================


# Every kind of card cagentic/gateway_assets/app.js:cardOf can draw.
# Keep the two in step: a type missing here is a renderer the model can never
# reach, and a type here with no case there renders nothing at all.
_WIDGET_TYPES = {
    # charts
    "bar",
    "line",
    "pie",
    # data
    "table",
    "list",
    "stats",
    "progress",
    "metric",
    # rich cards
    "alert",
    "image",
    "map",
    "web",
    "calendar",
    "stocks",
    "crypto",
    "weather",
    "sports",
}

# The shape `data` must take, per type. Sent to the model in the schema so it
# doesn't have to guess key names.
_WIDGET_SHAPES = (
    "bar/pie: {labels:[str], values:[num], unit} · "
    "line: {labels:[str], datasets:[{label,values:[num]}], unit} · "
    "table: {columns:[str], rows:[[cell]]} · "
    "list: {items:[str]} · "
    "stats: {items:[{label,value}]} · "
    "progress: {items:[{label,pct}]} · "
    "metric: {value,unit,trend:up|down|flat,sub} · "
    "alert: {level:info|warn|error,title,text} · "
    "image: {url,caption} · "
    "web: {results:[{title,url,snippet}]} · "
    "weather: {location,current:{temp,condition,humidity,wind},"
    "forecast:[{day,high,low,condition}]} · "
    "stocks/crypto: {symbol,name,price,change,change_pct,chart:{values:[num]}} · "
    "sports: {league,games:[{home,away,home_score,away_score,status}]} · "
    "calendar: {date,events:[{title,start:HH:MM,end:HH:MM,location}]} · "
    "map: {label,lat,lon}"
)


_WIDGET_NAMES = {
    "column": "bar",
    "histogram": "bar",
    "area": "line",
    "donut": "pie",
    "doughnut": "pie",
    "gauge": "metric",
    "kpi": "metric",
    "notice": "alert",
}


def widget_call(args: dict) -> tuple[str, str, object]:
    """What a show_widget call asks for: its kind, its title and its data.

    A small model writes the data as text, or straight beside the title, and calls a pie a donut.
    Each of these came back as an error, and the person waited for the whole call to be written
    again. A chat opened again reads its saved calls with this too, so that both show the same.
    """
    kind = str(args.get("type") or "").strip().lower()
    kind = re.sub(r"[\s_-]*(?:chart|graph|plot)$", "", kind) or kind
    data = args.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            pass  # told below what belongs there
    if data is None:
        data = {k: v for k, v in args.items() if k not in ("type", "title", "data")} or None
    if isinstance(data, list):
        data = {"items": data}
    title = args.get("title") or (data.get("title") if isinstance(data, dict) else "")
    return _WIDGET_NAMES.get(kind, kind), str(title or "").strip(), data


def t_show_widget(args: dict, ctx: ToolContext) -> str:
    widget_type, title, data = widget_call(args)
    if widget_type not in _WIDGET_TYPES:
        return f"ERROR: widget type must be one of {', '.join(sorted(_WIDGET_TYPES))}"
    if not isinstance(data, dict):
        return "ERROR: show_widget requires object 'data'"
    emitted = ctx.widget_action(widget_type, title, data) if ctx.widget_action else None
    if emitted == "emitted":
        return f"OK: displayed {widget_type} widget '{title}'"
    # It said "widget fallback", and the model told the person to look at the chart.
    return _truncate(
        "OK: no card can be drawn here, so the user doesn't see one. Put this into your answer, in "
        "words or as a Markdown table:\n"
        + json.dumps({"title": title, **data}, indent=2, ensure_ascii=False, default=str)
    )


NO_PICTURE_MODEL = "there is no model for pictures on this computer yet"
NO_EDITING_MODEL = "the model for pictures on this computer can only make new ones"


def t_create_image(args: dict, ctx: ToolContext) -> str:
    from . import image_engine, image_files

    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise ToolError("missing argument 'prompt': what the picture shows")
    source = None
    if given := str(args.get("source") or "").strip():
        try:
            source = _contain(_resolve(given, ctx.root), image_engine.folder())
        except PathEscapeError:
            source = _resolve_contained(given, ctx.root)
        if not source.is_file():
            raise ToolError(f"file not found: {given}")
        if source.suffix.lower() not in image_engine.READS:
            raise ToolError(f"{source.name} can't be changed: only PNG, JPEG, WebP and BMP can")
    if not image_files.supported():
        raise ToolError("pictures can't be made on this kind of computer")
    chosen = get_value(getattr(ctx.engine, "config", None) or {}, "images.model")
    try:
        made, (wide, high), model = image_engine.draw(
            prompt,
            str(args.get("shape") or ""),
            source,
            model=str(chosen or ""),
            say=ctx.progress or (lambda text: None),
            stopping=stop_requested(ctx),
            room=ctx.picture_room,
        )
    except image_engine.NoModel:
        edits = image_files.MODELS[-1].name
        why = f"{NO_EDITING_MODEL}; {edits} changes them" if source else NO_PICTURE_MODEL
        if not image_files.installed():
            why = NO_PICTURE_MODEL
        raise ToolError(
            f"{why}. The user downloads one in the Cagentic app, under Models > Pictures; you "
            "can't. Tell them so in one sentence."
        ) from None
    except image_engine.Stopped:
        raise ToolError("stopped by the user") from None
    except image_engine.ImageError as exc:
        raise ToolError(str(exc)) from None
    return (
        f"OK: made {made} ({wide} \u00d7 {high}, {model.name})\n"
        "[The user sees the picture here already. You don't, so don't say what it looks like, and "
        "don't link it. To change it, call create_image again with this path as source.]"
    )


# ============================================================================
# Registry + schemas
# ============================================================================

ToolFn = Callable[[dict, ToolContext], str]

TOOLS: dict[str, ToolFn] = {
    # files
    "read_file": t_read_file,
    "write_file": t_write_file,
    "edit_file": t_edit_file,
    "replace_lines": t_replace_lines,
    "list_dir": t_list_dir,
    "grep": t_grep,
    "glob": t_glob,
    "set_workspace": t_set_workspace,
    # notes
    "note_write": t_note_write,
    "note_get": t_note_get,
    "note_list": t_note_list,
    "note_search": t_note_search,
    "note_delete": t_note_delete,
    # past conversations
    "chat_search": t_chat_search,
    "chat_get": t_chat_get,
    # reminders
    "reminder_add": t_reminder_add,
    "reminder_list": t_reminder_list,
    "clock": t_clock,
    "reminder_done": t_reminder_done,
    "reminder_delete": t_reminder_delete,
    "reminder_update": t_reminder_update,
    # personal OS
    "goal_create": t_goal_create,
    "goal_list": t_goal_list,
    "goal_update": t_goal_update,
    "goal_delete": t_goal_delete,
    "calendar_event_add": t_calendar_event_add,
    "calendar_event_list": t_calendar_event_list,
    "calendar_event_update": t_calendar_event_update,
    "calendar_event_delete": t_calendar_event_delete,
    "personal_briefing": t_personal_briefing,
    "calendar_connection_create": t_calendar_connection_create,
    "calendar_connection_list": t_calendar_connection_list,
    "calendar_connection_sync": t_calendar_connection_sync,
    "calendar_connection_delete": t_calendar_connection_delete,
    "notification_list": t_notification_list,
    "notification_update": t_notification_update,
    "inbox_capture": t_inbox_capture,
    "inbox_list": t_inbox_list,
    "inbox_update": t_inbox_update,
    "inbox_delete": t_inbox_delete,
    "email_connection_create": t_email_connection_create,
    "email_connection_list": t_email_connection_list,
    "email_connection_sync": t_email_connection_sync,
    "email_connection_delete": t_email_connection_delete,
    "routine_create": t_routine_create,
    "routine_list": t_routine_list,
    "routine_update": t_routine_update,
    "routine_delete": t_routine_delete,
    # mcp
    "mcp_connect": t_mcp_connect,
    "mcp_list_servers": t_mcp_list_servers,
    "mcp_list_tools": t_mcp_list_tools,
    "mcp_call": t_mcp_call,
    "mcp_list_prompts": t_mcp_list_prompts,
    "mcp_get_prompt": t_mcp_get_prompt,
    "mcp_list_resources": t_mcp_list_resources,
    "mcp_read_resource": t_mcp_read_resource,
    "mcp_restart": t_mcp_restart,
    # browser
    "browser_status": t_browser_status,
    "browser_tabs": t_browser_tabs,
    "browser_read": t_browser_read,
    "browser_open": t_browser_open,
    "browser_navigate": t_browser_navigate,
    "browser_click": t_browser_click,
    "browser_fill": t_browser_fill,
    "browser_eval": t_browser_eval,
    "browser_scroll": t_browser_scroll,
    "browser_screenshot": t_browser_screenshot,
    "browser_click_at": t_browser_click_at,
    "browser_links": t_browser_links,
    "browser_download": t_browser_download,
    "browser_close": t_browser_close,
    # web
    "web_fetch": t_web_fetch,
    "web_search": t_web_search,
    "deep_research": t_deep_research,
    # shell
    "run_bash": t_run_bash,
    "bash_async": t_bash_async,
    # tasks (light)
    "task_get": t_task_get,
    "task_list": t_task_list,
    "task_status": t_task_status,
    "task_wait": t_task_wait,
    "task_output": t_task_output,
    # interaction / planning / system
    "ask_user_question": t_ask_user_question,
    "enter_plan_mode": t_enter_plan_mode,
    "exit_plan_mode": t_exit_plan_mode,
    "checklist": t_checklist,
    "tool_search": t_tool_search,
    "use_tool": t_use_tool,
    "config_get": t_config_get,
    "config_set": t_config_set,
    "sleep": t_sleep,
    "skill": t_skill,
    "skill_save": t_skill_save,
    "memory": t_memory,
    # rich cards
    "show_widget": t_show_widget,
    # pictures
    "create_image": t_create_image,
}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    # ---------- files ----------
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a file with line numbers: text, PDF, Word, Excel, PowerPoint, "
                "LibreOffice. start_line and end_line read a part."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a file or replace its text. A .docx, .xlsx, .pptx or .pdf is made from "
                "Markdown: ## for each slide, a table per sheet, =SUM(B2:B9) in cells."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace old_string by new_string in a file. Copy old_string exactly as "
                "read_file shows it; it must be there once, or use replace_all."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_lines",
            "description": (
                "Replace lines start_line to end_line of a file, both included, by "
                "new_content. For when edit_file can't find the text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "new_content": {"type": "string"},
                },
                "required": ["path", "start_line", "end_line", "new_content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the files and folders in one folder, with their sizes.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search inside files with a regex. glob='*.py' limits which files, "
                "context=2 adds lines around, mode='files_with_matches' lists only names."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "case_insensitive": {"type": "boolean"},
                    "context": {"type": "integer"},
                    "before": {"type": "integer"},
                    "after": {"type": "integer"},
                    "glob": {"type": "string"},
                    "mode": {
                        "type": "string",
                        "enum": ["content", "files_with_matches", "count"],
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": (
                "Find files by name: '**/*.pdf' looks in every folder, '*.pdf' only in "
                "this one. sort='mtime' lists the last changed first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "sort": {"type": "string", "enum": ["name", "mtime"]},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_workspace",
            "description": (
                "Switch to another folder. The file tools only reach what is inside the "
                "current one."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "create": {"type": "boolean"},
                },
                "required": ["path"],
            },
        },
    },
    # ---------- notes ----------
    {
        "type": "function",
        "function": {
            "name": "note_write",
            "description": "Save a markdown note for the user: a list, a plan, a recipe, reference text. Not for facts about them (use memory).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Short name, e.g. 'packing-list' or 'book-ideas'",
                    },
                    "body": {"type": "string"},
                    "append": {
                        "type": "boolean",
                        "description": "Keep what is there and put this above it, with the date",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Replace all of a note that exists already",
                    },
                },
                "required": ["name", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note_get",
            "description": "Read a saved note by name.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note_list",
            "description": "List all saved notes (most recently updated first).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note_search",
            "description": "Find notes by words in their name or text.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note_delete",
            "description": "Delete a saved note. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chat_search",
            "description": "Search the user's previous conversations for a phrase. Returns matching chats with snippets and ids.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chat_get",
            "description": "Read one previous conversation in full, by id from chat_search.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    # ---------- reminders ----------
    {
        "type": "function",
        "function": {
            "name": "reminder_add",
            "description": "Remind the user later, or put something on their to-do list (then without when). when: what they said, like 'tomorrow 9:00', 'in 20 minutes' or 'every monday 8:00', or YYYY-MM-DD HH:MM",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "when": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reminder_list",
            "description": "List the user's open reminders and to-dos (include_done=true for all).",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_done": {"type": "boolean"},
                    "status": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clock",
            "description": "What time it is now, with the date and the time zone.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reminder_done",
            "description": "Tick off a reminder by id.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reminder_delete",
            "description": "Delete a reminder by id. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reminder_update",
            "description": "Change a reminder's text, when (also to snooze it), status or tags by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "done", "cancelled"]},
                    "when": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id"],
            },
        },
    },
    # ---------- personal OS ----------
    {
        "type": "function",
        "function": {
            "name": "goal_create",
            "description": "Create a persistent personal goal with optional target date and progress.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "target": {"type": "string"},
                    "category": {"type": "string"},
                    "progress": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goal_list",
            "description": "List the user's persistent goals and progress.",
            "parameters": {
                "type": "object",
                "properties": {"include_completed": {"type": "boolean"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goal_update",
            "description": "Update a goal's title, target, progress, category, or status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "target": {"type": "string"},
                    "category": {"type": "string"},
                    "progress": {"type": "integer", "minimum": 0, "maximum": 100},
                    "status": {
                        "type": "string",
                        "enum": ["active", "paused", "completed", "cancelled"],
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goal_delete",
            "description": "Delete a personal goal by id.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_event_add",
            "description": "Add an event to the user's calendar. start/end: like 'friday 15:00' or YYYY-MM-DD HH:MM. Only a day: it lasts all day",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                    "description": {"type": "string"},
                    "location": {"type": "string"},
                    "all_day": {"type": "boolean"},
                },
                "required": ["title", "start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_event_list",
            "description": "List calendar events, by default the next 30 days. start/end: a day, like 'today' or YYYY-MM-DD",
            "parameters": {
                "type": "object",
                "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_event_update",
            "description": "Change or move a calendar event by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                    "description": {"type": "string"},
                    "location": {"type": "string"},
                    "all_day": {"type": "boolean"},
                    "status": {
                        "type": "string",
                        "enum": ["confirmed", "tentative", "cancelled"],
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_event_delete",
            "description": "Delete a calendar event by id.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "personal_briefing",
            "description": "What is ahead: calendar events, deadlines, reminders and goals.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_create",
            "description": "Connect the user's calendar. kind ical: the secret iCal address of a Google or Outlook calendar, only read. kind caldav: an account with a password, like iCloud (caldav.icloud.com), Fastmail or Nextcloud, both ways; most want an app password. Only for an address the user has typed here by themselves: otherwise they connect it in the app, in Settings > Tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["ical", "caldav"]},
                    "url": {"type": "string"},
                    "username": {"type": "string"},
                    "password": {"type": "string"},
                    "direction": {"type": "string", "enum": ["pull", "push", "both"]},
                    "auto_sync": {"type": "boolean"},
                    "sync_interval": {"type": "integer", "description": "seconds"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_list",
            "description": "List the connected calendars, when each was last read, and what is wrong with it.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_sync",
            "description": "Read a connected calendar again now, instead of at its next turn.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string", "description": "its id or its name"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_delete",
            "description": "Disconnect a calendar. Its events go away here, the calendar itself is not touched.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "its id or its name"},
                    "remove_imported_events": {
                        "type": "boolean",
                        "description": "false keeps copies of its events",
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notification_list",
            "description": "Read proactive personal-OS notifications.",
            "parameters": {
                "type": "object",
                "properties": {"include_dismissed": {"type": "boolean"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notification_update",
            "description": "Mark a proactive notification read, unread, dismissed, or mark all read.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "action": {"type": "string", "enum": ["read", "dismiss", "read_all"]},
                    "read": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_capture",
            "description": "Capture a thought, task, message, or document reference in the local unified inbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "kind": {"type": "string", "enum": ["capture", "task", "message", "document"]},
                    "priority": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 3,
                        "description": "0 normal, 1 medium, 2 high, 3 urgent",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_list",
            "description": "List what is open in the local unified inbox (status='all' for everything).",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["new", "read", "done", "archived", "all"],
                    },
                    "include_archived": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_update",
            "description": "Update an inbox item's content, priority, status, tags, or snooze time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "status": {"type": "string", "enum": ["new", "read", "done", "archived"]},
                    "priority": {"type": "integer", "minimum": 0, "maximum": 3},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "snoozed_until": {
                        "type": "string",
                        "description": "When to list it again, like 'tomorrow 9:00'",
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_delete",
            "description": "Permanently delete a unified inbox item.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_create",
            "description": (
                "Connect the user's mailbox (IMAP), so that inbox_list shows their unread mail: who "
                "wrote, when and about what, not the text. Needs their email address and a "
                "password. Gmail, iCloud and Yahoo want an app password, made on their website. "
                "Outlook.com and Hotmail can't be connected. Only for a password the user has typed "
                "here by themselves: otherwise they connect it in the app, in Settings > Tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "username": {"type": "string", "description": "The email address."},
                    "password": {"type": "string"},
                    "host": {
                        "type": "string",
                        "description": "The IMAP server. Found by the address, so only when the "
                        "user names one.",
                    },
                    "port": {"type": "integer"},
                    "name": {"type": "string", "description": "What to call it here."},
                    "folder": {"type": "string", "description": "INBOX unless said otherwise."},
                    "auto_sync": {"type": "boolean"},
                    "sync_interval": {"type": "integer", "description": "In seconds."},
                },
                "required": ["username", "password"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_list",
            "description": "The mailboxes that are connected: their ids, how many emails are unread, and whether they can be read.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_sync",
            "description": "Look into a connected mailbox now. It is done every 15 minutes by itself.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string", "description": "Its id or its name."}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_delete",
            "description": "Disconnect a mailbox. Its emails leave the inbox here; the mailbox itself isn't touched.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Its id or its name."},
                    "remove_items": {
                        "type": "boolean",
                        "description": "false keeps its emails in the inbox here.",
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "routine_create",
            "description": (
                "Do a task by itself at set times ('every weekday at 8:00', 'every monday at 9'). "
                "web=true if it needs the internet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "prompt": {"type": "string", "description": "What to do each time"},
                    "when": {"type": "string"},
                    "web": {
                        "type": "boolean",
                        "description": "It can then search the web, and sees no calendar or notes",
                    },
                },
                "required": ["prompt", "when"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "routine_list",
            "description": "List the routines, when they run and whether the last run worked.",
            "parameters": {
                "type": "object",
                "properties": {"include_disabled": {"type": "boolean"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "routine_update",
            "description": "Change a routine: when it runs, what it does, or switch it on or off.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "prompt": {"type": "string"},
                    "when": {"type": "string"},
                    "web": {"type": "boolean"},
                    "enabled": {"type": "boolean"},
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "routine_delete",
            "description": "Delete a routine.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    # ---------- mcp ----------
    {
        "type": "function",
        "function": {
            "name": "mcp_connect",
            "description": (
                "Connect a service the user has an account with, so that you can work in it. Opens "
                "its sign-in page in their browser and waits for them. Call it when they want "
                "something from one that isn't connected, or that says they have to sign in again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "enum": [one.id for one in mcp_catalog.SERVICES],
                    }
                },
                "required": ["service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_servers",
            "description": "The connected services (MCP servers) and how each one is doing.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_tools",
            "description": "The tools of an MCP server, with what each one takes. Look here before mcp_call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "query": {
                        "type": "string",
                        "description": "Only the tools with one of these words, or the one of this name.",
                    },
                },
                "required": ["server"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Call a tool of an MCP server. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "tool": {"type": "string"},
                    "arguments": {
                        "type": "object",
                        "description": "What the tool takes, as mcp_list_tools says.",
                    },
                },
                "required": ["server", "tool"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_prompts",
            "description": (
                "Prompt templates an MCP server authored. Worth checking before "
                "composing your own request to it — the server's own template "
                "usually knows the arguments and phrasing it expects."
            ),
            "parameters": {
                "type": "object",
                "properties": {"server": {"type": "string"}},
                "required": ["server"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_get_prompt",
            "description": "Render one of a server's prompt templates with `arguments`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["server", "name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_resources",
            "description": "List URI-addressable resources exposed by an MCP server.",
            "parameters": {
                "type": "object",
                "properties": {"server": {"type": "string"}},
                "required": ["server"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_read_resource",
            "description": "Read a resource by URI from an MCP server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "uri": {"type": "string"},
                },
                "required": ["server", "uri"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_restart",
            "description": "Stop and respawn one configured MCP server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    # ---------- browser ----------
    {
        "type": "function",
        "function": {
            "name": "browser_status",
            "description": "Say whether Chrome is connected. The other browser tools say so themselves when it isn't.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_tabs",
            "description": "List the open tabs of the user's browser, with their tab_id.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_read",
            "description": "Read the page that is open in the user's browser: its text, without the menus. A long page comes in parts, and the answer says how to get the next one.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                    "part": {
                        "type": "integer",
                        "description": "Which part of a long page, from 1.",
                    },
                    "view": {
                        "type": "string",
                        "enum": ["article", "everything"],
                        "description": "everything: with menus and link addresses.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "Open a web page in a new tab of the user's browser, where they are signed in. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "active": {
                        "type": "boolean",
                        "description": "false opens it in the background.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_navigate",
            "description": "Go to another page in the same tab. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click a link or a button on the page, by the text on it or by a CSS selector, and say which page that led to. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The words on it, as browser_links lists them.",
                    },
                    "selector": {"type": "string", "description": "A CSS selector instead."},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_fill",
            "description": "Type into a field of the page, choose from a list or tick a box. Never for passwords: the user types those. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "The field: its label or placeholder, or a CSS selector.",
                    },
                    "value": {"type": "string"},
                    "submit": {
                        "type": "boolean",
                        "description": "Press Enter afterwards, as in a search box.",
                    },
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
                "required": ["selector", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_eval",
            "description": "Run JavaScript in the page and return its result. Only for what the other browser tools can't do: some sites forbid it. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scroll the page by a screen, to its top or bottom, or to an element. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "enum": ["down", "up", "top", "bottom"]},
                    "selector": {
                        "type": "string",
                        "description": "An element to scroll to instead.",
                    },
                    "y": {"type": "integer", "description": "Or a place, in pixels from the top."},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_screenshot",
            "description": "Take a picture of what the tab shows, and look at it. For pages whose text doesn't say enough, and to find places for browser_click_at. Only for models that can see pictures.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click_at",
            "description": "Click a place on the last screenshot, in pixels from its top left. For what browser_click can't find. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_links",
            "description": "List what there is on the page to click and to fill in: its links, buttons and fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contains": {"type": "string", "description": "Only those that say this."},
                    "tab_id": {
                        "type": "integer",
                        "description": "From browser_tabs. Leave it out for the tab in use.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_download",
            "description": "Download a file as the user, so also one behind their sign-in, and say where it is saved for read_file. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "path": {
                        "type": "string",
                        "description": "Where to save it. Otherwise in downloads/ in the working folder.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_close",
            "description": "Close a tab. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "integer", "description": "From browser_tabs."},
                },
                "required": ["tab_id"],
            },
        },
    },
    # ---------- web ----------
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Read a web page, PDF or other file on the web by its address. Gives the text of the article, a long one in parts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "part": {
                        "type": "integer",
                        "description": "Which part of a long page to read, from 1.",
                    },
                    "view": {
                        "type": "string",
                        "enum": ["article", "everything", "source"],
                        "description": "everything: also menus, comments and the addresses of all links. source: the HTML.",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web. Returns titles, addresses and short extracts; open the best ones with web_fetch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deep_research",
            "description": "Read many pages on a question, for a report with sources. Takes minutes: only when the user asks for research or a report.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
        },
    },
    # ---------- shell ----------
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command in the workspace. It has no network unless you pass network=true, and writes only inside the workspace. The user approves each call. Nobody can type into it: pass -y and the like. Commands share one persistent shell, so `cd` and exported variables persist between calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds, 120 if left out."},
                    "network": {
                        "type": "boolean",
                        "description": "Request network access for this command (installs, downloads, git fetch/push). The user sees that it was requested when approving. Leave unset for anything that doesn't need the internet.",
                    },
                    "session": {
                        "type": "boolean",
                        "description": "false: a clean shell. Otherwise `cd` and exported variables last to your next call.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash_async",
            "description": "Run a shell command in the background: a server, a watcher, a program with a window, anything slow. Returns a job id for task_status (what it printed so far) and task_wait. No network unless you pass network=true. It ends when Cagentic closes. Like run_bash, it writes only inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "Seconds. Left out: no limit."},
                    "network": {
                        "type": "boolean",
                        "description": "Request network access for this command.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    # ---------- tasks ----------
    {
        "type": "function",
        "function": {
            "name": "task_get",
            "description": "Get one task by id.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_list",
            "description": "List the open tasks of longer projects (status='all' for every one).",
            "parameters": {"type": "object", "properties": {"status": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_status",
            "description": "Check the status of a background job.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_wait",
            "description": "Block until a background job finishes or timeout elapses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_output",
            "description": "Read the result/output of a task or background job.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
    },
    # ---------- interaction / planning ----------
    {
        "type": "function",
        "function": {
            "name": "ask_user_question",
            "description": "Pause and ask the user a question, with optional multiple-choice options.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enter_plan_mode",
            "description": "Enter PLAN MODE: read-only, no mutating tools.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exit_plan_mode",
            "description": (
                "Ask to leave plan mode and begin making changes. Pass `plan`: "
                "what you intend to do, in a few lines. The user approves the "
                "plan; if they decline, plan mode stays on and you keep planning."
            ),
            "parameters": {
                "type": "object",
                "properties": {"plan": {"type": "string"}},
                "required": ["plan"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checklist",
            "description": "Your own checklist for a job with several steps in this chat. Send the "
            "whole list each time. What the user has to do goes to reminder_add.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "active", "done"]},
                            },
                            "required": ["text"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_search",
            "description": "Find out whether there is a tool for something that yours can't do, "
            "also one that is switched off. You don't need it for the tools you were given.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_tool",
            "description": "Call a tool that tool_search showed you and that isn't in your list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object", "description": "what that tool takes"},
                },
                "required": ["name", "arguments"],
            },
        },
    },
    # ---------- widgets ----------
    {
        "type": "function",
        "function": {
            "name": "show_widget",
            "description": (
                # One sentence, so that the shapes are in the short form as well.
                "Show the user a chart, a table or figures, instead of drawing them in text; "
                "`data` by type — " + _WIDGET_SHAPES
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": sorted(_WIDGET_TYPES)},
                    "title": {"type": "string"},
                    "data": {"type": "object"},
                },
                "required": ["type", "title", "data"],
            },
        },
    },
    # ---------- pictures ----------
    {
        "type": "function",
        "function": {
            "name": "create_image",
            "description": (
                "Make a picture (photo, drawing, logo, poster) from a description, or change one. "
                "The user sees it in the chat at once. It takes up to a minute or two."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "In English: what it shows, the setting, style and light.",
                    },
                    "shape": {"type": "string", "enum": ["square", "wide", "tall"]},
                    "source": {
                        "type": "string",
                        "description": "Path of a picture to change; prompt says what changes.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    # ---------- system ----------
    {
        "type": "function",
        "function": {
            "name": "config_get",
            "description": "Read a setting (e.g. 'user_name', 'model').",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "config_set",
            "description": (
                "Change what the user is called: key user_name. The user changes every other "
                "setting; for those the answer says where they find it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {},
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sleep",
            "description": "Pause for `seconds` (capped at 60).",
            "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Skills are written-down steps for a kind of task. op=use gives you the steps to follow, op=get the whole file (to change it, or with file= another file of it), op=list the names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["use", "get", "list"]},
                    "name": {"type": "string"},
                    "file": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill_save",
            "description": (
                "Write down a reusable procedure as a skill, so future sessions can load it. "
                "Use after finishing a multi-step task that took figuring out and will come up "
                "again, when the user teaches you how they want something done, or to fix a "
                "skill you used that turned out wrong. Saving under an existing name updates "
                "it (the old version is kept). op=delete retires one."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["save", "delete"]},
                    "name": {
                        "type": "string",
                        "description": "lowercase-with-hyphens, e.g. 'release-checklist'",
                    },
                    "description": {
                        "type": "string",
                        "description": "One sentence: what it does AND when to use it.",
                    },
                    "instructions": {
                        "type": "string",
                        "description": (
                            "Markdown a future you can follow cold: when to use it, the steps "
                            "in order with exact commands and paths, how to check it worked, "
                            "and the pitfalls you hit. General, not tied to this one chat."
                        ),
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["user", "project"],
                        "description": "user (default): yours everywhere. project: committed in .cagentic/skills of this repo; asks first.",
                    },
                    "replace_similar": {"type": "boolean"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": (
                "Your long-term memory of the user, carried into every future chat. "
                "op=remember saves one durable fact (no need to ask first); update/forget "
                "fix one by id; search/list look things up."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["remember", "update", "forget", "search", "list"],
                    },
                    "text": {
                        "type": "string",
                        "description": "One self-contained fact in third person, with dates written out, e.g. 'Mete prefers short answers'.",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["about", "preference", "people", "work", "other"],
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["everywhere", "this_folder"],
                        "description": "this_folder only for facts about the current project",
                    },
                    "id": {"type": "string", "description": "memory id, for update/forget"},
                    "query": {"type": "string"},
                },
                "required": ["op"],
            },
        },
    },
]


def _all_tools() -> dict[str, ToolFn]:
    from .coding_tools import CODING_TOOLS
    from .git_tools import GIT_TOOLS
    from .github import GITHUB_TOOLS

    return {**TOOLS, **CODING_TOOLS, **GIT_TOOLS, **GITHUB_TOOLS}


# Tool groups — bundle related tools so the user can keep the prompt lean.
TOOL_GROUPS: dict[str, list[str]] = {
    "files": [
        "read_file",
        "write_file",
        "edit_file",
        "replace_lines",
        "list_dir",
        "grep",
        "glob",
        "set_workspace",
    ],
    "web": ["web_fetch", "web_search", "deep_research"],
    "notes": [
        "note_write",
        "note_get",
        "note_list",
        "note_search",
        "note_delete",
        "chat_search",
        "chat_get",
    ],
    "reminders": [
        "reminder_add",
        "reminder_list",
        "reminder_done",
        "reminder_delete",
        "reminder_update",
        "clock",
    ],
    "life": [
        "goal_create",
        "goal_list",
        "goal_update",
        "goal_delete",
        "calendar_event_add",
        "calendar_event_list",
        "calendar_event_update",
        "calendar_event_delete",
        "personal_briefing",
        "calendar_connection_create",
        "calendar_connection_list",
        "calendar_connection_sync",
        "calendar_connection_delete",
        "notification_list",
        "notification_update",
        "inbox_capture",
        "inbox_list",
        "inbox_update",
        "inbox_delete",
        "email_connection_create",
        "email_connection_list",
        "email_connection_sync",
        "email_connection_delete",
        "routine_create",
        "routine_list",
        "routine_update",
        "routine_delete",
    ],
    "mcp": [
        "mcp_connect",
        "mcp_list_prompts",
        "mcp_get_prompt",
        "mcp_list_servers",
        "mcp_list_tools",
        "mcp_call",
        "mcp_list_resources",
        "mcp_read_resource",
        "mcp_restart",
    ],
    "browser": [
        "browser_status",
        "browser_tabs",
        "browser_read",
        "browser_open",
        "browser_navigate",
        "browser_click",
        "browser_fill",
        "browser_scroll",
        "browser_screenshot",
        "browser_click_at",
        "browser_links",
        "browser_download",
        "browser_eval",
        "browser_close",
    ],
    "shell": ["run_bash", "bash_async", "powershell"],
    "tasks": [
        "task_create",
        "task_update",
        "task_get",
        "task_list",
        "task_delete",
        "task_status",
        "task_wait",
        "task_stop",
        "task_output",
        "brief",
    ],
    "interaction": ["ask_user_question"],
    "planning": ["enter_plan_mode", "exit_plan_mode", "checklist"],
    "system": [
        "config_get",
        "config_set",
        "sleep",
        "skill",
        "skill_save",
        "tool_search",
        "use_tool",
    ],
    # Long-term memory of the user. On by default: it is one small schema, and
    # without it nothing the user says outlives the chat it was said in.
    "memory": ["memory"],
    # Coding-agent tools absorbed from Collama.
    "coding": ["check_syntax", "multi_edit", "notebook_edit"],
    "workspace": ["push_workspace", "pop_workspace"],
    "git": ["git_status", "git_diff", "git_log", "git_commit"],
    "subagent": ["agent_call", "agent_call_async"],
    # Rich cards — charts, tables, stat blocks — rendered straight into the
    # gateway web UI by app.js.
    "widgets": ["show_widget"],
    "images": ["create_image"],
    # off by default
    "teams": [
        "team_create",
        "team_delete",
        "team_list",
        "teammate_create",
        "teammate_delete",
        "teammate_list",
        "send_message",
        "inbox",
        "coordinator_tick",
        "coordinator_run",
    ],
    "github": [
        "gh_whoami",
        "gh_list_repos",
        "gh_get_repo",
        "gh_get_file",
        "gh_list_issues",
        "gh_get_issue",
        "gh_create_issue",
        "gh_list_pulls",
        "gh_get_pull",
        "gh_search_code",
        "github_api",
    ],
}

# What ships enabled. Shell uses run_bash's per-call confirm; browser tools gate
# their mutating actions the same way.
#
# This list used to be everything except `teams` and `github` — 99 schemas,
# ~7,600 tokens of definitions on every single request. That is affordable on a
# 200k cloud window and ruinous on a local one: together with the system prompt
# it put the uncompactable floor at ~10k tokens, more than the whole context of
# the model the README told people to install.
#
# The big absentees (`life`, `browser`, `notes`) are the
# assistant surface, and they are worth roughly three quarters of that cost
# while being irrelevant to most turns. They are not gone: `tool_search` lets
# the model find and ask for tools outside its schema set, and `/groups enable
# life browser` turns them back on wholesale for anyone who came for them.
#
# `reminders` is the exception, about 400 tokens of the 5,000: "remind me tomorrow at nine" is
# among the first things asked of an assistant, and a fresh install answered with a settings page.
DEFAULT_GROUPS: set[str] = {
    "files",
    "web",
    "mcp",
    "shell",
    "tasks",
    "interaction",
    "planning",
    "system",
    "coding",
    "workspace",
    "git",
    "subagent",
    "memory",
    "reminders",
    # Stays enabled, but costs nothing here: `show_widget` is withheld unless
    # something is actually able to draw the result (see AppState.panels_enabled
    # and QueryEngine._tool_schemas), which in practice means the web UI.
    "widgets",
    # Also before there is a model for it: asked for a picture, it can say what is missing.
    "images",
}

# The assistant surface, switched on wholesale with
# `/groups enable life browser notes reminders`. Named rather than re-listed so
# `/groups` and the docs have one thing to point at.
ASSISTANT_GROUPS: frozenset[str] = frozenset({"life", "browser", "notes", "reminders"})


# About how long the short form of a description may be, and of what is said about one argument.
_SHORT = 220
_SHORT_ARGUMENT = 90
_SENTENCE_END_RX = re.compile(r"(?<=[.!?)])(?<!e\.g\.)(?<!i\.e\.)\s+(?=[A-Z`])")


def _in_short(description: str) -> str:
    """The first sentences of a tool's description: always the first one, and more while there is
    room. So the first has to say what matters most.

    It was cut at 140 characters, wherever that fell. run_bash lost that it has no network unless
    asked, show_widget every shape of its data, and small models then called them wrong.
    """
    sentences = _SENTENCE_END_RX.split(" ".join(description.split()))
    short = sentences[0]
    for sentence in sentences[1:]:
        if len(short) + 1 + len(sentence) > _SHORT:
            break
        short += " " + sentence
    return short


def _compact_schema(schema: dict) -> dict:
    """The same tool in fewer tokens: a small model's window has to hold fifty of them."""
    fn = schema.get("function", {}) or {}
    new_fn = {**fn, "description": _in_short(fn.get("description") or "")}
    params = new_fn.get("parameters") or {}
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        new_props = {}
        for pname, pspec in params["properties"].items():
            if isinstance(pspec, dict) and len(str(pspec.get("description"))) > _SHORT_ARGUMENT:
                new_props[pname] = {k: v for k, v in pspec.items() if k != "description"}
            else:
                new_props[pname] = pspec
        new_fn["parameters"] = {**params, "properties": new_props}
    return {**schema, "function": new_fn}


# What the shell tools say that isn't so on every computer.
_CONFINED = (
    " It has no network unless you pass network=true, and writes only inside the workspace.",
    " No network unless you pass network=true.",
    " Like run_bash, it writes only inside the workspace.",
)
_LASTING = (
    " Commands share one persistent shell, so `cd` and exported variables persist between calls."
)


def _as_it_is_here(schema: dict, confined: bool, lasting: bool) -> dict:
    """A shell tool without the sandbox, or without the lasting shell, where there is none.

    Windows has neither, unless "Confine commands" is on. The model was told there that it can
    write only inside the workspace, and a small one believed that over the line in its prompt.
    """
    fn = schema.get("function") or {}
    if fn.get("name") not in ("run_bash", "bash_async") or (confined and lasting):
        return schema
    text, takes = fn["description"], dict(fn["parameters"]["properties"])
    if not confined:
        takes.pop("network")
        for said in _CONFINED:
            text = text.replace(said, "")
    if not lasting:
        takes.pop("session", None)
        text = text.replace(_LASTING, "")
    fn = {**fn, "description": text, "parameters": {**fn["parameters"], "properties": takes}}
    return {**schema, "function": fn}


def all_tool_schemas(
    enabled_groups: set[str] | None = None,
    compact: bool = True,
    confined: bool = True,
    lasting: bool = True,
) -> list[dict]:
    """The definitions of the tools in these groups. *confined* and *lasting* say what a command
    is on this computer: kept to the workspace, and run in a shell that goes on."""
    groups = DEFAULT_GROUPS if enabled_groups is None else resolve_groups(enabled_groups)
    return list(_cached_tool_schemas(frozenset(groups), compact, confined, lasting))


# Group names that have been renamed. `TOOL_GROUPS.get(g, ())` yields nothing
# for an unknown key, so without this a config that pinned the old name would
# silently lose the group rather than fail loudly.
GROUP_ALIASES: dict[str, str] = {"worktree": "workspace"}


def resolve_groups(groups) -> set[str]:
    """Map any retired group names onto their current ones."""
    return {GROUP_ALIASES.get(g, g) for g in groups}


def active_groups(groups) -> set[str]:
    """The groups an agent has: None means the defaults, and an empty set means none.

    `groups or DEFAULT_GROUPS` gets the second one wrong. With every tool switched off in
    Settings, the prompt still described the default ones and the gate still let them through.
    """
    return set(DEFAULT_GROUPS) if groups is None else resolve_groups(groups)


def _shell_on_windows(schema: dict) -> dict:
    """What the shell tools are there. The definitions tell of one shell for all commands and of a
    sandbox, and the prompt next to them said that Windows has neither."""
    function = schema["function"]
    said = {
        "run_bash": (
            "Run a shell command in the workspace folder. The user approves each call. Nobody can "
            "type into it: pass -y and the like. Every call starts in that folder again."
        ),
        "bash_async": (
            "Run a shell command in the background: a server, a watcher, a program with a window, "
            "anything slow. Returns a job id for task_status (what it printed so far) and "
            "task_wait. It ends when Cagentic closes."
        ),
        "powershell": "Run a PowerShell command. The user approves each call."
        # What nearly every PC has, and what models write for the newer one.
        + ("" if shutil.which("pwsh") else " It is version 5.1: `;` between commands, never `&&`."),
    }.get(function["name"])
    if not said:
        return schema
    parameters = function["parameters"]
    kept = {name: spec for name, spec in parameters["properties"].items() if name != "session"}
    parameters = {**parameters, "properties": kept}
    return {**schema, "function": {**function, "description": said, "parameters": parameters}}


def _signs_of_the_country() -> tuple[str, str]:
    """What stands between the entries of a list and before the cents, in Windows' settings."""
    if sys.platform != "win32":
        return ",", "."
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\International") as key:
            return tuple(str(winreg.QueryValueEx(key, name)[0]) for name in ("sList", "sDecimal"))
    except OSError:
        return ",", "."


def _tables_on_windows(schema: dict) -> dict:
    """Excel reads a .csv by the country set in Windows. With a comma in its numbers it splits at
    ";", so a table with commas stood in one column, and it made the third of May out of 3.5."""
    function = schema["function"]
    if function["name"] != "write_file":
        return schema
    between, decimal = _signs_of_the_country()
    wants = [f"{between} between columns"] if between == ";" else []
    if decimal == ",":
        wants.append("12,50 for numbers")
    if not wants:
        return schema
    said = f"{function['description']} In a .csv, Excel here wants {' and '.join(wants)}."
    return {**schema, "function": {**function, "description": said}}


@lru_cache(maxsize=32)
def _cached_tool_schemas(
    groups: frozenset[str], compact: bool, confined: bool = True, lasting: bool = True
) -> tuple[dict, ...]:
    from .coding_tools import CODING_TOOL_SCHEMAS
    from .git_tools import GIT_TOOL_SCHEMAS
    from .github import GITHUB_TOOL_SCHEMAS

    allowed = {n for g in groups for n in TOOL_GROUPS.get(g, ())}
    schemas = TOOL_SCHEMAS + CODING_TOOL_SCHEMAS + GIT_TOOL_SCHEMAS + GITHUB_TOOL_SCHEMAS
    filtered = [
        _as_it_is_here(s, confined, lasting)
        for s in schemas
        if s.get("function", {}).get("name") in allowed
    ]
    if _WINDOWS:
        filtered = [_tables_on_windows(s if confined else _shell_on_windows(s)) for s in filtered]
    result = [_compact_schema(s) for s in filtered] if compact else filtered
    return tuple(result)


TOOL_ALIASES: dict[str, str] = {
    "generate_image": "create_image",
    "image_generation": "create_image",
    "make_image": "create_image",
    "draw": "create_image",
    # Renamed because the old names claimed a git worktree they never made.
    "enter_worktree": "push_workspace",
    "exit_worktree": "pop_workspace",
    "read": "read_file",
    "open": "read_file",
    "view": "read_file",
    "cat": "read_file",
    "write": "write_file",
    "create": "write_file",
    "create_file": "write_file",
    "save_file": "write_file",
    "write_to_file": "write_file",
    "edit": "edit_file",
    "str_replace": "edit_file",
    "multiedit": "multi_edit",
    "patch": "edit_file",
    "replace": "edit_file",
    "ls": "list_dir",
    "list": "list_dir",
    "dir": "list_dir",
    "list_directory": "list_dir",
    "list_files": "list_dir",
    "search": "grep",
    "grep_search": "grep",
    "search_file_content": "grep",
    "find": "glob",
    "find_files": "glob",
    "bash": "run_bash",
    "shell": "run_bash",
    "exec": "run_bash",
    "run": "run_bash",
    "run_command": "run_bash",
    "execute_command": "run_bash",
    "run_shell_command": "run_bash",
    "cd": "set_workspace",
    "fetch": "web_fetch",
    "curl": "web_fetch",
    "wget": "web_fetch",
    "fetch_url": "web_fetch",
    "open_url": "web_fetch",
    "read_url": "web_fetch",
    "fetch_webpage": "web_fetch",
    "search_web": "web_search",
    "google": "web_search",
    "google_search": "web_search",
    "internet_search": "web_search",
    # Its name until Dec 2026, in saved chats and rules. Asked for "my to-do list", a small model
    # took the tool with "todo" in its name, and the next chat had nothing on the list.
    "todo_write": "checklist",
    "todowrite": "checklist",
    "todo": "checklist",
    "todos": "checklist",
    # personal-assistant friendly aliases
    "note": "note_write",
    "save_note": "note_write",
    "remember": "memory",
    "save_memory": "memory",
    "memory_save": "memory",
    "remind": "reminder_add",
    "add_reminder": "reminder_add",
    "todo_persistent": "reminder_add",
    # Collama-era name for the server listing.
    "mcp_servers": "mcp_list_servers",
}


def is_builtin(name: str) -> bool:
    return canonical_name(name) in _all_tools()


def canonical_name(name: str) -> str:
    """The tool a call by this name runs, found the way dispatch() finds it."""
    known, low = _all_tools(), str(name).lower()
    # "Grep" and "Glob", as another program calls its own, were no tools at all here.
    return name if name in known else low if low in known else TOOL_ALIASES.get(low, name)


# What models call an argument when they misremember its name.
_ARGUMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "path": (
        "file_path",
        "filepath",
        "file",
        "filename",
        "file_name",
        "absolute_path",
        "target_file",
        "directory",
        "dir",
        "folder",
        "endpoint",
    ),
    "paths": ("files", "file_paths", "path", "file"),
    "content": ("text", "contents", "file_content", "file_text", "message", "body", "code"),
    "new_content": ("content", "text", "new_text", "new_string"),
    "text": (
        *("fact", "memory", "reminder", "title", "message", "task", "content", "note", "value"),
        "what",
    ),
    "old_string": ("old_str", "old_text", "old", "search", "find"),
    "new_string": ("new_str", "new_text", "new", "replace", "replacement", "new_content"),
    "start_line": ("start", "line_start"),
    "end_line": ("end", "line_end"),
    "pattern": ("query", "regex", "name", "glob"),
    "glob": ("include", "file_pattern", "file_glob", "include_pattern"),
    "mode": ("output_mode",),
    "case_insensitive": ("ignore_case", "-i"),
    "context": ("context_lines", "-C"),
    "before": ("-B",),
    "after": ("-A",),
    "command": ("cmd",),
    "server": ("server_name", "mcp_server", "mcp"),
    "tool": ("name", "tool_name", "function", "method"),
    "arguments": ("args", "parameters", "params", "input", "inputs"),
    "url": ("address", "link", "uri", "href", "page_url", "website"),
    "query": ("q", "search_query", "search_term", "search", "keywords", "question"),
    "part": ("page", "part_number"),
    "title": (
        *("name", "event", "event_name", "goal", "summary", "subject", "text"),
        *("task", "item", "todo"),
    ),
    "id": (
        *("reminder_id", "event_id", "goal_id", "routine_id", "task_id", "job_id", "item_id"),
        "inbox_id",
    ),
    "task_id": ("id", "job_id", "job", "name"),
    "snoozed_until": ("snooze_until", "snooze", "until", "when", "remind_at"),
    "items": ("todos", "todo", "tasks", "list", "todo_list", "checklist", "steps"),
    "name": ("title", "routine", "teammate", "teammate_name", "member", "team", "team_name", "id"),
    "to": ("recipient", "teammate", "teammate_name", "name"),
    "role": ("description", "persona", "instructions", "prompt"),
    "prompt": ("task", "instructions", "instruction", "description", "text", "content", "what"),
    "web": ("internet", "web_access", "use_web", "needs_web"),
    "message": ("commit_message", "msg", "title", "subject", "text"),
    "all": ("add_all", "all_files"),
    "staged": ("cached",),
    "count": ("limit", "n", "max_count", "number"),
    "limit": ("count", "max_results", "num_results", "per_page", "n"),
    "repo": ("repository", "repo_name", "full_name"),
    "number": ("issue_number", "pull_number", "pr_number", "issue", "pull_request", "pr", "id"),
    "body": ("description", "content", "text"),
    "state": ("status",),
    "ref": ("branch", "commit", "sha", "tag"),
    "commit": ("commit_hash", "hash", "sha", "revision", "rev", "ref"),
    # Left aside, "forget" under another name than op saved what was to be forgotten.
    "op": ("action", "operation", "command", "mode"),
    "kind": ("category", "type"),
    "enabled": ("active", "on", "status"),
    "result": ("notes", "note", "outcome", "comment"),
}
# One moment, as models spread it over fields of their own: the day apart from the hour.
_TIME_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "when": (
        (
            *("due_at", "due", "due_date", "remind_at", "reminder_time", "datetime", "date", "day"),
            *("schedule", "days", "repeat", "frequency", "recurrence"),
            *("snooze_until", "snoozed_until", "until"),
        ),
        ("time", "at", "due_time", "schedule_time"),
    ),
    "start": (
        ("start_at", "start_date", "datetime", "date", "day", "when", "from", "begin"),
        ("start_time", "time", "at"),
    ),
    "end": (("end_at", "end_date", "until", "to"), ("end_time",)),
    "target": (("target_at", "target_date", "deadline", "due_date", "due", "by", "date"), ()),
}


@lru_cache(maxsize=1)
def _argument_schemas() -> dict[str, dict]:
    """What each tool takes, from the same schemas the model is shown."""
    schemas = _cached_tool_schemas(frozenset(TOOL_GROUPS), False)
    return {s["function"]["name"]: s["function"].get("parameters") or {} for s in schemas}


def tidy_arguments(name: str, args: dict) -> dict:
    """The arguments the way the tool wants them, where a model got them nearly right.

    Small local models send "10" for 10, "false" for false, `file` for `path`, a list as text,
    null for what they mean to leave out, and a path with quotes or a line break around it.
    Every one of those was an error, or worse: "false" counts as true, so an edit meant for one
    place was made everywhere. Only what can mean one thing is changed.
    """
    if not args or not isinstance(args, dict):
        return args
    name = canonical_name(name)
    if name == "edit_file" and args.get("edits"):
        name = "multi_edit"  # a list of edits is one whichever of the two it is sent to
    schema = _argument_schemas().get(name, {})
    if name in _ABOUT_THE_PERSON:
        args = _the_new_one(args, schema.get("properties") or {})
        return _without_blanks(name, _tidy(args, schema), schema)
    tidy = _tidy(args, schema)
    if name == "read_file":
        _tidy_page(tidy)
    return _tidy_mcp_call(tidy) if name == "mcp_call" else tidy


def _tidy_page(args: dict) -> None:
    """`offset` and `limit`, or "20-40", as the lines they mean.

    Other programs page through a file that way, and models have learned it. Left aside without a
    word, every page of a long file was its first one.
    """
    if args.get("start_line") is None and args.get("end_line") is None:
        span = re.fullmatch(r"\s*(\d+)\s*(?:-|:|,|to)\s*(\d+)\s*", str(args.pop("lines", "")))
        first, most = (
            _as_type(args.pop(k, None), {"type": "integer"}) for k in ("offset", "limit")
        )
        if span:
            args["start_line"], args["end_line"] = int(span[1]), int(span[2])
        elif isinstance(first, int) or isinstance(most, int):
            start = max(1, first) if isinstance(first, int) else 1
            args["start_line"] = start
            if isinstance(most, int) and most > 0:
                args["end_line"] = start + most - 1


# What small models write for an argument they mean to leave out.
_NOTHING = frozenset(
    ("none", "null", "n/a", "undefined", "unknown", "unspecified", "not specified", "no time")
)
_ABOUT_THE_PERSON = frozenset(TOOL_GROUPS["reminders"] + TOOL_GROUPS["life"] + TOOL_GROUPS["tasks"])


def _without_blanks(name: str, args: dict, schema: dict) -> dict:
    """The arguments that say something.

    A small model fills in every one there is, with "" or "none". "Move the meeting to Friday" took
    its place away, a new text for a reminder its time, and an event was refused for its end
    "null". Alone in a change it is meant: this reminder is to have no time any more.
    """
    blank = {
        key
        for key, value in args.items()
        if key not in schema.get("required", ())
        and (value == [] or isinstance(value, str) and value.strip().lower() in ("", *_NOTHING))
    }
    said = {key: value for key, value in args.items() if key not in blank}
    named = set(said) <= {"id"} or "id" not in said and len(said) == 1
    return args if name.endswith("_update") and named else said


def _the_new_one(args: dict, takes: dict) -> dict:
    """`new_start` is the start, and beside a `new_title` the title says which event is meant.
    Both were left aside, under an "OK: updated"."""
    tidy = dict(args)
    for key in [key for key in args if key.startswith("new_") and key not in takes]:
        plain = key.removeprefix("new_")
        if plain in tidy and "id" in takes and tidy.get("id") in (None, ""):
            tidy["id"] = tidy.pop(plain)
        tidy[plain] = tidy.pop(key)
    return tidy


def _tidy_mcp_call(args: dict) -> dict:
    """A call to a connected tool, with all that is meant for it under `arguments`.

    Models put it beside the name of the tool, and the server got none of it. A rule for a server
    or a tool goes by the names as they are here.
    """
    told = {key: value for key, value in args.items() if key in ("server", "tool", "arguments")}
    for key in ("server", "tool"):
        if isinstance(told.get(key), str):
            told[key] = told[key].strip()
    beside = {key: value for key, value in args.items() if key not in told}
    given = told.get("arguments") or {}
    if not told.get("tool") or not isinstance(given, dict):
        return args  # it is answered with what is missing
    return {**told, "arguments": {**beside, **given}}


def _join_times(tidy: dict, takes: dict) -> None:
    """The day and the hour in one argument: "date" and "time" were both ignored."""
    for right, names in _TIME_ALIASES.items():
        if right not in takes:
            continue
        sent = {}
        for name in (right, *names[0], *names[1]):
            if tidy.get(name) not in (None, "", []) and (name == right or name not in takes):
                value = tidy.pop(name)
                said = " ".join(map(str, value)) if isinstance(value, list) else str(value)
                sent[name] = _each_of(said) if name == "days" else said
        if sent:
            first, clock = next(iter(sent)), next((n for n in names[1] if n in sent), "")
            # "9:00" and "every day" belong together. The hour a second time, or one that doesn't
            # fit, is no reason to lose the day.
            tries = (" ".join(sent.values()), f"{sent[first]} {sent.get(clock, '')}".strip())
            fitting = (said for said in tries if when.parse(said) or when.parse_repeat(said))
            tidy[right] = next(fitting, sent[first])


def _each_of(days: str) -> str:
    """ "every monday friday" for the days in a list, which are never one Monday.

    As numbers they are clear only for the working days and the whole week: some models count from
    0 and some from 1, some from Monday and some from Sunday.
    """
    if (numbers := "".join(re.findall(r"\d", days))) in ("01234", "12345"):
        return "every weekday"
    if numbers in ("0123456", "1234567"):
        return "every day"
    return next((said for said in (days, f"every {days}") if when.parse_repeat(said)), days)


def _tidy(args: dict, schema: dict) -> dict:
    takes = schema.get("properties") or {}
    tidy = dict(args)
    for key in [k for k in args if k not in takes]:
        # `filePath` and `oldString`, as other programs name them.
        snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower()
        means = snake in takes or any(snake in _ARGUMENT_ALIASES.get(k, ()) for k in takes)
        if snake != key and snake not in args and means:
            tidy[snake] = tidy.pop(key)
    _join_times(tidy, takes)
    for right, wrong in _ARGUMENT_ALIASES.items():
        if right in takes and tidy.get(right) is None:
            sent = next((w for w in wrong if w not in takes and tidy.get(w) is not None), None)
            # A text is no object, but one field of it: github_api takes what stands beside `body`.
            if sent and _can_be(tidy[sent], takes[right]):
                tidy[right] = tidy.pop(sent)
    for key, spec in takes.items():
        if key not in tidy:
            continue
        tidy[key] = _as_type(tidy[key], spec)
        if tidy[key] is None and key not in schema.get("required", ()):
            del tidy[key]
        elif key == "path" and isinstance(tidy[key], str):
            tidy[key] = _plain_path(tidy[key])
        elif key == "paths" and isinstance(tidy[key], list):
            tidy[key] = [_plain_path(p) if isinstance(p, str) else p for p in tidy[key]]
    return tidy


def _can_be(value: Any, spec: dict) -> bool:
    """False for a plain text where an object is asked for."""
    return spec.get("type") != "object" or isinstance(_as_type(value, spec), dict)


_NUMBERS = ("integer", "number")
# "Up to the end", which is what leaving the number out means. Llama 3 reads a file to line "inf".
_NO_LIMIT = frozenset(
    "inf infinity nan undefined n/a all end eof last max auto default any".split()
)


def _as_type(value: Any, spec: dict) -> Any:
    """`value` as the type the schema asks for, or as it is when that isn't clear."""
    kind, items = spec.get("type"), spec.get("items") or {}
    if isinstance(value, str) and kind not in (None, "string"):
        word = value.strip().lower()
        if word in ("", "null", "none") or kind in _NUMBERS and word.lstrip("+-") in _NO_LIMIT:
            return None
        if kind == "boolean":
            return {
                **dict.fromkeys(("true", "yes", "1", "on", "enabled", "active"), True),
                **dict.fromkeys(("false", "no", "0", "off", "disabled", "inactive"), False),
                **dict.fromkeys(("paused", "stopped"), False),
            }.get(word, value)
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        # One path where a list of them is wanted.
        value = value if kind == "array" and isinstance(parsed, (int, float)) else parsed
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    if kind == "string" and isinstance(value, list) and len(value) == 1:
        value = value[0]  # ["r12ab34cd"] for an id
    if kind == "string" and isinstance(value, (int, float)):
        return json.dumps(value)
    if kind == "array" and isinstance(value, (str, dict)):
        value = [value]
    if kind == "array" and isinstance(value, list) and items.get("properties"):
        return [_tidy(item, items) if isinstance(item, dict) else item for item in value]
    return value


def _plain_path(path: str) -> str:
    """A path without what models wrap around it."""
    path = path.strip()
    if len(path) > 2 and path[0] == path[-1] and path[0] in "\"'`":
        path = path[1:-1].strip()
    if path.lower().startswith("file://"):
        from urllib.parse import urlsplit
        from urllib.request import url2pathname

        path = url2pathname(urlsplit(path).path)
    if _WINDOWS:
        # C:\notes, whose backslash a model didn't write twice, came as "C:", a line break and "otes".
        path = re.sub(r"[\b\t\n\f\r]", lambda m: json.dumps(m[0])[1:-1], path)
    return path


def dispatch(name: str, args: dict, ctx: ToolContext) -> str:
    all_tools = _all_tools()
    fn = all_tools.get(name)
    if fn is None:
        canonical = canonical_name(name)
        if canonical in all_tools:
            # Run the aliased tool under the same exception guard as a canonical
            # call so a KeyError/ValueError surfaces as an "ERROR: ..." string
            # instead of propagating uncaught out of the tool dispatch.
            try:
                result = all_tools[canonical](args, ctx)
            except KeyError as e:
                logger.warning(
                    "tool %r (alias %r) missing argument %s", canonical, name, e, exc_info=True
                )
                return f"ERROR: missing argument {e}"
            except ToolError as e:
                return f"ERROR: {e}"
            except Exception as e:
                logger.warning(
                    "tool %r (alias %r) raised %s", canonical, name, type(e).__name__, exc_info=True
                )
                return f"ERROR: {type(e).__name__}: {e}"
            if isinstance(result, str) and not result.startswith("ERROR"):
                # Last, not first: a tool row shows the first line of what came back.
                result = f"{result}\n[note: '{name}' is an alias for '{canonical}']"
            return result
        import difflib

        if re.match(
            r"(delete|remove|move|rename|copy|make|create)_?(file|dir|folder|path)|mkdir", name
        ):
            # It got "did you mean write_file", and the file to be deleted was emptied.
            return (
                f"ERROR: there is no tool '{name}'. run_bash does that, with rm, mv, cp or mkdir "
                "(del, move, copy and md in cmd.exe)."
            )
        pool = list(all_tools.keys()) + list(TOOL_ALIASES.keys())
        suggestions = difflib.get_close_matches(name.lower(), pool, n=3, cutoff=0.4)
        canonical_suggestions: list[str] = []
        for s in suggestions:
            c = TOOL_ALIASES.get(s, s)
            if c in all_tools and c not in canonical_suggestions:
                canonical_suggestions.append(c)
        hint = (
            f"  Did you mean: {', '.join(canonical_suggestions)}?" if canonical_suggestions else ""
        )
        return f"ERROR: unknown tool '{name}'.{hint}  Use /tools to see the full list."
    try:
        return fn(args, ctx)
    except KeyError as e:
        logger.warning("tool %r missing argument %s", name, e, exc_info=True)
        return f"ERROR: missing argument {e}"
    except ToolError as e:
        return f"ERROR: {e}"
    except Exception as e:
        logger.warning("tool %r raised %s", name, type(e).__name__, exc_info=True)
        return f"ERROR: {type(e).__name__}: {e}"
