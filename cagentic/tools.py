"""Tool implementations the model can call.

Every tool receives a dict of arguments and returns a string result that gets
fed back to the model as the tool's output.
"""

from __future__ import annotations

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
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from . import diff as _diff
from . import documents as _documents
from . import inbox as _inbox
from . import integrations as _integrations
from . import notes as _notes
from . import personal_os as _personal_os
from . import proactive as _proactive
from . import reminders as _reminders
from . import routines as _routines
from . import search as _search
from . import text_files, ui, when

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 16000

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


def _resolve(path: str, root: Path) -> Path:
    expanded = os.path.expanduser(os.path.expandvars(path))
    p = Path(expanded)
    if not p.is_absolute():
        p = root / p
    return p


def _resolve_contained(path: str, root: Path) -> Path:
    """_resolve + containment check. Raises PathEscapeError on escape.

    Returns the resolved (real) path, which callers may use directly.
    """
    return _contain(_resolve(path, root), root)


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
# "my essay as a Word file" writes its text into essay.docx, and then Word refuses to open it.
_NOT_FROM_TEXT = {
    **dict.fromkeys((".docx", ".doc", ".odt"), "Save it as .html, which Word opens, or as .md"),
    **dict.fromkeys((".xlsx", ".xls", ".ods"), "Save it as .csv, which Excel opens"),
    **dict.fromkeys((".pptx", ".ppt", ".odp"), "Save it as .html or .md"),
    ".pdf": "Save it as .html, which a browser can print to PDF, or as .md",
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


def _blocked(path: str, exc: OSError) -> str:
    """Why the system refused, in words that say what to do about it."""
    if isinstance(exc, PermissionError):
        # What Windows answers for a file that Word or Excel has open, as well as for one that
        # is read-only or somebody else's.
        return (
            f"the system does not allow it for {path}. It may be open in another program, "
            "read-only, or belong to another user. Ask the person to check that."
        )
    return f"could not open {path}: {exc.strerror or exc}"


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
    try:
        if kind:
            lines = text_files.split_lines(_documents.whole_text(p, version or ""))
        elif p.stat().st_size > _STREAM_BYTES:
            return _read_big(path, p, start, end)
        else:
            lines = text_files.split_lines(text_files.load(p)[0])
    except _documents.DocumentError as exc:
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
    if kind:
        header += f"  text taken out of the {kind}"
    out = f"{header}\n{body}"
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
) -> None:
    state = getattr(ctx, "state", None)
    if state is not None:
        import time as _t

        hist: list = getattr(state, "edit_history", None) or []
        hist.append(
            {
                "ts": _t.time(),
                "path": str(path.resolve()),
                "before": before,
                "after": after,
                "op": op,
                # What the file was in, for the undo. Take the last accented letter out of a
                # Windows-1252 file and nothing in it says so any more.
                "encoding": encoding,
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


def _shared_indent(region: list[str], want: list[str]) -> str | None:
    """The indentation that `region` has in front of every line of `want`, if it is one and the
    same; "" when they differ only at the line ends; None when they differ in more."""
    shared: str | None = None
    for have, line in zip(region, want):
        have, line = have.rstrip(), line.rstrip()
        extra = have[: len(have) - len(line)]
        if extra + line != have or extra.strip() or (line and shared not in (None, extra)):
            return None
        if line:
            shared = extra
    return shared or ""


def _loose_edit(rows: list[str], old: str, new: str) -> tuple[int, int, list[str], str] | None:
    """Where `old` fits apart from trailing spaces or missing indentation, and what to put there.

    Only when there is exactly one such place. Lines the edit doesn't change keep the file's own
    spaces, and new ones get the indentation that was left out. Anything looser is a guess.
    """
    want = old.strip("\n").split("\n")
    found = []
    for i in range(len(rows) - len(want) + 1):
        if rows[i].strip() == want[0].strip():
            indent = _shared_indent(rows[i : i + len(want)], want)
            if indent is not None:
                found.append((i, indent))
    if len(found) != 1:
        return None
    i, indent = found[0]
    kept = {line.rstrip(): row for line, row in zip(want, rows[i : i + len(want)])}
    put = new.strip("\n").split("\n") if new.strip("\n") else []
    put = [kept.get(line.rstrip(), indent + line if line.strip() else line) for line in put]
    return i, i + len(want), put, indent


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
    spans, label = _find_text(raw, old), "exact"
    if not spans and (plain := _without_line_numbers(old)) is not None:
        spans = _find_text(raw, plain) if plain.strip() else []
        if spans:
            old, new, label = plain, re.sub(r"(?m)^ *\d+(?:  |$)", "", _norm_eol(new)), "numbered"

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
        lines = [raw.count("\n", 0, begin) + 1 for begin, _ in spans]
        where = ", ".join(map(str, lines[:10])) + (", …" if len(lines) > 10 else "")
        return (
            None,
            "",
            f"ERROR: old_string matches {len(spans)} times (lines {where}). Add the lines around "
            f"the one you mean, or pass replace_all=true to change them all",
        )

    rows = text_files.split_lines(raw)
    loose = _loose_edit([row.rstrip("\r\n") for row in rows], _norm_eol(old), _norm_eol(new))
    if loose is None:
        return None, "", _EDIT_NOT_FOUND
    i, j, put, indent = loose
    label = f"lines {i + 1}-{j}, indented" if indent else "spaces at the line ends"
    return "".join(rows[:i] + _as_rows(put, rows, i, j) + rows[j:]), label, ""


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


def _text_to_edit(path: str, p: Path) -> tuple[str, text_files.Encoding]:
    """The text of a file that is about to be changed. Raises ToolError when that can't work."""
    if _documents.is_document(p):
        raise ToolError(
            f"{path} is a {p.suffix.lower()} document. read_file shows its text, but these tools "
            "write plain text, and that would destroy it. Save the new version as another file, "
            "for example .html or .md."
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
    if instead and not content.startswith("%PDF-"):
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
    before, encoding = _text_to_edit(path, p) if existed else ("", None)
    if not existed:
        _check_new_name(path, p, content)
    if before.strip() and not content.strip() and not args.get("allow_empty"):
        raise ToolError(
            f"refusing to write empty content to existing file {path}. "
            f"If you really meant to empty it, pass allow_empty=true."
        )
    plain = _without_line_numbers(content, 1)
    content = content if plain is None else plain
    if existed:
        # Overwriting a CRLF file with the model's LF text would flip every
        # line ending in it; keep the file's own convention.
        content = _restore_eol(before, _norm_eol(content))
    elif p.suffix.lower() in (".bat", ".cmd"):
        # cmd.exe loses its place in a script with bare LF endings and then "cannot find the
        # batch label specified".
        content = _norm_eol(content).replace("\n", "\r\n")
    op = "write" if existed else "create"
    return Change(path, p, before, content, op, f"wrote {path}", encoding=encoding)


def _plan_edit_file(args: dict, path: str, p: Path, before: str) -> Change:
    old, new = args.get("old_string"), args.get("new_string")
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
    return Change(path, p, before, after, "edit", f"edited {path}", _loose_note(label))


def _loose_note(label: str) -> str:
    if not label.endswith("indented"):
        return ""
    return (
        f"NOTE: old_string was missing the file's indentation ({label.removesuffix(', indented')})"
        ", so the new text got the same one."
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
    after, s, e, error = _plan_replace_lines(before, start, end, new_content)
    if error or after is None:
        raise ToolError(f"{path}: {error.removeprefix('ERROR: ')}")
    moved = len(text_files.split_lines(after)) - len(text_files.split_lines(before))
    note = ""
    if moved and e < len(text_files.split_lines(before)):
        # The next call of a batch still has the numbers from before this one.
        note = f"NOTE: what was line {e + 1} is now line {e + 1 + moved}."
    return Change(path, p, before, after, "replace_lines", f"replaced {path}:{s + 1}-{e}", note)


def _plan_batch(args: dict, path: str, p: Path, before: str) -> Change:
    from .coding_tools import plan_multi_edit

    edits = args.get("edits")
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
    if blocked:
        raise ToolError(blocked.removeprefix("ERROR: "))
    before, encoding = _text_to_edit(path, p)
    change = _EDIT_PLANS[name](args, path, p, before)
    change.encoding = encoding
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
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        recoded = _write_text_raw(p, after, change.encoding)
    except OSError as exc:
        return f"ERROR: {_blocked(change.path, exc)}"
    _record_edit(ctx, p, before, after, change.op, change.encoding)
    adds, dels = _diff.stats(before, after)
    notes = "".join(f"\n{note}" for note in (change.note, recoded and f"NOTE: {recoded}") if note)
    return f"OK: {change.done} +{adds} -{dels}{notes}" + _syntax_note(p, before, after)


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
    path = args.get("path") or "."
    before, after, file_glob, mode = _grep_options(args)
    root = ctx.root.resolve()
    try:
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
    return "\n".join([*(rows or ["(no matches)"]), *notes])


def t_glob(args: dict, ctx: ToolContext) -> str:
    pattern = str(args.get("pattern") or "").strip().replace("\\", "/")
    if not pattern:
        return "ERROR: missing argument 'pattern', for example **/*.md"
    root = ctx.root.resolve()
    # The folders that are written out are walked to, not searched for. That takes no time, and
    # it is the only way into one that searches leave out, such as node_modules.
    parts = pattern.split("/")
    fixed = next(
        (i for i, part in enumerate(parts[:-1]) if set(part) & set("*?[{")), len(parts) - 1
    )
    folder, wanted = "/".join(parts[:fixed]), "/".join(parts[fixed:])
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
    name = args.get("name")
    body = args.get("body") or args.get("content")
    append = bool(args.get("append", False))
    if not name or body is None:
        return "ERROR: note_write requires 'name' and 'body'"
    if not ctx.confirm(
        "save note", f"{name} ({len(body)} chars, {'append' if append else 'overwrite'})"
    ):
        return "ERROR: user denied"
    note = _notes.write(name, body, append=append)
    return f"OK: saved note '{note.name}' ({len(note.body)} chars) at {note.path}"


def t_note_get(args: dict, ctx: ToolContext) -> str:
    name = args.get("name")
    if not name:
        return "ERROR: note_get requires 'name'"
    note = _notes.get(name)
    if not note:
        return f"(no note named '{name}')"
    return _truncate(f"--- {note.name} ({note.path}) ---\n{note.body}")


def t_note_list(args: dict, ctx: ToolContext) -> str:
    items = _notes.list_all()
    if not items:
        return "(no notes saved yet)"
    return "\n".join(n.short() for n in items[:80])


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
    return "OK: deleted" if _notes.delete(name) else f"ERROR: no note named '{name}'"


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
        around = _sessions.snippets(chat["messages"], query, before=80, after=160, most=3)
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


def _which(kind: str, args: dict) -> tuple[str, str]:
    """The id of the one thing a call is about, or "" and what to tell the model instead.

    A small model passes on what the person said, "the dentist one", where an id belongs, and "no
    such reminder" was all it got to work with. What is open comes before what is done or over.
    """
    asked = str(args.get("id") or args.get("text") or args.get("title") or args.get("name") or "")
    asked = asked.strip().casefold()
    if not asked:
        return "", f"ERROR: give the 'id' of the {kind}"
    items = _KINDS[kind]()
    if any(i == asked for i, *_ in items):
        return asked, ""
    # A prefix, or words, can mean several, and acting on the first of them changed the wrong one.
    hits = [i for i, *_ in items if i.startswith(asked)]
    hits = hits or [i for i, name, _, current in items if current and name.casefold() == asked]
    hits = hits or [i for i, name, _, current in items if current and asked in name.casefold()]
    hits = hits or [i for i, name, *_ in items if asked in name.casefold()]
    if len(hits) == 1:
        return hits[0], ""
    lines = [f"{i}  {line}" for i, _, line, current in items if (i in hits if hits else current)]
    listed = "\n".join(lines[:15]) or "(there is none)"
    if hits:
        return "", f"ERROR: '{asked}' matches {len(hits)}, use the full id:\n{listed}"
    return "", f"ERROR: no {kind} '{asked}'. There is:\n{listed}"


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
    since = time.time() - 7 * 86400
    return [
        (e["id"], e["title"], _event_line(e), float(e.get("end_at") or 0) > since)
        for e in _personal_os.list_events(include_cancelled=True)
    ]


def _routine_items() -> _Items:
    return [(r["id"], r["name"], _routine_line(r), True) for r in _routines.list_routines()]


_KINDS: dict[str, Callable[[], _Items]] = {
    "reminder": _reminder_items,
    "goal": _goal_items,
    "event": _event_items,
    "routine": _routine_items,
}


def times_and_names(tool: str, args: dict) -> dict:
    """The arguments of a call about a reminder, goal, event or routine, as a person can check them.

    The card before "Delete a reminder" said "id: rc3e8f7b5", and the one before adding an event
    "start: friday", without the day that was going to be.
    """
    kind = tool.removeprefix("calendar_").split("_")[0]
    if kind not in _KINDS or tool.startswith("calendar_connection") or tool.endswith("_list"):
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
            shown.pop("when", None)
            if text:
                shown["text"] = text
            moment, rhythm = when.parse(said), when.parse_repeat(said)
            if rhythm:
                said = when.say_repeat(rhythm.days, rhythm.clock)
            elif moment and moment.kind != "offset":  # "in 20 minutes" counts from the yes
                said = when.say(moment.at)
            if said:
                shown["when"] = said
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
            target = _personal_os.parse_timestamp(shown["target"], "target")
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
    if isinstance(raw, str):
        return [t.strip() for t in raw.split(",") if t.strip()]
    if isinstance(raw, (list, tuple, set)):
        return [str(t).strip() for t in raw if str(t).strip()]
    return [str(raw)]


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
        return f"OK: saved without a time, so it will not ring: {r.text} [{r.id}]"
    return f"OK: the reminder is set: {r.text} ({r.due()}) [{r.id}]{_kept_silent(ctx)}"


def _kept_silent(ctx: ToolContext) -> str:
    """What keeps a reminder from being heard, so that nobody counts on one that stays silent."""
    from .config import get_value

    cfg = getattr(getattr(ctx, "engine", None), "config", None) or {}
    if get_value(cfg, "proactive.enabled", True) is False:
        return (
            '\nIt will NOT ring: "Watch my schedule and deadlines" is off in Settings > '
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


def t_reminder_list(args: dict, ctx: ToolContext) -> str:
    status = _reminder_status(args.get("status"))
    every = bool(args.get("include_done")) or args.get("status") == "all"
    rems = _reminders.list_all(status=status, include_done=every)
    if not rems:
        return "(no reminders)"
    more = f"\n  … {len(rems) - 80} more" if len(rems) > 80 else ""
    return "\n".join(r.short() for r in rems[:80]) + more


def t_reminder_done(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    r = _reminders.done(rid)
    if r is None:
        return problem or f"ERROR: no reminder {rid}"
    if r.status == "done":
        return f"OK: done: {r.text}"
    return f"OK: done for this time: {r.text} ({r.due()}). reminder_delete ends it for good."


def t_reminder_delete(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    r = _reminders.get(rid)
    if r is None or not _reminders.delete(rid):
        return problem or f"ERROR: no reminder {rid}"
    return f"OK: deleted: {r.text}"


def t_reminder_update(args: dict, ctx: ToolContext) -> str:
    rid, problem = _which("reminder", args)
    if problem:
        return problem
    changes: dict = {}
    if args.get("id") and str(args.get("text") or "").strip():
        changes["text"] = str(args["text"]).strip()
    if "when" in args:
        said = str(args["when"] or "").strip()
        if said.lower() in ("", "none", "null", "never", "no time"):
            changes.update(due_at=None, repeat=None)
        else:
            try:
                changes["due_at"], repeat = _reminders.time_of(said)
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


def _goal_line(goal: dict) -> str:
    target = goal.get("target_at")
    until = f", by {when.say(target, timed=False).removeprefix('on ')}" if target else ""
    status = goal.get("status", "active")
    return f"{goal['title']}  {goal.get('progress', 0)}%{until}" + (
        f"  [{status}]" if status != "active" else ""
    )


def t_goal_create(args: dict, ctx: ToolContext) -> str:
    if not args.get("title"):
        return "ERROR: goal_create requires 'title'"
    try:
        target = _personal_os.parse_timestamp(args.get("target"), "target")
        if target and target < time.time() - 86400:
            raise ValueError(f"the target '{args['target']}' is over")
        goal = _personal_os.create_goal(
            args["title"],
            description=args.get("description", ""),
            target_at=target,
            category=args.get("category", "personal"),
            progress=args.get("progress", 0),
        )
    except ValueError as e:
        return _unclear(e)
    return f"OK: {_goal_line(goal)}  [{goal['id']}]"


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
    try:
        goal = _personal_os.update_goal(goal_id, **changes)
    except ValueError as e:
        return _unclear(e)
    return f"OK: {_goal_line(goal)}  [{goal_id}]" if goal else f"ERROR: no goal {goal_id}"


def t_goal_delete(args: dict, ctx: ToolContext) -> str:
    goal_id, problem = _which("goal", args)
    if problem:
        return problem
    return "OK: deleted" if _personal_os.delete_goal(goal_id) else f"ERROR: no goal {goal_id}"


def _event_line(event: dict) -> str:
    place = f" @ {event['location']}" if event.get("location") else ""
    status = str(event.get("status") or "confirmed")
    return f"{event['title']}{place}  ({_personal_os.say_span(event)})" + (
        f"  [{status}]" if status != "confirmed" else ""
    )


def _saved_event(event: dict) -> str:
    # A model writes the year it was trained in. Yesterday is a slip as well, more often than not.
    over = float(event.get("end_at") or 0) < time.time()
    return f"OK: {_event_line(event)}  [{event['id']}]" + (
        f"\nThat is in the past, it is now {when.say_now()}. Unless the user meant that, "
        "correct it with calendar_event_update."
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
    return {name: args[key] for key, name in names.items() if args.get(key) not in (None, "")}


def t_calendar_event_add(args: dict, ctx: ToolContext) -> str:
    if not args.get("title") or not args.get("start"):
        return "ERROR: calendar_event_add requires 'title' and 'start'"
    try:
        event = _personal_os.create_event(
            args["title"],
            description=args.get("description", ""),
            location=args.get("location", ""),
            **_event_times(args),
        )
    except ValueError as e:
        return _unclear(e)
    return _saved_event(event)


def t_calendar_event_list(args: dict, ctx: ToolContext) -> str:
    try:
        # Whole days: "today" to "today" was no time at all, and never had anything in it.
        start, end, _ = _personal_os.event_span(
            args.get("start") or "today",
            args.get("end") or (None if args.get("start") else "in 30 days"),
            all_day=True,
            ahead=False,  # last January can be asked for
        )
    except ValueError:  # "this week": showing more than was asked beats an error
        start, end, _ = _personal_os.event_span("today", "in 30 days", all_day=True)
    events = _personal_os.list_events(start_at=start + 1, end_at=end - 1)
    if not events:
        span = {"start_at": start, "end_at": end, "all_day": True}
        return f"(no calendar events {_personal_os.say_span(span).removesuffix(', all day')})"
    more = f"\n… {len(events) - 100} more" if len(events) > 100 else ""
    return "\n".join(f"{e['id']}  {_event_line(e)}" for e in events[:100]) + more


def t_calendar_event_update(args: dict, ctx: ToolContext) -> str:
    event_id, problem = _which("event", args)
    if problem:
        return problem
    changes = {key: args[key] for key in ("description", "location", "status") if key in args}
    if args.get("id") and args.get("title"):
        changes["title"] = args["title"]
    changes |= _event_times(args)
    try:
        event = _personal_os.update_event(event_id, **changes)
    except ValueError as e:
        return _unclear(e)
    return _saved_event(event) if event else f"ERROR: no event {event_id}"


def t_calendar_event_delete(args: dict, ctx: ToolContext) -> str:
    event_id, problem = _which("event", args)
    if problem:
        return problem
    gone = _personal_os.delete_event(event_id)
    return "OK: deleted" if gone else f"ERROR: no calendar event {event_id}"


def t_personal_briefing(args: dict, ctx: ToolContext) -> str:
    data = _personal_os.briefing()
    lines = [
        f"{data['greeting']} — {data['date_label']}",
        f"Today: {data['stats']['events_today']} events, "
        f"{data['stats']['open_deadlines']} open deadlines, "
        f"{data['stats']['active_goals']} active goals",
    ]
    lines.extend(f"- {item['title']}: {item['body']}" for item in data["insights"])
    if data["agenda"]:
        lines.append("Upcoming:")
        lines.extend(
            f"- {time.strftime('%a %H:%M', time.localtime(item['start_at']))} {item['title']}"
            for item in data["agenda"][:12]
        )
    return "\n".join(lines)


def t_calendar_connection_create(args: dict, ctx: ToolContext) -> str:
    if not args.get("name") or not args.get("url"):
        return "ERROR: calendar_connection_create requires 'name' and 'url'"
    connection = _integrations.create_connection(
        args["name"],
        args.get("kind", "ical"),
        args["url"],
        username=args.get("username", ""),
        password=args.get("password", ""),
        direction=args.get("direction"),
        auto_sync=bool(args.get("auto_sync", True)),
        sync_interval=args.get("sync_interval", 900),
    )
    return f"OK: {connection['id']} — {connection['name']} ({connection['kind']})"


def t_calendar_connection_list(args: dict, ctx: ToolContext) -> str:
    connections = _integrations.list_connections()
    if not connections:
        return "(no calendar connections)"
    return "\n".join(
        f"{item['id']}  [{item['status']}]  {item['name']}  {item['kind']}  {item['detail']}"
        for item in connections
    )


def t_calendar_connection_sync(args: dict, ctx: ToolContext) -> str:
    connection_id = str(args.get("id", ""))
    if not connection_id:
        return "ERROR: calendar_connection_sync requires 'id'"
    result = _integrations.sync_connection(connection_id)
    if not result.get("ok"):
        return f"ERROR: {result.get('error', 'sync failed')}"
    return (
        f"OK: imported {result['imported']}, updated {result['updated']}, "
        f"removed {result['removed']}, pushed {result['pushed']}"
    )


def t_calendar_connection_delete(args: dict, ctx: ToolContext) -> str:
    connection_id = str(args.get("id", ""))
    if not connection_id:
        return "ERROR: calendar_connection_delete requires 'id'"
    deleted = _integrations.delete_connection(
        connection_id,
        remove_imported_events=bool(args.get("remove_imported_events", False)),
    )
    return "OK: deleted" if deleted else f"ERROR: no connection {connection_id}"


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
    if not args.get("title"):
        return "ERROR: inbox_capture requires 'title'"
    item = _inbox.create_item(
        args["title"],
        summary=args.get("summary", ""),
        kind=args.get("kind", "capture"),
        priority=args.get("priority", 0),
        tags=args.get("tags") or [],
    )
    return f"OK: {item['id']} — {item['title']}"


def t_inbox_list(args: dict, ctx: ToolContext) -> str:
    items = _inbox.list_items(
        status=args.get("status"),
        include_archived=bool(args.get("include_archived", False)),
        limit=args.get("limit", 100),
    )
    if not items:
        return "(inbox is empty)"
    return "\n".join(
        f"{item['id']}  [{item.get('status', 'new')}/{item.get('kind', 'item')}]  "
        f"{item['title']}" + (f" — {item['sender']}" if item.get("sender") else "")
        for item in items
    )


def t_inbox_update(args: dict, ctx: ToolContext) -> str:
    item_id = str(args.get("id", ""))
    if not item_id:
        return "ERROR: inbox_update requires 'id'"
    changes = {
        key: args[key]
        for key in ("title", "summary", "status", "priority", "tags", "snoozed_until")
        if key in args
    }
    item = _inbox.update_item(item_id, **changes)
    return f"OK: {item['id']} — {item['title']}" if item else f"ERROR: no inbox item {item_id}"


def t_inbox_delete(args: dict, ctx: ToolContext) -> str:
    item_id = str(args.get("id", ""))
    if not item_id:
        return "ERROR: inbox_delete requires 'id'"
    return "OK: deleted" if _inbox.delete_item(item_id) else f"ERROR: no inbox item {item_id}"


def t_email_connection_create(args: dict, ctx: ToolContext) -> str:
    if not args.get("name") or not args.get("host") or not args.get("username"):
        return "ERROR: email_connection_create requires name, host, and username"
    connection = _inbox.create_email_connection(
        args["name"],
        args["host"],
        args["username"],
        args.get("password", ""),
        port=args.get("port", 993),
        use_ssl=bool(args.get("use_ssl", True)),
        folder=args.get("folder", "INBOX"),
        auto_sync=bool(args.get("auto_sync", True)),
        sync_interval=args.get("sync_interval", 900),
    )
    return f"OK: {connection['id']} — {connection['name']}"


def t_email_connection_list(args: dict, ctx: ToolContext) -> str:
    connections = _inbox.list_email_connections()
    if not connections:
        return "(no email connections)"
    return "\n".join(
        f"{item['id']}  [{item['status']}]  {item['name']}  {item['detail']}"
        for item in connections
    )


def t_email_connection_sync(args: dict, ctx: ToolContext) -> str:
    connection_id = str(args.get("id", ""))
    if not connection_id:
        return "ERROR: email_connection_sync requires 'id'"
    result = _inbox.sync_email_connection(connection_id)
    if not result.get("ok"):
        return f"ERROR: {result.get('error', 'sync failed')}"
    return f"OK: imported {result['imported']}, updated {result['updated']}"


def t_email_connection_delete(args: dict, ctx: ToolContext) -> str:
    connection_id = str(args.get("id", ""))
    if not connection_id:
        return "ERROR: email_connection_delete requires 'id'"
    deleted = _inbox.delete_email_connection(
        connection_id, remove_items=bool(args.get("remove_items", False))
    )
    return "OK: deleted" if deleted else f"ERROR: no email connection {connection_id}"


def _routine_line(routine: dict) -> str:
    on = "" if routine.get("enabled", True) else "  [off]"
    return f"{routine['name']}  ({_routines.say_times(routine)})" + on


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
    said = f"OK: {_routine_line(routine)}  [{routine['id']}]"
    if not routine.get("enabled", True):
        return said + "\nIt doesn't run while it is off."
    if get_value(cfg, "proactive.enabled", True) is False:
        return (
            f'{said}\nIt will NOT run: "Watch my schedule and deadlines" is off in Settings > '
            "Notifications. Tell the user."
        )
    said += (
        f"\nIt runs next {when.say(routine['next_run_at'])}, while the Cagentic app is open or in the "
        "tray. The result comes as a notification and is kept in a chat of that name."
    )
    if routine.get("web"):
        return said + " It can use the web, and doesn't see the calendar, notes or chats."
    return (
        said + " It can't use the web: if the task needs that, call routine_update with web=true."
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


def t_mcp_list_servers(args: dict, ctx: ToolContext) -> str:
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    names = mgr.names()
    if not names:
        return (
            "(no MCP servers configured — add one under mcp.servers in "
            "~/.config/cagentic/config.json, e.g. notion / gdrive / slack)"
        )
    return "\n".join(f"  - {n}" for n in names)


def t_mcp_list_tools(args: dict, ctx: ToolContext) -> str:
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server = args.get("server")
    if not server:
        return "ERROR: mcp_list_tools requires 'server'"
    try:
        tools = mgr.list_tools(server)
    except Exception as e:
        return f"ERROR: {e}"
    if not tools:
        return f"(server '{server}' exposes no tools)"
    lines = []
    for t in tools[:60]:
        n = t.get("name", "?")
        d = (t.get("description") or "").splitlines()[0][:160]
        lines.append(f"  - {n}  —  {d}")
    return "\n".join(lines)


def t_mcp_call(args: dict, ctx: ToolContext) -> str:
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server = args.get("server")
    name = args.get("tool") or args.get("name")
    arguments = args.get("arguments") or {}
    if not server or not name:
        return "ERROR: mcp_call requires 'server' and 'tool'"
    if not ctx.confirm("MCP call", f"{server}/{name}  {str(arguments)[:80]}"):
        return "ERROR: user denied"
    try:
        from .mcp_client import format_tool_result

        result = mgr.call_tool(server, name, arguments)
    except Exception as e:
        return f"ERROR: {e}"
    return _truncate(format_tool_result(result))


def t_mcp_list_prompts(args: dict, ctx: ToolContext) -> str:
    """Prompt templates the server authored — its own idea of how to ask it."""
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server = args.get("server")
    if not server:
        return "ERROR: mcp_list_prompts requires 'server'"
    try:
        items = mgr.list_prompts(server)
    except Exception as e:
        return f"ERROR: {e}"
    if not items:
        return f"(server '{server}' exposes no prompts)"
    lines = []
    for prompt in items[:60]:
        name = prompt.get("name", "?")
        desc = (prompt.get("description") or "").strip().splitlines()
        arg_names = [a.get("name", "?") for a in (prompt.get("arguments") or [])]
        suffix = f"  ({', '.join(arg_names)})" if arg_names else ""
        lines.append(f"- {name}{suffix}" + (f" — {desc[0]}" if desc else ""))
    return _truncate("\n".join(lines))


def t_mcp_get_prompt(args: dict, ctx: ToolContext) -> str:
    """Render one prompt template and hand back its messages as text."""
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server, name = args.get("server"), args.get("name")
    if not server or not name:
        return "ERROR: mcp_get_prompt requires 'server' and 'name'"
    arguments = args.get("arguments")
    try:
        result = mgr.get_prompt(server, name, arguments if isinstance(arguments, dict) else {})
    except Exception as e:
        return f"ERROR: {e}"
    parts = []
    for message in result.get("messages") or []:
        role = message.get("role", "?")
        content = message.get("content")
        if isinstance(content, dict):
            text = content.get("text") or json.dumps(content)[:400]
        elif isinstance(content, list):
            text = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        else:
            text = str(content)
        parts.append(f"{role}: {text}")
    return _truncate("\n".join(parts) or "(prompt rendered to nothing)")


def t_mcp_list_resources(args: dict, ctx: ToolContext) -> str:
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server = args.get("server")
    if not server:
        return "ERROR: mcp_list_resources requires 'server'"
    try:
        items = mgr.list_resources(server)
    except Exception as e:
        return f"ERROR: {e}"
    if not items:
        return f"(server '{server}' exposes no resources)"
    lines = []
    for r in items[:60]:
        uri = r.get("uri", "?")
        name = r.get("name") or ""
        mime = r.get("mimeType") or ""
        lines.append(f"  - {uri}  {name}  [{mime}]".rstrip())
    return "\n".join(lines)


def t_mcp_read_resource(args: dict, ctx: ToolContext) -> str:
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    server = args.get("server")
    uri = args.get("uri")
    if not server or not uri:
        return "ERROR: mcp_read_resource requires 'server' and 'uri'"
    try:
        res = mgr.read_resource(server, uri)
    except Exception as e:
        return f"ERROR: {e}"
    contents = res.get("contents") or []
    parts: list[str] = []
    for c in contents:
        if not isinstance(c, dict):
            continue
        if "text" in c:
            parts.append(c["text"])
        elif "blob" in c:
            parts.append(f"[binary blob: {len(c['blob'])} chars b64]")
    return _truncate("\n".join(parts) if parts else "(empty resource)")


def t_mcp_restart(args: dict, ctx: ToolContext) -> str:
    """Stop and re-spawn one configured MCP server. Handy after editing its
    environment or upgrading the server binary."""
    mgr = _mcp_manager(ctx)
    if mgr is None:
        return "ERROR: MCP manager unavailable"
    name = args.get("name") or args.get("server")
    if not name:
        return "ERROR: missing argument 'name'"
    if not ctx.confirm("restart MCP server", str(name)):
        return "ERROR: user denied"
    try:
        srv = mgr.get(str(name), start=False)
        srv.stop()
        srv.start()
    except Exception as e:
        return f"ERROR: {e}"
    return f"OK: restarted MCP server '{name}'"


# ============================================================================
# Browser — control Chrome through the companion extension
# ============================================================================


def _browser(ctx: ToolContext):
    """Get (lazily creating + starting) the BrowserBridge on the state."""
    state = getattr(ctx, "state", None)
    if state is None:
        return None
    if getattr(state, "browser", None) is None:
        from .browser import BrowserBridge

        engine = getattr(ctx, "engine", None)
        cfg = (engine.config if engine is not None else {}) or {}
        browser_cfg = cfg.get("browser")
        if not isinstance(browser_cfg, dict):
            browser_cfg = {}
        raw_port = browser_cfg.get("port", 8765)
        try:
            port = 0 if isinstance(raw_port, bool) else int(raw_port)
        except (TypeError, ValueError):
            port = 8765
        if not 1 <= port <= 65535:
            port = 8765
        bridge = BrowserBridge(port=port, site_rules=browser_cfg.get("sites"))
        if bridge.start():
            state.update(browser=bridge)
        return bridge
    return state.browser


def _browser_setup_hint(bridge) -> str:
    return (
        f"the Cagentic Chrome extension isn't connected (bridge listening on "
        f"port {bridge.port}). To connect it: open chrome://extensions, turn on "
        f"Developer mode, click 'Load unpacked', and select the 'extension/' "
        f"folder in the Cagentic repo. Run /browser for the exact path."
    )


def t_browser_status(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    if b.error:
        return f"ERROR: browser bridge could not start — {b.error}"
    if b.is_connected():
        return f"OK: the Chrome extension is connected (bridge on port {b.port})."
    return _browser_setup_hint(b)


def t_browser_tabs(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    r = b.send("tabs", {})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    tabs = r.get("result") or []
    if not tabs:
        return "(no open browser tabs)"
    lines = []
    for t in tabs:
        mark = "*" if t.get("active") else " "
        title = (t.get("title") or "")[:60]
        lines.append(f"  [{mark}] tab {t.get('id')}  {title}  — {t.get('url', '')}")
    return _truncate("\n".join(lines))


def t_browser_read(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    r = b.send("read", {"tab_id": args.get("tab_id")})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    return _truncate(f"{res.get('title', '')}\n{res.get('url', '')}\n\n{res.get('text', '')}")


def t_browser_open(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    url = args.get("url")
    if not url:
        return "ERROR: browser_open requires 'url'"
    if not ctx.confirm("open a browser tab", url):
        return "ERROR: user denied"
    r = b.send("open", {"url": url, "active": args.get("active", True)})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    return f"OK: opened tab {res.get('id')} → {res.get('url', url)}"


def t_browser_navigate(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    url = args.get("url")
    if not url:
        return "ERROR: browser_navigate requires 'url'"
    if not ctx.confirm("navigate the browser", url):
        return "ERROR: user denied"
    r = b.send("navigate", {"url": url, "tab_id": args.get("tab_id")})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    return f"OK: navigated to {url}"


def t_browser_click(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    selector = args.get("selector")
    text = args.get("text")
    if not selector and not text:
        return "ERROR: browser_click requires 'selector' or 'text'"
    target = selector or f"text:{text}"
    if not ctx.confirm("click in the browser", target):
        return "ERROR: user denied"
    r = b.send("click", {"selector": selector, "text": text, "tab_id": args.get("tab_id")})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'click failed')}"
    return f"OK: clicked {res.get('clicked', target)}"


def t_browser_fill(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    selector = args.get("selector")
    value = args.get("value")
    if not selector or value is None:
        return "ERROR: browser_fill requires 'selector' and 'value'"
    if not ctx.confirm("fill a browser field", f"{selector} = {str(value)[:60]}"):
        return "ERROR: user denied"
    r = b.send("fill", {"selector": selector, "value": value, "tab_id": args.get("tab_id")})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'fill failed')}"
    return f"OK: filled {selector}"


def t_browser_eval(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    code = args.get("code")
    if not code:
        return "ERROR: browser_eval requires 'code'"
    # Show the full script in the approval detail so a dangerous tail isn't
    # hidden behind a truncation; flag very long scripts explicitly.
    if len(code) > 2000:
        detail = f"[long script — {len(code)} chars]\n{code}"
    else:
        detail = code
    if not ctx.confirm("run JavaScript in the browser", detail):
        return "ERROR: user denied"
    r = b.send("eval", {"code": code, "tab_id": args.get("tab_id")})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'eval failed')}"
    return _truncate(f"OK: {res.get('value', '')}")


def t_browser_close(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    tab_id = args.get("tab_id")
    if tab_id is None:
        return "ERROR: browser_close requires 'tab_id' (use browser_tabs to find it)"
    if not ctx.confirm("close a browser tab", f"tab {tab_id}"):
        return "ERROR: user denied"
    r = b.send("close", {"tab_id": tab_id})
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    return f"OK: closed tab {tab_id}"


def t_browser_scroll(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    to = args.get("to")
    y = args.get("y")
    selector = args.get("selector")
    target = selector or (f"y={y}" if y is not None else (to or "bottom"))
    if not ctx.confirm("scroll the page", target):
        return "ERROR: user denied"
    r = b.send(
        "scroll",
        {
            "to": to,
            "y": y,
            "selector": selector,
            "tab_id": args.get("tab_id"),
        },
    )
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'scroll failed')}"
    return f"OK: scrolled {res.get('scrolled', target)}"


def t_browser_screenshot(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    r = b.send("screenshot", {"tab_id": args.get("tab_id")}, timeout=15)
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    img_b64 = res.get("data")
    if not img_b64:
        return "ERROR: screenshot returned no image data"
    w = res.get("width") or 0
    h = res.get("height") or 0
    # Hand the raw base64 to the engine so it can attach the image to the
    # tool result message — vision-capable Ollama models will see it.
    try:
        ctx.pending_images.append(img_b64)
    except Exception:
        logger.warning("browser_screenshot: could not queue image for vision", exc_info=True)
    # Also save a copy to disk so the user can open it directly.
    saved = ""
    try:
        import base64 as _b64
        import time as _t
        from pathlib import Path

        sdir = Path.home() / ".config" / "cagentic" / "screenshots"
        sdir.mkdir(parents=True, exist_ok=True)
        path = sdir / f"shot-{int(_t.time())}.png"
        path.write_bytes(_b64.b64decode(img_b64))
        saved = f"  ·  saved to {path}"
    except Exception:
        logger.warning("browser_screenshot: failed saving screenshot to disk", exc_info=True)
    return (
        f"OK: captured the viewport ({w}×{h}). The image is attached for "
        f"vision models — use browser_click_at with x,y in this coordinate "
        f"space (origin top-left).{saved}"
    )


def t_browser_links(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    r = b.send("links", {"tab_id": args.get("tab_id")}, timeout=15)
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    links = res.get("links") or []
    if not links:
        return "(no links found on this page)"
    contains = (args.get("contains") or "").lower().strip()
    if contains:
        links = [
            ln
            for ln in links
            if contains in (ln.get("text", "").lower())
            or contains in (ln.get("aria", "").lower())
            or contains in (ln.get("href", "").lower())
        ]
    out = []
    for ln in links[:120]:
        label = (ln.get("text") or ln.get("aria") or "").strip()
        label = label.replace("\n", " ")
        out.append(f"  {label[:80]}  →  {ln.get('href', '')}")
    head = f"{len(links)} link(s){' matching ' + contains if contains else ''}:"
    return _truncate(head + "\n" + "\n".join(out))


def t_browser_download(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    url = args.get("url")
    if not url:
        return "ERROR: browser_download requires 'url'"
    if not ctx.confirm("download via browser", url[:80]):
        return "ERROR: user denied"
    r = b.send("download", {"url": url}, timeout=120)
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'download failed')}"
    data_b64 = res.get("data") or ""
    if not data_b64:
        return "ERROR: download returned no bytes"

    # Hard ceiling on the decoded blob. Base64 inflates by ~4/3, so a too-large
    # payload would otherwise be held fully in memory. Reject early using the
    # encoded length, then re-check the decoded length defensively.
    MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
    approx_decoded = (len(data_b64) * 3) // 4
    if approx_decoded > MAX_DOWNLOAD_BYTES:
        return (
            f"ERROR: download too large (~{approx_decoded:,} bytes, cap "
            f"{MAX_DOWNLOAD_BYTES:,}). Fetch a smaller resource."
        )

    import base64 as _b64

    try:
        raw = _b64.b64decode(data_b64)
    except Exception as e:
        logger.warning("browser_download: base64 decode failed", exc_info=True)
        return f"ERROR: bad base64 from extension: {e}"
    if len(raw) > MAX_DOWNLOAD_BYTES:
        return (
            f"ERROR: download too large ({len(raw):,} bytes, cap "
            f"{MAX_DOWNLOAD_BYTES:,}). Fetch a smaller resource."
        )

    # Decide on the destination path.
    out_path = args.get("path")
    if out_path:
        try:
            p = _resolve_contained(out_path, ctx.root)
        except PathEscapeError as exc:
            return f"ERROR: {exc}"
        p.parent.mkdir(parents=True, exist_ok=True)
    else:
        import re as _re
        import time as _t

        ddir = Path.home() / ".config" / "cagentic" / "downloads"
        ddir.mkdir(parents=True, exist_ok=True)
        ext = ""
        ct = (res.get("contentType") or "").lower()
        if "pdf" in ct:
            ext = ".pdf"
        elif "html" in ct:
            ext = ".html"
        elif "json" in ct:
            ext = ".json"
        elif "text/plain" in ct:
            ext = ".txt"
        elif "csv" in ct:
            ext = ".csv"
        elif "presentation" in ct or "powerpoint" in ct:
            ext = ".pptx"
        elif "wordprocessing" in ct or "msword" in ct:
            ext = ".docx"
        elif "png" in ct:
            ext = ".png"
        elif "jpeg" in ct or "jpg" in ct:
            ext = ".jpg"
        elif "zip" in ct:
            ext = ".zip"
        # Try to lift a name out of the URL.
        slug = _re.search(r"[?&]title=([^&]+)", url)
        name = slug.group(1) if slug else f"download-{int(_t.time())}"
        name = _re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80]
        p = ddir / (name + ext)

    p.write_bytes(raw)
    sz = len(raw)
    return f"OK: saved {sz:,} bytes to {p}  (content-type: {res.get('contentType', 'unknown')})"


def t_browser_click_at(args: dict, ctx: ToolContext) -> str:
    b = _browser(ctx)
    if b is None:
        return "ERROR: browser bridge unavailable"
    x = args.get("x")
    y = args.get("y")
    if x is None or y is None:
        return (
            "ERROR: browser_click_at needs 'x' and 'y' — call "
            "browser_screenshot first to see where things are"
        )
    if not ctx.confirm("click at coordinates", f"({x}, {y})"):
        return "ERROR: user denied"
    r = b.send(
        "click_at",
        {
            "x": int(x),
            "y": int(y),
            "tab_id": args.get("tab_id"),
        },
    )
    if not r.get("ok"):
        return f"ERROR: {r.get('error')}"
    res = r.get("result") or {}
    if not res.get("ok"):
        return f"ERROR: {res.get('error', 'click failed')}"
    return f"OK: clicked {res.get('clicked', '')} at ({x}, {y})"


# ============================================================================
# Web — fetch + search
# ============================================================================


def _ip_is_blocked(ip: str) -> bool:
    """True if `ip` is loopback/link-local/private/reserved/multicast.

    Reusable SSRF guard: refuses 127/8, 10/8, 172.16/12, 192.168/16,
    169.254/16, ::1, fc00::/7, etc. so a URL (or a redirect hop) can't be
    used to reach internal services.
    """
    import ipaddress

    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        # Not a literal IP — treat as unsafe; we only ever pass resolved IPs.
        return True
    # ipaddress flags cover loopback, link-local, private, reserved,
    # multicast and the unspecified address (0.0.0.0 / ::).
    return (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def _host_is_blocked(host: str) -> tuple[bool, str]:
    """Resolve `host` and report whether any resolved IP is in a blocked range.

    Returns (blocked, detail). Blocks when resolution fails or any address
    falls in a private/loopback/link-local/reserved range. We block if *any*
    resolved address is unsafe (DNS rebinding / multi-record defence).
    """
    import socket

    if not host:
        return True, "missing host"
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        logger.warning("web_fetch: DNS resolution failed for %r", host, exc_info=True)
        return True, f"could not resolve host {host!r}: {exc}"
    for info in infos:
        ip = str(info[4][0])
        if _ip_is_blocked(ip):
            return True, f"host {host!r} resolves to blocked address {ip}"
    return False, ""


def describe_request_error(exc: Exception, url: str) -> str:
    """One actionable line for a failed HTTP request.

    The raw `requests` exception string is a nested wall of urllib3 detail —
    useless to the user and, worse, useless to the *model*, which then retries
    the same doomed call. Name the actual cause and the actual fix.
    """
    import requests

    text = str(exc)
    host = ""
    try:
        from urllib.parse import urlparse

        host = urlparse(url).hostname or ""
    except ValueError:
        host = ""

    if isinstance(exc, requests.exceptions.SSLError):
        # Overwhelmingly a corporate/school TLS-inspecting proxy, not a real
        # attack — and there is a supported switch for it, so say so.
        return (
            f"ERROR: TLS certificate verification failed for {host or url}. "
            "This usually means a network appliance (corporate/school proxy, or "
            "some antivirus) is intercepting HTTPS with its own certificate. "
            "Do NOT retry this URL as-is — either install that proxy's root "
            "certificate, or the user can run `/set insecure_ssl true` to skip "
            "verification for this session (which weakens transport security)."
        )
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return f"ERROR: timed out connecting to {host or url}. The host may be down or blocked."
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return f"ERROR: {host or url} accepted the connection but sent no response in time."
    if isinstance(exc, requests.exceptions.TooManyRedirects):
        return f"ERROR: too many redirects from {host or url}."
    if isinstance(exc, requests.exceptions.ProxyError):
        return f"ERROR: the configured HTTP proxy refused the request to {host or url}."
    if isinstance(exc, requests.exceptions.ConnectionError):
        lowered = text.lower()
        if "name or service not known" in lowered or "nodename nor servname" in lowered:
            return f"ERROR: could not resolve {host or url} — check the address or your DNS."
        if "connection refused" in lowered:
            return f"ERROR: {host or url} refused the connection."
        return f"ERROR: could not reach {host or url} — no network route, or the host is offline."
    # Anything else: one line of the underlying message, never the traceback.
    first = text.splitlines()[0] if text else exc.__class__.__name__
    return f"ERROR: fetch failed for {host or url}: {_truncate_line(first)}"


def _truncate_line(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def t_web_fetch(args: dict, ctx: ToolContext) -> str:
    from urllib.parse import urljoin, urlparse

    import requests

    url = args["url"]
    if not url.startswith(("http://", "https://")):
        return "ERROR: url must be http:// or https://"
    timeout = int(args.get("timeout", 20))
    max_bytes = int(args.get("max_bytes", 200_000))
    headers = {"User-Agent": "cagentic/0.1"}
    max_redirects = 5

    # Disable automatic redirect following so we can re-validate every hop
    # against the SSRF guard (a public URL can 30x to a private one).
    current = url
    r = None
    for _ in range(max_redirects + 1):
        parsed = urlparse(current)
        if parsed.scheme not in ("http", "https"):
            return f"ERROR: refusing non-http(s) redirect target: {current}"
        blocked, detail = _host_is_blocked(parsed.hostname or "")
        if blocked:
            return f"ERROR: refusing to fetch internal/blocked address ({detail})"
        try:
            r = requests.get(
                current,
                timeout=timeout,
                headers=headers,
                verify=not ctx.insecure_ssl,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as e:
            # The traceback goes to the log file (see cagentic/logs.py); the
            # model and the user get one sentence they can act on.
            logger.warning("web_fetch: request to %r failed", current, exc_info=True)
            return describe_request_error(e, current)
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            location = r.headers.get("Location")
            try:
                r.close()
            except Exception:
                logger.warning("web_fetch: failed closing redirect response", exc_info=True)
            if not location:
                return f"ERROR: redirect with no Location header from {current}"
            current = urljoin(current, location)
            continue
        break
    else:
        return f"ERROR: too many redirects (>{max_redirects})"

    if r is None:
        return "ERROR: fetch failed: no response"

    chunks: list[bytes] = []
    seen = 0
    try:
        for chunk in r.iter_content(8192):
            if not chunk:
                continue
            # Hard total ceiling: never keep more than max_bytes overall.
            remaining = max_bytes - seen
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            chunks.append(chunk)
            seen += len(chunk)
            if seen >= max_bytes:
                break
    finally:
        # Close in finally so a connection drop mid-stream (iter_content
        # raising) still releases the socket instead of leaking it.
        try:
            r.close()
        except Exception:
            logger.warning("web_fetch: failed closing response", exc_info=True)
    raw = b"".join(chunks)
    try:
        body = raw.decode(r.encoding or "utf-8", errors="replace")
    except Exception:
        logger.warning("web_fetch: decode with declared encoding failed", exc_info=True)
        body = raw.decode("utf-8", errors="replace")
    # Optional: strip HTML tags for readability.
    if args.get("text_only") and ("<html" in body.lower() or "<body" in body.lower()):
        body = _strip_html(body)
    return _truncate(f"HTTP {r.status_code}  {current}\n{body}")


_HTML_TAG_RX = re.compile(r"<[^>]+>")
_HTML_SCRIPT_RX = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_HTML_WS_RX = re.compile(r"\n[ \t]*\n[ \t]*\n+")

# Cap the input handed to backtracking regexes. Adversarial/huge HTML can make
# the DOTALL script/style pattern backtrack pathologically; only scan a bounded
# prefix so a hostile page can't hang the process.
_HTML_SCAN_CAP = 512 * 1024  # 512 KB


def _strip_html(html: str) -> str:
    if len(html) > _HTML_SCAN_CAP:
        html = html[:_HTML_SCAN_CAP]
    text = _HTML_SCRIPT_RX.sub("", html)
    text = _HTML_TAG_RX.sub("", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&quot;", '"', text)
    text = _HTML_WS_RX.sub("\n\n", text)
    return text.strip()


# DuckDuckGo answers a *GET* on duckduckgo.com/html/ with HTTP 202 and an
# anti-bot "anomaly" interstitial carrying zero results, so every search failed
# with a bare `ERROR: HTTP 202`. The form on that page POSTs to
# html.duckduckgo.com, and that endpoint answers 200 with real results.
_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"
_BING_RSS_ENDPOINT = "https://www.bing.com/search"

_DDG_RESULT_RX = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL
)
# DDG has shipped the snippet as both an <a> and a <div> over the years, and it
# is only a bonus on top of title+url — so close on whichever tag arrives rather
# than losing every snippet the next time they switch.
_DDG_SNIPPET_RX = re.compile(
    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>', re.DOTALL
)
# The interstitial names itself, which is what lets us say "blocked" instead of
# reporting an empty-but-successful search.
_DDG_CHALLENGE_RX = re.compile(r"anomaly|challenge-form|captcha", re.IGNORECASE)

# Search pages increasingly challenge non-browser clients. Keep the primary
# DDG parser because its results are good, but fail over to Bing's XML/RSS
# representation when DDG serves an interstitial or is unavailable. XML is a
# much more stable fallback contract than scraping a second engine's HTML.
_SEARCH_CHALLENGE_RX = re.compile(
    r"captcha|challenge-form|verify (?:that )?you are human|unusual traffic|"
    r"automated queries|bot check|bots use",
    re.IGNORECASE,
)


def _ddg_clean(fragment: str) -> str:
    """Tags out, entities decoded, whitespace collapsed. Raw `&#x27;` in titles
    reached the model, which then quoted them back verbatim; and the markup's
    own newlines would break the one-line-per-field result layout."""
    import html as html_mod

    return " ".join(html_mod.unescape(_HTML_TAG_RX.sub("", fragment)).split())


def _ddg_unwrap(href: str) -> str:
    """DDG sometimes wraps hits as `//duckduckgo.com/l/?uddg=<encoded>`. The
    model is handed these to fetch, so give it the destination, not the
    redirector."""
    if "duckduckgo.com/l/" not in href:
        return href
    from urllib.parse import parse_qs, urlsplit

    try:
        target = parse_qs(urlsplit(href).query).get("uddg", [""])[0]
    except ValueError:
        return href
    return target or href


def _format_search_results(results: list[tuple[str, str, str]], limit: int) -> str:
    out: list[str] = []
    for title, url, snippet in results[:limit]:
        line = f"- {title}\n  {url}"
        if snippet:
            line += "\n  " + (snippet if len(snippet) <= 240 else snippet[:239] + "…")
        out.append(line)
    return _truncate("\n".join(out)) if out else "(no results)"


def _search_ddg(query: str, limit: int, ctx: ToolContext) -> tuple[str | None, str | None]:
    """Return ``(results, failure)`` for the DuckDuckGo HTML frontend."""
    import requests

    try:
        r = requests.post(
            _DDG_ENDPOINT,
            data={"q": query},
            headers={
                "User-Agent": "Mozilla/5.0 cagentic/0.1",
                # This endpoint is the search form's own target; a matching
                # Referer makes it markedly less likely to serve the interstitial.
                "Referer": "https://duckduckgo.com/",
            },
            timeout=15,
            verify=not ctx.insecure_ssl,
        )
    except requests.RequestException as e:
        logger.warning("web_search: DuckDuckGo request failed", exc_info=True)
        return None, describe_request_error(e, _DDG_ENDPOINT).removeprefix("ERROR: ")

    # Bound the HTML we run the (DOTALL, backtracking) result regexes over so a
    # huge/adversarial response can't trigger pathological backtracking.
    body = r.text
    if len(body) > _HTML_SCAN_CAP:
        body = body[:_HTML_SCAN_CAP]

    hits = list(_DDG_RESULT_RX.finditer(body))
    if not hits:
        if _DDG_CHALLENGE_RX.search(body) or _SEARCH_CHALLENGE_RX.search(body):
            return None, f"DuckDuckGo returned a bot check (HTTP {r.status_code})"
        if r.status_code != 200:
            return None, f"DuckDuckGo returned HTTP {r.status_code}"
        return "(no results)", None

    snippets = list(_DDG_SNIPPET_RX.finditer(body))
    results: list[tuple[str, str, str]] = []
    for i, m in enumerate(hits[:limit]):
        # Pair by position: a snippet belongs to the last title above it, so
        # only accept one that falls before the next result begins.
        stop = hits[i + 1].start() if i + 1 < len(hits) else len(body)
        nxt = next((s for s in snippets if m.end() < s.start() < stop), None)
        snippet = _ddg_clean(nxt.group(1)) if nxt is not None else ""
        results.append((_ddg_clean(m.group(2)), _ddg_unwrap(m.group(1)), snippet))
    return _format_search_results(results, limit), None


def _search_bing_rss(query: str, limit: int, ctx: ToolContext) -> tuple[str | None, str | None]:
    """Structured fallback that avoids scraping another challenge-prone page."""
    import xml.etree.ElementTree as ET

    import requests

    try:
        r = requests.get(
            _BING_RSS_ENDPOINT,
            params={"q": query, "format": "rss"},
            headers={
                "User-Agent": "Mozilla/5.0 cagentic/0.1",
                "Accept": "application/rss+xml, application/xml, text/xml",
            },
            timeout=15,
            verify=not ctx.insecure_ssl,
        )
    except requests.RequestException as e:
        logger.warning("web_search: Bing RSS request failed", exc_info=True)
        return None, describe_request_error(e, _BING_RSS_ENDPOINT).removeprefix("ERROR: ")

    body = r.content[:_HTML_SCAN_CAP]
    preview = body[:16_384].decode(r.encoding or "utf-8", errors="replace")
    if _SEARCH_CHALLENGE_RX.search(preview):
        return None, f"Bing returned a bot check (HTTP {r.status_code})"
    if r.status_code != 200:
        return None, f"Bing returned HTTP {r.status_code}"
    try:
        root = ET.fromstring(body)
    except (ET.ParseError, ValueError):
        logger.warning("web_search: Bing returned malformed RSS")
        return None, "Bing returned an unreadable RSS response"

    results: list[tuple[str, str, str]] = []
    for item in root.findall(".//item"):
        title = _ddg_clean(item.findtext("title") or "")
        url = (item.findtext("link") or "").strip()
        snippet = _ddg_clean(item.findtext("description") or "")
        if title and url.startswith(("http://", "https://")):
            results.append((title, url, snippet))
        if len(results) >= limit:
            break
    if not results:
        return "(no results)", None
    return _format_search_results(results, limit), None


def t_web_search(args: dict, ctx: ToolContext) -> str:
    """Search the web with automatic fallback when a provider blocks bots."""
    query = str(args["query"]).strip()
    if not query:
        return "ERROR: query must not be empty"
    limit = max(1, min(int(args.get("limit", 10)), 20))

    result, ddg_failure = _search_ddg(query, limit, ctx)
    if result is not None:
        return result

    result, bing_failure = _search_bing_rss(query, limit, ctx)
    if result is not None:
        return result

    details = "; ".join(part for part in (ddg_failure, bing_failure) if part)
    return (
        "ERROR: all search providers failed"
        + (f": {details}" if details else "")
        + ". Do not immediately retry the same search; fetch a known URL or try a narrower query."
    )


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
        if found and not _is_wsl_launcher(found):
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


def _shell_run_invocation(cmd: str):
    """Return (args, shell) for subprocess to execute `cmd` under a shell.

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
            return ([posix_shell, "-c", cmd], False)
        return (_cmd_line(cmd), False)
    return (cmd, True)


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
    elif windows_posix_shell():
        text = "Windows. run_bash is Git Bash: Unix commands, paths like /c/Users."
    else:
        text = (
            "Windows. run_bash is cmd.exe: dir, type and findstr, not ls, cat and grep. "
            "For anything more, use the powershell tool."
        )
    if windows:
        text += " Every command starts in the working dir, so write `cd folder && ...`."
    if sandbox.backend(config or {}) == "none":
        text += " Commands are not sandboxed here, and always have the network."
    return text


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
    r"stdin is not|could not read (?:Username|Password)|\[y/n\]|\(y(?:es)?/n(?:o)?\)",
    re.IGNORECASE,
)


def command_result(
    code: int,
    streams: list[tuple[str, str]],
    *,
    ended: str = "",
    network: bool = True,
    notes: "list[str] | None" = None,
) -> str:
    """What the model, and the person who opens the row, reads about a command.

    `ended` says why it was cut off, if it was. What it printed until then is kept:
    "timed out after 60s" alone told nobody that the server had been up all along.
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
        if _WANTED_INPUT.search(printed):
            parts.append(
                "NOTE: nobody can type into a command here. Put the answer in the command "
                "itself, for example with -y or `echo y | …`."
            )
        if "Python was not found" in printed:
            parts.append(
                "NOTE: Python isn't installed on this PC. This `python` is only Windows' link "
                "to the Microsoft Store. Try `py`, or ask the user to install it from python.org."
            )
        hint = _analyze_failure(printed, "")
        if hint:
            parts.append(hint)
    parts.extend(notes or [])
    return _truncate_ends("\n".join(parts))


TIMED_OUT_NOTE = (
    "NOTE: it was ended, with everything it started. Pass a longer timeout if it needs one. "
    "A server or a watcher never finishes: use bash_async for that. If it was waiting for "
    "input, it can't get any here."
)


def _confinement_note(note: str) -> list[str]:
    # Never let a missing sandbox be silent: the user's safety expectation
    # depends on knowing whether one is actually in place.
    return [f"NOTE: {note}"] if note.startswith("NOT sandboxed") else []


def _session_result(cmd: str, ctx: ToolContext, args: dict, timeout: float) -> str | None:
    """Run `cmd` in the workspace's persistent shell, or None to fall back.

    None (rather than an error) whenever there is no shell to run it in: a session
    is an optimisation, and a user whose shell can't start should still get their
    command run. Once it has been handed the command there is no falling back,
    because that would run it a second time.
    """
    from . import sandbox as _sandbox
    from .shell_session import EXITED, NOT_RUNNING, POOL, STOPPED

    if not POOL.supported():
        return None
    engine = getattr(ctx, "engine", None)
    cfg = getattr(engine, "config", None) or {}
    shell_cfg = cfg.get("shell") if isinstance(cfg, dict) else None
    shell_cfg = shell_cfg if isinstance(shell_cfg, dict) else {}
    if str(shell_cfg.get("session", "auto")).lower() == "off":
        return None
    enabled, network = shell_sandbox_settings(ctx, args)
    # The sandbox profile is baked into the shell at launch, so a call whose
    # confinement differs from the session's cannot reuse it.
    # A chat has a shell of its own, or one chat's `cd` moved the next one's commands.
    chat = getattr(engine, "session_id", "")
    key = f"{Path(ctx.root).resolve()}|{enabled}|{network}|{chat}"
    argv, use_shell, note = _sandbox.wrap(
        ["/bin/sh"], False, workspace=Path(ctx.root), network=network, enabled=enabled
    )
    if use_shell or not isinstance(argv, list):
        return None
    session = POOL.get(key, Path(ctx.root), argv)
    if session is None:
        return None

    with session.lock:
        with ui.Spinner(f"running: {cmd[:40] + ('…' if len(cmd) > 40 else '')}"):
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
        notes=[*notes, *_confinement_note(note)],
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

    run_cmd, use_shell = _shell_run_invocation(cmd)
    enabled, network = shell_sandbox_settings(ctx, args)
    try:
        with ui.Spinner(f"running: {cmd[:40] + ('…' if len(cmd) > 40 else '')}"):
            # sandbox.run picks the mechanism: a wrapped argv (Seatbelt,
            # bubblewrap) or a launch inside the Windows AppContainer.
            proc, note = _sandbox.run(
                run_cmd,
                use_shell,
                cwd=Path(ctx.root),
                timeout=timeout,
                network=network,
                enabled=enabled,
                config=getattr(getattr(ctx, "engine", None), "config", None),
                stop=stop_requested(ctx),
            )
    except (subprocess.TimeoutExpired, processes.Stopped) as exc:
        return ended_result(exc)
    except FileNotFoundError as exc:
        # The sandbox binary vanished between the availability check and the
        # run. Say so rather than reporting it as the command's own failure.
        return (
            f"ERROR: could not start the sandbox ({exc}). Set shell.sandbox=off to run unconfined."
        )
    except OSError as exc:
        # The Windows AppContainer couldn't start. Never fall back to running
        # unconfined behind the user's back: they turned the sandbox on.
        return (
            f"ERROR: could not start the Windows sandbox ({exc}). Turn off "
            '"Confine commands" in Settings > Tools to run commands unconfined.'
        )
    return command_result(
        proc.returncode,
        [("stdout", proc.stdout), ("stderr", proc.stderr)],
        network=network,
        notes=_confinement_note(note),
    )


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
    return f"OK: started {job_id}  (task_status shows its output, task_stop ends it)"


# ============================================================================
# Tasks (light, kept for background-job tracking)
# ============================================================================


def _tasks(ctx: ToolContext):
    return getattr(ctx, "tasks", None)


def t_task_get(args: dict, ctx: ToolContext) -> str:
    tg = _tasks(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    task = tg.get(args["id"])
    if not task:
        return f"ERROR: no task with id {args['id']}"
    import json as _json

    return _json.dumps(task.to_dict(), indent=2)


def t_task_list(args: dict, ctx: ToolContext) -> str:
    tg = _tasks(ctx)
    if tg is None:
        return "ERROR: task graph not available"
    tasks = tg.list(status=args.get("status"))
    if not tasks:
        return "(no tasks)"
    return "\n".join(t.short() for t in tasks[:60])


def _job_text(job) -> str:
    """What a background job has printed, also while it is running."""
    if job.command is not None:
        # The last of it: that is where a server says it is ready, or why it isn't.
        out = "\n".join(text.rstrip() for text in job.command.output() if text.strip())
        return f"--- output so far ---\n{out[-4000:]}" if out else "(no output so far)"
    return job.result


def t_task_status(args: dict, ctx: ToolContext) -> str:
    bg = getattr(ctx, "background", None)
    if bg is None:
        return "ERROR: background executor not available"
    job = bg.status(args["task_id"])
    if not job:
        return f"ERROR: no background job {args['task_id']}"
    text = _job_text(job) if job.status == "running" else "\n".join(job.result.splitlines()[:1])
    return f"{job.id}  status={job.status}  kind={job.kind}  label={job.label[:80]}\n{text}"


def t_task_wait(args: dict, ctx: ToolContext) -> str:
    bg = getattr(ctx, "background", None)
    if bg is None:
        return "ERROR: background executor not available"
    timeout = seconds_argument(args, 60)
    job = bg.wait(args["task_id"], timeout=timeout, stop=stop_requested(ctx))
    if not job:
        return f"ERROR: no background job {args['task_id']}"
    if job.status == "running":
        return f"still running after {timeout:g}s\n{_job_text(job)}"
    return _truncate_ends(f"{job.id} finished {job.status}\n\n{job.result}")


def t_task_output(args: dict, ctx: ToolContext) -> str:
    bg = getattr(ctx, "background", None)
    tasks = getattr(ctx, "tasks", None)
    tid = args["id"]
    if bg is not None:
        job = bg.status(tid)
        if job:
            return _truncate_ends(f"[bg {job.id} status={job.status}]\n{_job_text(job)}")
    if tasks is not None:
        t = tasks.get(tid)
        if t:
            return _truncate(f"[task {t.id} status={t.status}]\n{t.result}")
    return f"ERROR: no task/job with id {tid}"


# ============================================================================
# Interaction, planning, todo, config, sleep
# ============================================================================


def t_ask_user_question(args: dict, ctx: ToolContext) -> str:
    question = args.get("question") or args.get("prompt") or args.get("q")
    if not question:
        return "ERROR: missing argument 'question'"
    options = args.get("options") or []

    # This prompt reads the terminal's stdin, which only belongs to the REPL.
    # The web gateway runs its own engine in this same process, on an HTTP
    # worker thread: calling input() there either steals the line the REPL user
    # is typing or blocks the request forever. The terminal resolver is what
    # marks an engine as the one that owns the tty, so anything else gets told
    # to ask in its reply instead.
    engine = getattr(ctx, "engine", None)
    if engine is not None:
        from .permissions import terminal_resolver

        if getattr(engine, "permission_resolver", None) is not terminal_resolver:
            # Not the engine that owns the tty. A front end that can prompt some other way says
            # so by supplying `ask_user`; it blocks this turn until somebody answers, exactly as
            # an approval prompt does.
            asker = getattr(ctx, "ask_user", None)
            if asker is not None:
                answer = str(asker(str(question), [str(o) for o in options])).strip()
                return answer or "(empty)"
            opts = ("  Options: " + " / ".join(str(o) for o in options)) if options else ""
            return (
                "ERROR: no terminal to prompt on. Ask the user directly in your "
                f"reply and wait for their answer.\n  Question: {question}{opts}"
            )

    # Yolo mode skips APPROVAL prompts — but asking the user a question
    # is a separate channel (the model needs information, not permission),
    # so it's allowed regardless. EOFError still handles non-interactive runs.
    ui.stop_all_spinners()
    import sys as _sys

    if _sys.stdout.isatty():
        _sys.stdout.write("\033[?25h")
        _sys.stdout.flush()
    print()
    ui.heading("Question")
    ui.info(question)
    for i, opt in enumerate(options, 1):
        ui.list_item(opt, marker=str(i))
    try:
        ans = ui.input_prompt("Answer").strip()
    except EOFError:
        return "ERROR: no tty"
    if options and ans.isdigit():
        idx = int(ans) - 1
        if 0 <= idx < len(options):
            return options[idx]
    return ans or "(empty)"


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


def t_todo_write(args: dict, ctx: ToolContext) -> str:
    state = getattr(ctx, "state", None)
    if state is None:
        return "ERROR: state not available"
    items = args.get("items")
    if not isinstance(items, list):
        return "ERROR: items must be a list of {text, status?}"
    todos: list[dict] = []
    for it in items:
        if isinstance(it, str):
            todos.append({"text": it, "status": "pending"})
        elif isinstance(it, dict) and "text" in it:
            # `get("status", "pending")` only defaults when the key is absent;
            # the model can send "status": "" or null, which would then crash
            # t['status'][0] below. Coerce falsy to "pending".
            status = it.get("status") or "pending"
            todos.append({"text": it["text"], "status": status})
    state.update(todos=todos)
    out = "\n".join(f"  [{t['status'][0]}] {t['text']}" for t in todos)
    return f"OK: {len(todos)} todo(s):\n{out}"


def t_tool_search(args: dict, ctx: ToolContext) -> str:
    from .coding_tools import CODING_TOOL_SCHEMAS
    from .git_tools import GIT_TOOL_SCHEMAS
    from .github import GITHUB_TOOL_SCHEMAS

    q = (args.get("query") or "").lower().strip()
    # Search every schema — searching only this module made optional coding and
    # GitHub tools undiscoverable through the very tool meant to find them.
    out: list[str] = []
    for s in TOOL_SCHEMAS + CODING_TOOL_SCHEMAS + GIT_TOOL_SCHEMAS + GITHUB_TOOL_SCHEMAS:
        fn = s.get("function") or {}
        name = fn.get("name", "")
        desc = fn.get("description", "")
        hay = f"{name} {desc}".lower()
        if not q or q in hay:
            out.append(f"{name}  —  {desc.splitlines()[0][:140] if desc else ''}")
    if not out:
        return f"(no tool matches {q!r}) — call tool_search with no query to list them all"
    return _truncate("\n".join(out))


def t_config_get(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    if engine is None or engine.config is None:
        return "ERROR: config not available"
    from .config import get_value

    key = args["key"]
    if key == "model":
        # The configured default can differ from the model activated for the
        # current session. Report what will actually handle this turn, which
        # is also what the gateway badge displays.
        state = getattr(engine, "state", None) or getattr(ctx, "state", None)
        active = getattr(state, "active_model_spec", None) or getattr(engine, "model", None)
        if active:
            return f"model = {active}"
    v = get_value(engine.config, key, None)
    if v is None:
        return f"(unset: {key})"
    # Redact obvious secrets
    if "token" in key.lower() or "secret" in key.lower() or "key" in key.lower():
        s = str(v)
        v = s[:4] + "…" + s[-4:] if len(s) > 8 else "••••"
    return f"{key} = {v}"


# Keys the model is allowed to set via the config_set tool. Anything that
# affects security posture (insecure_ssl), networking (ports/hosts), secrets
# (tokens/keys), or process execution (MCP commands) is deliberately excluded —
# those must be edited in the config file by the user directly.
_CONFIG_SET_ALLOWLIST = frozenset(
    {
        "model",
        "temperature",
        "max_tokens",
        "system_prompt",
        "theme",
        "editor",
        "default_workspace",
        "yolo",
        "auto_continue",
    }
)


def t_config_set(args: dict, ctx: ToolContext) -> str:
    engine = getattr(ctx, "engine", None)
    if engine is None or engine.config is None:
        return "ERROR: config not available"
    from .config import save, set_value

    key = args["key"]
    val = args["value"]
    if key not in _CONFIG_SET_ALLOWLIST:
        return (
            f"ERROR: config_set refuses to write '{key}'. Only user-facing keys "
            f"are settable here ({', '.join(sorted(_CONFIG_SET_ALLOWLIST))}). "
            f"Security/networking/secret/MCP keys must be edited in the config "
            f"file manually."
        )
    if not ctx.confirm("config set", f"{key} = {val}"):
        return "ERROR: user denied"
    set_value(engine.config, key, val)
    save(engine.config)
    return f"OK: {key} = {val} (saved)"


def t_sleep(args: dict, ctx: ToolContext) -> str:
    import time as _time

    secs = float(args.get("seconds", 1))
    secs = max(0.0, min(60.0, secs))
    stop, until = stop_requested(ctx), _time.monotonic() + secs
    while (left := until - _time.monotonic()) > 0 and not stop():
        _time.sleep(min(left, 0.1))
    return f"OK: slept {secs}s"


def t_skill(args: dict, ctx: ToolContext) -> str:
    """Append a named skill's instructions onto the engine for the rest of
    the session.

    Skills come from the project first (`.cagentic/skills/<name>.md` in the
    workspace) and the user's own directory second, so a repo can ship its
    review process and have it beat whatever the individual developer happens
    to have installed globally.
    """
    from .config import config_dir
    from .project_scope import describe_skills, find_skill, project_dir

    op = args.get("op", "use")
    name = args.get("name", "")
    skills_dir = config_dir() / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    if op == "list":
        found = describe_skills(ctx.root)
        if not found:
            return (
                "(no skills installed; drop *.md files in "
                + str(project_dir(ctx.root) / "skills")
                + " for this project, or "
                + str(skills_dir)
                + " for every project)"
            )
        return "\n".join(
            f"- {skill_name}  ({origin})" + (f" — {summary}" if summary else "")
            for skill_name, origin, summary in found
        )

    if not name:
        return "ERROR: skill name required"
    candidate = find_skill(ctx.root, name)
    if op == "get":
        if not candidate:
            return f"ERROR: no skill '{name}'"
        return _truncate(text_files.decode(candidate.read_bytes()))
    if op == "use":
        if not candidate:
            return f"ERROR: no skill '{name}'"
        engine = getattr(ctx, "engine", None)
        if engine is None:
            return "ERROR: engine not available"
        body = text_files.decode(candidate.read_bytes())
        if not engine.messages or engine.messages[0].get("role") != "system":
            # Nothing to attach to — reporting OK here made an attach that
            # never happened look successful.
            return "ERROR: no system prompt to attach the skill to"
        attached = getattr(engine, "attached_skills", None)
        if attached is None:
            # An engine without the field is an embedder's own object; fall back
            # to the old in-place append rather than refusing outright.
            marker = f"=== SKILL: {name} ==="
            if marker in (engine.messages[0].get("content") or ""):
                return f"OK: skill '{name}' is already attached"
            engine.messages[0]["content"] += f"\n\n{marker}\n{body}"
            return f"OK: skill '{name}' attached ({len(body)} chars)"
        if any(existing == name for existing, _body in attached):
            return f"OK: skill '{name}' is already attached"
        attached.append((name, body))
        # Rebuild rather than append, so the skill is in the prompt the same way
        # it will be after any later refresh.
        engine.refresh_system_prompt()
        return f"OK: skill '{name}' attached ({len(body)} chars)"
    return f"ERROR: unknown op '{op}'"


def _memory_scope(args: dict, ctx: ToolContext):
    """The workspace a memory belongs to, or None for "everywhere"."""
    scope = str(args.get("scope") or "everywhere").strip().lower()
    return ctx.root if scope in {"this_folder", "folder", "workspace", "project"} else None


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
        if op == "remember":
            m, action = _mem.remember(
                str(args.get("text") or ""),
                str(args.get("kind") or "about"),
                workspace=_memory_scope(args, ctx),
                source="told",
            )
            where = " (this folder only)" if m.scope else ""
            if action == "unchanged":
                return f"OK: already remembered [{m.id}] {m.text}"
            if action == "updated":
                return f"OK: updated memory [{m.id}]{where}: {m.text}"
            return f"OK: remembered [{m.id}]{where}: {m.text}"
        if op == "update":
            m = _mem.update(
                str(args.get("id") or ""), str(args.get("text") or ""), args.get("kind")
            )
            return f"OK: updated memory [{m.id}]: {m.text}"
        if op == "forget":
            target = str(args.get("id") or "").strip()
            if not target and args.get("text"):
                # "forget that I live in Berlin" → the closest memory, if it is close.
                hits = _mem.search(str(args["text"]), ctx.root, limit=1)
                if hits and _mem.similarity(hits[0].text, str(args["text"])) >= 0.3:
                    target = hits[0].id
            if not target:
                return "ERROR: give the id of the memory to forget (memory op=list shows ids)"
            gone = _mem.forget(target)
            if gone is None:
                return f"ERROR: no memory '{target}'"
            return f"OK: forgot [{gone.id}] {gone.text}"
        if op == "search":
            query = str(args.get("query") or args.get("text") or "")
            hits = _mem.search(query, ctx.root)
            if not hits:
                return f"(no memories match '{query}')"
            return "\n".join(_mem.format_line(m) for m in hits)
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
            where = _skills.delete_skill(args.get("name"), workspace=ctx.root, scope=scope)
            return f"OK: retired skill '{args.get('name')}' (a copy is kept in {where})"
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
    name = path.parent.name if path.name == _skills.SKILL_FILE else path.stem
    if action == "unchanged":
        return f"OK: skill '{name}' is already up to date"
    # A skill attached this session is refreshed in place, so the fix applies now.
    engine = getattr(ctx, "engine", None)
    attached = getattr(engine, "attached_skills", None)
    if engine is not None and attached:
        body = path.read_text(encoding="utf-8", errors="replace")
        for i, (existing, _body) in enumerate(attached):
            if existing == name:
                attached[i] = (name, body)
                engine.refresh_system_prompt()
    verb = "saved new" if action == "created" else "updated"
    return f"OK: {verb} skill '{name}' at {path}. Future sessions will list it."


# ============================================================================
# Widgets — rich cards rendered by the gateway web UI
# ============================================================================


# Every panel kind cagentic/gateway_assets/app.js:buildPanelInner can draw.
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
    "bar/pie: {labels:[str], values:[num]} · "
    "line: {labels:[str], datasets:[{label,values:[num]}]} · "
    "table: {columns:[str], rows:[[cell]]} · "
    "list: {items:[str]} · "
    "stats: {items:[{label,value}]} · "
    "progress: {items:[{label,pct}]} · "
    "metric: {value,unit,trend:up|down|flat,sub} · "
    "alert: {level:info|warn|error,title,text} · "
    "image: {url,caption}"
)


def t_show_widget(args: dict, ctx: ToolContext) -> str:
    widget_type = str(args.get("type") or "").strip().lower()
    title = str(args.get("title") or "").strip()
    data = args.get("data")
    if widget_type not in _WIDGET_TYPES:
        return f"ERROR: widget type must be one of {', '.join(sorted(_WIDGET_TYPES))}"
    if not title:
        return "ERROR: show_widget requires 'title'"
    if not isinstance(data, dict):
        return "ERROR: show_widget requires object 'data'"
    emitted = ctx.widget_action(widget_type, title, data) if ctx.widget_action else None
    if emitted == "emitted":
        return f"OK: displayed {widget_type} widget '{title}'"
    return _truncate(
        f"OK: widget fallback — {title} ({widget_type})\n"
        + json.dumps(data, indent=2, ensure_ascii=False, default=str)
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
    "todo_write": t_todo_write,
    "tool_search": t_tool_search,
    "config_get": t_config_get,
    "config_set": t_config_set,
    "sleep": t_sleep,
    "skill": t_skill,
    "skill_save": t_skill_save,
    "memory": t_memory,
    # rich cards
    "show_widget": t_show_widget,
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
                "Create a file or replace all of its text. Can't make .docx, .xlsx, .pdf "
                "or pictures: write .html, .md or .csv. Asks for approval."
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
            "description": "Save or update a markdown note in the assistant's knowledge base. Use for facts the user wants you to remember across sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Short name like 'home-wifi' or 'travel-prefs'",
                    },
                    "body": {"type": "string"},
                    "append": {
                        "type": "boolean",
                        "description": "Prepend a dated entry instead of overwriting",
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
            "description": "Substring search across saved notes.",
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
            "description": "Remind the user later. when: what they said, like 'tomorrow 9:00', 'in 20 minutes' or 'every monday 8:00', or YYYY-MM-DD HH:MM",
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
            "description": "List open reminders (include_done=true for all).",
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
            "description": "Read today's proactive briefing across calendar events, deadlines, and goals.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_create",
            "description": "Connect an iCalendar feed or CalDAV calendar. Credentials remain local. Ask the user for approval before creating it.",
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
                    "sync_interval": {"type": "integer"},
                },
                "required": ["name", "url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_list",
            "description": "List calendar connections and their last sync state without exposing credentials.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_connection_sync",
            "description": "Synchronize one calendar connection now.",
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
            "name": "calendar_connection_delete",
            "description": "Delete a calendar connection, optionally removing its imported events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "remove_imported_events": {"type": "boolean"},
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
                    "priority": {"type": "integer", "minimum": 0, "maximum": 3},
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
            "description": "List active items in the local unified inbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["new", "read", "done", "archived"]},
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
                    "snoozed_until": {"type": "number"},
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
            "description": "Connect an email inbox over IMAP. Credentials remain local and sync fetches headers only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "host": {"type": "string"},
                    "port": {"type": "integer"},
                    "username": {"type": "string"},
                    "password": {"type": "string"},
                    "use_ssl": {"type": "boolean"},
                    "folder": {"type": "string"},
                    "auto_sync": {"type": "boolean"},
                    "sync_interval": {"type": "integer"},
                },
                "required": ["name", "host", "username"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_list",
            "description": "List email connections and sync state without exposing credentials.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email_connection_sync",
            "description": "Synchronize unread email headers from one IMAP connection now.",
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
            "name": "email_connection_delete",
            "description": "Delete an email connection, optionally removing its imported inbox items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "remove_items": {"type": "boolean"},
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
            "name": "mcp_list_servers",
            "description": "List configured MCP servers (Notion, Google Drive, Slack, etc.).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_list_tools",
            "description": "List the tools an MCP server exposes.",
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
            "name": "mcp_call",
            "description": "Call a tool on an MCP server. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "tool": {"type": "string"},
                    "arguments": {"type": "object"},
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
            "description": "Check whether the Cagentic Chrome extension is connected. Call this before other browser_* tools.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_tabs",
            "description": "List the open browser tabs (id, title, url, which is active).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_read",
            "description": "Read the title, URL and visible text of a browser tab (the active tab if tab_id is omitted).",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": "Open a URL in a new browser tab. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "active": {"type": "boolean"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_navigate",
            "description": "Navigate a tab to a URL (active tab if tab_id omitted). Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "tab_id": {"type": "integer"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click an element in a tab — by CSS 'selector' or by visible 'text'. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "text": {"type": "string"},
                    "tab_id": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_fill",
            "description": "Set the value of a form field matched by CSS selector. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "value": {"type": "string"},
                    "tab_id": {"type": "integer"},
                },
                "required": ["selector", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_eval",
            "description": "Run a JavaScript expression in a browser tab and return its result. Prefer the dedicated browser_scroll, browser_click, and browser_fill for those actions — pages with strict Content Security Policy reject eval. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "tab_id": {"type": "integer"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scroll a browser tab. Set 'to' to 'top' or 'bottom', OR pass a 'selector' to scroll an element into view, OR pass a numeric 'y' pixel offset. CSP-safe — works on every page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "enum": ["top", "bottom"]},
                    "selector": {"type": "string"},
                    "y": {"type": "integer"},
                    "tab_id": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_screenshot",
            "description": "Capture the visible viewport of the current browser tab as a PNG. Vision-capable models receive the image inline (attached to the tool result); a copy is also saved to ~/.config/cagentic/screenshots/. Use this with browser_click_at when CSS selectors aren't enough.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_click_at",
            "description": "Click at exact viewport coordinates (x, y) — the fallback when browser_click can't find the element by CSS. Coordinates are in the same space as the most recent browser_screenshot (origin top-left, pixels). Bypasses CSP and works with framework-rendered apps. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "tab_id": {"type": "integer"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_links",
            "description": "List every clickable thing on the page — text, href, aria-label — without using eval. Use this on dynamically-rendered pages (Google Drive, Classroom, React apps) where browser_read returns very little. Pass 'contains' to filter to matching links.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contains": {
                        "type": "string",
                        "description": "Case-insensitive substring filter.",
                    },
                    "tab_id": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_download",
            "description": "Download a URL through the browser session and save the bytes to disk. Authenticated as the user (their cookies are sent), so it works with Google Drive / Docs export URLs and any other login-walled file. Saves to ~/.config/cagentic/downloads/ unless 'path' is given; returns the local file path so you can read_file it. Asks for approval. Google export URL patterns:  https://docs.google.com/document/d/<ID>/export?format=txt  ·  https://docs.google.com/presentation/d/<ID>/export/txt  ·  https://docs.google.com/presentation/d/<ID>/export/pdf  ·  https://drive.google.com/uc?export=download&id=<ID>",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "path": {
                        "type": "string",
                        "description": "Optional destination path; defaults to ~/.config/cagentic/downloads/.",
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
            "description": "Close a browser tab by id. Asks for approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "integer"},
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
            "description": "Fetch a URL and return the body. Pass text_only=true to strip HTML for readability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "max_bytes": {"type": "integer"},
                    "text_only": {"type": "boolean"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web with automatic provider fallback. Returns titles, URLs, and snippets.",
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
    # ---------- shell ----------
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Run a shell command in the workspace. Requires user approval. Runs in a sandbox: it can read the system but can only write inside the workspace, and has NO network access unless you pass network=true. Commands share one persistent shell, so `cd` and exported variables persist between calls. Nobody can type into it: pass -y and the like.",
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
                        "description": "Default true: run in the workspace's persistent shell, so a `cd` or an exported variable carries over to your next call. Pass false to run in a clean one-shot shell instead.",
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
            "description": "Run a shell command in the background: a server, a watcher, anything slow. Returns a job id; task_status shows what it printed so far, task_wait waits for it. It ends when Cagentic closes. Sandboxed exactly like run_bash — workspace-only writes, no network unless network=true.",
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
            "description": "List tasks, optionally filtered by status.",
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
            "name": "todo_write",
            "description": "Replace this session's todo list. Use reminder_add for persistent reminders.",
            "parameters": {
                "type": "object",
                "properties": {"items": {"type": "array", "items": {}}},
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_search",
            "description": "Search the registered tools by keyword.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    },
    # ---------- widgets ----------
    {
        "type": "function",
        "function": {
            "name": "show_widget",
            "description": (
                "Draw structured data as a rich visual panel in the user's Cagentic tab "
                "— bar/line/pie charts, tables, stat blocks, progress bars and more. "
                "Prefer this over an ASCII table whenever the user should compare or "
                "scan numbers. Data shapes — " + _WIDGET_SHAPES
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
    # ---------- system ----------
    {
        "type": "function",
        "function": {
            "name": "config_get",
            "description": "Read a value from the persistent config (e.g. 'user_name').",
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
            "description": "Set a config value. Asks for approval.",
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
            "description": "Manage and apply skills (markdown bundles in ~/.config/cagentic/skills/). op: list | get | use.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["list", "get", "use"]},
                    "name": {"type": "string"},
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
                        "description": "One self-contained fact in third person, e.g. 'Mete prefers short answers'.",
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
    "web": ["web_fetch", "web_search"],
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
    "planning": ["enter_plan_mode", "exit_plan_mode", "todo_write"],
    "system": ["config_get", "config_set", "sleep", "skill", "skill_save", "tool_search"],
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
}

# The assistant surface, switched on wholesale with
# `/groups enable life browser notes reminders`. Named rather than re-listed so
# `/groups` and the docs have one thing to point at.
ASSISTANT_GROUPS: frozenset[str] = frozenset({"life", "browser", "notes", "reminders"})


def _compact_schema(schema: dict) -> dict:
    fn = schema.get("function", {}) or {}
    desc = (fn.get("description") or "").strip()
    short_desc = desc.splitlines()[0].strip() if desc else ""
    if len(short_desc) > 140:
        short_desc = short_desc[:137] + "…"
    new_fn = {**fn, "description": short_desc}
    params = new_fn.get("parameters") or {}
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        new_props = {}
        for pname, pspec in params["properties"].items():
            if isinstance(pspec, dict):
                new_props[pname] = {k: v for k, v in pspec.items() if k != "description"}
            else:
                new_props[pname] = pspec
        new_fn["parameters"] = {**params, "properties": new_props}
    return {**schema, "function": new_fn}


def all_tool_schemas(
    enabled_groups: set[str] | None = None,
    compact: bool = True,
) -> list[dict]:
    groups = DEFAULT_GROUPS if enabled_groups is None else resolve_groups(enabled_groups)
    return list(_cached_tool_schemas(frozenset(groups), compact))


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


@lru_cache(maxsize=32)
def _cached_tool_schemas(groups: frozenset[str], compact: bool) -> tuple[dict, ...]:
    from .coding_tools import CODING_TOOL_SCHEMAS
    from .git_tools import GIT_TOOL_SCHEMAS
    from .github import GITHUB_TOOL_SCHEMAS

    allowed = {n for g in groups for n in TOOL_GROUPS.get(g, ())}
    schemas = TOOL_SCHEMAS + CODING_TOOL_SCHEMAS + GIT_TOOL_SCHEMAS + GITHUB_TOOL_SCHEMAS
    filtered = [s for s in schemas if s.get("function", {}).get("name") in allowed]
    result = [_compact_schema(s) for s in filtered] if compact else filtered
    return tuple(result)


TOOL_ALIASES: dict[str, str] = {
    # Renamed because the old names claimed a git worktree they never made.
    "enter_worktree": "push_workspace",
    "exit_worktree": "pop_workspace",
    "read": "read_file",
    "open": "read_file",
    "view": "read_file",
    "cat": "read_file",
    "write": "write_file",
    "create": "write_file",
    "edit": "edit_file",
    "patch": "edit_file",
    "replace": "edit_file",
    "ls": "list_dir",
    "list": "list_dir",
    "dir": "list_dir",
    "search": "grep",
    "find": "glob",
    "bash": "run_bash",
    "shell": "run_bash",
    "exec": "run_bash",
    "run": "run_bash",
    "cd": "set_workspace",
    "fetch": "web_fetch",
    "curl": "web_fetch",
    "wget": "web_fetch",
    "search_web": "web_search",
    "todo": "todo_write",
    "todos": "todo_write",
    # personal-assistant friendly aliases
    "note": "note_write",
    "save_note": "note_write",
    "remember": "note_write",
    "remind": "reminder_add",
    "add_reminder": "reminder_add",
    "todo_persistent": "reminder_add",
    # Collama-era name for the server listing.
    "mcp_servers": "mcp_list_servers",
}


def canonical_name(name: str) -> str:
    """The tool a call by this name runs, found the way dispatch() finds it."""
    if name in _all_tools():
        return name
    return TOOL_ALIASES.get(str(name).lower(), name)


# What models call an argument when they misremember its name.
_ARGUMENT_ALIASES: dict[str, tuple[str, ...]] = {
    "path": (
        "file_path",
        "filepath",
        "file",
        "filename",
        "file_name",
        "directory",
        "dir",
        "folder",
    ),
    "paths": ("files", "file_paths", "path", "file"),
    "content": ("text", "contents", "file_content", "file_text"),
    "new_content": ("content", "text", "new_text", "new_string"),
    "old_string": ("old_str", "old_text", "old"),
    "new_string": ("new_str", "new_text", "new"),
    "start_line": ("start", "line_start"),
    "end_line": ("end", "line_end"),
    "pattern": ("query", "regex", "name", "glob"),
    "command": ("cmd",),
    "text": ("reminder", "title", "message", "task", "content", "what"),
    "title": ("name", "event", "event_name", "goal", "summary", "subject", "text"),
    "id": ("reminder_id", "event_id", "goal_id", "routine_id"),
    "name": ("title", "routine"),
    "prompt": ("task", "instructions", "instruction", "description", "text", "content", "what"),
    "web": ("internet", "web_access", "use_web", "needs_web"),
}
# One moment, as models spread it over fields of their own: the day apart from the hour.
_TIME_ALIASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "when": (
        (
            *("due_at", "due", "due_date", "remind_at", "reminder_time", "datetime", "date", "day"),
            *("schedule", "days", "repeat", "frequency", "recurrence"),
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
    schema = _argument_schemas().get(canonical_name(name), {})
    return _tidy(args, schema) if args and isinstance(args, dict) else args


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
    _join_times(tidy, takes)
    for right, wrong in _ARGUMENT_ALIASES.items():
        if right in takes and tidy.get(right) is None:
            sent = next((w for w in wrong if w not in takes and tidy.get(w) is not None), None)
            if sent:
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


def _as_type(value: Any, spec: dict) -> Any:
    """`value` as the type the schema asks for, or as it is when that isn't clear."""
    kind, items = spec.get("type"), spec.get("items") or {}
    if isinstance(value, str) and kind not in (None, "string"):
        word = value.strip().lower()
        if word in ("", "null", "none"):
            return None
        if kind == "boolean":
            return {
                "true": True,
                "yes": True,
                "1": True,
                "false": False,
                "no": False,
                "0": False,
            }.get(word, value)
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        # One path where a list of them is wanted.
        value = value if kind == "array" and isinstance(parsed, (int, float)) else parsed
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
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
    return path


def dispatch(name: str, args: dict, ctx: ToolContext) -> str:
    all_tools = _all_tools()
    fn = all_tools.get(name)
    if fn is None:
        canonical = TOOL_ALIASES.get(name.lower())
        if canonical and canonical in all_tools:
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
    except Exception as e:
        logger.warning("tool %r raised %s", name, type(e).__name__, exc_info=True)
        return f"ERROR: {type(e).__name__}: {e}"
