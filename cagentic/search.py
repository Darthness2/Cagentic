"""Finding files by name and text in files: what `glob`, `grep` and "did you mean" share.

`grep` uses ripgrep when it is installed and Python when it is not, which is most Windows
computers. Both end up in the same `Hit`s, so only the order depends on which one ran: the same
paths (from the workspace, with forward slashes, ready to hand to read_file), the same files left
out, the same limits.

The limits are time, not a number of files. "The first 2,000 files" are used up in a third of a
second, and then a text that is there gets reported as not found.

Links are listed but never followed: one inside the workspace can point anywhere outside it.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, NamedTuple

from . import text_files
from .gitignore import matcher_for

# Other people's code and caches. Skipped unless the search is pointed at one by name.
NOISE = frozenset(
    {
        ".cache",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
        "site-packages",
        "venv",
        "AppData",
    }
)
MAX_FILE_BYTES = 50_000_000


class Hit(NamedTuple):
    path: str
    number: int
    text: str
    start: int  # where in the line the match is, -1 for a line of context


class Clock:
    """How long a search may still take, and whether it had to stop."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.end = time.monotonic() + seconds
        self.stopped = False

    def up(self) -> bool:
        self.stopped = self.stopped or time.monotonic() > self.end
        return self.stopped


@lru_cache(maxsize=128)
def glob_regex(pattern: str) -> re.Pattern[str]:
    """`*` and `?` stay inside one folder, `**` spans any number of them, `{a,b}` is either.

    fnmatch, which did this before, knows none of the three: `src/**/*.py` missed the files
    directly in src, and `*.{ts,tsx}` matched nothing. Case is ignored, as Windows does: nobody
    who asks for "readme*" means to leave out README.md.
    """
    out, depth, i = "", 0, 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i) and (i == 0 or pattern[i - 1] in "/{,"):
            out += "(?:[^/]+/)*"
            i += 2
        elif pattern.startswith("**", i):
            out += ".*"
            i += 1
        elif c == "*":
            out += "[^/]*"
        elif c == "?":
            out += "[^/]"
        elif c == "[" and (end := pattern.find("]", i + 2)) != -1:
            chosen = pattern[i + 1 : end].replace("\\", "\\\\")
            out += "[" + ("^" + chosen[1:] if chosen[0] == "!" else chosen) + "]"
            i = end
        elif c == "{" and "}" in pattern[i:]:
            out += "(?:"
            depth += 1
        elif c == "," and depth:
            out += "|"
        elif c == "}" and depth:
            out += ")"
            depth -= 1
        else:
            out += re.escape(c)
        i += 1
    out += ")" * depth
    try:
        return re.compile(out, re.IGNORECASE | re.DOTALL)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE)


def _is_link(path: str) -> bool:
    # A junction is Windows' other kind of folder link; Python only knows it since 3.12.
    return os.path.islink(path) or getattr(os.path, "isjunction", lambda _: False)(path)


def walk(root: Path, base: Path, clock: Clock, deep: bool = True) -> Iterator[tuple[str, bool]]:
    """(path from the workspace, is it a folder) for what is under `base`, ignored things left out.

    What `base` itself is inside of doesn't count: somebody who names node_modules/react wants to
    look in there.
    """
    ignores = matcher_for(root)
    top = str(root)
    home = str(Path.home())
    for dirpath, dirnames, filenames in os.walk(base):
        if clock.up():
            return
        prefix = dirpath[len(top) :].strip(os.sep).replace(os.sep, "/")
        prefix = f"{prefix}/" if prefix else ""
        keep = []
        # Hidden folders last. In a home folder they hold the caches of every program there is,
        # and would use up the time before Documents gets its turn.
        for name in sorted(dirnames, key=lambda d: (d.startswith("."), d.lower())):
            if name in NOISE or (
                name == "Library" and dirpath == home and sys.platform == "darwin"
            ):
                continue
            if ignores.is_ignored_rel(prefix + name, True, ancestors_clear=True):
                continue
            yield prefix + name, True
            if not _is_link(os.path.join(dirpath, name)):
                keep.append(name)
        dirnames[:] = keep
        for name in sorted(filenames, key=str.lower):
            if not ignores.is_ignored_rel(prefix + name, False, ancestors_clear=True):
                yield prefix + name, False
        if not deep:
            return


def named(root: Path, name: str, *, folder: bool = False, most: int = 3) -> list[Path]:
    """Files (or folders) called `name` anywhere in the workspace, the nearest first."""
    wanted = name.lower()
    clock = Clock(1.0)
    hits = [
        rel
        for rel, is_dir in walk(root, root, clock)
        if is_dir == folder and rel.rpartition("/")[2].lower() == wanted
    ]
    return [root / rel for rel in sorted(hits, key=lambda rel: (rel.count("/"), rel))[:most]]


def _matches(regex: re.Pattern[str] | None, rel: str, base_rel: str) -> bool:
    """Whether a file filter such as `*.py` or `src/**/*.py` covers this file."""
    if regex is None:
        return True
    inner = rel[len(base_rel) + 1 :] if base_rel else rel
    return bool(regex.fullmatch(rel) or regex.fullmatch(inner))


def file_filter(pattern: str) -> re.Pattern[str] | None:
    """The regex for grep's `glob`. Without a slash it is about the name, in any folder."""
    pattern = pattern.replace("\\", "/").removeprefix("./")
    if not pattern:
        return None
    if re.fullmatch(r"\.\w+", pattern):  # ".py" for "*.py", which also covers a file called .env
        pattern = f"*{pattern}"
    return glob_regex(pattern if "/" in pattern else f"**/{pattern}")


class Skipped:
    """Files a search left out although they were in reach, for the note under the result."""

    def __init__(self) -> None:
        self.big: list[str] = []
        self.elsewhere: list[str] = []  # see text_files.elsewhere


def python_hits(
    root: Path,
    base: Path,
    rx: re.Pattern[str],
    wanted: re.Pattern[str] | None,
    around: tuple[int, int],
    once: bool,
    clock: Clock,
    skipped: Skipped,
) -> Iterator[Hit]:
    """The hits without ripgrep."""
    before, after = around
    whole = re.compile(rx.pattern, rx.flags | re.MULTILINE)
    single = base.is_file()
    base_rel = "" if base == root else base.relative_to(root).as_posix()
    files = iter([(base_rel, False)]) if single else walk(root, base, clock)
    for rel, is_dir in files:
        if clock.up():
            return
        if is_dir or not (single or _matches(wanted, rel, base_rel)):
            continue
        path = root / rel
        try:
            # A pipe or a device among the files would be waited for, and a link can lead out.
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            # One search for a word would fetch somebody's whole OneDrive.
            if text_files.elsewhere(info) and not single:
                skipped.elsewhere.append(rel)
                continue
            if info.st_size > MAX_FILE_BYTES and not single:
                skipped.big.append(rel)
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if text_files.detect(data[:8192]) is None and text_files.detect(data) is None:
            continue
        text = text_files.decode(data).replace("\r\n", "\n")
        # Most files have no hit, and one look at the whole text is much faster than a thousand
        # at its lines.
        if not whole.search(text):
            continue
        lines = [line.rstrip("\r\n") for line in text_files.split_lines(text)]
        found = {i: m.start() for i, line in enumerate(lines) if (m := rx.search(line))}
        shown = -1
        for i in list(found)[:1] if once else found:
            for j in range(max(shown + 1, i - before), min(len(lines), i + after + 1)):
                yield Hit(rel, j + 1, lines[j], found.get(j, -1))
                shown = j


class RipgrepFailed(Exception):
    """It could not run this search; the Python one can."""


def ripgrep_hits(
    rg: str,
    root: Path,
    base: Path,
    pattern: str,
    ignore_case: bool,
    file_glob: str,
    around: tuple[int, int],
    once: bool,
    clock: Clock,
    window: dict[str, Any],
) -> Iterator[Hit]:
    """The hits from ripgrep, stopped as soon as the reader has enough."""
    base_rel = "" if base == root else base.relative_to(root).as_posix()
    # --no-require-git: rg only applies .gitignore inside a repository, but the Python search
    # applies it everywhere. --hidden: .env and .github are files like any other.
    cmd = [rg, "--json", "--no-config", "--no-require-git", "--hidden", "--sort", "path"]
    cmd += ["--max-filesize", str(MAX_FILE_BYTES)] if base.is_dir() else []
    cmd += ["-B", str(around[0]), "-A", str(around[1])]
    if ignore_case:
        cmd.append("-i")
    if once:
        cmd += ["-m", "1"]
    named_folders = set(base_rel.split("/"))
    for name in sorted({*NOISE, ".git", ".hg", ".svn"} - named_folders):
        cmd += ["--glob", f"!**/{name}/**"]
    cmd += ["--", pattern, base_rel or "."]
    proc = subprocess.Popen(
        cmd,
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **window,
    )
    assert proc.stdout is not None and proc.stderr is not None
    errors: deque[bytes] = deque(maxlen=20)
    reader = threading.Thread(target=lambda: errors.extend(proc.stderr or ()), daemon=True)
    reader.start()

    def stop() -> None:
        clock.stopped = True
        proc.kill()

    alarm = threading.Timer(max(0.0, clock.end - time.monotonic()), stop)
    alarm.start()
    wanted = file_filter(file_glob) if base.is_dir() else None
    any_hit = False
    try:
        for raw in proc.stdout:
            event = json.loads(raw)
            if event["type"] not in ("match", "context"):
                continue
            data = event["data"]
            rel = _rg_text(data["path"]).replace("\\", "/").removeprefix("./")
            if not _matches(wanted, rel, base_rel):
                continue
            line = _rg_text(data["lines"]).rstrip("\r\n")
            spots = data["submatches"]
            start = -1
            if event["type"] == "match":
                # The offsets count bytes.
                begin = spots[0]["start"] if spots else 0
                start = len(line.encode("utf-8")[:begin].decode("utf-8", "ignore"))
            any_hit = True
            yield Hit(rel, data["line_number"], line, start)
        proc.wait()
        reader.join(1)
        # 2 is also what it says when one of a thousand files could not be opened.
        if proc.returncode == 2 and not any_hit and b"error" in b"".join(errors).lower():
            raise RipgrepFailed(b"".join(errors).decode("utf-8", "replace"))
    except (ValueError, KeyError) as exc:
        if not clock.stopped and not any_hit:
            raise RipgrepFailed(str(exc)) from exc
    finally:
        alarm.cancel()
        proc.kill()
        proc.stdout.close()
        proc.wait()


def _rg_text(field: dict[str, str]) -> str:
    """ripgrep gives text as it is, and what isn't UTF-8 as base64."""
    if "text" in field:
        return field["text"]
    return text_files.decode(base64.b64decode(field["bytes"]))


def _in_onedrive(base: Path) -> bool:
    """Whether a search under `base` comes through somebody's OneDrive on Windows."""
    names = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
    places = [Path(place) for name in names if (place := os.environ.get(name))]
    return any(base.is_relative_to(place) or place.is_relative_to(base) for place in places)


def hits(
    root: Path,
    base: Path,
    rx: re.Pattern[str],
    file_glob: str,
    around: tuple[int, int],
    once: bool,
    clock: Clock,
    skipped: Skipped,
    window: dict[str, Any],
) -> Iterator[Hit]:
    """The lines under `base` (a folder or one file) that match, file by file."""
    # ripgrep reads what is only in OneDrive as well, which downloads it.
    rg = None if _in_onedrive(base) else shutil.which("rg")
    # Windows finds one in the folder we stand in first. At the terminal that is the project, and
    # its own rg.exe is not one to run for a search nobody is asked about.
    if rg and os.path.isabs(rg):
        ignore_case = bool(rx.flags & re.IGNORECASE)
        try:
            yield from ripgrep_hits(
                rg, root, base, rx.pattern, ignore_case, file_glob, around, once, clock, window
            )
            return
        except (RipgrepFailed, OSError):
            pass  # nothing was found yet, so nothing comes twice
    yield from python_hits(root, base, rx, file_filter(file_glob), around, once, clock, skipped)
