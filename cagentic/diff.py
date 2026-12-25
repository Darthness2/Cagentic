"""Colorized unified diffs for terminal display."""

from __future__ import annotations

import difflib
import os.path
import re
from collections import Counter

from . import ui

# Keep file-edit diffs short in the terminal — show a preview and cut off.
DEFAULT_MAX_LINES = 12
# A minified file is one line of a megabyte. This much of a line is shown, around the change.
_LINE_WIDTH = 300
# Up to this many lines are compared with each other; difflib takes minutes over more.
_COMPARED = 4000


def _same_ends(a: list[str], b: list[str]) -> tuple[int, int]:
    """How many lines at the start and at the end of both are the same.

    Comparing takes time by the square of the lines, and an edit leaves nearly all of them alone:
    one changed word in a JSON file of half a megabyte took twenty seconds to show and twenty
    more to make.
    """
    most = min(len(a), len(b))
    head = 0
    while head < most and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < most - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    return head, tail


def _shorten(lines: list[str]) -> list[str]:
    """Diff lines cut to a readable width, with what changed still in view."""
    out = list(lines)
    for i, line in enumerate(lines):
        if len(line) <= _LINE_WIDTH or line.startswith("@@"):
            continue
        # The line it replaces, or is replaced by, is as far away as its block is long.
        run = i
        while run and lines[run - 1][:1] == line[:1]:
            run -= 1
        end = i
        while end < len(lines) and lines[end][:1] == line[:1]:
            end += 1
        other = i + (end - run) if line[0] == "-" else i - (end - run) if line[0] == "+" else i
        pair = lines[other] if 0 <= other < len(lines) and other != i else line
        same = len(os.path.commonprefix([line[1:], pair[1:]])) if pair[:1] != line[:1] else 0
        at = max(1, same - _LINE_WIDTH // 3)
        cut = line[at : at + _LINE_WIDTH]
        after = "…" if at + _LINE_WIDTH < len(line) else ""
        out[i] = f"{line[0]}{'…' if at > 1 else ''}{cut}{after}"
    return out


def render(
    old: str,
    new: str,
    path: str,
    context: int = 3,
    max_lines: int = DEFAULT_MAX_LINES,
    colorize: bool = True,
) -> str:
    """Return a unified-diff string, truncated to `max_lines`.

    Empty if nothing changed. When the diff is longer than `max_lines`, the
    preview is cut off and a '… +N more lines' marker is appended so you can
    see something changed without flooding the terminal.

    `colorize=False` yields plain text — needed by non-terminal consumers such
    as the gateway, which puts the diff in a JSON event where ANSI escapes
    would be rendered literally by the browser.
    """
    old_lines = old.splitlines(keepends=False)
    new_lines = new.splitlines(keepends=False)
    if old == new:
        return ""

    head, tail = _same_ends(old_lines, new_lines)
    if head == len(old_lines) == len(new_lines):
        return "  (only the line endings change)"
    hidden = 0
    if len(old_lines) == len(new_lines) and len(old_lines) - head - tail > _COMPARED:
        # A word replaced all through a big file: line by line is exact, and enough to show the
        # first of them.
        changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
        if max_lines < len(changed) < len(old_lines) // 2:
            hidden, end = 2 * (len(changed) - max_lines), changed[max_lines]
            old_lines, new_lines, tail = old_lines[:end], new_lines[:end], 0
    skip, keep = max(0, head - context), max(0, tail - context)
    diff_lines = list(
        difflib.unified_diff(
            old_lines[skip : len(old_lines) - keep],
            new_lines[skip : len(new_lines) - keep],
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context,
            lineterm="",
        )
    )
    if skip:
        diff_lines = [
            re.sub(r"(?<=[-+])\d+", lambda m: str(int(m[0]) + skip), line, count=2)
            if line.startswith("@@")
            else line
            for line in diff_lines
        ]

    out = []
    shown = _shorten(diff_lines[:max_lines])
    for line in shown:
        line = ui.sanitize(line)
        if not colorize:
            out.append(line)
            continue
        if line.startswith("+++") or line.startswith("---"):
            rendered = ui.color(line, ui.BOLD)
        elif line.startswith("@@"):
            rendered = ui.color(line, ui.DUSK)
        elif line.startswith("+"):
            rendered = ui.color(line, ui.GREEN)
        elif line.startswith("-"):
            rendered = ui.color(line, ui.RED)
        else:
            rendered = ui.color(line, ui.SOFT)
        out.append(ui.truncate(rendered, ui.width()))

    remaining = len(diff_lines) - len(shown) + hidden
    if remaining > 0:
        note = f"  … +{remaining} more diff line(s) (truncated)"
        out.append(note if not colorize else ui.truncate(ui.color(note, ui.SOFT), ui.width()))
    return "\n".join(out)


def stats(old: str, new: str) -> tuple[int, int]:
    """(additions, deletions) line counts."""
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    head, tail = _same_ends(old_lines, new_lines)
    old_lines = old_lines[head : len(old_lines) - tail]
    new_lines = new_lines[head : len(new_lines) - tail]
    if len(old_lines) + len(new_lines) > _COMPARED:
        before, after = Counter(old_lines), Counter(new_lines)
        return (after - before).total(), (before - after).total()
    # Compared the way render() does it, so the counts are the ones of the diff that is shown.
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    adds = dels = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            dels += i2 - i1
            adds += j2 - j1
        elif tag == "delete":
            dels += i2 - i1
        elif tag == "insert":
            adds += j2 - j1
    return adds, dels
