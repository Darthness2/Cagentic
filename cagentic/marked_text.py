"""Markdown as blocks: what `made_files` turns into a Word, Excel, PowerPoint or PDF file.

Every model writes Markdown without being told how, so that is what it hands over for a document.
This reads the part of it that models use: headings, paragraphs, lists, tables, code, quotes, lines,
and bold, italic, struck-out, code and links inside them. What isn't understood stays as text, so
nothing that was written goes missing.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Run:
    """A piece of text that looks the same from its first letter to its last."""

    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    strike: bool = False
    link: str = ""


@dataclass
class Block:
    """`kind` is heading, text, item, table, code, quote, rule or page (a page break)."""

    kind: str
    runs: list[Run] = field(default_factory=list)
    level: int = 0  # of a heading from 1, of a list item from 0
    number: int = 0  # of an item in a numbered list, 0 for a bullet
    rows: list[list[str]] = field(default_factory=list)  # of a table, its heading first, as written
    aligns: list[str] = field(default_factory=list)  # "", "left", "center" or "right" per column
    text: str = ""  # of a code block


_ESCAPED = r"\\([\\`*_{}\[\]()#+\-.!|~<>$])"
_INLINE = re.compile(
    _ESCAPED + r"|(?P<tick>`+)(?P<code>.+?)(?<!`)(?P=tick)(?!`)"
    r"|!\[(?P<alt>[^\]]*)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)"
    r"|\[(?P<label>[^\[\]]+)\]\(<?(?P<url>(?:[^()\s<>]|\([^()\s]*\))+)>?(?:\s+\"[^\"]*\")?\)"
    r"|<(?P<auto>https?://[^\s<>]+)>|(?P<bare>https?://[^\s<>\"*]*[^\s<>\"*.,;:!?)\]'])"
    r"|(?P<br><br\s*/?>)"
    r"|(?P<both>\*\*\*|___)(?=\S)(?P<bi>.+?)(?<=\S)(?P=both)"
    r"|\*\*(?=\S)(?P<b1>.+?)(?<=\S)\*\*(?!\*)|(?<!\w)__(?=\S)(?P<b2>.+?)(?<=\S)__(?!\w)"
    r"|\*(?=[^\s*])(?P<i1>.+?)(?<=[^\s*])\*(?!\*)|(?<!\w)_(?=[^\s_])(?P<i2>.+?)(?<=[^\s_])_(?!\w)"
    r"|~~(?=\S)(?P<gone>.+?)(?<=\S)~~",
    re.DOTALL | re.IGNORECASE,
)


def inline(text: str, like: Run = Run("")) -> list[Run]:
    """The runs of one paragraph. A line break in it stays a "\\n"."""
    runs: list[Run] = []

    def say(words: str, **looks: object) -> None:
        if words:
            runs.append(replace(like, text=words, **looks))  # type: ignore[arg-type]

    at = 0
    for m in _INLINE.finditer(text):
        say(html.unescape(text[at : m.start()]))
        at = m.end()
        if m[1]:
            say(m[1])
        elif m["code"]:
            say(m["code"].strip() or m["code"], code=True)
        elif m["alt"] is not None:
            say(m["alt"], italic=True)
        elif m["label"]:
            runs += inline(m["label"], replace(like, link=m["url"]))
        elif m["auto"] or m["bare"]:
            say(m["auto"] or m["bare"], link=like.link or m["auto"] or m["bare"])
        elif m["br"]:
            say("\n")
        elif m["bi"]:
            runs += inline(m["bi"], replace(like, bold=True, italic=True))
        elif m["b1"] or m["b2"]:
            runs += inline(m["b1"] or m["b2"], replace(like, bold=True))
        elif m["i1"] or m["i2"]:
            runs += inline(m["i1"] or m["i2"], replace(like, italic=True))
        else:
            runs += inline(m["gone"], replace(like, strike=True))
    say(html.unescape(text[at:]))
    return runs


def plain(runs: list[Run]) -> str:
    return "".join(run.text for run in runs)


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[^`]*$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_RULE = re.compile(r"^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_ITEM = re.compile(r"^([ \t]*)(?:([-*+\u2022])|(\d{1,9})[.)])[ \t]+(.*)$")
_PAGE = re.compile(r"^\s*(?:<!--\s*page-?\s?break\s*-->|\\(?:pagebreak|newpage)|\f)\s*$", re.I)
_LINE_UP = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
# A line that was broken only because the writer's window ended has about this many letters. A
# shorter one ends there on purpose: an address, the name under a letter.
_WRAPPED = 60


def cells(line: str) -> list[str]:
    """The cells of one row of a table. "\\|" is a stroke in the text, and so is one in `code`."""
    line = line.strip()
    line = line[1:] if line.startswith("|") else line
    out: list[str] = []
    cell, ticked, quoted, at = "", False, False, 0
    while at < len(line):
        ch = line[at]
        if ch == "\\" and line[at + 1 : at + 2] == "|":
            cell, at = cell + "|", at + 2
            continue
        ticked ^= ch == "`" and (ticked or "`" in line[at + 1 :])
        # ="a|b" in a formula
        quoted ^= ch == '"' and cell.lstrip("` ").startswith("=")
        if ch == "|" and not ticked and not quoted:
            out, cell, quoted = [*out, cell.strip()], "", False
        else:
            cell += ch
        at += 1
    return [*out, cell.strip()] if cell.strip() else out


def _is_table(lines: list[str], at: int) -> bool:
    return (
        "|" in lines[at]
        and at + 1 < len(lines)
        and "|" in lines[at + 1] + lines[at]
        and bool(_LINE_UP.match(lines[at + 1]))
        and len(cells(lines[at + 1])) == len(cells(lines[at]))
    )


def _table(lines: list[str], at: int) -> tuple[Block, int]:
    head = cells(lines[at])
    aligns = []
    for mark in cells(lines[at + 1]):
        left, right = mark.startswith(":"), mark.endswith(":")
        aligns.append("center" if left and right else "right" if right else "left" * left)
    rows, at = [head], at + 2
    while at < len(lines) and "|" in lines[at] and lines[at].strip():
        row = cells(lines[at])
        rows.append(row)
        at += 1
    wide = max(map(len, rows))
    rows = [row + [""] * (wide - len(row)) for row in rows]
    return Block("table", rows=rows, aligns=aligns + [""] * (wide - len(aligns))), at


def _starts_something(lines: list[str], at: int) -> bool:
    line = lines[at]
    return bool(
        not line.strip()
        or _HEADING.match(line)
        or _FENCE.match(line)
        or _RULE.match(line)
        or _PAGE.match(line)
        or _ITEM.match(line)
        or line.lstrip().startswith(">")
        or _is_table(lines, at)
    )


def _joined(lines: list[str]) -> str:
    """The lines of one paragraph as its text."""
    out = ""
    for n, line in enumerate(lines):
        ends = line.endswith(("  ", "\\")) or len(line.strip()) < _WRAPPED
        text = line.strip().removesuffix("\\")
        out += text + ("" if n == len(lines) - 1 else "\n" if ends else " ")
    return out


def blocks(text: str) -> list[Block]:
    """All the blocks of *text*, in their order."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").removeprefix("\ufeff").expandtabs(4)
    text = re.sub(r"\A---\n(?:[\w-]+:.*\n|[ -].*\n)+---\n", "", text)  # a page's front matter
    text = re.sub(r"<!--(?!\s*page-?\s?break).*?-->", "", text, flags=re.DOTALL | re.I)
    lines = text.split("\n")
    out: list[Block] = []
    indents: list[int] = []  # of the lists that are open, the outermost first
    at = 0
    while at < len(lines):
        line = lines[at]
        item = _ITEM.match(line)
        if not line.strip():
            at += 1
            continue
        if not item and not line.startswith(" "):
            indents = []
        if fence := _FENCE.match(line):
            mark, inside, at = fence[1], [], at + 1
            while at < len(lines) and not re.match(
                rf"^\s*{re.escape(mark[0])}{{{len(mark)},}}\s*$", lines[at]
            ):
                inside.append(lines[at])
                at += 1
            out.append(Block("code", text="\n".join(inside)))
            at += 1
        elif _PAGE.match(line):
            out.append(Block("page"))
            at += 1
        elif heading := _HEADING.match(line):
            out.append(Block("heading", inline(heading[2]), level=len(heading[1])))
            at += 1
        elif _RULE.match(line):
            out.append(Block("rule"))
            at += 1
        elif _is_table(lines, at):
            table, at = _table(lines, at)
            out.append(table)
        elif item:
            indent = len(item[1])
            while indents and indents[-1] > indent:
                indents.pop()
            if not indents or indent > indents[-1] + 1:
                indents.append(indent)
            said, at = [item[4]], at + 1
            while at < len(lines) and not _starts_something(lines, at):
                said.append(lines[at])
                at += 1
            words = re.sub(r"^\[( |x|X)\]\s+", _tick, _joined(said))
            number = int(item[3]) if item[3] else 0
            out.append(Block("item", inline(words), level=len(indents) - 1, number=number))
        elif line.lstrip().startswith(">"):
            said = []
            while at < len(lines) and lines[at].lstrip().startswith(">"):
                said.append(re.sub(r"^\s*>\s?", "", lines[at]))
                at += 1
            for part in re.split(r"\n\s*\n", "\n".join(said)):
                if part.strip():
                    out.append(Block("quote", inline(_joined(part.strip("\n").split("\n")))))
        else:
            said, at = [line], at + 1
            while at < len(lines) and not _starts_something(lines, at):
                said.append(lines[at])
                at += 1
            out.append(Block("text", inline(_joined(said))))
    return out


def _tick(box: re.Match[str]) -> str:
    return "\u2610 " if box[1] == " " else "\u2611 "


def title_of(parts: list[Block]) -> str:
    """What the document is called: its first heading."""
    return next((plain(b.runs).strip() for b in parts if b.kind == "heading"), "")
