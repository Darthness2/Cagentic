"""Word, Excel, PowerPoint and PDF files out of what a model writes.

There is no tool of its own for it. `write_file` with a name like report.docx takes Markdown and
comes here, because every model can write a file and can write Markdown, a small one as well, while
another tool with a schema for slides and cells is one more thing it gets wrong. What the person
approves is the text, and it can be undone like any other file.

Nothing here needs a package: Office files are ZIPs of XML, and a PDF is text with a table at its
end. `make_docx`, `make_xlsx`, `make_pptx` and `make_pdf` write one kind each.
"""

from __future__ import annotations

import hashlib
import json
import locale
import re
import subprocess
import sys
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import make_docx, make_pdf, make_pptx, make_xlsx, marked_text, storage
from .office_parts import MAKER

KINDS = frozenset((".docx", ".xlsx", ".pptx", ".pdf"))


# What a file was made from, by the checksum of the file. With it the next wish ("make the title
# shorter") is an edit of that text, where the model would have to write all of it again from what
# read_file can still get out of the document. Once another program saves the file, the checksum is
# another one, and the text, which knows nothing of that change, isn't used any more.
_SOURCES = "made_files"
_KEPT = 300
_LONGEST = 1_000_000


class MakeError(ValueError):
    """This can't become such a file. Says why, and what to write instead."""


def _rows_as_text(rows: list[Any]) -> str:
    """Rows as a model passes them in JSON, as a table in Markdown."""
    if rows and all(isinstance(row, dict) for row in rows):
        heads = list(dict.fromkeys(key for row in rows for key in row))
        rows = [heads, *([row.get(key) for key in heads] for row in rows)]
    if not rows or not all(isinstance(row, list) and row for row in rows):
        raise MakeError("rows have to be lists of cells, all of the same length")

    def cell(value: Any) -> str:
        said = "" if value is None else str(value)
        return said.replace("|", "\\|").replace("\n", "<br>")

    lines = ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]])


def as_text(content: Any, kind: str) -> Any:
    """The rows of a table, or sheets of them by name, as the text that stands for them."""
    if kind == ".xlsx" and isinstance(content, str) and content.lstrip()[:1] in ("[", "{"):
        try:
            content = json.loads(content)
        except ValueError:
            return content
    if isinstance(content, dict) and isinstance(content.get("sheets"), (list, dict)):
        content = content["sheets"]
    if isinstance(content, list) and all(
        isinstance(s, dict) and isinstance(s.get("rows"), list) for s in content
    ):
        content = {str(s.get("name") or f"Sheet{n}"): s for n, s in enumerate(content, 1)}
    if isinstance(content, dict):
        sheets = []
        for name, rows in content.items():
            rows = rows.get("rows") if isinstance(rows, dict) else rows
            if not isinstance(rows, list):
                return content
            sheets.append(f"## {name}\n\n{_rows_as_text(rows)}\n")
        return "\n".join(sheets)
    return _rows_as_text(content) if isinstance(content, list) else content


def problem(kind: str, content: str) -> str:
    """Why *content* can't become such a file, or "". Asked before the person is."""
    if not content.strip():
        return "there is nothing to put into it"
    if re.match(r"\s*(?:<!doctype html|<html\b|<\?xml|<(?:h1|div|p|body|table)\b)", content, re.I):
        return f"a {kind} file is made from Markdown, not from HTML"
    if re.match(r"\s*\\documentclass", content):
        return f"a {kind} file is made from Markdown, not from LaTeX"
    return make_xlsx.check(content) if kind == ".xlsx" else ""


def make(path: Path, content: str) -> tuple[bytes, str, list[str]]:
    """The file, its size in a few words ("3 slides"), and what the model should know about it."""
    kind = path.suffix.lower()
    if why := problem(kind, content):
        raise MakeError(why)
    title = marked_text.title_of(marked_text.blocks(content)) or path.stem
    notes: list[str] = []
    if re.search(r"!\[[^\]]*\]\([^)]+\)", content):
        notes.append("Pictures can't be put in yet: only their description is there.")
    if kind == ".xlsx":
        data, about, more = make_xlsx.make(content, title)
    else:
        makers = {".docx": make_docx.make, ".pptx": make_pptx.make, ".pdf": make_pdf.make}
        try:
            data, about, more = makers[kind](content, title, _letter_paper())
        except make_pdf.CantSet as exc:
            raise MakeError(str(exc)) from exc
    _keep(data, content)
    return data, about, notes + more


def _keep(data: bytes, content: str) -> None:
    if len(content) > _LONGEST:
        return
    try:
        storage.put(_SOURCES, hashlib.sha256(data).hexdigest(), {"text": content})
        for key, _date in storage.dates(_SOURCES)[_KEPT:]:
            storage.delete(_SOURCES, key)
    except (OSError, storage.sqlite3.Error):
        pass  # the file is what was asked for; without this, a change takes writing it again


def source(path: Path) -> str | None:
    """The text a file was made from, or None when it isn't known or the file has changed since."""
    if path.suffix.lower() not in KINDS:
        return None
    try:
        kept = storage.get(_SOURCES, hashlib.sha256(path.read_bytes()).hexdigest())
    except (OSError, storage.sqlite3.Error):
        return None
    return str(kept["text"]) if isinstance(kept, dict) and "text" in kept else None


def worked_out(path: Path, text: str) -> str:
    """What the formulas in the text of a workbook come to, for a model that reads that text."""
    if path.suffix.lower() != ".xlsx":
        return ""
    said, wrong = make_xlsx.results(text)
    if not said and not wrong:
        return ""
    more = f"; and {len(said) - 100} more" if len(said) > 100 else ""
    return f"[The formulas come to: {'; '.join(wrong[:20] + said[:100])}{more}]"


def is_ours(path: Path) -> bool:
    """Whether Cagentic made this file and no other program has saved it since.

    Only then may a new text take its place. A document from Word has a design, pictures and
    comments that no text has, and writing over it would lose them.
    """
    try:
        if path.suffix.lower() == ".pdf":
            data = path.read_bytes()
            return f"/Producer ({MAKER})".encode() in data and data.count(b"%%EOF") == 1
        with zipfile.ZipFile(path) as zf:
            return f"<Application>{MAKER}</Application>".encode() in zf.read("docProps/app.xml")
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return False


@lru_cache(maxsize=1)
def _letter_paper() -> bool:
    """Whether paper is Letter here, as in North America, and not A4."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\International") as key:
                return str(winreg.QueryValueEx(key, "iPaperSize")[0]) == "1"
        except OSError:
            return False
    here = locale.getlocale()[0] or ""
    if sys.platform == "darwin":
        # An app that was started from the Dock has no language in its environment.
        try:
            asked = ["/usr/bin/defaults", "read", "-g", "AppleLocale"]
            here = subprocess.run(asked, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    region = re.split(r"[_-]", here.partition("@")[0])[-1]
    return region in ("US", "CA", "MX", "PH", "CL", "CO", "VE")
