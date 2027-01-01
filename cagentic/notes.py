"""Persistent notes — a markdown knowledge base the assistant can read/write.

Notes live as plain .md files at ~/.config/cagentic/notes/<name>.md so they
work outside Cagentic too (open in any editor, sync via iCloud/Drive, etc.).
A note's name is its file name, in any language; what a file can't be called on
Windows, macOS or Linux becomes a dash. The assistant uses note_write /
note_get / note_list / note_search to remember things between sessions without
you having to repeat yourself.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import text_files
from .config import _patiently, config_dir
from .sessions import fold

# Names that Windows keeps for devices, whatever comes after the first dot.
_DEVICES = {"con", "prn", "aux", "nul"} | {f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10)}


def notes_dir(*, create: bool = True) -> Path:
    d = config_dir() / "notes"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def slugify(name: str) -> str:
    """Map a free-form note name to a safe filename stem.

    It kept a-z only until Dec 2026: "Şarkılar" became "ark-lar", and every title in Russian or
    Chinese "untitled", so that each new note took the place of the last one.
    """
    s = unicodedata.normalize("NFC", str(name)).strip().lower().replace("i\u0307", "i")
    s = "".join(c if c in "._-" or unicodedata.category(c)[0] in "LMN" else "-" for c in s)
    s = re.sub(r"-{2,}", "-", s).strip("-. ")
    if s.split(".")[0] in _DEVICES:
        s = f"note-{s}"
    # A file name may have 255 bytes, and a letter can take four.
    return s.encode("utf-8")[:200].decode("utf-8", "ignore").strip("-. ") or "untitled"


def _files() -> list[Path]:
    directory = notes_dir(create=False)
    return sorted(directory.glob("*.md")) if directory.is_dir() else []


def _title(name: str) -> str:
    """A name without the ending of its file. "profile.md" became the file "profile.md.md", and
    what is looked for as "profile", the note that goes along with every message, wasn't it."""
    return re.sub(r"(?:\.md)+$", "", str(name).strip(), flags=re.I)


def _find(name: str) -> Path | None:
    """The file of a note, however its name is written: somebody may have put a "Shopping
    List.md" there themselves, and a small model leaves the accents out."""
    wanted = slugify(_title(name))
    exact = notes_dir(create=False) / f"{wanted}.md"
    if exact.is_file():
        return exact
    files = _files()
    for p in files:
        if fold(slugify(_title(p.stem))) == fold(wanted):
            return p
    # Written when only a-z was kept of a name.
    old = re.sub(r"[^a-z0-9._-]+", "-", str(name).strip().lower()).strip("-")
    return next((p for p in files if old and p.stem == old), None)


def _read(p: Path) -> str:
    """In whatever encoding an editor left it, with plain line ends."""
    return text_files.decode(p.read_bytes()).replace("\r\n", "\n")


@dataclass
class Note:
    name: str
    path: Path
    body: str
    updated_at: float

    def short(self) -> str:
        first = ""
        for ln in self.body.splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                first = ln
                break
        return f"{self.name:<24}  {first[:60]}".rstrip()


def write(name: str, body: str, *, append: bool = False) -> Note:
    """Write or overwrite a note. If `append`, prepend a timestamped entry."""
    p = _find(name) or notes_dir() / f"{slugify(_title(name))}.md"
    existing = _read(p) if p.exists() else ""
    stamp = time.strftime("%Y-%m-%d %H:%M")
    if append and existing:
        new_body = f"## {stamp}\n{body.strip()}\n\n{existing}"
    elif append:
        new_body = f"# {name}\n\n## {stamp}\n{body.strip()}\n"
    else:
        new_body = body if body.endswith("\n") else body + "\n"
    text_files.save(p, new_body.replace("\r\n", "\n").replace("\n", os.linesep))
    return Note(name=p.stem, path=p, body=new_body, updated_at=p.stat().st_mtime)


def get(name: str) -> Note | None:
    p = _find(name)
    return _note(p) if p else None


# The note about the person, under any of these names. The first with something in it counts.
PROFILE_NAMES = ("profile", "about-me", "me")


def profile() -> Note | None:
    """What the person is like, in their own file: it goes along with every message."""
    return next((n for name in PROFILE_NAMES if (n := get(name)) and n.body.strip()), None)


def _note(p: Path) -> Note | None:
    try:
        return Note(name=p.stem, path=p, body=_read(p), updated_at=p.stat().st_mtime)
    except OSError:
        return None


def delete(name: str) -> bool:
    p = _find(name)
    if p is None:
        return False
    _patiently(p.unlink)
    return True


def list_all() -> list[Note]:
    """Every note, the one changed last first."""
    found = [n for p in _files() if (n := _note(p))]
    return sorted(found, key=lambda n: n.updated_at, reverse=True)


def search(query: str, *, limit: int = 50) -> list[tuple[Note, list[str]]]:
    """The notes with every word of the query in their name or text, and up to five of the lines
    that have the most of them. "pasta sauce" used to find neither the note called that nor one
    with "sauce for the pasta" in it."""
    words = set(fold(query).split())
    out: list[tuple[Note, list[str]]] = []
    for n in list_all() if words else ():
        everything = fold(f"{n.name} {n.name.replace('-', ' ')} {n.body}")
        if not all(w in everything for w in words):
            continue
        lines = [ln.strip() for ln in n.body.splitlines()]
        hits = [(sum(w in fold(ln) for w in words), -i) for i, ln in enumerate(lines)]
        best = sorted((h for h in hits if h[0]), reverse=True)[:5]
        out.append((n, [lines[-i] for _, i in sorted(best, key=lambda h: -h[1])]))
        if len(out) >= limit:
            break
    return out
