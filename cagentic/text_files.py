"""Reading and writing a person's text files without changing what they are.

A file is bytes and the tools work on text. In between sit an encoding, sometimes a byte order
mark, and line endings, and an edit has to hand all three back the way it found them. Everything
used to be read as UTF-8 with the bad bytes replaced and written back as UTF-8, so changing one
word in a Windows-1252 file turned every accented letter in it into "\\ufffd" for good, and a
UTF-16 file (what Windows PowerShell's `>` writes) read as noise.

`load` says what a file is, `save` keeps it that way. Neither translates line endings: the text
holds the "\\r\\n" that is on the disk.

This is a leaf: it imports nothing from the package, so any layer can use it.
"""

from __future__ import annotations

import codecs
import locale
import os
import time
from pathlib import Path
from typing import Iterator, NamedTuple


class NotTextError(ValueError):
    """The file holds no text: a picture, a program, an archive."""


class Encoding(NamedTuple):
    """How a file's bytes became text, exactly enough to turn it back into the same bytes."""

    codec: str
    bom: bytes = b""
    errors: str = "strict"


UTF8 = Encoding("utf-8")
MARKED = Encoding("utf-8", codecs.BOM_UTF8)

# UTF-32 first: its little-endian mark starts with UTF-16's.
_MARKS = (
    MARKED,
    Encoding("utf-32-le", codecs.BOM_UTF32_LE),
    Encoding("utf-32-be", codecs.BOM_UTF32_BE),
    Encoding("utf-16-le", codecs.BOM_UTF16_LE),
    Encoding("utf-16-be", codecs.BOM_UTF16_BE),
)


def _code_page() -> str:
    """What this computer's older programs save text in: cp1252, cp1254, cp932..."""
    # getencoding() (3.11) answers for the system even when Python itself runs in UTF-8 mode.
    ask = getattr(locale, "getencoding", None)
    try:
        name = codecs.lookup(ask() if ask else locale.getpreferredencoding(False)).name
    except LookupError:
        return "cp1252"
    return "cp1252" if name in ("utf-8", "ascii") else name


def _decodes(data: bytes, encoding: Encoding) -> bool:
    try:
        data[len(encoding.bom) :].decode(encoding.codec, encoding.errors)
    except UnicodeDecodeError:
        return False
    return True


def detect(data: bytes) -> Encoding | None:
    """The encoding of these bytes, or None when they are not text."""
    for marked in _MARKS:
        if data.startswith(marked.bom):
            return marked if _decodes(data, marked) else None
    if b"\0" in data[:8192]:  # git's own test for a binary file
        return None
    if _decodes(data, UTF8):
        return UTF8
    # UTF-8 with a few broken bytes, or a code page? In a code page file nearly every accented
    # letter is a broken byte. surrogateescape carries the broken ones through untouched.
    text = data.decode("utf-8", "surrogateescape")
    broken = sum("\udc80" <= ch <= "\udcff" for ch in text)
    if sum(ch > "\x7f" for ch in text) - broken > broken:
        return Encoding("utf-8", errors="surrogateescape")
    # latin-1 gives every byte a letter, so it always works.
    for codec in (_code_page(), "cp1252"):
        if _decodes(data, Encoding(codec)):
            return Encoding(codec)
    return Encoding("latin-1")


def decode(data: bytes) -> str:
    """These bytes as text to look at. Never fails: what is not text comes out as "\\ufffd"."""
    encoding = detect(data)
    if encoding is None:
        return data.decode("utf-8", "replace")
    return printable(data[len(encoding.bom) :].decode(encoding.codec, encoding.errors))


def elsewhere(info: os.stat_result) -> bool:
    """Whether only the file's name is on this computer, so that reading it downloads it.

    OneDrive leaves files like that ("available when online"), and so does iCloud on a Mac.
    """
    # FILE_ATTRIBUTE_OFFLINE, _RECALL_ON_OPEN and _RECALL_ON_DATA_ACCESS; SF_DATALESS.
    on_windows = getattr(info, "st_file_attributes", 0) & 0x00441000
    return bool(on_windows or getattr(info, "st_flags", 0) & 0x40000000)


def printable(text: str) -> str:
    """`text` without the half characters that no JSON, terminal or database accepts."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def split_lines(text: str) -> list[str]:
    """The lines with their endings on, counted the way editors, grep and git count them.

    str.splitlines also breaks at a form feed and a few rarer characters, which put every line
    number after one of those off by one.
    """
    end = "\n" if "\n" in text or "\r" not in text else "\r"
    *lines, rest = text.split(end)
    return [line + end for line in lines] + ([rest] if rest else [])


def stream_lines(path: Path) -> Iterator[str]:
    """The lines, endings on, of a file too big to hold in memory."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    # Up to a line end, or the letter that the cut goes through looks like a broken byte.
    encoding = detect(head[: head.rfind(b"\n") + 1] or head)
    if encoding is None:
        raise NotTextError(f"{path.name} is not a text file")
    with open(path, encoding=encoding.codec, errors="replace", newline="") as f:
        for number, line in enumerate(f):
            yield line.lstrip("\ufeff") if number == 0 else line


def load(path: Path) -> tuple[str, Encoding]:
    """A file's text and its encoding. Raises NotTextError for a binary file."""
    data = path.read_bytes()
    encoding = detect(data)
    if encoding is None:
        raise NotTextError(f"{path.name} is not a text file")
    return data[len(encoding.bom) :].decode(encoding.codec, encoding.errors), encoding


def save(path: Path, text: str, encoding: Encoding | None = None) -> str:
    """Write `text` in `encoding`; without one, in the encoding the file has now, or UTF-8.

    Returns a sentence when that was not possible, "" otherwise.
    """
    old: bytes | None = None
    try:
        old = path.read_bytes()
    except OSError:
        pass  # a new file, or one we may not read: the write below says which
    encoding = encoding or (detect(old) if old else None) or UTF8
    note = ""
    # Encoded before the file is opened. Opening it for writing empties it, so a character that
    # could not be encoded used to leave an empty file behind.
    try:
        data = encoding.bom + text.encode(encoding.codec, encoding.errors)
    except UnicodeEncodeError:
        if encoding.codec.startswith("utf"):
            data = encoding.bom + printable(text).encode(encoding.codec)
        else:
            data = printable(text).encode("utf-8")
            note = (
                f"The file is now UTF-8: it was {encoding.codec}, which has no way to write "
                "one of the new characters."
            )
    try:
        _put(path, data, old is not None)
    except OSError:
        if old:  # a full disk: the old text fitted, so put that back
            try:
                _put(path, old, True)
            except OSError:
                pass
        raise
    return note


# On Windows another program's open file can't be written. OneDrive and virus scanners open each one
# that was just saved, for a moment, and that is when a model changes it for the second time.
_IN_USE = (0.05, 0.15, 0.4) if os.name == "nt" else ()


def _put(path: Path, data: bytes, exists: bool) -> None:
    """Write into the file itself, not into a new one that takes its place: that keeps links,
    permissions and what an editor has open.

    Windows refuses "wb" for a hidden file, and on a drive shared by a NAS or a Linux server every
    file whose name starts with a dot (.env, .gitignore) is hidden.
    """
    for wait in (*_IN_USE, None):
        try:
            with open(path, "r+b" if exists else "wb") as f:
                f.write(data)
                f.truncate()
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)
