"""The letters for a PDF: find fonts on this computer, measure text, and take out what was used.

A PDF has to bring its fonts along. The fourteen that every reader has know Western European letters
only, so "Şubat" or "Łódź" came out with holes. So a font of the computer goes in, and of that only
the letters that the document has: 60 KB for a page, where all of Arial is a megabyte.

Only TrueType outlines are read (.ttf, and .ttc collections), which is what Windows and macOS have.
"""

from __future__ import annotations

import os
import struct
import sys
from functools import lru_cache
from pathlib import Path

# For each way to write, the files to look for, the best first. Arial and its two doubles have the
# same widths, so a document breaks its lines at the same places on every computer.
_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "win32": {
        "": ("arial.ttf", "segoeui.ttf"),
        "b": ("arialbd.ttf", "segoeuib.ttf"),
        "i": ("ariali.ttf", "segoeuii.ttf"),
        "bi": ("arialbi.ttf", "segoeuiz.ttf"),
        "mono": ("consola.ttf", "cour.ttf"),
        "more": tuple(
            "segoeui.ttf seguisym.ttf YuGothM.ttc msgothic.ttc msyh.ttc simsun.ttc malgun.ttf "
            "msjh.ttc LeelawUI.ttf seguiemj.ttf".split()
        ),
    },
    "darwin": {
        "": ("Arial.ttf",),
        "b": ("Arial Bold.ttf",),
        "i": ("Arial Italic.ttf",),
        "bi": ("Arial Bold Italic.ttf",),
        "mono": ("Menlo.ttc", "Courier New.ttf"),
        "more": ("Arial Unicode.ttf", "Apple Symbols.ttf"),
    },
    "linux": {
        "": ("LiberationSans-Regular.ttf", "Arimo-Regular.ttf", "DejaVuSans.ttf", "FreeSans.ttf"),
        "b": ("LiberationSans-Bold.ttf", "Arimo-Bold.ttf", "DejaVuSans-Bold.ttf"),
        "i": ("LiberationSans-Italic.ttf", "Arimo-Italic.ttf", "DejaVuSans-Oblique.ttf"),
        "bi": ("LiberationSans-BoldItalic.ttf", "Arimo-BoldItalic.ttf"),
        "mono": ("LiberationMono-Regular.ttf", "Cousine-Regular.ttf", "DejaVuSansMono.ttf"),
        "more": ("DejaVuSans.ttf", "wqy-zenhei.ttc", "DroidSansFallbackFull.ttf", "FreeSans.ttf"),
    },
}


def _folders() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        own = [Path(local) / "Microsoft" / "Windows" / "Fonts"] if local else []
        return [Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts", *own]
    if sys.platform == "darwin":
        system = Path("/System/Library/Fonts")
        return [system / "Supplemental", system, Path("/Library/Fonts"), home / "Library/Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local/share/fonts"]


@lru_cache(maxsize=1)
def _files() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for folder in _folders():
        for where, _folders_in, names in os.walk(folder):
            for name in names:
                if name.lower().endswith((".ttf", ".ttc")):
                    found.setdefault(name.lower(), Path(where) / name)
    return found


class FontError(ValueError):
    """This file can't be used for a PDF."""


class Font:
    """One TrueType font: which letters it has, how wide they are, and their outlines."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data = path.read_bytes()
        start = 0
        if self._data[:4] == b"ttcf":  # several in one file, of which the first is the plain one
            start = struct.unpack_from(">I", self._data, 12)[0]
        if self._data[start : start + 4] not in (b"\0\1\0\0", b"true"):
            raise FontError(f"{path.name} has no TrueType outlines")
        self._tables: dict[str, tuple[int, int]] = {}
        for n in range(struct.unpack_from(">H", self._data, start + 4)[0]):
            tag, _sum, at, size = struct.unpack_from(">4sIII", self._data, start + 12 + 16 * n)
            self._tables[tag.decode("latin-1")] = (at, size)
        if not {"glyf", "loca", "cmap", "head", "hhea", "hmtx", "maxp"} <= self._tables.keys():
            raise FontError(f"{path.name} has no TrueType outlines")
        # Its maker may forbid taking it along in a document.
        if "OS/2" in self._tables and self._u16("OS/2", 8) & 0x000F == 2:
            raise FontError(f"{path.name} may not be put into a document")
        self.units = self._u16("head", 18)
        self.box = struct.unpack_from(">4h", self._data, self._tables["head"][0] + 36)
        self.ascent, self.descent = struct.unpack_from(
            ">2h", self._data, self._tables["hhea"][0] + 4
        )
        self.count = self._u16("maxp", 4)
        self._metrics = self._u16("hhea", 34)
        self._map = self._letters()
        self.name = "".join(ch for ch in path.stem if ch.isascii() and ch.isalnum()) or "Font"

    def _u16(self, table: str, at: int) -> int:
        return int(struct.unpack_from(">H", self._data, self._tables[table][0] + at)[0])

    def _letters(self) -> dict[int, int]:
        base = self._tables["cmap"][0]
        best = (0, 0)
        for n in range(struct.unpack_from(">H", self._data, base + 2)[0]):
            platform, kind, at = struct.unpack_from(">HHI", self._data, base + 4 + 8 * n)
            form = struct.unpack_from(">H", self._data, base + at)[0]
            if form in (4, 12) and (platform == 0 or (platform, kind) in ((3, 1), (3, 10))):
                best = max(best, (form, base + at))
        form, at = best
        out: dict[int, int] = {}
        if form == 12:
            for n in range(struct.unpack_from(">I", self._data, at + 12)[0]):
                first, last, glyph = struct.unpack_from(">III", self._data, at + 16 + 12 * n)
                out.update(zip(range(first, last + 1), range(glyph, glyph + last - first + 1)))
        elif form == 4:
            n = struct.unpack_from(">H", self._data, at + 6)[0] // 2
            ends = struct.unpack_from(f">{n}H", self._data, at + 14)
            starts = struct.unpack_from(f">{n}H", self._data, at + 16 + 2 * n)
            deltas = struct.unpack_from(f">{n}H", self._data, at + 16 + 4 * n)
            places = at + 16 + 6 * n
            offsets = struct.unpack_from(f">{n}H", self._data, places)
            for k in range(n):
                for code in range(starts[k], min(ends[k], 0xFFFE) + 1):
                    glyph = code
                    if offsets[k]:
                        where = places + 2 * k + offsets[k] + 2 * (code - starts[k])
                        glyph = struct.unpack_from(">H", self._data, where)[0]
                    if glyph or not offsets[k]:
                        out[code] = (glyph + deltas[k]) & 0xFFFF
        return {code: glyph for code, glyph in out.items() if 0 < glyph < self.count}

    def glyph(self, ch: str) -> int:
        """The number of the letter in this font, 0 when it hasn't got it."""
        return self._map.get(ord(ch), 0)

    def width(self, glyph: int) -> float:
        """How wide it is, for letters of the size 1."""
        at = self._tables["hmtx"][0] + 4 * min(glyph, self._metrics - 1)
        return float(struct.unpack_from(">H", self._data, at)[0] / self.units)

    def _outline(self, glyph: int) -> bytes:
        at, size = self._tables["loca"][0], self._tables["glyf"][0]
        if self._u16("head", 50):
            first, last = struct.unpack_from(">2I", self._data, at + 4 * glyph)
        else:
            first, last = (2 * v for v in struct.unpack_from(">2H", self._data, at + 2 * glyph))
        return self._data[size + first : size + last]

    def only(self, glyphs: set[int]) -> bytes:
        """The font with these letters alone. They keep their numbers; the others are empty."""
        outlines: dict[int, bytes] = {}
        left = [0, *glyphs]
        while left:
            glyph = left.pop()
            if glyph in outlines or glyph >= self.count:
                continue
            outline = outlines[glyph] = self._outline(glyph)
            if len(outline) > 10 and outline[0] & 0x80:  # made of others: "ş" is "s" and its tail
                at, more = 10, True
                while more:
                    flags, part = struct.unpack_from(">HH", outline, at)
                    left.append(part)
                    at += 4 + (4 if flags & 1 else 2)
                    at += 2 if flags & 8 else 4 if flags & 0x40 else 8 if flags & 0x80 else 0
                    more = bool(flags & 0x20)
        glyf, loca = bytearray(), bytearray()
        for glyph in range(self.count + 1):
            loca += struct.pack(">I", len(glyf))
            outline = outlines.get(glyph, b"")
            glyf += outline + b"\0" * (-len(outline) % 4)
        head = bytearray(self._table("head"))
        head[8:12] = b"\0\0\0\0"
        head[50:52] = b"\0\1"  # the places in `loca` have four bytes now
        kept = {
            tag: self._table(tag)
            for tag in ("cvt ", "fpgm", "hhea", "hmtx", "maxp", "prep")
            if tag in self._tables
        }
        tables = sorted(
            (kept | {"glyf": bytes(glyf), "loca": bytes(loca), "head": bytes(head)}).items()
        )
        power = len(tables).bit_length() - 1
        reach = 16 << power
        out = struct.pack(">IHHHH", 0x10000, len(tables), reach, power, 16 * len(tables) - reach)
        at, body = 12 + 16 * len(tables), b""
        for tag, data in tables:
            padded = data + b"\0" * (-len(data) % 4)
            total = sum(struct.unpack(f">{len(padded) // 4}I", padded)) & 0xFFFFFFFF
            out += struct.pack(">4sIII", tag.encode(), total, at + len(body), len(data))
            body += padded
        return out + body

    def _table(self, tag: str) -> bytes:
        at, size = self._tables[tag]
        return self._data[at : at + size]


@lru_cache(maxsize=24)
def _load(path: Path) -> Font | None:
    try:
        return Font(path)
    except (OSError, ValueError, struct.error, IndexError):
        return None


def candidates(way: str) -> list[Font]:
    """The fonts on this computer for text that is "", "b", "i", "bi" or "mono", or has letters
    which those don't have ("more")."""
    names = _FAMILIES.get(sys.platform, _FAMILIES["linux"])[way]
    paths = [_files()[name.lower()] for name in names if name.lower() in _files()]
    return [font for path in paths if (font := _load(path))]
