"""Write a PDF from Markdown, with nothing but the standard library.

`pypdf`, which reads PDFs here, can't set text. What a document needs of the format is small: pages,
fonts (see `fonts`), text at a place, lines, boxes and links. The text can be searched and copied.

Scripts whose letters change with their neighbours or run from the right (Arabic, Hebrew, Hindi)
need a shaping engine. Those are refused with a word on what to do, for the letters would stand there
one by one and in the wrong order. Word sets them well, so a .docx is the way.
"""

from __future__ import annotations

import re
import unicodedata
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import fonts, marked_text
from .make_docx import column_shares
from .marked_text import Block, Run
from .office_parts import MAKER, safe_link

_MARGIN = 72.0
_TEXT = 11.0
_LEAD = 1.42  # from one line to the next, in sizes
_TITLE = 24.0
_HEADINGS = (16.0, 13.5, 12.0, 11.0)
_BULLETS = "\u2022\u25e6\u25aa"
_GREY, _LINK, _PALE, _EDGE = "0.35 g", "0.02 0.39 0.76 rg", "0.95 g", "0.78 G"

_NEEDS_SHAPING = re.compile("[\u0590-\u08ff\u0900-\u0dff\u1000-\u109f\u1780-\u17ff\ufb1d-\ufefc]")
_NO_WIDTH = re.compile("[\u00ad\u200b-\u200f\u2028-\u202e\u2060-\u2064\ufe00-\ufe0f\ufeff]")
# A line may end behind each of these, for they are written without spaces.
_BREAKS = re.compile("([\u2e80-\u9fff\uac00-\ud7a3\uf900-\ufaff\uff00-\uffef])")


class CantSet(ValueError):
    """This text can't become a PDF here. Says why."""


@dataclass
class _Piece:
    """A word, or the space between two, as it is drawn."""

    text: str
    way: str  # which font: "", "b", "i", "bi" or "mono"
    size: float
    width: float
    link: str = ""
    strike: bool = False


@dataclass
class _Page:
    ops: list[str] = field(default_factory=list)
    links: list[tuple[float, float, float, float, str]] = field(default_factory=list)


class _Letters:
    """The fonts in use, and which of them has which letter."""

    def __init__(self) -> None:
        self.used: dict[int, tuple[fonts.Font, dict[int, str]]] = {}  # number -> font, its letters
        self._numbers: dict[fonts.Font, int] = {}
        self._where: dict[tuple[str, str], tuple[fonts.Font, int] | None] = {}
        self.missing: set[str] = set()
        if not fonts.candidates(""):
            raise CantSet("there is no font on this computer that a PDF can take along")

    def find(self, ch: str, way: str) -> tuple[fonts.Font, int] | None:
        """The font and the number of a letter. None for one that no font here has."""
        key = (ch, way)
        if key not in self._where:
            every = (*fonts.candidates(way), *fonts.candidates(""), *fonts.candidates("more"))
            self._where[key] = next(((f, glyph) for f in every if (glyph := f.glyph(ch))), None)
            if self._where[key] is None:
                self.missing.add(ch)
        return self._where[key]

    def width(self, text: str, way: str, size: float) -> float:
        found = (self.find(ch, way) for ch in text)
        return size * sum(at[0].width(at[1]) for at in found if at)

    def spans(self, text: str, way: str) -> list[tuple[int, str]]:
        """*text* as the numbers of its fonts and its letters there, as a PDF writes them."""
        out: list[tuple[int, str]] = []
        for ch in text:
            at = self.find(ch, way)
            if not at:
                continue
            font, glyph = at
            number = self._numbers.setdefault(font, len(self._numbers) + 1)
            self.used.setdefault(number, (font, {}))[1].setdefault(glyph, ch)
            if out and out[-1][0] == number:
                out[-1] = (number, out[-1][1] + f"{glyph:04X}")
            else:
                out.append((number, f"{glyph:04X}"))
        return out


class _Layout:
    def __init__(self, letter: bool) -> None:
        self.wide, self.high = (612.0, 792.0) if letter else (595.28, 841.89)
        self.letters = _Letters()
        self.pages = [_Page()]
        self.y = self.high - _MARGIN  # the top of what comes next

    @property
    def across(self) -> float:
        return self.wide - 2 * _MARGIN

    def new_page(self) -> None:
        self.pages.append(_Page())
        self.y = self.high - _MARGIN

    def room(self, height: float) -> None:
        """Go to the next page if *height* doesn't fit on this one any more."""
        if self.y - height < _MARGIN and self.y < self.high - _MARGIN - 1:
            self.new_page()

    def gap(self, height: float) -> None:
        if self.y < self.high - _MARGIN - 1:  # none at the top of a page
            self.y -= height

    def lines(
        self, runs: list[Run], size: float, across: float, bold: bool = False
    ) -> list[list[_Piece]]:
        """The text broken into lines that are no wider than *across*."""
        out: list[list[_Piece]] = [[]]
        at = 0.0

        def put(words: str, run: Run) -> None:
            nonlocal at
            heavy = run.bold or bold
            way = "mono" if run.code else "b" * heavy + "i" * run.italic
            real = size * 0.92 if run.code else size
            width = self.letters.width(words, way, real)
            if width > across and len(words) > 1:  # an address without a place to break
                half = len(words) // 2
                put(words[:half], run)
                put(words[half:], run)
                return
            # What is glued to the word before ("**bold**,") goes to the next line with it.
            if at + width > across and not words.isspace() and out[-1]:
                carried: list[_Piece] = []
                while out[-1] and not out[-1][-1].text.isspace() and not _BREAKS.match(words):
                    carried.insert(0, out[-1].pop())
                if not out[-1]:  # the line is one word
                    out[-1], carried = carried, []
                if sum(p.width for p in carried) + width > across:
                    out[-1] += carried
                    carried = []
                out.append(carried)
                at = sum(p.width for p in carried)
            if words.isspace() and not out[-1] and len(out) > 1:
                return
            out[-1].append(_Piece(words, way, real, width, safe_link(run.link), run.strike))
            at += width

        for run in runs:
            said = _NO_WIDTH.sub("", unicodedata.normalize("NFC", run.text))
            for n, line in enumerate(said.split("\n")):
                if n:
                    out.append([])
                    at = 0.0
                for word in re.split(r"([ \t]+)", line):
                    for part in _BREAKS.split(word):
                        if part:
                            put(" " if part.isspace() and not run.code else part, run)
            if run.link and not safe_link(run.link) and run.link != run.text:
                put(f" ({run.link})", Run(""))
        return out

    def draw(self, line: list[_Piece], x: float, base: float, color: str = "0 g") -> None:
        """One line of text that stands on *base*."""
        page = self.pages[-1]
        for piece in line:
            tone = _LINK if piece.link else color
            at = x
            for number, codes in self.letters.spans(piece.text, piece.way):
                font = self.letters.used[number][0]
                page.ops.append(
                    f"{tone} BT /F{number} {piece.size:g} Tf {at:.2f} {base:.2f} Td <{codes}> Tj ET"
                )
                at += piece.size * sum(
                    font.width(int(codes[n : n + 4], 16)) for n in range(0, len(codes), 4)
                )
            under = base - 1.5 if piece.link else base + piece.size * 0.3 if piece.strike else None
            if under is not None:
                page.ops.append(f"{tone} {x:.2f} {under:.2f} {piece.width:.2f} 0.6 re f")
            if piece.link:
                page.links.append((x, base - 3, x + piece.width, base + piece.size, piece.link))
            x += piece.width

    def paragraph(
        self,
        runs: list[Run],
        size: float = _TEXT,
        indent: float = 0.0,
        bold: bool = False,
        color: str = "0 g",
        mark: str = "",
        bar: bool = False,
    ) -> None:
        lead = size * (_LEAD if size < 14 else 1.22)
        lines = self.lines(runs, size, self.across - indent, bold)
        self.room(lead * min(len(lines), 2))  # its first line doesn't stay behind alone
        for n, line in enumerate(lines):
            self.room(lead)
            base = self.y - lead * 0.74
            if n == 0 and mark:
                width = self.letters.width(mark + " ", "", size)
                left = _MARGIN + indent - max(width, 14 if mark in _BULLETS else width)
                self.draw([_Piece(mark, "", size, width)], left, base)
            if bar:
                self.pages[-1].ops.append(
                    f"0.75 g {_MARGIN + indent - 12:.2f} {self.y - lead:.2f} 2.2 {lead:.2f} re f"
                )
            self.draw(line, _MARGIN + indent, base, color)
            self.y -= lead

    def code(self, text: str) -> None:
        size = 9.5
        lead = size * 1.35
        wide = self.letters.width("0", "mono", size) or size * 0.6
        most = max(int((self.across - 16) / wide), 10)
        text = text.expandtabs(4)
        rows = [
            line[at : at + most]
            for line in text.split("\n")
            for at in range(0, len(line) or 1, most)
        ]
        self.room(lead * min(len(rows), 4) + 12)
        for n, row in enumerate(rows):
            self.room(lead)
            top = self.y + (6 if n == 0 else 0)
            low = self.y - lead - (6 if n == len(rows) - 1 else 0)
            self.pages[-1].ops.append(
                f"{_PALE} {_MARGIN:.2f} {low:.2f} {self.across:.2f} {top - low:.2f} re f"
            )
            row = _NO_WIDTH.sub("", row)
            self.draw([_Piece(row, "mono", size, 0)], _MARGIN + 8, self.y - lead * 0.74)
            self.y -= lead
        self.y -= 6

    def table(self, block: Block) -> None:
        size, pad = 10.0, 5.0
        lead = size * 1.32
        widths = [share * self.across for share in column_shares(block.rows)]
        rows = [
            [
                self.lines(marked_text.inline(words), size, width - 2 * pad, bold=n == 0)
                for words, width in zip(row, widths)
            ]
            for n, row in enumerate(block.rows)
        ]
        full = self.high - 2 * _MARGIN

        def draw(cells: list[list[list[_Piece]]], head: bool) -> None:
            tall = max(map(len, cells)) * lead + 2 * pad
            page, x = self.pages[-1], _MARGIN
            if head:
                page.ops.append(
                    f"0.93 g {_MARGIN:.2f} {self.y - tall:.2f} {self.across:.2f} {tall:.2f} re f"
                )
            for lines, width, align in zip(cells, widths, block.aligns):
                for n, line in enumerate(lines):
                    spare = width - 2 * pad - sum(piece.width for piece in line)
                    at = x + pad + {"right": spare, "center": spare / 2}.get(align, 0)
                    self.draw(line, at, self.y - pad - lead * (n + 0.76))
                x += width
            page.ops.append(
                f"{_EDGE} 0.5 w {_MARGIN:.2f} {self.y - tall:.2f} m "
                f"{_MARGIN + self.across:.2f} {self.y - tall:.2f} l S"
            )
            self.y -= tall

        def high(cells: list[list[list[_Piece]]]) -> float:
            return max(map(len, cells)) * lead + 2 * pad

        head, *rest = rows
        self.room(high(head) + (min(high(rest[0]), full / 2) if rest else 0))
        draw(head, True)
        for cells in rest:
            while cells:
                if self.y - high(cells) >= _MARGIN:
                    draw(cells, False)
                    break
                fits = int((self.y - _MARGIN - 2 * pad) / lead)
                if high(cells) + high(head) > full and fits > 3:  # longer than a page by itself
                    draw([lines[:fits] or [[]] for lines in cells], False)
                    cells = [lines[fits:] or [[]] for lines in cells]
                self.new_page()
                if high(head) < full / 3:
                    draw(head, True)


def make(content: str, title: str, letter: bool) -> tuple[bytes, str, list[str]]:
    """The PDF, how many pages it has, and what the model should know about it."""
    if found := _NEEDS_SHAPING.search(content):
        name = unicodedata.name(found[0], "").split(" ")[0].capitalize()
        raise CantSet(f"{name} letters can't be set in a PDF here. Save it as .docx: Word can")
    parts = marked_text.blocks(content)
    page = _Layout(letter)
    tops = [b for b in parts if b.kind == "heading" and b.level == 1]
    titled = len(tops) == 1 and parts[0] is tops[0]
    for n, block in enumerate(parts):
        behind = parts[n + 1].kind if n + 1 < len(parts) else ""
        if block.kind == "heading":
            if titled and block is tops[0]:
                page.paragraph(block.runs, _TITLE, bold=True)
                page.gap(10)
                continue
            size = _HEADINGS[min(max(block.level - titled, 1), len(_HEADINGS)) - 1]
            page.gap(size * 0.9)
            page.room(size * 1.3 + _TEXT * _LEAD * 2 + 6)  # not at the foot, away from its text
            page.paragraph(block.runs, size, bold=True)
            page.gap(4)
        elif block.kind == "item":
            level = min(block.level, 8)
            mark = f"{block.number}." if block.number else _BULLETS[level % 3]
            page.paragraph(block.runs, indent=20.0 * (level + 1), mark=mark)
            page.gap(3 if behind == "item" else 8)
        elif block.kind == "table":
            page.gap(2)
            page.table(block)
            page.gap(12)
        elif block.kind == "code":
            page.gap(4)
            page.code(block.text)
            page.gap(8)
        elif block.kind == "quote":
            page.paragraph(block.runs, indent=14, color=_GREY, bar=True)
            page.gap(8)
        elif block.kind == "rule":
            page.gap(4)
            page.room(12)
            page.pages[-1].ops.append(
                f"{_EDGE} 0.75 w {_MARGIN:.2f} {page.y:.2f} m "
                f"{_MARGIN + page.across:.2f} {page.y:.2f} l S"
            )
            page.gap(12)
        elif block.kind == "page":
            page.new_page()
        else:
            page.paragraph(block.runs)
            page.gap(8)
    if len(page.pages) > 1 and not page.pages[-1].ops:
        page.pages.pop()
    count = len(page.pages)
    if count > 1:
        for n, sheet in enumerate(page.pages, 1):
            page.pages.append(sheet)  # `draw` writes on the last one
            width = page.letters.width(str(n), "", 9)
            page.draw([_Piece(str(n), "", 9, width)], (page.wide - width) / 2, 36, _GREY)
            page.pages.pop()
    notes = []
    missing = sorted(ch for ch in page.letters.missing if ch.isprintable())
    if missing:
        notes.append(
            f"No font on this computer has {' '.join(missing[:10])}, so the PDF was made without. "
            "Write it without them, or as .docx."
        )
    return _written(page, title), f"{count} page{'s' * (count != 1)}", notes


def _string(said: str) -> str:
    return "<" + ("\ufeff" + said).encode("utf-16-be", "ignore").hex() + ">"


def _written(layout: _Layout, title: str) -> bytes:
    objects: list[bytes] = []

    def add(body: str | bytes, stream: bytes | None = None) -> int:
        data = body.encode("latin-1") if isinstance(body, str) else body
        if stream is not None:
            packed = zlib.compress(stream, 9)
            data = (
                b"<< /Length %d /Filter /FlateDecode " % len(packed)
                + data
                + b" >>\nstream\n"
                + packed
                + b"\nendstream"
            )
        objects.append(data)
        return len(objects)

    add("<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /DisplayDocTitle true >> >>")
    add("")  # the list of pages, once they are known
    named = ""
    for number, (font, used) in layout.letters.used.items():
        scale = 1000 / font.units
        data = font.only(set(used))
        file = add(f"/Length1 {len(data)}", data)
        name = f"/CAGENT+{font.name}"
        box = " ".join(str(round(v * scale)) for v in font.box)
        up, down = round(font.ascent * scale), round(font.descent * scale)
        about = add(
            f"<< /Type /FontDescriptor /FontName {name} /Flags 4 /FontBBox [{box}] /ItalicAngle 0 "
            f"/Ascent {up} /Descent {down} /CapHeight {up} /StemV 80 /FontFile2 {file} 0 R >>"
        )
        widths = " ".join(f"{g} [{font.width(g) * 1000:.0f}]" for g in sorted(used))
        inner = add(
            f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont {name} /CIDSystemInfo "
            "<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /CIDToGIDMap /Identity "
            f"/FontDescriptor {about} 0 R /W [{widths}] >>"
        )
        # Which letter each number stands for, so that the text can be searched and copied.
        pairs = [f"<{g:04X}> <{ch.encode('utf-16-be').hex()}>" for g, ch in sorted(used.items())]
        groups = "".join(
            f"{len(pairs[at : at + 100])} beginbfchar\n" + "\n".join(pairs[at : at + 100])
            + "\nendbfchar\n"
            for at in range(0, len(pairs), 100)
        )  # fmt: skip
        letters = add(
            "",
            (
                "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /Letters def "
                "/CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
                f"{groups}endcmap CMapName currentdict /CMap defineresource pop end end"
            ).encode("latin-1"),
        )
        whole = add(
            f"<< /Type /Font /Subtype /Type0 /BaseFont {name} /Encoding /Identity-H "
            f"/DescendantFonts [{inner} 0 R] /ToUnicode {letters} 0 R >>"
        )
        named += f"/F{number} {whole} 0 R "
    kids = []
    for page in layout.pages:
        drawn = add("", "\n".join(page.ops).encode("latin-1"))
        links = ""
        for left, low, right, top, url in page.links:
            where = "".join(ch if 32 < ord(ch) < 127 and ch not in "()\\" else "".join(
                f"%{b:02X}" for b in ch.encode()) for ch in url)  # fmt: skip
            note = add(
                f"<< /Type /Annot /Subtype /Link /Rect [{left:.1f} {low:.1f} {right:.1f} {top:.1f}] "
                f"/Border [0 0 0] /A << /S /URI /URI ({where}) >> >>"
            )
            links += f"{note} 0 R "
        kids.append(
            add(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {layout.wide:g} {layout.high:g}] "
                f"/Resources << /Font << {named}>> >> /Contents {drawn} 0 R /Annots [{links}] >>"
            )
        )
    listed = " ".join(f"{kid} 0 R" for kid in kids)
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{listed}] >>".encode()
    now = f"{datetime.now(timezone.utc):D:%Y%m%d%H%M%SZ}"
    about = add(f"<< /Title {_string(title)} /Producer ({MAKER}) /CreationDate ({now}) >>")
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    places = []
    for n, data in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n" % n + data + b"\nendobj\n"
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % place for place in places)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\n" % (len(objects) + 1, about)
    return bytes(out + b"startxref\n%d\n%%%%EOF\n" % table)
