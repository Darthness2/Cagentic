"""Write a PowerPoint deck from Markdown: a heading begins a slide, and what follows is on it.

The titles and the text sit in the placeholders of a real slide master, so a design picked in
PowerPoint, the outline and a screen reader work on them. Text gets smaller until it fits, and what
still doesn't fit goes on to a second slide: nothing runs over the edge.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from . import marked_text
from .make_docx import column_shares, leans_right
from .marked_text import Block, Run
from .office_parts import OFFICE, Package, attr, safe_link, text

_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_NS = f'xmlns:a="{_A}" xmlns:p="{_P}" xmlns:r="{OFFICE}"'
_KIND = "application/vnd.openxmlformats-officedocument.presentationml"
_DECK = "ppt/presentation.xml"
_PT = 12700  # the units of a point
_WIDE, _HIGH = 960 * _PT, 540 * _PT  # 13.33 x 7.5 inches, in points
_LEFT, _ACROSS = 54, 852  # where the text begins, and how wide it is
_TOP, _DOWN = 126, 366  # and the same from the top, under the title
_SIZES = (28, 24, 22, 20, 18, 16)  # of the text, the biggest that fits
_TABLE_SIZES = (18, 16, 14, 12)
_LINE = 1.2
_BULLETS = "\u2022\u2013"
_GAP = 0.45  # between two paragraphs, in lines


@dataclass
class _Slide:
    title: list[Run] = field(default_factory=list)
    parts: list[Block] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    opening: bool = False  # the first one, with nothing but the title


_NOTES = re.compile(r"(?:speaker |presenter )?notes?\s*:\s*", re.I)
_NUMBERED = re.compile(r"^slide\s+\d+\s*[:.\u2013\u2014-]\s*", re.I)


def _slides(content: str) -> list[_Slide]:
    out: list[_Slide] = []
    fresh = False  # a line across ended the slide before, and nothing has begun the next
    noting = False
    # Where "#" is every slide's, "##" is a line on it. Else "##" begins one too.
    parts = marked_text.blocks(content)
    tops = sum(b.kind == "heading" and b.level == 1 for b in parts)
    begins = 1 if tops > 2 else 2
    for block in parts:
        if block.kind in ("rule", "page"):
            fresh, noting = True, False
            continue
        said = marked_text.plain(block.runs).strip()
        if block.kind == "heading" and _NOTES.fullmatch(said.rstrip(":") + ":"):
            noting = True
            continue
        if block.kind == "heading" and (block.level <= begins or fresh or not out):
            first, *rest = block.runs or [Run("")]
            out.append(_Slide([replace(first, text=_NUMBERED.sub("", first.text)), *rest]))
            fresh = noting = False
            continue
        if not out or fresh:
            out.append(_Slide())
            fresh = noting = False
        note = _NOTES.match(said) if block.kind in ("text", "quote") else None
        if noting or note:
            out[-1].notes.append(said[note.end() :] if note else said or block.text)
            noting = noting or bool(note and note.end() == len(said))
        elif block.kind == "heading":
            bold = [replace(run, bold=True) for run in block.runs]
            out[-1].parts.append(Block("text", bold))
        else:
            out[-1].parts.append(block)
    if out and out[0].title:
        few = out[0].parts
        out[0].opening = (
            len(few) <= 3
            and all(b.kind == "text" for b in few)
            and sum(len(marked_text.plain(b.runs)) for b in few) < 240
            and (len(out) > 1 or not few)
        )
    return out


def _lines(block: Block, size: float, across: float = _ACROSS) -> float:
    """About how many lines a paragraph takes."""
    if block.kind == "code":
        per = across / (size * 0.8 * 0.56)
        return sum(max(1, math.ceil(len(s) / per)) for s in block.text.split("\n")) * 0.8
    room = across - (block.level + 1) * size * 1.1 * (block.kind == "item")
    lines = marked_text.plain(block.runs).split("\n")
    return float(sum(max(1, math.ceil(_wide(line) * size / room)) for line in lines))


def _wide(words: str) -> float:
    """The width of a line, in letters' heights. A Chinese sign takes the room of two letters."""
    return sum(1.0 if ord(ch) > 0x2E80 else 0.5 for ch in words)


def _height(parts: list[Block], size: float) -> float:
    return sum((_lines(block, size) * _LINE + _GAP) * size for block in parts)


def _rows_high(block: Block, size: float) -> list[float]:
    shares = column_shares(block.rows)
    out = []
    for row in block.rows:
        lines = 1
        for share, words in zip(shares, row):
            said = marked_text.plain(marked_text.inline(words))
            room = max(share * _ACROSS - 16, size)
            lines = max(
                lines, sum(math.ceil(_wide(s) * size / room) or 1 for s in said.split("\n"))
            )
        out.append(lines * size * _LINE + 10)
    return out


def _fitted(slide: _Slide) -> list[tuple[_Slide, int]]:
    """The slide with the size of its text, or several where it doesn't fit on one."""
    pages: list[tuple[_Slide, int]] = []
    texts = [b for b in slide.parts if b.kind != "table"]
    tables = [b for b in slide.parts if b.kind == "table"]
    if texts or not tables:
        down = _DOWN
        if len(tables) == 1:  # both on one slide, if they fit
            for size in (*_SIZES[1:], 14):
                if _height(texts, size) + 12 + sum(_rows_high(tables[0], _beside(size))) <= down:
                    return [(slide, size)]
        size = next((s for s in _SIZES if _height(texts, s) <= down), _SIZES[-1])
        page: list[Block] = []
        for block in _cut(texts, size):
            if page and _height([*page, block], size) > down:
                pages.append((replace(slide, parts=page), size))
                page = []
            page.append(block)
        pages.append((replace(slide, parts=page), size))
    for table in tables:
        size = next((s for s in _TABLE_SIZES if sum(_rows_high(table, s)) <= _DOWN), 12)
        high = _rows_high(table, size)
        rows, used = [table.rows[0]], high[0]
        for row, tall in zip(table.rows[1:], high[1:]):
            if len(rows) > 1 and used + tall > _DOWN:
                pages.append((replace(slide, parts=[replace(table, rows=rows)]), size))
                rows, used = [table.rows[0]], high[0]
            rows.append(row)
            used += tall
        pages.append((replace(slide, parts=[replace(table, rows=rows)]), size))
    return [
        (replace(page, notes=slide.notes if n == 0 else []), s) for n, (page, s) in enumerate(pages)
    ]


def _beside(size: int) -> int:
    """The size of a table's text under other text of this size."""
    return max(size - 4, _TABLE_SIZES[-1])


def _cut(parts: list[Block], size: float) -> list[Block]:
    """Paragraphs that are longer than a slide, in pieces."""
    out = []
    for block in parts:
        if block.kind == "code":
            lines = block.text.split("\n")
            most = int(_DOWN / (size * 0.8 * _LINE)) - 1
            pieces = ["\n".join(lines[at : at + most]) for at in range(0, len(lines), most)]
            out += [replace(block, text=piece) for piece in pieces]
        elif _height([block], size) > _DOWN:
            said = re.split(r"(?<=[.!?])\s+", marked_text.plain(block.runs))
            half = max(len(said) // 2, 1)
            pieces = [" ".join(said[:half]), " ".join(said[half:])]
            if not pieces[1]:
                words = pieces[0].split()
                pieces = [" ".join(words[: len(words) // 2]), " ".join(words[len(words) // 2 :])]
            if not pieces[0] or not pieces[1]:
                out.append(block)
            else:
                out += _cut([replace(block, runs=[Run(piece)]) for piece in pieces], size)
        else:
            out.append(block)
    return out


def _run(run: Run, package: Package, part: str, size: float, bold: bool) -> str:
    looks = (
        ' b="1"' * (run.bold or bold) + ' i="1"' * run.italic + ' strike="sngStrike"' * run.strike
    )
    size_ = f' sz="{int(size * 100)}"' if size else ""
    inside = '<a:latin typeface="Consolas"/><a:cs typeface="Consolas"/>' * run.code
    if link := safe_link(run.link):
        ref = package.refer(part, link, "hyperlink", outside=True)
        inside += f'<a:hlinkClick r:id="{ref}"/>'
    rpr = f'<a:rPr{size_}{looks} dirty="0">{inside}</a:rPr>'
    return f"<a:br>{rpr}</a:br>".join(
        f"<a:r>{rpr}<a:t>{text(line)}</a:t></a:r>" if line else "" for line in run.text.split("\n")
    )


def _paragraph(
    runs: list[Run], package: Package, part: str, size: float, ppr: str = "", bold: bool = False
) -> str:
    ppr = ppr or "<a:pPr>"
    if leans_right(marked_text.plain(runs)):
        way = ' rtl="1"' + ' algn="r"' * ("algn=" not in ppr)
        ppr = ppr.replace("<a:pPr", f"<a:pPr{way}", 1)
    inside = "".join(_run(run, package, part, size, bold) for run in runs)
    return f"<a:p>{ppr}</a:pPr>{inside}</a:p>"


def _body(parts: list[Block], package: Package, part: str, size: float) -> str:
    out = ""
    counts: dict[int, int] = {}
    for block in parts:
        step = size * 1.1
        if block.kind == "item":
            level = min(block.level, 4)
            counts = {at: n for at, n in counts.items() if at <= level}
            sign = f'<a:buFont typeface="Arial"/><a:buChar char="{_BULLETS[level % 2]}"/>'
            if block.number:
                begin = counts.setdefault(level, block.number)
                sign = f'<a:buFont typeface="+mj-lt"/><a:buAutoNum type="arabicPeriod" startAt="{begin}"/>'
            ppr = (
                f'<a:pPr marL="{int((level + 1) * step * _PT)}" indent="-{int(step * _PT)}" '
                f'lvl="{level}">{sign}'
            )
            out += _paragraph(block.runs, package, part, size, ppr)
            continue
        counts = {}
        ppr = '<a:pPr marL="0" indent="0"><a:buNone/>'
        if block.kind == "code":
            out += _paragraph([Run(block.text, code=True)], package, part, size * 0.8, ppr)
        elif block.kind == "quote":
            runs = [replace(run, italic=True) for run in block.runs]
            out += _paragraph(runs, package, part, size, ppr)
        else:
            out += _paragraph(block.runs, package, part, size, ppr)
    return out or "<a:p/>"


def _box(x: float, y: float, w: float, h: float, tag: str = "a") -> str:
    return (
        f'<{tag}:xfrm><a:off x="{int(x * _PT)}" y="{int(y * _PT)}"/>'
        f'<a:ext cx="{int(w * _PT)}" cy="{int(h * _PT)}"/></{tag}:xfrm>'
    )


def _shape(n: int, name: str, place: str, said: str, box: str = "", body: str = "") -> str:
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{n}" name="{name}"/><p:cNvSpPr><a:spLocks noGrp="1"/>'
        f"</p:cNvSpPr><p:nvPr><p:ph {place}/></p:nvPr></p:nvSpPr><p:spPr>{box}</p:spPr>"
        f"<p:txBody>{body or '<a:bodyPr/>'}<a:lstStyle/>{said}</p:txBody></p:sp>"
    )


def _table(block: Block, package: Package, part: str, size: float, top: float, n: int) -> str:
    widths = [int(share * _ACROSS * _PT) for share in column_shares(block.rows)]
    high = _rows_high(block, size)
    edge = '<a:solidFill><a:schemeClr val="bg1"><a:lumMod val="75000"/></a:schemeClr></a:solidFill>'
    none = "".join(f'<a:{side} w="0"><a:noFill/></a:{side}>' for side in ("lnL", "lnR", "lnT"))
    rows = ""
    for at, (row, tall) in enumerate(zip(block.rows, high)):
        rows += f'<a:tr h="{int(tall * _PT)}">'
        for align, words in zip(block.aligns, row):
            lean = {"center": ' algn="ctr"', "right": ' algn="r"'}.get(align, "")
            said = _paragraph(
                marked_text.inline(words), package, part, size, f"<a:pPr{lean}>", bold=at == 0
            )
            fill = (
                '<a:solidFill><a:schemeClr val="bg2"/></a:solidFill>' if at == 0 else "<a:noFill/>"
            )
            rows += (
                f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{said}</a:txBody><a:tcPr "
                f'marT="{5 * _PT}" marB="{5 * _PT}" anchor="ctr">{none}<a:lnB w="9525">{edge}</a:lnB>'
                f"{fill}</a:tcPr></a:tc>"
            )
        rows += "</a:tr>"
    grid = "".join(f'<a:gridCol w="{w}"/>' for w in widths)
    return (
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{n}" name="Table {n}"/>'
        '<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/>'
        f"</p:nvGraphicFramePr>{_box(_LEFT, top, _ACROSS, sum(high), 'p')}<a:graphic><a:graphicData "
        'uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr '
        f'firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{rows}</a:tbl></a:graphicData></a:graphic>'
        "</p:graphicFrame>"
    )


_ROOT = (
    '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr>'
    '<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" '
    'cy="0"/></a:xfrm></p:grpSpPr>'
)
_AS_MASTER = "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
_MAP = (
    '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
    'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" '
    'folHlink="folHlink"/>'
)


def _slide_xml(slide: _Slide, size: int, package: Package, part: str, n: int) -> str:
    title = [replace(run, bold=False, link="") for run in slide.title]
    if slide.opening:
        words = len(marked_text.plain(title))
        shapes = _shape(
            2,
            "Title 1",
            'type="ctrTitle"',
            _paragraph(title, package, part, 54 if words < 50 else 40 if words < 110 else 30),
        )
        if slide.parts:
            said = "".join(_paragraph(b.runs, package, part, 0) for b in slide.parts)
            shapes += _shape(3, "Subtitle 2", 'type="subTitle" idx="1"', said)
    else:
        shapes = ""
        if title:
            wide = _wide(marked_text.plain(title))
            # Two lines at most: 32 points give 53 letters a line, 24 give 71.
            big = 0 if wide * 32 < _ACROSS * 1.9 else 24 if wide * 24 < _ACROSS * 1.9 else 18
            shapes = _shape(2, "Title 1", 'type="title"', _paragraph(title, package, part, big))
        texts = [b for b in slide.parts if b.kind != "table"]
        tables = [b for b in slide.parts if b.kind == "table"]
        if texts:
            down = _height(texts, size) + 8 if tables else _DOWN
            box = _box(_LEFT, _TOP, _ACROSS, down) if tables else ""
            body = _body(texts, package, part, size)
            shapes += _shape(3, "Content 2", 'idx="1"', body, box)
        top: float = _TOP + (_height(texts, size) + 12 if texts else 0)
        for at, table in enumerate(tables):
            small = _beside(size) if texts else size
            shapes += _table(table, package, part, small, top, 4 + at)
    number = (
        f'<a:p><a:fld id="{{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}}" type="slidenum"><a:rPr/>'
        f"<a:t>{n}</a:t></a:fld></a:p>"
    )
    if not slide.opening:
        shapes += _shape(20, "Slide Number 3", 'type="sldNum" sz="quarter" idx="12"', number)
    return f"<p:sld {_NS}><p:cSld><p:spTree>{_ROOT}{shapes}</p:spTree></p:cSld>{_AS_MASTER}</p:sld>"


def _theme() -> str:
    def color(name: str, value: str) -> str:
        return f'<a:{name}><a:srgbClr val="{value}"/></a:{name}>'

    colors = {
        "dk1": "111111", "lt1": "FFFFFF", "dk2": "3C3C3C", "lt2": "EDEDED", "accent1": "2F5D8C",
        "accent2": "C0622D", "accent3": "4F7D4C", "accent4": "8A6BA8", "accent5": "B58B21",
        "accent6": "5B6770", "hlink": "0563C1", "folHlink": "954F72",
    }  # fmt: skip
    font = '<a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/>'
    fill = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    line = f'<a:ln w="9525">{fill}</a:ln>'
    effect = "<a:effectStyle><a:effectLst/></a:effectStyle>"
    return (
        f'<a:theme xmlns:a="{_A}" name="Plain"><a:themeElements><a:clrScheme name="Plain">'
        f"{''.join(color(*pair) for pair in colors.items())}</a:clrScheme><a:fontScheme "
        f'name="Plain"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont>'
        f'</a:fontScheme><a:fmtScheme name="Plain"><a:fillStyleLst>{fill * 3}</a:fillStyleLst>'
        f"<a:lnStyleLst>{line * 3}</a:lnStyleLst><a:effectStyleLst>{effect * 3}</a:effectStyleLst>"
        f"<a:bgFillStyleLst>{fill * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>"
    )


def _levels(tag: str, size: int, more: str = "", color: str = "tx1") -> str:
    fill = f'<a:solidFill><a:schemeClr val="{color}"/></a:solidFill>'
    font = '<a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/>'
    levels = ""
    for n in range(1, 10 if tag == "p:bodyStyle" else 2):
        indent = f'marL="{n * 24 * _PT}" indent="-{22 * _PT}"' if tag == "p:bodyStyle" else ""
        sign = (
            f'<a:spcBef><a:spcPct val="{int(_GAP * 100000)}"/></a:spcBef>'
            '<a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>'
            if tag == "p:bodyStyle"
            else "<a:buNone/>"
        )
        levels += (
            f'<a:lvl{n}pPr {indent} algn="l"><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>{sign}'
            f'<a:defRPr sz="{size * 100}"{more}>{fill}{font}</a:defRPr></a:lvl{n}pPr>'
        )
    return f"<{tag}>{levels}</{tag}>"


def _frame(package: Package) -> dict[str, str]:
    """The master and its layouts. Returns the layout for each kind of slide."""
    master = "ppt/slideMasters/slideMaster1.xml"
    empty = "<a:p><a:endParaRPr/></a:p>"
    title_box = _box(_LEFT, 32, _ACROSS, 84)
    low = '<a:bodyPr lIns="0" rIns="0" tIns="0" bIns="0" anchor="b"><a:normAutofit/></a:bodyPr>'
    high = low.replace('anchor="b"', 'anchor="t"')
    corner = (
        '<a:bodyPr lIns="0" rIns="0" anchor="ctr"/><a:lstStyle><a:lvl1pPr algn="r"><a:defRPr '
        'sz="1100"><a:solidFill><a:schemeClr val="accent6"/></a:solidFill></a:defRPr></a:lvl1pPr>'
        "</a:lstStyle>"
    )
    number = _shape(
        6, "Slide Number", 'type="sldNum" sz="quarter" idx="12"',
        '<a:p><a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum"><a:rPr/>'
        "<a:t>\u2039#\u203a</a:t></a:fld></a:p>",
        _box(806, 502, 100, 22),
    ).replace("<a:bodyPr/><a:lstStyle/>", corner)  # fmt: skip

    def light(size: int, color: str) -> str:
        return (
            f'<a:lstStyle><a:lvl1pPr marL="0" indent="0" algn="l"><a:buNone/><a:defRPr '
            f'sz="{size}00"><a:solidFill><a:schemeClr val="{color}"/></a:solidFill></a:defRPr>'
            "</a:lvl1pPr></a:lstStyle>"
        )

    layouts = {
        "opening": (
            "title",
            "Title Slide",
            '<p:bg><p:bgPr><a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:effectLst/>'
            "</p:bgPr></p:bg>",
            _shape(2, "Title 1", 'type="ctrTitle"', empty, _box(_LEFT, 110, _ACROSS, 190), low)
            .replace("<a:lstStyle/>", light(54, "bg1"))
            + _shape(3, "Subtitle 2", 'type="subTitle" idx="1"', empty,
                     _box(_LEFT, 318, _ACROSS, 110), high)
            .replace("<a:lstStyle/>", light(24, "bg2")),
        ),
        "content": (
            "obj",
            "Title and Content",
            "",
            _shape(2, "Title 1", 'type="title"', empty)
            + _shape(3, "Content 2", 'idx="1"', empty)
            + number,
        ),
        "title": (
            "titleOnly",
            "Title Only",
            "",
            _shape(2, "Title 1", 'type="title"', empty)
            + number,
        ),
    }  # fmt: skip
    used, listed = {}, ""
    for n, (key, (kind, name, back, shapes)) in enumerate(layouts.items(), 1):
        part = f"ppt/slideLayouts/slideLayout{n}.xml"
        ref = package.refer(master, part, "slideLayout")
        package.refer(part, master, "slideMaster")
        package.add(
            part,
            f"{_KIND}.slideLayout+xml",
            f'<p:sldLayout {_NS} type="{kind}" preserve="1"><p:cSld name="{name}">{back}<p:spTree>'
            f"{_ROOT}{shapes}</p:spTree></p:cSld>{_AS_MASTER}</p:sldLayout>",
        )
        listed += f'<p:sldLayoutId id="{2147483648 + n}" r:id="{ref}"/>'
        used[key] = part
    package.refer(master, "ppt/theme/theme1.xml", "theme")
    package.add(
        "ppt/theme/theme1.xml", "application/vnd.openxmlformats-officedocument.theme+xml", _theme()
    )
    shapes = (
        _shape(2, "Title", 'type="title"', empty, title_box, low)
        + _shape(3, "Text", 'type="body" idx="1"', empty, _box(_LEFT, _TOP, _ACROSS, _DOWN), high)
        + number
    )
    package.add(
        master,
        f"{_KIND}.slideMaster+xml",
        f'<p:sldMaster {_NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef>'
        f"</p:bg><p:spTree>{_ROOT}{shapes}</p:spTree></p:cSld>{_MAP}<p:sldLayoutIdLst>{listed}"
        f"</p:sldLayoutIdLst><p:txStyles>{_levels('p:titleStyle', 32, ' b=' + chr(34) + '1' + chr(34))}"
        f"{_levels('p:bodyStyle', 28)}{_levels('p:otherStyle', 18)}</p:txStyles></p:sldMaster>",
    )
    return used


def _notes(package: Package, slide: str, n: int, said: list[str]) -> None:
    """What the speaker reads and nobody else sees."""
    master = "ppt/notesMasters/notesMaster1.xml"
    picture = (
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image"/><p:cNvSpPr><a:spLocks noGrp="1" '
        'noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"{0}/></p:nvPr>'
        "</p:nvSpPr><p:spPr>{1}</p:spPr></p:sp>"
    )
    part = f"ppt/notesSlides/notesSlide{n}.xml"
    words = "".join(
        f"<a:p><a:r><a:rPr/><a:t>{text(line)}</a:t></a:r></a:p>"
        for note in said
        for line in note.split("\n")
    )
    package.refer(slide, part, "notesSlide")
    package.refer(part, master, "notesMaster")
    package.refer(part, slide, "slide")
    package.add(
        part,
        f"{_KIND}.notesSlide+xml",
        f"<p:notes {_NS}><p:cSld><p:spTree>{_ROOT}{picture.format('', '')}"
        f"{_shape(3, 'Notes', 'type=' + attr('body') + ' idx=' + attr('1'), words)}</p:spTree>"
        f"</p:cSld>{_AS_MASTER}</p:notes>",
    )
    shape = _shape(
        3, "Notes", 'type="body" idx="1"', "<a:p><a:endParaRPr/></a:p>", _box(54, 360, 432, 324)
    )
    place = _box(54, 72, 432, 243) + '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
    package.add(
        master,
        f"{_KIND}.notesMaster+xml",
        f'<p:notesMaster {_NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef>'
        f"</p:bg><p:spTree>{_ROOT}{picture.format(' idx=' + attr('2'), place)}{shape}</p:spTree>"
        f"</p:cSld>{_MAP}{_levels('p:notesStyle', 12)}</p:notesMaster>",
    )


def make(content: str, title: str, letter: bool) -> tuple[bytes, str, list[str]]:
    """The deck, how many slides it has, and what the model should know about it."""
    package = Package(_DECK, f"{_KIND}.presentation.main+xml", title)
    package.refer(_DECK, "ppt/slideMasters/slideMaster1.xml", "slideMaster")
    layouts = _frame(package)
    written = _slides(content)
    pages = [
        page for slide in written for page in ([(slide, 0)] if slide.opening else _fitted(slide))
    ]
    listed, noted = "", False
    for n, (slide, size) in enumerate(pages, 1):
        part = f"ppt/slides/slide{n}.xml"
        ref = package.refer(_DECK, part, "slide")
        listed += f'<p:sldId id="{255 + n}" r:id="{ref}"/>'
        plain = any(block.kind != "table" for block in slide.parts)
        kind = "opening" if slide.opening else "content" if plain else "title"
        package.refer(part, layouts[kind], "slideLayout")
        package.add(part, f"{_KIND}.slide+xml", _slide_xml(slide, size, package, part, n))
        if slide.notes:
            _notes(package, part, n, slide.notes)
            noted = True
    notes_master = ""
    if noted:
        master = "ppt/notesMasters/notesMaster1.xml"
        ref = package.refer(_DECK, master, "notesMaster")
        notes_master = f'<p:notesMasterIdLst><p:notesMasterId r:id="{ref}"/></p:notesMasterIdLst>'
        package.refer(master, "ppt/theme/theme2.xml", "theme")
        package.add(
            "ppt/theme/theme2.xml",
            "application/vnd.openxmlformats-officedocument.theme+xml",
            _theme(),
        )
    package.main(
        f'<p:presentation {_NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId '
        f'id="2147483648" r:id="rId1"/></p:sldMasterIdLst>{notes_master}<p:sldIdLst>{listed}'
        f'</p:sldIdLst><p:sldSz cx="{_WIDE}" cy="{_HIGH}"/><p:notesSz cx="6858000" cy="9144000"/>'
        "</p:presentation>"
    )
    notes = []
    if len(pages) > len(written):
        notes.append(
            f"{len(pages) - len(written)} of them go on from the one before, because there was "
            "too much on it. Shorter slides read better."
        )
    return package.bytes(), f"{len(pages)} slide{'s' * (len(pages) != 1)}", notes
