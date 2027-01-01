"""Write a Word document from Markdown.

Headings, lists and the title are Word's own styles and not just big letters, so its navigation, a
table of contents and a change of design work on the document like on one that was typed in Word.
"""

from __future__ import annotations

import unicodedata

from . import marked_text
from .marked_text import Block, Run
from .office_parts import OFFICE, Package, attr, safe_link, text

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_KIND = "application/vnd.openxmlformats-officedocument.wordprocessingml"
_NS = f'xmlns:w="{_W}" xmlns:r="{OFFICE}"'
_MARGIN = 1440  # an inch, in twentieths of a point
_BULLETS = "\u2022\u25e6\u25aa"
_NUMBERS = ("decimal", "lowerLetter", "lowerRoman")
_DEEPEST = 8  # Word has nine levels

_HEADINGS = ((32, 360, 120), (26, 280, 80), (23, 220, 60), (22, 200, 40))  # size, before, after


def leans_right(words: str) -> bool:
    """Whether this is written from right to left, which its first real letter says."""
    for ch in words:
        if (way := unicodedata.bidirectional(ch)) in ("L", "R", "AL"):
            return way != "L"
    return False


def _style(name: str, said: str, ppr: str = "", rpr: str = "", more: str = "") -> str:
    return (
        f'<w:style w:type="paragraph" w:styleId="{name}"><w:name w:val="{said}"/>'
        f'<w:basedOn w:val="Normal"/>{more}<w:qFormat/>'
        f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>"
    )


def _styles() -> str:
    fonts = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/>'
    mono = '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
    after = '<w:next w:val="Normal"/>'
    headings = "".join(
        _style(
            f"Heading{n}",
            f"heading {n}",
            f'<w:keepNext/><w:keepLines/><w:spacing w:before="{before}" w:after="{behind}" '
            f'w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="{n - 1}"/>',
            f'<w:b/><w:bCs/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>',
            after,
        )
        for n, (size, before, behind) in enumerate(_HEADINGS, 1)
    )
    edge = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>'
    return (
        f"<w:styles {_NS}><w:docDefaults><w:rPrDefault><w:rPr>{fonts}"
        '<w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>'
        '<w:spacing w:after="140" w:line="271" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
        '</w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/></w:style>'
        '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont">'
        '<w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/></w:style>'
        '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name '
        'w:val="Normal Table"/><w:uiPriority w:val="99"/><w:semiHidden/><w:tblPr><w:tblInd '
        'w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" '
        'w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/>'
        "</w:tblCellMar></w:tblPr></w:style>"
        + _style(
            "Title",
            "Title",
            '<w:keepNext/><w:spacing w:before="0" w:after="200" w:line="240" w:lineRule="auto"/>',
            '<w:b/><w:bCs/><w:sz w:val="48"/><w:szCs w:val="48"/>',
            after,
        )
        + headings
        + _style(
            "ListParagraph", "List Paragraph", '<w:spacing w:after="60"/><w:ind w:left="720"/>'
        )
        + _style(
            "Quote",
            "Quote",
            '<w:pBdr><w:left w:val="single" w:sz="18" w:space="12" w:color="BFBFBF"/></w:pBdr>'
            '<w:ind w:left="360"/>',
            '<w:color w:val="404040"/>',
        )
        + _style(
            "Code",
            "Code",
            '<w:keepLines/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
            '<w:spacing w:after="160" w:line="240" w:lineRule="auto"/>',
            f'{mono}<w:sz w:val="19"/><w:szCs w:val="19"/>',
        )
        + '<w:style w:type="character" w:styleId="CodeWords"><w:name w:val="Code Words"/>'
        f'<w:rPr>{mono}<w:sz w:val="20"/><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
        '</w:rPr></w:style><w:style w:type="character" w:styleId="Hyperlink">'
        '<w:name w:val="Hyperlink"/><w:rPr><w:color w:val="0563C1"/><w:u w:val="single"/></w:rPr>'
        '</w:style><w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/>'
        '<w:basedOn w:val="TableNormal"/><w:pPr><w:spacing w:before="40" w:after="40" '
        'w:line="240" w:lineRule="auto"/></w:pPr><w:tblPr><w:tblBorders>'
        + "".join(edge.format(side) for side in "top left bottom right insideH insideV".split())
        + "</w:tblBorders></w:tblPr></w:style></w:styles>"
    )


class _Document:
    def __init__(self, package: Package) -> None:
        self.package = package
        self.lists: list[bool] = []  # one per list: whether it is numbered
        self.links: dict[str, str] = {}

    def runs(self, runs: list[Run], bold: bool = False) -> str:
        return "".join(self._run(run, bold) for run in runs)

    def _run(self, run: Run, bold: bool) -> str:
        looks = '<w:rStyle w:val="CodeWords"/>' * run.code
        link = safe_link(run.link)
        looks = '<w:rStyle w:val="Hyperlink"/>' if link else looks
        looks += "<w:b/><w:bCs/>" * (run.bold or bold) + "<w:i/><w:iCs/>" * run.italic
        looks += "<w:strike/>" * run.strike + "<w:rtl/>" * leans_right(run.text)
        out = f"<w:r><w:rPr>{looks}</w:rPr>{self.words(run.text)}</w:r>"
        if link:
            if link not in self.links:
                self.links[link] = self.package.refer(
                    "word/document.xml", link, "hyperlink", outside=True
                )
            out = f'<w:hyperlink r:id="{self.links[link]}">{out}</w:hyperlink>'
        elif run.link and run.link != run.text:
            out += f"<w:r>{self.words(f' ({run.link})')}</w:r>"
        return out

    @staticmethod
    def words(said: str) -> str:
        return "<w:br/>".join(
            f'<w:t xml:space="preserve">{text(line)}</w:t>' for line in said.split("\n")
        )

    def paragraph(self, runs: list[Run], style: str = "", ppr: str = "", bold: bool = False) -> str:
        named = f'<w:pStyle w:val="{style}"/>' if style else ""
        if leans_right(marked_text.plain(runs)):
            # The order of these is fixed: a list's number comes before it, the rest after.
            head, mark, rest = ppr.rpartition("</w:numPr>")
            ppr = f"{head}{mark}<w:bidi/>{rest}"
        return f"<w:p><w:pPr>{named}{ppr}</w:pPr>{self.runs(runs, bold)}</w:p>"

    def table(self, block: Block, width: int) -> str:
        shares = column_shares(block.rows)
        sizes = [max(int(width * share), 300) for share in shares]
        out = (
            '<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/>'
            f'<w:tblW w:w="{sum(sizes)}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr>'
            f"<w:tblGrid>{''.join(f'<w:gridCol w:w={attr(str(s))}/>' for s in sizes)}</w:tblGrid>"
        )
        for n, row in enumerate(block.rows):
            head = n == 0
            out += f"<w:tr><w:trPr><w:cantSplit/>{'<w:tblHeader/>' * head}</w:trPr>"
            for size, align, words in zip(sizes, block.aligns, row):
                shade = '<w:shd w:val="clear" w:color="auto" w:fill="EDEDED"/>' * head
                lean = f'<w:jc w:val="{align}"/>' if align in ("center", "right") else ""
                out += (
                    f'<w:tc><w:tcPr><w:tcW w:w="{size}" w:type="dxa"/>{shade}</w:tcPr>'
                    f"{self.paragraph(marked_text.inline(words), ppr=lean, bold=head)}</w:tc>"
                )
            out += "</w:tr>"
        return out + '</w:tbl><w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>'

    def numbering(self) -> str:
        """Each list counts for itself, or the second one in a document goes on with 4."""
        kinds = ""
        for kind in (0, 1):
            levels = ""
            for level in range(_DEEPEST + 1):
                sign = f"%{level + 1}." if kind else _BULLETS[level % 3]
                fmt = _NUMBERS[level % 3] if kind else "bullet"
                levels += (
                    f'<w:lvl w:ilvl="{level}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>'
                    f'<w:lvlText w:val="{sign}"/><w:lvlJc w:val="left"/><w:pPr><w:ind '
                    f'w:left="{(level + 1) * 400}" w:hanging="300"/></w:pPr></w:lvl>'
                )
            kinds += (
                f'<w:abstractNum w:abstractNumId="{kind}"><w:multiLevelType '
                f'w:val="hybridMultilevel"/>{levels}</w:abstractNum>'
            )
        again = "".join(
            f'<w:lvlOverride w:ilvl="{level}"><w:startOverride w:val="1"/></w:lvlOverride>'
            for level in range(_DEEPEST + 1)
        )
        used = "".join(
            f'<w:num w:numId="{n}"><w:abstractNumId w:val="{int(numbered)}"/>'
            f"{again if numbered else ''}</w:num>"
            for n, numbered in enumerate(self.lists, 1)
        )
        return f"<w:numbering {_NS}>{kinds}{used}</w:numbering>"


def column_shares(rows: list[list[str]]) -> list[float]:
    """How much of the width each column gets: more for longer text, and enough for every word."""
    wants, needs = [], []
    for column in zip(*rows):
        said = [marked_text.plain(marked_text.inline(words)) for words in column]
        words_ = [len(word) for cell in said for word in cell.split()]
        needs.append(min(max(words_, default=1) + 2, 24))
        wants.append(min(max(map(len, said)), 60) + 2)
    total = sum(wants)
    shares = [max(want / total, 0.0) for want in wants]
    room = max(100, sum(needs))  # about as many letters as fit beside each other
    short = [max(need / room - share, 0) for need, share in zip(needs, shares)]
    spare = [max(share - need / room, 0) for need, share in zip(needs, shares)]
    if sum(spare):
        give = min(sum(short) / sum(spare), 1)
        shares = [s + lack - extra * give for s, lack, extra in zip(shares, short, spare)]
    return [share / sum(shares) for share in shares]


def make(content: str, title: str, letter: bool) -> tuple[bytes, str, list[str]]:
    """The document, its length in words, and what the model should know about it."""
    parts = marked_text.blocks(content)
    package = Package("word/document.xml", f"{_KIND}.document.main+xml", title)
    doc = _Document(package)
    tops = [b for b in parts if b.kind == "heading" and b.level == 1]
    titled = len(tops) == 1 and parts[0] is tops[0]  # then "##" is the first level below it
    wide, high = (12240, 15840) if letter else (11906, 16838)
    body, words = "", 0
    numbers: dict[int, int] = {}  # level -> the list that is open there
    for n, block in enumerate(parts):
        words += len((marked_text.plain(block.runs) + " " + block.text).split())
        words += sum(len(cell.split()) for row in block.rows for cell in row)
        if block.kind != "item" and not (block.kind in ("text", "code") and _inside(parts, n)):
            numbers = {}
        if block.kind == "heading":
            if titled and block is tops[0]:
                style = "Title"
            else:
                style = f"Heading{min(max(block.level - titled, 1), len(_HEADINGS))}"
            body += doc.paragraph(block.runs, style)
        elif block.kind == "item":
            level = min(block.level, _DEEPEST)
            numbers = {at: num for at, num in numbers.items() if at <= level}
            if level not in numbers or doc.lists[numbers[level] - 1] != bool(block.number):
                doc.lists.append(bool(block.number))
                numbers[level] = len(doc.lists)
            last = n + 1 == len(parts) or parts[n + 1].kind != "item"
            ppr = (
                f'<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{numbers[level]}"/></w:numPr>'
                f"{'<w:spacing w:after=' + attr('140') + '/>' if last else ''}"
                f'<w:ind w:left="{(level + 1) * 400}" w:hanging="300"/>'
            )
            body += doc.paragraph(block.runs, "ListParagraph", ppr)
        elif block.kind == "table":
            body += doc.table(block, wide - 2 * _MARGIN)
        elif block.kind == "code":
            body += doc.paragraph([Run(block.text)], "Code")
        elif block.kind == "quote":
            body += doc.paragraph(block.runs, "Quote")
        elif block.kind == "rule":
            body += (
                '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" '
                'w:color="BFBFBF"/></w:pBdr><w:spacing w:after="160"/></w:pPr></w:p>'
            )
        elif block.kind == "page":
            body += '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
        else:
            body += doc.paragraph(block.runs)
    foot = ""
    if words > 700:  # more than a page or so; a number under a letter looks odd
        ref = package.refer("word/document.xml", "word/footer1.xml", "footer")
        foot = f'<w:footerReference w:type="default" r:id="{ref}"/>'
        package.add(
            "word/footer1.xml",
            f"{_KIND}.footer+xml",
            f'<w:ftr {_NS}><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:fldSimple '
            'w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>',
        )
    package.refer("word/document.xml", "word/styles.xml", "styles")
    package.add("word/styles.xml", f"{_KIND}.styles+xml", _styles())
    package.refer("word/document.xml", "word/numbering.xml", "numbering")
    package.add("word/numbering.xml", f"{_KIND}.numbering+xml", doc.numbering())
    # Without it Word opens the file in "compatibility mode", as one from before 2013.
    package.refer("word/document.xml", "word/settings.xml", "settings")
    package.add(
        "word/settings.xml",
        f"{_KIND}.settings+xml",
        f'<w:settings {_NS}><w:compat><w:compatSetting w:name="compatibilityMode" '
        'w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>',
    )
    package.main(
        f"<w:document {_NS}><w:body>{body}<w:sectPr>{foot}"
        f'<w:pgSz w:w="{wide}" w:h="{high}"/><w:pgMar w:top="{_MARGIN}" w:right="{_MARGIN}" '
        f'w:bottom="{_MARGIN}" w:left="{_MARGIN}" w:header="708" w:footer="708" w:gutter="0"/>'
        "</w:sectPr></w:body></w:document>"
    )
    return package.bytes(), f"{words:,} word{'s' * (words != 1)}", []


def _inside(parts: list[Block], n: int) -> bool:
    """Whether a list goes on behind this block: "1. Open it", a command, "2. Close it"."""
    follows = next((b for b in parts[n + 1 :] if b.kind not in ("text", "code")), None)
    return follows is not None and follows.kind == "item" and follows.number > 1
