"""Write an Excel workbook from tables in Markdown or from CSV.

Each table becomes a sheet of its own that begins in A1, with its heading in row 1. That is what a
model can count on when it writes "=SUM(C2:C9)"; with a title above the table every formula would be
off by two. What stands around the tables goes below them. Numbers, amounts, per cents and dates are
recognised, so they can be added up and sorted, and keep the look they were written in.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from . import marked_text
from .formulas import Book, Cells, Unknown, Value, Wrong, column, letters
from .office_parts import OFFICE, Package, attr, text

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_KIND = "application/vnd.openxmlformats-officedocument.spreadsheetml"
_ROWS, _COLUMNS, _LETTERS = 1_048_576, 16_384, 32_767  # what Excel holds

_DAY = "yyyy\\-mm\\-dd"
_MONEY = "$\u20ac\u00a3\u00a5\u20ba\u20b9"
_NUMBER = re.compile(
    rf"(?P<minus>[-\u2212]?)(?P<before>[{_MONEY}]?)\s?(?P<minus2>[-\u2212]?)"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d+(?:\.\d+)?|\d+,\d{1,2}|\.\d+)"
    rf"\s?(?P<after>[%{_MONEY}]?)"
)
_DATE = re.compile(r"(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d))?)?")

# Functions that Excel got after 2007 are stored under a longer name; with the one that is typed,
# the cell says #NAME? until somebody clicks into it.
_NEWER = re.compile(
    r"(?<![\w.])(XLOOKUP|XMATCH|IFS|SWITCH|CONCAT|TEXTJOIN|MAXIFS|MINIFS|FILTER|UNIQUE|SORTBY|"
    r"SEQUENCE|RANDARRAY|LET|IFNA|DAYS|STDEV\.[SP]|VAR\.[SP]|PERCENTILE\.(?:INC|EXC)|"
    r"QUARTILE\.(?:INC|EXC)|RANK\.(?:EQ|AVG)|MODE\.SNGL|TEXTBEFORE|TEXTAFTER|TEXTSPLIT|VSTACK|HSTACK)"
    r"(?=\()",
    re.I,
)
# These fetch something or start a program when the workbook is opened. A model may have such a
# formula from a page that it read, and nobody looks into every cell.
_REACHES_OUT = re.compile(
    r"(?<![\w.])(?:WEBSERVICE|FILTERXML|IMPORTDATA|IMPORTXML|IMPORTHTML|IMPORTFEED|IMPORTRANGE|IMAGE|"
    r"RTD|CALL|REGISTER(?:\.ID)?|EXEC|DDE|PY|STOCKHISTORY)\s*\(|\||\[|\\\\|://",
    re.I,
)


@dataclass
class _Cell:
    value: Value
    look: str = "General"  # how Excel writes the number
    bold: bool = False
    formula: str = ""


@dataclass
class _Sheet:
    name: str
    rows: list[list[_Cell]] = field(default_factory=list)
    aligns: list[str] = field(default_factory=list)
    below: list[str] = field(default_factory=list)


def _number(words: str) -> _Cell | None:
    """ "$1,234.50", "12 %", "3.5" or "12,50 €" as a number and its look."""
    m = _NUMBER.fullmatch(words)
    if not m or (m["before"] and m["after"]) or (m["minus"] and m["minus2"]):
        return None
    digits, money = m["digits"], m["before"] or m["after"]
    grouped = bool(re.match(r"\d{1,3}(?:,\d{3})+(?:\.|$)|\d{1,3}(?:\.\d{3})+,", digits))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+|\d+,\d{1,2}", digits):
        digits = digits.replace(".", "").replace(",", ".")
    digits = digits.replace(",", "")
    # A post code, a phone number or the number of a card: nothing to add up, and Excel would
    # take the zeros in front away and everything after the fifteenth digit.
    if re.match(r"0\d", digits) or len(digits.replace(".", "")) > 15:
        return None
    places = len(digits.partition(".")[2])
    value = float(digits) * (-1 if m["minus"] or m["minus2"] else 1)
    look = ("#,##0" if grouped or money and money != "%" else "0") + ("." + "0" * places) * (
        places > 0
    )
    if money == "%":
        return _Cell(float(f"{value / 100:.15g}"), look + "%")
    if money:
        look = f'"{money}"{look}' if m["before"] else f'{look} "{money}"'
    elif look == "0":
        look = "General"
    return _Cell(value, look)


def _moment(words: str) -> _Cell | None:
    m = _DATE.fullmatch(words)
    if not m:
        return None
    try:
        moment = datetime(*(int(part or 0) for part in m.groups()))  # type: ignore[arg-type]
    except ValueError:
        return None
    if moment.date() < date(1900, 3, 1):  # Excel counts a 29 February 1900 that never was
        return None
    since = moment - datetime(1899, 12, 30)
    return _Cell(since.days + since.seconds / 86400, _DAY + " hh:mm" * (m[4] is not None))


def _semicolons(formula: str) -> str:
    """ "=SUM(A1;B2)", as it is typed in Germany or Turkey. In the file it is always a comma."""
    out, quoted, braces = "", False, 0
    for ch in formula:
        quoted ^= ch == '"'
        braces += not quoted and (ch == "{") - (ch == "}")
        out += "," if ch == ";" and not quoted and not braces else ch
    return out


def _cell(written: str) -> _Cell:
    words = written.strip()
    bare = re.sub(r"^(`+|\*\*)(.*)\1$", r"\2", words).strip()
    if re.match(r"=[^=\s]", bare) and len(bare) < 8000:
        if not _REACHES_OUT.search(re.sub(r'"[^"]*"', '""', bare)) and "://" not in bare:
            return _Cell(None, "", words.startswith("**"), _semicolons(bare))
        return _Cell(bare)
    runs = marked_text.inline(words)
    said = marked_text.plain(runs).strip()
    bold = bool(said) and all(run.bold for run in runs if run.text.strip())
    cell = _number(said) or _moment(said) or _Cell(said[:_LETTERS] or None)
    if said.upper() in ("TRUE", "FALSE"):
        cell = _Cell(said.upper() == "TRUE")
    cell.bold = bold
    return cell


def _sheet_name(wanted: str, taken: set[str]) -> str:
    """A name that Excel takes: up to 31 letters, without some signs, and only once."""
    name = re.sub(r"[\[\]:*?/\\]+", " ", wanted)
    name = re.sub(r"\s+", " ", name).strip(" '")[:31].strip(" '") or "Sheet"
    name = "History " if name.casefold() == "history" else name  # Excel keeps that one for itself
    name, n, base = name.strip() if name != "History " else "History 1", 2, name.strip()
    while name.casefold() in taken:
        name = f"{base[: 30 - len(str(n))]} {n}"
        n += 1
    taken.add(name.casefold())
    return name


def _from_csv(content: str) -> list[list[str]]:
    content = content.strip("\n")
    first = content.partition("\n")[0]
    counts = {sign: first.count(sign) for sign in "\t;,"}
    sign = max(counts, key=lambda s: counts[s])
    if not counts[sign]:
        return []
    rows = [row for row in csv.reader(io.StringIO(content), delimiter=sign) if row]
    # Sentences have commas too. In a table every row has the same number of cells, or nearly.
    wide = len(rows[0])
    return rows if len(rows) > 1 and sum(len(row) == wide for row in rows) * 2 > len(rows) else []


def _sheets(content: str) -> list[_Sheet]:
    parts = marked_text.blocks(content)
    taken: set[str] = set()
    sheets: list[_Sheet] = []
    heading = ""
    loose: list[str] = []
    for block in parts:
        if block.kind == "heading":
            heading = marked_text.plain(block.runs)
        elif block.kind == "table":
            rows = [[_cell(words) for words in row] for row in block.rows]
            name = _sheet_name(re.sub(r"^sheet\s*\d*\s*:\s+", "", heading, flags=re.I), taken)
            sheets.append(_Sheet(name, rows, block.aligns))
        elif block.kind == "code" and (rows_ := _from_csv(block.text)):
            rows = [[_cell(words) for words in row] for row in rows_]
            sheets.append(_Sheet(_sheet_name(heading, taken), rows))
        elif words := (block.text or marked_text.plain(block.runs)).strip():
            (sheets[-1].below if sheets else loose).append(words)
    if sheets:
        sheets[0].below[:0] = loose
    elif rows_ := _from_csv(content):
        sheets = [_Sheet("Sheet1", [[_cell(words) for words in row] for row in rows_])]
    return sheets


def _common(looks: list[str]) -> str:
    """The look of most of a column, with as many places as any of them has."""
    counted = Counter(looks)
    if not counted:
        return ""
    most = counted.most_common(1)[0][0]
    bare = re.sub(r"\.0+", "", most)
    return max((look for look in counted if re.sub(r"\.0+", "", look) == bare), key=len)


def _settle_looks(sheet: _Sheet) -> None:
    """Give the formulas the look of their column, or of what they count with."""
    width = max(map(len, sheet.rows), default=0)
    common = [
        _common(
            [
                row[at].look
                for row in sheet.rows[1:]
                if at < len(row) and not row[at].formula and isinstance(row[at].value, float)
            ]
        )
        for at in range(width)
    ]
    for row in sheet.rows:
        for at, cell in enumerate(row):
            if not cell.formula:
                continue
            look = common[at]
            if not look and not re.search(r"(?i)COUNT|/", cell.formula):
                for col in re.findall(r"(?<![!\w])\$?([A-Z]{1,3})\$?\d+", cell.formula):
                    there = column(col) - 1
                    found = common[there] if there < width else ""
                    if any(sign in found for sign in _MONEY) or found.startswith(_DAY):
                        look = common[at] = found  # the total under it counts with this column
                        break
            cell.look = look or "General"


def _results(sheets: list[_Sheet]) -> tuple[list[str], list[str]]:
    """Store what the formulas come to. Returns the last results, and what is wrong, in words."""
    values: dict[str, Cells] = {}
    formulas: dict[tuple[str, int, int], str] = {}
    for sheet in sheets:
        cells = values.setdefault(sheet.name, {})
        for r, row in enumerate(sheet.rows, 1):
            for c, cell in enumerate(row, 1):
                if cell.formula:
                    formulas[sheet.name, r, c] = cell.formula
                else:
                    cells[r, c] = cell.value
    book = Book(values, formulas)
    said, wrong = [], []
    for name, r, c in formulas:
        cell = next(s for s in sheets if s.name == name).rows[r - 1][c - 1]
        where = (f"{name}!" if len(sheets) > 1 else "") + f"{letters(c)}{r}"
        try:
            cell.value = book.value(name, r, c)
        except Wrong as exc:
            cell.value = str(exc)
            cell.look = "#"  # an error, no text
            wrong.append(f"{where} {cell.formula} gives {exc}")
        except Unknown as exc:
            if "itself" in str(exc):
                wrong.append(f"{where} {cell.formula} refers to itself")
        else:
            if isinstance(cell.value, float) and cell.look == "General":
                if not cell.value.is_integer():
                    cell.look = "#,##0.00"
            said.append(f"{where} = {shown(cell.value, cell.look)}")
    return said, wrong


def shown(value: Value, look: str) -> str:
    """About what the cell shows."""
    if not isinstance(value, float):
        return str(value)
    if look.startswith(_DAY):
        return f"{datetime(1899, 12, 30) + timedelta(days=value):%Y-%m-%d}"
    places = len(re.sub(r'"[^"]*"', "", look).partition(".")[2].rstrip("% "))
    if look.endswith("%"):
        return f"{value * 100:.{places}f}%"
    if look == "General":
        return f"{value:.10g}"
    number = f"{abs(value):,.{places}f}" if "," in look else f"{abs(value):.{places}f}"
    before, after = re.match(r'(?:"([^"]*)")?[^"]*(?:"([^"]*)")?', look).groups()  # type: ignore[union-attr]
    return f"{'-' * (value < 0)}{before or ''}{number}{' ' + after if after else ''}"


class _Styles:
    """The looks that are used, each once: Excel names them by their number."""

    def __init__(self) -> None:
        self.formats: list[str] = []
        self.looks: dict[tuple[str, bool, bool, str, bool], int] = {
            ("General", False, False, "", False): 0
        }

    def of(self, look: str, bold: bool, head: bool, align: str, wrap: bool) -> int:
        return self.looks.setdefault((look, bold, head, align, wrap), len(self.looks))

    def xml(self) -> str:
        xfs = ""
        for look, bold, head, align, wrap in self.looks:
            if look == "General":
                code = 0
            else:
                if look not in self.formats:
                    self.formats.append(look)
                code = 164 + self.formats.index(look)
            face = 1 if bold or head else 0
            at = f' horizontal="{align}"' if align else ""
            at += ' vertical="top" wrapText="1"' if wrap else ""
            xfs += (
                f'<xf numFmtId="{code}" fontId="{face}" fillId="{2 if head else 0}" '
                f'borderId="{1 if head else 0}" xfId="0" applyNumberFormat="1" applyFont="1" '
                f'applyFill="1" applyBorder="1" applyAlignment="1">'
                + (f"<alignment{at}/>" if at else "")
                + "</xf>"
            )
        formats = "".join(
            f'<numFmt numFmtId="{164 + n}" formatCode={attr(look)}/>'
            for n, look in enumerate(self.formats)
        )
        formats = formats and f'<numFmts count="{len(self.formats)}">{formats}</numFmts>'
        font = '<sz val="11"/><name val="Calibri"/><family val="2"/>'
        none = "<left/><right/><top/>"
        return (
            f'<styleSheet xmlns="{_MAIN}">{formats}<fonts count="2"><font>{font}</font>'
            f'<font><b/>{font}</font></fonts><fills count="3">'
            '<fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill><fill><patternFill '
            'patternType="solid"><fgColor rgb="FFEDEDED"/><bgColor indexed="64"/></patternFill>'
            f'</fill></fills><borders count="2"><border>{none}<bottom/><diagonal/></border>'
            f'<border>{none}<bottom style="thin"><color rgb="FF8C8C8C"/></bottom><diagonal/>'
            '</border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" '
            f'borderId="0"/></cellStyleXfs><cellXfs count="{len(self.looks)}">{xfs}</cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
            "</styleSheet>"
        )


def _is_total(row: list[_Cell]) -> bool:
    first = next((cell.value for cell in row if cell.value is not None), "")
    return bool(re.match(r"(?:grand |sub)?total|sum\b|summe|toplam", str(first), re.I))


def _sheet_xml(sheet: _Sheet, strings: dict[str, int], styles: _Styles, first: bool) -> str:
    wide = max(map(len, sheet.rows))
    longest = [0] * wide
    for row in sheet.rows:
        for at, cell in enumerate(row):
            if cell.value is not None or cell.formula:
                said = shown(cell.value, cell.look) if cell.value is not None else "1,000,000.00"
                # A bold letter is wider, and the heading has the button for the filter beside it.
                extra = 3 if row is sheet.rows[0] else 1 if cell.bold else 0
                longest[at] = max(longest[at], max(map(len, said.split("\n"))) + extra)
    widths = [min(max(n + 2, 9), 60) for n in longest]
    numeric = [
        any(at < len(r) and isinstance(r[at].value, float) for r in sheet.rows[1:])
        for at in range(wide)
    ]
    body = []

    def put(words: str) -> int:
        return strings.setdefault(words, len(strings))

    total = len(sheet.rows) > 2 and _is_total(sheet.rows[-1])
    for r, row in enumerate(sheet.rows, 1):
        out = ""
        for at, cell in enumerate(row):
            value, where, head = cell.value, f"{letters(at + 1)}{r}", r == 1
            if value is None and not cell.formula and not head:
                continue
            align = sheet.aligns[at] if at < len(sheet.aligns) else ""
            align = align or ("right" if head and numeric[at] else "")
            long = isinstance(value, str) and ("\n" in value or len(value) > 58)
            bold = cell.bold or (total and r == len(sheet.rows))
            look = "General" if cell.look in ("#", "") else cell.look
            style = styles.of(look, bold, head, align, long)
            inside, kind = "", ""
            if cell.formula:
                typed = _NEWER.sub(lambda m: "_xlfn." + m[1].upper(), cell.formula[1:])
                inside = f"<f>{text(typed)}</f>"
            if isinstance(value, bool):
                kind, inside = ' t="b"', f"{inside}<v>{int(value)}</v>"
            elif isinstance(value, str) and cell.formula:
                kind = ' t="e"' if cell.look == "#" else ' t="str"'
                inside += f"<v>{text(value)}</v>"
            elif isinstance(value, str):
                kind, inside = ' t="s"', f"<v>{put(value)}</v>"
            elif value is not None:
                inside += f"<v>{value:.17g}</v>"
            out += f'<c r="{where}" s="{style}"{kind}>{inside}</c>'
        body.append(f'<row r="{r}">{out}</row>')
    for n, words in enumerate(sheet.below, len(sheet.rows) + 2):
        body.append(f'<row r="{n}"><c r="A{n}" t="s"><v>{put(words[:_LETTERS])}</v></c></row>')
    last = len(sheet.rows) - total
    # Frozen only where there is something to scroll past it.
    frozen = len(sheet.rows) > 2
    pane = (
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
    )
    cols = "".join(
        f'<col min="{n}" max="{n}" width="{w}" customWidth="1"/>' for n, w in enumerate(widths, 1)
    )
    end = letters(wide)
    rows_to = len(sheet.rows) + (len(sheet.below) + 1 if sheet.below else 0)
    return (
        f'<worksheet xmlns="{_MAIN}"><sheetPr><pageSetUpPr fitToPage="1"/></sheetPr>'
        f'<dimension ref="A1:{end}{rows_to}"/><sheetViews><sheetView '
        f'{"tabSelected=" + chr(34) + "1" + chr(34) + " " if first else ""}workbookViewId="0">'
        f'{pane if frozen else ""}</sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/>'
        f"<cols>{cols}</cols><sheetData>{''.join(body)}</sheetData>"
        + (f'<autoFilter ref="A1:{end}{last}"/>' if last > 2 else "")
        + '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/>'
        f'<pageSetup orientation="{"landscape" if sum(widths) > 95 else "portrait"}" '
        'fitToWidth="1" fitToHeight="0"/></worksheet>'
    )


def check(content: str) -> str:
    """What is missing for a workbook, or ""."""
    sheets = _sheets(content)
    if not sheets:
        return (
            "there is no table in it. Write each sheet as a Markdown table, under a heading with "
            "the name of the sheet"
        )
    for sheet in sheets:
        if len(sheet.rows) + len(sheet.below) + 1 > _ROWS or len(sheet.rows[0]) > _COLUMNS:
            return f"the table {sheet.name} is bigger than a sheet in Excel can be"
    return ""


def results(content: str) -> tuple[list[str], list[str]]:
    """What the formulas in *content* come to, and what is wrong with any of them."""
    sheets = _sheets(content)
    for sheet in sheets:
        _settle_looks(sheet)
    return _results(sheets)


def make(content: str, title: str = "") -> tuple[bytes, str, list[str]]:
    """The workbook, what is in it in a few words, and what the model should know about it."""
    sheets = _sheets(content)
    for sheet in sheets:
        _settle_looks(sheet)
    said, wrong = _results(sheets)
    package = Package("xl/workbook.xml", f"{_KIND}.sheet.main+xml", title)
    strings: dict[str, int] = {}
    styles = _Styles()
    listed = names = ""
    for n, sheet in enumerate(sheets, 1):
        part = f"xl/worksheets/sheet{n}.xml"
        package.add(part, f"{_KIND}.worksheet+xml", _sheet_xml(sheet, strings, styles, n == 1))
        ref = package.refer("xl/workbook.xml", part, "worksheet")
        listed += f'<sheet name={attr(sheet.name)} sheetId="{n}" r:id="{ref}"/>'
        quoted = text(sheet.name.replace("'", "''"))
        names += (  # the heading again on every printed page
            f'<definedName name="_xlnm.Print_Titles" localSheetId="{n - 1}">'
            f"'{quoted}'!$1:$1</definedName>"
        )
    package.refer("xl/workbook.xml", "xl/styles.xml", "styles")
    package.add("xl/styles.xml", f"{_KIND}.styles+xml", styles.xml())
    package.refer("xl/workbook.xml", "xl/sharedStrings.xml", "sharedStrings")
    package.add(
        "xl/sharedStrings.xml",
        f"{_KIND}.sharedStrings+xml",
        f'<sst xmlns="{_MAIN}" uniqueCount="{len(strings)}">'
        + "".join(f'<si><t xml:space="preserve">{text(s)}</t></si>' for s in strings)
        + "</sst>",
    )
    package.main(
        f'<workbook xmlns="{_MAIN}" xmlns:r="{OFFICE}"><bookViews><workbookView/></bookViews>'
        f"<sheets>{listed}</sheets><definedNames>{names}</definedNames>"
        '<calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>'
    )
    rows = sum(len(sheet.rows) - 1 for sheet in sheets)
    about = f"{rows:,} row{'s' * (rows != 1)}"
    if len(sheets) > 1:
        about = f"{len(sheets)} sheets, {about}"
    notes = []
    if wrong:
        more = f" and {len(wrong) - 5} more" if len(wrong) > 5 else ""
        notes.append(
            f"{'; '.join(wrong[:5])}{more}. Row 1 is the heading of each table, so its first "
            "entry is in row 2. Correct it and write the file again."
        )
    if said:
        notes.append(
            f"Worked out: {'; '.join(said[-8:])}. Use these numbers, don't add up yourself."
        )
    return package.bytes(), about, notes
