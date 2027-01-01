"""Text extraction for files that are not plain text.

`read_file` and the files a person attaches go through here, so the assistant can read a résumé,
a contract, a spreadsheet or a deck without the user converting it first.

- Word, Excel, PowerPoint (.docx .xlsx .pptx) and LibreOffice (.odt .ods .odp) files are ZIPs of
  XML parts. We pull the text out with the standard library; no dependency.
- PDF needs the `pypdf` package. If it isn't installed we raise a clear, actionable
  DocumentError instead of a stack trace.

What can't be read is refused with a sentence that says what to do instead. An Excel file used to
reach the model as its raw bytes ("PK\\x03\\x04..."): thousands of tokens of noise, and an answer
made up from them.
"""

from __future__ import annotations

import contextlib
import posixpath
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Callable, Iterable, Iterator

from . import aes, text_files
from .formulas import letters

# Extensions this module knows how to turn into text.
SUPPORTED = {".pdf", ".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".pptm", ".odt", ".ods", ".odp"}

# How much of a document goes into a message when the whole file is put there.
_EXTRACT_CHAR_CAP = 120_000
# read_file shows a document in parts, so it wants all of it. A PDF of thousands of pages, or a
# damaged one, must not hang the reply.
_EXTRACT_SECONDS = 30.0
_MAX_PART_BYTES = 200 * 1024 * 1024

_PICTURE = "This kind of picture can't be read. Save it as a PNG or JPEG and add that."
_IPHONE = (
    "This is an iPhone photo (HEIC), which can't be read here. Open it, save it as a JPEG and "
    "add that."
)
_EXPORT = "This file can't be read. Export it as a PDF and add that."
# What people attach that has no reader in the standard library, and the way to get its text in.
_INSTEAD = {
    ".doc": "This is the old Word format. Open it in Word, save it as .docx and add that.",
    ".xls": "This is the old Excel format. Open it in Excel, save it as .xlsx and add that.",
    ".ppt": "This is the old PowerPoint format. Open it in PowerPoint, save it as .pptx and add that.",
    **dict.fromkeys((".heic", ".heif"), _IPHONE),
    **dict.fromkeys((".avif", ".tif", ".tiff", ".ico", ".psd"), _PICTURE),
    **dict.fromkeys((".pages", ".numbers", ".key", ".epub", ".one", ".vsdx", ".pub"), _EXPORT),
    **dict.fromkeys(
        (".zip", ".rar", ".7z", ".gz", ".tar", ".tgz"),
        "This is a packed folder. Unpack it and add the files you need.",
    ),
}
_NOT_TEXT = "There is no text in this file, so a model can't read it."
_DAMAGED = "This file is damaged and can't be opened."
_LOCKED = "This file is protected with a password. Save a copy without one and add that."
_SEALED = "This PDF is encrypted, so its text can't be read. Print it as a new PDF and add that."
_THE_REST = "read_file shows the rest of its lines]"
_GOES_ON = f"… [the document goes on: {_THE_REST}"
_NO_TEXT = "(the document has no readable text)"
_SCANNED = (
    "(no extractable text — this PDF is likely scanned images. "
    "It would need OCR, which Cagentic doesn't do.)"
)


class DocumentError(RuntimeError):
    """Raised when a document can't be read (bad file, missing dep, locked)."""


def is_document(path: Path) -> bool:
    """True if `path` is a format extract_text() can handle."""
    return path.suffix.lower() in SUPPORTED


@lru_cache(maxsize=2)
def whole_text(path: Path, version: str) -> str:
    """All the text of a document, kept while the file stays as it is (`version`).

    A model reads a long document in twenty calls, and taking the text out again for each of them
    took longer than reading it.
    """
    return extract_text(path, most=None)


def extract_text(path: Path, most: int | None = _EXTRACT_CHAR_CAP) -> str:
    """Extract plain text from a supported document, about the first `most` characters of it.

    Raises DocumentError with a human-readable reason on any failure.
    """
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(path, most)
    readers = {".xlsx": _xlsx, ".xlsm": _xlsx, ".pptx": _pptx, ".pptm": _pptx}
    readers |= {".docx": _docx, ".docm": _docx}
    if ext in SUPPORTED:
        with _open_zip(path) as zf:
            try:
                return _capped(readers.get(ext, _open_document)(zf), most) or _NO_TEXT
            except (
                KeyError,
                ValueError,
                RecursionError,  # nested deeper than any program writes it
                ET.ParseError,
                zipfile.BadZipFile,
                OSError,
            ) as e:
                raise DocumentError(_DAMAGED) from e
    raise DocumentError(_INSTEAD.get(ext, f"unsupported document type: {ext or '(no extension)'}"))


def goes_on(text: str) -> bool:
    """Whether `extract_text` left out the rest of a long document."""
    return text.endswith(_THE_REST)


def instead(path: Path) -> str:
    """What to say about a file that is neither text nor a document, and what to do about it."""
    return _INSTEAD.get(path.suffix.lower(), _NOT_TEXT)


def read_text_or_document(path: Path) -> str:
    """Read any file as text — transparently extracting documents.

    Raises DocumentError for a document that can't be read and for a file that isn't text,
    OSError on a plain-file IO error.
    """
    if is_document(path):
        return extract_text(path)
    try:
        return text_files.printable(text_files.load(path)[0])
    except text_files.NotTextError:
        raise DocumentError(instead(path)) from None


def check(path: Path) -> tuple[str, int]:
    """Why a model would get nothing out of this file, in words for the person adding it ("" when
    it can be read), and how many characters it would get.

    Asked while the file is being added: found out at send time it was the model that got the
    bad news, and it answered as if it had read something.
    """
    try:
        text = read_text_or_document(path)
    except DocumentError as exc:
        return str(exc), 0
    except OSError:
        return "This file could not be opened.", 0
    if text == _SCANNED:
        return "This PDF is a scan: pictures of pages, with no text a model can read.", 0
    if text == _NO_TEXT or not text.strip():
        return "There is no text in this file.", 0
    return "", len(text)


def _capped(lines: Iterable[str], most: int | None) -> str:
    out: list[str] = []
    total = 0
    end = time.monotonic() + _EXTRACT_SECONDS
    for line in lines:
        out.append(line)
        total += len(line) + 1
        if most is not None and total > most:
            out.append(_GOES_ON)
            break
        if time.monotonic() > end:
            out.append("… [this is only the first part: the rest takes too long to read]")
            break
    return "\n".join(out).strip()


# ----------------------------------------------- Excel, PowerPoint, LibreOffice --


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        # A password turns an Office file into another kind of container altogether.
        with open(path, "rb") as f:
            locked = f.read(4) == b"\xd0\xcf\x11\xe0"
        raise DocumentError(_LOCKED if locked else _DAMAGED) from e
    except OSError as e:
        raise DocumentError(f"could not open '{path.name}': {e}") from e


# Tags are compared without their namespace: Office writes the same parts in two of them
# ("Strict Open XML" has its own), and there is nothing to confuse them with.
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find(root: ET.Element, *names: str) -> Iterator[ET.Element]:
    return (el for el in root.iter() if _local(el.tag) in names)


def _part(zf: zipfile.ZipFile, part: str) -> IO[bytes]:
    # A small file can unpack to gigabytes, by design or because a sheet was filled to the end.
    if zf.getinfo(part).file_size > _MAX_PART_BYTES:
        raise DocumentError("This file is too big to read. Save the part you need as its own file.")
    return zf.open(part)


def _xml(zf: zipfile.ZipFile, part: str) -> ET.Element:
    with _part(zf, part) as f:
        return ET.parse(f).getroot()


def _targets(zf: zipfile.ZipFile, part: str) -> dict[str, str]:
    """The parts that `part` refers to, by the id it uses for them."""
    folder, name = posixpath.split(part)
    try:
        rels = _xml(zf, f"{folder}/_rels/{name}.rels")
    except KeyError:
        return {}
    return {
        rel.get("Id", ""): posixpath.normpath(posixpath.join("/", folder, rel.get("Target", "")))[
            1:
        ]
        for rel in _find(rels, "Relationship")
    }


def _ref(el: ET.Element) -> str:
    """The r:id of an element that also has an id of its own."""
    return next((v for k, v in el.attrib.items() if k.startswith("{") and _local(k) == "id"), "")


_TABLES = ("tbl", "table")


def _lines(el: ET.Element, text_of: Callable[[ET.Element], str]) -> Iterator[str]:
    """The paragraphs in *el*, and each row of a table as one line with its cells in their columns.

    Every cell used to be a line of its own, and nothing said any more which price belonged to what.
    Where a table only lays out the page (a CV, a letter in a frame), its paragraphs stay lines.
    """
    for child in el:
        name = _local(child.tag)
        if name in ("p", "h"):
            yield text_of(child)
        if name in _TABLES:
            for row in _nearest(child, "tr", "table-row"):
                cells, column, layout = [], 1, False
                for cell in _nearest(row, "tc", "table-cell", "covered-table-cell"):
                    lines = [line for line in _lines(cell, text_of) if line.strip()]
                    cells.append((column, lines))
                    layout |= len(lines) > 5 or any(True for _ in _find(cell, *_TABLES))
                    # Word has one cell where the others have the empty ones as well.
                    wide = _named(next(_nearest(cell, "gridSpan"), cell), "val")
                    column += int(wide or _named(cell, "number-columns-repeated") or 1)
                filled = [lines for _, lines in cells if lines]
                if layout or (len(filled) == 1 and len(filled[0]) > 1):
                    yield from (line for lines in filled for line in lines)
                elif filled:
                    yield _row((at, " ".join(lines)) for at, lines in cells)
        elif name != "Fallback":  # the same text box once more, for an older Word
            yield from _lines(child, text_of)


def _nearest(el: ET.Element, *names: str) -> Iterator[ET.Element]:
    """The first elements of these names on every way down, but not those of a table inside."""
    for child in el:
        name = _local(child.tag)
        if name in names:
            yield child
        elif name not in _TABLES:
            yield from _nearest(child, *names)


_MARKS = {"tab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}


def _office_text(p: ET.Element) -> str:
    """The text of a Word or PowerPoint paragraph. Paragraphs inside it (a text box) come on their
    own, and what is set for it isn't text: a tab stop is called like a tab. Nor is what somebody
    moved away with tracked changes on: Word keeps it in its old place as well."""
    out = ""
    for child in p:
        name = _local(child.tag)
        if name == "t":
            out += child.text or ""
        elif name in _MARKS:
            out += _MARKS[name]
        elif name not in ("p", "pPr", "rPr", "Fallback", "moveFrom"):
            out += _office_text(child)
    return out


def _paragraphs(root: ET.Element) -> Iterator[str]:
    return (text for text in _lines(root, _office_text) if text.strip())


def _docx(zf: zipfile.ZipFile) -> Iterator[str]:
    root = _xml(zf, "word/document.xml")
    return _lines(next(_find(root, "body"), root), _office_text)


def _pptx(zf: zipfile.ZipFile) -> Iterator[str]:
    deck = "ppt/presentation.xml"
    parts = _targets(zf, deck)
    slides = [parts[_ref(el)] for el in _find(_xml(zf, deck), "sldId")]
    for n, slide in enumerate(slides, 1):
        yield f"[slide {n} of {len(slides)}]"
        yield from _paragraphs(_xml(zf, slide))
        for part in _targets(zf, slide).values():
            if "notesSlide" in part:
                # The page number sits on the notes page too.
                notes = [
                    t for t in _paragraphs(_xml(zf, part)) if not re.fullmatch(r"\d+|<number>", t)
                ]
                if notes:
                    yield "Notes: " + "\n".join(notes)


# Excel keeps a date as a number and says "date" in the cell's style. Without that a due date
# reads as 45992.
_DATE_FORMATS = {*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59)}


def _date_styles(zf: zipfile.ZipFile) -> set[int]:
    try:
        styles = _xml(zf, "xl/styles.xml")
    except KeyError:
        return set()
    dates = set(_DATE_FORMATS)
    for fmt in _find(styles, "numFmt"):
        code = str(fmt.get("formatCode") or "")
        if re.search(r"\[[hms]+\]", code, re.I):
            continue  # a length of time, not a moment
        code = re.sub(r'"[^"]*"|\\.|_.|\*.|\[[^\]]*\]', "", code)
        if re.search(r"[dmyhs]", code, re.I) and "general" not in code.lower():
            dates.add(int(fmt.get("numFmtId") or 0))
    formats = next(_find(styles, "cellXfs"), None)
    return {
        i
        for i, xf in enumerate(formats if formats is not None else ())
        if int(xf.get("numFmtId") or 0) in dates
    }


def _cell(c: ET.Element, strings: list[str], dates: set[int], epoch: datetime) -> str:
    kind = c.get("t") or "n"
    if kind == "inlineStr":
        return "".join(el.text or "" for el in _find(c, "t"))
    parts = {_local(el.tag): el.text or "" for el in c}
    raw = parts.get("v", "")
    if not raw:
        return "=" + parts["f"] if parts.get("f") else ""
    if kind == "s":
        return strings[int(raw)] if int(raw) < len(strings) else ""
    if kind == "b":
        return "TRUE" if raw == "1" else "FALSE"
    if kind != "n":
        return raw
    if int(c.get("s") or 0) in dates:
        try:
            moment = epoch + timedelta(days=float(raw))
        except OverflowError:
            return raw
        moment = (moment + timedelta(milliseconds=500)).replace(microsecond=0)
        if float(raw) < 1:
            return moment.strftime("%H:%M:%S")
        return moment.strftime("%Y-%m-%d" if float(raw).is_integer() else "%Y-%m-%d %H:%M:%S")
    # 0.1 + 0.2 is stored as 0.30000000000000004; Excel shows 15 digits.
    return raw if raw.lstrip("-").isdigit() else f"{float(raw):.15g}"


def _column(ref: str) -> int:
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + ord(ch.upper()) - 64
    return n


def _row(cells: Iterable[tuple[int, str]]) -> str:
    """Cells as one line, in their columns: a gap stays a gap, or prices end up under names."""
    line, at = "", 1
    for column, text in cells:
        if text:
            line += "\t" * min(max(column - at, 0), 50) + " ".join(text.split())
            at = column
    return line


_CELL = re.compile(r"(?<![\w.])(\$?)([A-Z]{1,3})(\$?)(\d{1,7})(?![\w(.])")
_MOST_FORMULAS = 40


class _Formulas:
    """How the numbers of a sheet are worked out, said once for a column that does it in each row.

    The rows show what a formula came to. Without the formula itself, "why is this total wrong?"
    could only be guessed at.
    """

    def __init__(self) -> None:
        # [column, first row, last row, the formula, and the same seen from its own cell]
        self._runs: list[list[Any]] = []
        self._last: dict[int, list[Any]] = {}

    def add(self, column: int, row: int, formula: str) -> None:
        def seen(ref: re.Match[str]) -> str:
            across = ref[2] if ref[1] else f"<{_column(ref[2]) - column}>"
            return across + (ref[4] if ref[3] else f"<{int(ref[4]) - row}>")

        # Excel stores a formula that was pulled down only in the first cell, and "" in the rest.
        alike = _CELL.sub(seen, formula) if formula else None
        run = self._last.get(column)
        if run and run[2] == row - 1 and alike in (None, run[4]):
            run[2] = row
        elif formula:
            self._last[column] = run = [column, row, row, formula, alike]
            self._runs.append(run)

    def said(self) -> str:
        if not self._runs:
            return ""
        out = []
        for column, first, last, formula, _ in self._runs[:_MOST_FORMULAS]:
            where = f"{letters(column)}{first}"
            out.append(f"{where}{f':{letters(column)}{last}' if last > first else ''} ={formula}")
        more = len(self._runs) - _MOST_FORMULAS
        return f"[formulas: {'; '.join(out)}{f'; and {more} more' if more > 0 else ''}]"


def _xlsx(zf: zipfile.ZipFile) -> Iterator[str]:
    book = "xl/workbook.xml"
    root, parts, dates = _xml(zf, book), _targets(zf, book), _date_styles(zf)
    from_1904 = any(el.get("date1904") in ("1", "true") for el in _find(root, "workbookPr"))
    epoch = datetime(1904, 1, 1) if from_1904 else datetime(1899, 12, 30)
    strings: list[str] = []
    if "xl/sharedStrings.xml" in zf.namelist():
        for si in _xml(zf, "xl/sharedStrings.xml"):
            # rPh is the reading aid over Japanese text, which repeats the word.
            hidden = {t for ph in _find(si, "rPh") for t in ph.iter()}
            strings.append("".join(t.text or "" for t in _find(si, "t") if t not in hidden))
    for sheet in _find(root, "sheet"):
        yield f"[sheet: {sheet.get('name') or ''}]"
        formulas, number = _Formulas(), 0
        with _part(zf, parts[_ref(sheet)]) as f:
            # Row by row: the XML of a big sheet is many times the file, and only its start is read.
            for _event, el in ET.iterparse(f):
                if _local(el.tag) != "row":
                    continue
                cells, column = [], 0
                number = int(el.get("r") or number + 1)
                for c in _find(el, "c"):
                    column = _column(c.get("r") or "") or column + 1
                    inside = {_local(part.tag): part.text or "" for part in c}
                    if "f" in inside and inside.get("v"):  # without a result it stands in its cell
                        formulas.add(column, number, inside["f"])
                    cells.append((column, _cell(c, strings, dates, epoch)))
                line = _row(cells)
                if line:
                    yield line
                el.clear()
        if said := formulas.said():
            yield said


def _odf_text(el: ET.Element) -> str:
    """The text of one LibreOffice paragraph. Paragraphs inside it (a text box) come on their own."""
    out = el.text or ""
    for child in el:
        name = _local(child.tag)
        if name == "tab":
            out += "\t"
        elif name == "line-break":
            out += "\n"
        elif name == "s":
            out += " " * min(int(_named(child, "c") or 1), 50)
        elif name not in ("p", "h"):
            out += _odf_text(child)
        out += child.tail or ""
    return out


def _named(el: ET.Element, name: str) -> str:
    return next((v for k, v in el.attrib.items() if _local(k) == name), "")


def _open_document(zf: zipfile.ZipFile) -> Iterator[str]:
    root = _xml(zf, "content.xml")
    body = next(_find(root, "body"), root)
    if next(_find(body, "spreadsheet"), None) is not None:
        for table in _find(body, "table"):
            yield f"[sheet: {_named(table, 'name')}]"
            for row in _find(table, "table-row"):
                cells, column = [], 1
                for cell in _find(row, "table-cell", "covered-table-cell"):
                    text = " ".join(_odf_text(p) for p in _find(cell, "p"))
                    repeated = int(_named(cell, "number-columns-repeated") or 1)
                    # The blank rest of a sheet is one cell repeated 16,000 times.
                    for i in range(min(repeated, 200) if text else 0):
                        cells.append((column + i, text))
                    column += repeated
                line = _row(cells)
                for _ in range(
                    min(int(_named(row, "number-rows-repeated") or 1), 200) if line else 0
                ):
                    yield line
        return
    pages = list(_find(body, "page"))
    for n, page in enumerate(pages or [body], 1):
        if pages:
            yield f"[slide {n} of {len(pages)}]"
        yield from (text for text in _lines(page, _odf_text) if text.strip())


# --------------------------------------------------------------- PDF --------


def _pdf_problem(exc: Exception) -> DocumentError:
    """What pypdf failed at, for the person who adds the file: "PdfStreamError: Stream has ended
    unexpectedly" was no help with half a download, nor the name of a package to install."""
    why = {"FileNotDecryptedError": _LOCKED, "DependencyError": _SEALED}
    return DocumentError(why.get(type(exc).__name__, _DAMAGED))


def _extract_pdf(path: Path, most: int | None) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise DocumentError(
            "reading PDF files needs the 'pypdf' package. Install it with:\n  pip install pypdf"
        ) from None
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        # pypdf eagerly imports the optional native 'cryptography' package.
        # A broken build of it can fail with a Rust-level panic, which is a
        # BaseException (not Exception) — catch broadly so a bad optional
        # dependency degrades into a clear message instead of crashing.
        raise DocumentError(
            f"the 'pypdf' package failed to load ({type(e).__name__}: {e}). "
            f"Try reinstalling it:  pip install --force-reinstall pypdf"
        ) from None

    with contextlib.suppress(Exception):  # its private parts: without them such a PDF is refused
        from pypdf import _encryption

        if _encryption.CryptAES.__module__.endswith("_fallback"):
            for name in ("CryptAES", "aes_cbc_decrypt", "aes_cbc_encrypt", "aes_ecb_decrypt"):
                setattr(_encryption, name, getattr(aes, name))

    try:
        # Many PDFs are 'encrypted' only with an empty user password. pypdf tries that one by itself.
        pages = list(PdfReader(str(path)).pages)
    except OSError as e:
        raise DocumentError(f"could not open '{path.name}': {e}") from e
    except Exception as e:
        raise _pdf_problem(e) from e

    if not pages:
        return _NO_TEXT

    out: list[str] = []
    total = 0
    extracted_any = False
    failed: Exception | None = None
    end = time.monotonic() + _EXTRACT_SECONDS
    for i, page in enumerate(pages, 1):
        try:
            txt = (page.extract_text() or "").strip()
        except Exception as e:
            txt = f"[page {i}: text extraction failed — {type(e).__name__}: {e}]"
            failed = e
        if txt and not txt.startswith("[page "):
            extracted_any = True
        header = f"[page {i} of {len(pages)}]"
        out.append(f"{header}\n{txt}" if txt else f"{header}  (no extractable text)")
        total += len(txt)
        if i == len(pages):
            break
        if most is not None and total > most:
            out.append(f"… [these are the first {i} of {len(pages)} pages: {_THE_REST}")
            break
        if time.monotonic() > end:
            out.append(f"… [only the first {i} of {len(pages)} pages: the rest takes too long]")
            break

    if not extracted_any:
        if failed:  # it may well have text: a bank's PDF was called a scan
            raise _pdf_problem(failed) from failed
        # A PDF that's all scanned images yields no text layer.
        return _SCANNED

    return "\n\n".join(out)
