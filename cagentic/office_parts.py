"""What Word, Excel and PowerPoint files have in common: a ZIP of XML parts that name each other.

Office refuses a file over one wrong letter in it ("We found a problem with some content"), and says
no more than that. So every part goes through here: text is escaped once, characters that XML can't
hold are left out, and each part is listed in the two places where Office looks for it.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime, timezone
from xml.sax.saxutils import escape, quoteattr

# Written into each file as the program that made it. A program that saves the file puts its own
# name there, so this says that nobody has changed it since (see `made_files.is_ours`).
MAKER = "Cagentic"

OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_NOT_IN_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def text(words: str) -> str:
    return escape(_NOT_IN_XML.sub("", words))


def attr(words: str) -> str:
    """The value of an attribute, with its quotation marks."""
    return quoteattr(_NOT_IN_XML.sub("", words))


def safe_link(url: str) -> str:
    """*url* if a click in a document may open it. "file://server/x" hands Windows' sign-in to
    that server, and a model can have the address from a page it read."""
    return url if re.match(r"(?:https?://|mailto:)[^\s]+$", url, re.I) else ""


class Package:
    """An Office file while it is put together."""

    def __init__(self, main: str, main_type: str, title: str) -> None:
        self._parts: dict[str, str] = {}
        self._types: dict[str, str] = {}
        self._rels: dict[str, list[str]] = {}
        self.refer("", main, "officeDocument")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.add(
            "docProps/core.xml",
            "application/vnd.openxmlformats-package.core-properties+xml",
            f'<cp:coreProperties xmlns:cp="{_PACKAGE}/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{text(title)}</dc:title>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
            "</cp:coreProperties>",
        )
        self.add(
            "docProps/app.xml",
            "application/vnd.openxmlformats-officedocument.extended-properties+xml",
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/'
            f'extended-properties"><Application>{MAKER}</Application></Properties>',
        )
        self.refer("", "docProps/app.xml", "extended-properties")
        self._rels[""].append(
            f'<Relationship Id="rId{len(self._rels[""]) + 1}" Type="{_PACKAGE}/relationships/'
            'metadata/core-properties" Target="docProps/core.xml"/>'
        )
        self._main, self._main_type = main, main_type

    def main(self, xml: str) -> None:
        self.add(self._main, self._main_type, xml)

    def add(self, part: str, kind: str, xml: str) -> None:
        self._parts[part] = _HEAD + xml
        self._types[part] = kind

    def refer(self, source: str, target: str, kind: str, outside: bool = False) -> str:
        """Note that *source* uses *target*, and return the id that it uses it by."""
        rels = self._rels.setdefault(source, [])
        name = f"rId{len(rels) + 1}"
        where = attr(target) if outside else f'"/{target}"'
        mode = ' TargetMode="External"' if outside else ""
        rels.append(f'<Relationship Id="{name}" Type="{OFFICE}/{kind}" Target={where}{mode}/>')
        return name

    def bytes(self) -> bytes:
        types = "".join(
            f'<Override PartName="/{part}" ContentType="{kind}"/>'
            for part, kind in self._types.items()
        )
        files = {
            "[Content_Types].xml": f'{_HEAD}<Types xmlns="{_PACKAGE}/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/>{types}</Types>'
        }
        for source, rels in self._rels.items():
            folder, _, name = source.rpartition("/")
            files[f"{folder}/_rels/{name}.rels".lstrip("/")] = (
                f'{_HEAD}<Relationships xmlns="{_PACKAGE}/relationships">'
                f"{''.join(rels)}</Relationships>"
            )
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for part, xml in (files | self._parts).items():
                zf.writestr(part, xml.encode("utf-8"))
        return out.getvalue()
