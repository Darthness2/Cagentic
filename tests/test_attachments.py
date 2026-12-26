"""What the model gets from a file or a picture that a person adds to a message.

An Excel file reached it as raw bytes ("PK..."), and it made up an answer from them. A picture
went to models that can't look at one, which described something they never saw. Neither was
said to anyone.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from cagentic import documents
from cagentic.engine import QueryEngine, process_user_input
from cagentic.state import AppState

OFFICE = "http://schemas.openxmlformats.org"
REF = f"{OFFICE}/officeDocument/2006/relationships"


def _zip(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, xml in parts.items():
            zf.writestr(name, xml)
    return path


def _rels(**targets: str) -> str:
    rows = "".join(f'<Relationship Id="{i}" Target="{t}"/>' for i, t in targets.items())
    return f'<Relationships xmlns="{OFFICE}/package/2006/relationships">{rows}</Relationships>'


def _sheet(path: Path, main: str = f"{OFFICE}/spreadsheetml/2006/main") -> Path:
    ns = f'xmlns="{main}"'
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {ns} xmlns:r="{REF}"><sheets>'
            '<sheet name="Costs" sheetId="1" r:id="rId1"/><sheet name="Two" sheetId="2" r:id="rId2"/>'
            "</sheets></workbook>",
            "xl/_rels/workbook.xml.rels": _rels(
                rId1="worksheets/sheet1.xml", rId2="/xl/worksheets/sheet2.xml"
            ),
            "xl/sharedStrings.xml": f"<sst {ns}><si><t>Date</t></si>"
            "<si><r><t>Am</t></r><r><t>ount</t></r></si></sst>",
            "xl/styles.xml": f"<styleSheet {ns}><numFmts>"
            '<numFmt numFmtId="164" formatCode="dd/mm/yyyy\\ hh:mm"/>'
            '<numFmt numFmtId="165" formatCode="#,##0.00\\ &quot;days&quot;"/>'
            '</numFmts><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/>'
            '<xf numFmtId="165"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f"<worksheet {ns}><sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" s="1"><v>45992</v></c><c r="C2" s="3"><v>0.30000000000000004</v></c></row>'
            '<row r="3"><c r="A3" s="2"><v>45992.5</v></c><c r="B3" t="b"><v>1</v></c>'
            '<c r="C3"><v>1234567890123456</v></c></row>'
            '<row r="9"><c r="C9"><f>SUM(C2:C3)</f></c></row></sheetData></worksheet>',
            "xl/worksheets/sheet2.xml": f"<worksheet {ns}><sheetData>"
            '<row><c t="inlineStr"><is><t>typed in place</t></is></c></row></sheetData></worksheet>',
        },
    )


SHEET_TEXT = (
    "[sheet: Costs]\n"
    "Date\t\tAmount\n"
    "2025-12-01\t\t0.3\n"
    "2025-12-01 12:00:00\tTRUE\t1234567890123456\n"
    "\t\t=SUM(C2:C3)\n"
    "[sheet: Two]\n"
    "typed in place"
)


@pytest.mark.parametrize("space", [f"{OFFICE}/spreadsheetml/2006/main", "http://purl.oclc.org/x"])
def test_an_excel_file_is_its_rows_with_dates_and_columns_in_place(tmp_path, space):
    assert documents.extract_text(_sheet(tmp_path / "costs.xlsx", space)) == SHEET_TEXT


def test_a_powerpoint_file_is_its_slides_in_the_order_they_are_shown(tmp_path):
    def slide(text: str) -> str:
        return f'<p:sld xmlns:p="p" xmlns:a="a"><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>'

    deck = _zip(
        tmp_path / "deck.pptx",
        {
            "ppt/presentation.xml": f'<p:presentation xmlns:p="p" xmlns:r="{REF}">'
            '<p:sldId id="256" r:id="rId2"/><p:sldId id="257" r:id="rId1"/></p:presentation>',
            "ppt/_rels/presentation.xml.rels": _rels(
                rId1="slides/slide1.xml", rId2="slides/slide2.xml"
            ),
            "ppt/slides/slide1.xml": slide("last"),
            "ppt/slides/slide2.xml": slide("first"),
            "ppt/slides/_rels/slide2.xml.rels": _rels(rId1="../notesSlides/notesSlide1.xml"),
            "ppt/notesSlides/notesSlide1.xml": '<p:notes xmlns:p="p" xmlns:a="a"><a:p><a:t>pause here</a:t>'
            "</a:p><a:p><a:t>1</a:t></a:p></p:notes>",
        },
    )
    assert documents.extract_text(deck) == (
        "[slide 1 of 2]\nfirst\nNotes: pause here\n[slide 2 of 2]\nlast"
    )


def test_libreoffice_files_are_read_too(tmp_path):
    names = 'xmlns:office="o" xmlns:text="t" xmlns:table="b"'
    letter = _zip(
        tmp_path / "letter.odt",
        {
            "content.xml": f"<office:doc {names}><office:body><office:text><text:h>Title</text:h>"
            '<text:p>one<text:s text:c="3"/>two<text:tab/><text:span>three</text:span> four</text:p>'
            "</office:text></office:body></office:doc>"
        },
    )
    assert documents.extract_text(letter) == "Title\none   two\tthree four"
    sheet = _zip(
        tmp_path / "sheet.ods",
        {
            "content.xml": f"<office:doc {names}><office:body><office:spreadsheet>"
            '<table:table table:name="S"><table:table-row><table:table-cell><text:p>a</text:p>'
            '</table:table-cell><table:table-cell table:number-columns-repeated="2"/><table:table-cell>'
            '<text:p>d</text:p></table:table-cell><table:table-cell table:number-columns-repeated="16000"/>'
            '</table:table-row><table:table-row table:number-rows-repeated="1048000"><table:table-cell/>'
            "</table:table-row></table:table></office:spreadsheet></office:body></office:doc>"
        },
    )
    assert documents.extract_text(sheet) == "[sheet: S]\na\t\t\td"


def _word(path: Path, body: str) -> Path:
    names = f'xmlns:w="{OFFICE}/wordprocessingml/2006/main" xmlns:mc="mc" xmlns:s="s"'
    xml = f"<w:document {names}><w:body>{body}</w:body></w:document>"
    return _zip(path, {"word/document.xml": xml})


def _p(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" if text else "<w:p/>"


def _tr(*cells: str) -> str:
    return "<w:tr>" + "".join(f"<w:tc>{cell}</w:tc>" for cell in cells) + "</w:tr>"


def test_a_table_in_a_word_file_is_one_line_for_each_row(tmp_path):
    """Every cell was a line of its own, and no model could tell which price belongs to what."""
    wide = '<w:tcPr><w:gridSpan w:val="2"/></w:tcPr>'
    offer = _word(
        tmp_path / "offer.docx",
        _p("Offer")
        + "<w:tbl>"
        + _tr(_p("Item"), _p("Amount"), _p("Price"))
        + _tr(_p("Paint") + _p("matt"), _p("10 l"), _p("89.90"))
        + _tr(_p("Primer"), _p(""), _p("24.50"))
        + _tr(wide + _p("Total"), _p("114.40"))
        + "</w:tbl>"
        + _p("Valid for four weeks.")
        + "<w:sdt><w:sdtContent><w:tbl>"
        + _tr(_p("Paint"), _p("white"))
        + "</w:tbl></w:sdtContent></w:sdt>",
    )
    assert documents.extract_text(offer) == (
        "Offer\n"
        "Item\tAmount\tPrice\n"
        "Paint matt\t10 l\t89.90\n"
        "Primer\t\t24.50\n"
        "Total\t\t114.40\n"
        "Valid for four weeks.\n"
        "Paint\twhite"
    )


def test_a_page_laid_out_with_a_table_keeps_its_paragraphs(tmp_path):
    """A CV in two columns and a letter in a frame are tables too, and no row of theirs is a line."""
    inner = "<w:tbl>" + _tr(_p("Paint"), _p("89.90")) + _tr(_p("Primer"), _p("24.50")) + "</w:tbl>"
    jobs = [f"Job {n}" for n in range(1, 7)]
    page = _word(
        tmp_path / "page.docx",
        "<w:tbl>"
        + _tr(_p("Jane Doe"), "".join(map(_p, jobs)))
        + _tr(_p("Dear Ann,") + _p("see below."), _p(""))
        + _tr(_p("Costs"), inner + _p(""))
        + "</w:tbl>",
    )
    assert documents.extract_text(page) == "\n".join(
        ["Jane Doe", *jobs, "Dear Ann,", "see below.", "Costs", "Paint\t89.90", "Primer\t24.50"]
    )


def test_a_word_file_nested_without_end_is_called_damaged(tmp_path):
    deep = _word(tmp_path / "deep.docx", "<w:p>" * 5000 + "</w:p>" * 5000)
    assert "damaged" in documents.check(deep)[0]


def test_a_text_box_in_a_word_file_is_read_once(tmp_path):
    """Word keeps it twice, the second time for older versions, and each was read more than once.
    A tab stop, which is only a setting, was read as a tab."""
    box = f"<s:txbx><w:txbxContent>{_p('In the box')}</w:txbxContent></s:txbx>"
    note = _word(
        tmp_path / "note.docx",
        '<w:p><w:pPr><w:tabs><w:tab w:pos="9"/></w:tabs></w:pPr><w:r><w:t>One</w:t><w:tab/>'
        f"<w:t>two</w:t><w:br/><w:t>three</w:t></w:r></w:p><w:p><w:r><w:t>Beside</w:t></w:r><w:r>"
        f"<mc:AlternateContent><mc:Choice>{box}</mc:Choice><mc:Fallback>{box}</mc:Fallback>"
        "</mc:AlternateContent></w:r></w:p>",
    )
    assert documents.extract_text(note) == "One\ttwo\nthree\nBeside\nIn the box"


def test_a_table_on_a_slide_and_in_a_libreoffice_text_is_one_line_for_each_row(tmp_path):
    def row(*cells: str) -> str:
        texts = "".join(f"<a:tc><a:p><a:t>{c}</a:t></a:p></a:tc>" for c in cells)
        return f"<a:tr>{texts}</a:tr>"

    deck = _zip(
        tmp_path / "costs.pptx",
        {
            "ppt/presentation.xml": f'<p:presentation xmlns:p="p" xmlns:r="{REF}">'
            '<p:sldId id="256" r:id="rId1"/></p:presentation>',
            "ppt/_rels/presentation.xml.rels": _rels(rId1="slides/slide1.xml"),
            "ppt/slides/slide1.xml": '<p:sld xmlns:p="p" xmlns:a="a"><a:p><a:t>Costs</a:t></a:p>'
            f"<a:tbl>{row('Item', 'Price')}{row('Paint', '89.90')}</a:tbl></p:sld>",
        },
    )
    assert documents.extract_text(deck) == "[slide 1 of 1]\nCosts\nItem\tPrice\nPaint\t89.90"

    def cell(text: str) -> str:
        return f"<b:table-cell><t:p>{text}</t:p></b:table-cell>"

    letter = _zip(
        tmp_path / "offer.odt",
        {
            "content.xml": '<o:doc xmlns:o="o" xmlns:t="t" xmlns:b="b"><o:body><o:text>'
            "<t:h>Offer</t:h><b:table><b:table-header-rows><b:table-row>"
            f"{cell('Item')}{cell('Amount')}{cell('Price')}</b:table-row></b:table-header-rows>"
            f"<b:table-row>{cell('Total')}<b:covered-table-cell/>{cell('114.40')}</b:table-row>"
            '<b:table-row><b:table-cell b:number-columns-repeated="2"/>'
            f"{cell('net')}</b:table-row></b:table><t:p>End</t:p></o:text></o:body></o:doc>"
        },
    )
    assert documents.extract_text(letter) == (
        "Offer\nItem\tAmount\tPrice\nTotal\t\t114.40\n\t\tnet\nEnd"
    )


def test_a_file_that_unpacks_to_too_much_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "_MAX_PART_BYTES", 100)
    assert "too big" in documents.check(_sheet(tmp_path / "costs.xlsx"))[0]


def test_text_from_older_windows_programs_keeps_its_letters(tmp_path):
    (tmp_path / "a.csv").write_bytes("caf\u00e9;1\r\n".encode("cp1252"))
    (tmp_path / "b.txt").write_bytes("caf\u00e9".encode("utf-16"))
    msg = process_user_input("@a.csv @b.txt", workspace=tmp_path, home=tmp_path)
    assert msg["content"].count("caf\u00e9") == 2


class _Eyes:
    """An Ollama client that says whether its model can look at pictures."""

    def __init__(self, vision: bool | None) -> None:
        self.vision = vision
        self.sent: list[dict] = []

    def model_limits(self, _model: str) -> dict:
        return {} if self.vision is None else {"vision": self.vision}

    def chat(self, messages=(), **_options) -> dict:
        self.sent = list(messages)
        return {"role": "assistant", "content": "ok"}


@pytest.mark.parametrize(("vision", "seen"), [(True, True), (None, True), (False, False)])
def test_a_picture_only_goes_to_a_model_that_can_see(tmp_path, monkeypatch, vision, seen):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "photo.png").write_bytes(b"\x89PNG")
    client = _Eyes(vision)
    engine = QueryEngine(client, AppState(workspace=tmp_path, home=tmp_path), "m", stream=False)
    engine.learning = False
    events = list(engine.submit_message("what is on @photo.png"))
    said = " ".join(str(e.data.get("text")) for e in events if e.kind == "warn")
    asked = client.sent[-1]
    assert bool(asked.get("images")) is seen
    assert ("can't see pictures" in said and "photo.png" in said) is not seen
    assert ("You can't see pictures" in asked["content"]) is not seen
    # The chat keeps the picture: another model can look at it after Regenerate.
    assert engine.messages[-2]["images"]


def test_a_file_that_could_not_be_read_is_mentioned_to_the_person(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0\0")
    engine = QueryEngine(
        _Eyes(None), AppState(workspace=tmp_path, home=tmp_path), "m", stream=False
    )
    engine.learning = False
    events = [(e.kind, str(e.data.get("text"))) for e in engine.submit_message("read @old.doc")]
    assert ("warn", "The model did not get old.doc: " + documents._INSTEAD[".doc"]) in events
    assert not any("attached" in text for _kind, text in events)
