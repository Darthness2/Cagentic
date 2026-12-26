"""What the model gets from a file or a picture that a person adds to a message.

An Excel file reached it as raw bytes ("PK..."), and it made up an answer from them. A picture
went to models that can't look at one, which described something they never saw. Neither was
said to anyone.
"""

from __future__ import annotations

import base64
import zipfile
import zlib
from pathlib import Path

import pytest

from cagentic import aes, documents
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


def test_what_was_moved_with_tracked_changes_is_read_where_it_is_now(tmp_path):
    run = "<w:r><w:t>{}</w:t></w:r>".format
    letter = _word(
        tmp_path / "letter.docx",
        f"<w:p><w:moveFrom>{run('Kind regards')}</w:moveFrom></w:p>{_p('Dear Ann')}"
        f"<w:p><w:del><w:r><w:delText>Bye</w:delText></w:r></w:del>{run('See you. ')}"
        f"<w:moveTo>{run('Kind regards')}</w:moveTo></w:p>",
    )
    assert documents.extract_text(letter).strip() == "Dear Ann\nSee you. Kind regards"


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


# Made with another program. Everybody may open them, only not change them, which is how a bank sends
# a statement: encrypted, with a key that is worked out from the file.
OPEN_PDFS = {
    "AES-128": (
        b"c-oCqy=xRf6t5i{OG!0_R~XRw*xA_~I1Vn!9f=w)+-X3g#mvrZa&p-XyL0)fEMg^sMaX|3Vij9$tZafrL<>JqP-_"
        b"c8ECkWny)!vD3wM`g-fw>I_ujlWud*=HJV(xZpz`_4i&ua^3{!OzRI318-dZydO-n0#=`uhIa@pjNIzk)NYQQAAA"
        b"ks01k_XVmuFl~S^a?(_0nl{XPb?%OuHHXgi$Ixi)IlUPZ**5qrJGI*yO$FR13?FhiFL#rvH`Pg^0c2tF3Cc%>2?P"
        b"T0{y>9558f1HWL4mNtW#j3~{la+sw#Su=oD)gKH<g^R1237oOZ{(cSFF!(I9D>gvJQx1a7lGWE%`^}~aAv)AW-p4"
        b"@LwY~NeD^=)IXd3*o&eDGm%a%bYy{nu|^{@QqU7(A`*JU>&!9ZC-~@W(1pWDQWKuWV@+AOUDf=B7Lknl-(3W4n<Y"
        b"IR_t6S%l0LqWBF@L}=(L3K<nl@PG>H3exRalR?z6GSM>A0JUIMF^_8!8X9rT7?E6uG1rWXKtzNy5_{N>1&OeSV=0"
        b"X`9>LgfuDF)5r&JA~E3m44UnxukXN*!Q2$on#?I|f7M3tbSika~ZGl3sU=7ceJHjm?2VuC}bGTkh@*0FlHs`u?mW"
        b"4*W$XeNzXYbGg3^AOb=oke<lP(JLgb6su1fk0toN5*l<HZv0g3<H3V9>{&)^I;5+Fyh)%?j*+;XJZ(l-WW!GGKP8"
        b"KIL1bKHj~|+$;v)<y4%L3huUfChGuZT=VsgtRDEHjR*GsC3ooYF4<h1WDH)5HQUurjhvKHEkwn?nnuYxDY~)sEwk"
        b"(Y64X9KattR*bx1cCK"
    ),
    "AES-256": (
        b"c-oCr&x;&I6c!-}b%_dI#6u}8<f2`_x_-d0knGN262mS#CYLDks_NBd!tTt{)0=D}<l;rdW5Anw$|>;@$t@sw5=0"
        b"R_h)536gZM9q;Om*mW?*u#yAM@gef7QfzIt72+na+o<y)GqJ^tgzpPA%>PvTY9>#^$H8wbd%4QOF+vdgM%*u^PVM"
        b"A%{L>kP-aBdV1RGajqXkMfjX=DOqa_gS?uIUKiKE^XD%+}Z_dkf`%W)dkEWI5RmSEkUo9io2lZisP1uQ*P$W9h^="
        b"Mn?y-=iUV4m4<xUjBt8EY@y$~FcW}JhUg2JJ>(jPD*k>mmeR8gRboA#}*RTHj;q#|{-@SilhyC*EukNK+{{HsGd-"
        b"j9B-n;qv$LBu%`r-XkCm*~#z5Cjo-@gCyyT|u_c;SoJPyF-EqsfDGQatzB<u`u1e*5mjTV33R^df_L#eptsRt*nh"
        b"JDYZ(WYrm%;;f$PZQQ$t?I^)g9d=3O60gY!ZjUQcHI28qQNaZ3R8VBdXs^YFSHl*@8Jf(hE#8yHq?mp2fGDNR0zg"
        b"6W${UeuRCUH=gK^QLRI*4w4O&D68H_X$48&Yg5SW6uQGj>o5{O#VHP}+3S!dNn-qWO&vJ9@|0M?n3wTnvHD6RFm5"
        b"Fm_=XjRr)fDYC~4MvnqjAE3ivv;M~s7*#^rI%6*Wn&1zQoMu|Wn(Zq^<kSAqtl1&mHxG^qpHnG+B(2-N4mhP)BWK"
        b"keQcCgi|(MU`vX1~=qAn6$yT5DP^&DpP1J}!kOu{$wK`}J1t_=Rld1!mS*ZFbjB@A^0)Yrc%h08Gkz|05!zOaZIW"
        b"k)2SS+~Yg#w#xk<QgdOHfJX;5}*+sAMOcO)h&VE|APNHv81;(V~~ik#uk%qY5EKmo1$cNQtRlZuz4I3lrQiar|&w"
        b"*Sh9~A7hf*a<(#lidnOQNu^gXRm&Aj`&G;=^V$YRd)UnScR0F<lwP$nnb2i1|F6$((!bv$7i<!~D2ufYDk1@-t%^"
        b"Vi5^??iQ0Ug^k5hBwpyl?-oiJ^oX=lbrs*|m)^|uD>KR-=s>i"
    ),
}


@pytest.mark.parametrize("how", OPEN_PDFS)
def test_a_pdf_that_only_may_not_be_changed_is_read(tmp_path, how):
    """It was called a scan, or "looks password-protected or damaged (DependencyError: ...)"."""
    statement = tmp_path / "statement.pdf"
    statement.write_bytes(zlib.decompress(base64.b85decode(OPEN_PDFS[how])))
    assert documents.check(statement)[0] == ""
    assert documents.extract_text(statement) == "[page 1 of 1]\nThe invoice is due on Friday"


def test_aes_gives_what_the_standard_says():
    """The examples in FIPS 197, and two blocks on end, where the second depends on the first."""
    text, none = bytes.fromhex("00112233445566778899aabbccddeeff"), bytes(16)
    for key, sealed in (
        (bytes(range(16)), "69c4e0d86a7b0430d8cdb78070b4c55a"),
        (bytes(range(32)), "8ea2b7ca516745bfeafc49904b496089"),
    ):
        assert aes.aes_cbc_encrypt(key, none, text).hex() == sealed
        assert aes.aes_ecb_decrypt(key, bytes.fromhex(sealed)) == text
        assert aes.aes_cbc_decrypt(key, text, aes.aes_cbc_encrypt(key, text, text * 2)) == text * 2


def test_a_pdf_that_cannot_be_opened_is_refused_in_plain_words(tmp_path):
    whole = zlib.decompress(base64.b85decode(OPEN_PDFS["AES-128"]))
    for name, data, said in (
        ("half a download", whole[:300], "This file is damaged and can't be opened."),
        ("no PDF at all", b"<!doctype html><p>Not found", "This file is damaged"),
        ("empty", b"", "This file is damaged"),
        # Without a password it gives the wrong key now, as one does that needs a password.
        ("locked", whole.replace(b"/P 4294967292", b"/P 4294967288"), "protected with a password"),
    ):
        pdf = tmp_path / f"{name}.pdf"
        pdf.write_bytes(data)
        problem = documents.check(pdf)[0]
        assert said in problem and "Error" not in problem, name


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
