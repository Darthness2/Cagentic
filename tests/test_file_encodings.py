"""A person's file stays what it is: its encoding, its byte order mark, its line endings.

Every file used to be read as UTF-8 (or, by read_file on Windows, in the code page of the
computer) with the bad bytes replaced, and written back as UTF-8. Changing one word in a
Windows-1252 file turned every accented letter in it into a question mark for good, and a
UTF-16 file, which is what `>` writes in Windows PowerShell, read as noise.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cagentic import text_files, tools
from cagentic.cli import _revert_edits
from cagentic.coding_tools import t_multi_edit
from cagentic.engine import process_user_input
from cagentic.state import AppState
from cagentic.tools import (
    ToolContext,
    t_edit_file,
    t_grep,
    t_read_file,
    t_replace_lines,
    t_write_file,
)

BEFORE = "café one\r\ntwo\r\nthree\r\n"
AFTER = "café one\r\n2\r\nthree\r\n"
ENCODINGS = {
    "utf-8": lambda text: text.encode("utf-8"),
    "utf-8 with a mark": lambda text: text.encode("utf-8-sig"),
    "utf-16, as PowerShell writes it": lambda text: b"\xff\xfe" + text.encode("utf-16-le"),
    "utf-16 big endian": lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
    "windows-1252": lambda text: text.encode("cp1252"),
}
EDITS = {
    t_edit_file: {"old_string": "two", "new_string": "2"},
    t_replace_lines: {"start_line": 2, "end_line": 2, "new_content": "2"},
    t_multi_edit: {"edits": [{"old_string": "two", "new_string": "2"}]},
    t_write_file: {"content": AFTER.replace("\r\n", "\n")},
}


@pytest.fixture()
def ctx(tmp_path: Path, monkeypatch) -> ToolContext:
    # What a Western European Windows says. The files must not depend on it, only the guess does.
    monkeypatch.setattr(text_files, "_code_page", lambda: "cp1252")
    root = tmp_path.resolve()
    return ToolContext(root=root, state=AppState(workspace=root, home=root), read_cache={})


@pytest.mark.parametrize("tool", EDITS, ids=lambda tool: tool.__name__)
@pytest.mark.parametrize("encoding", ENCODINGS)
def test_reading_and_editing_keep_the_encoding(ctx, encoding, tool):
    path = ctx.root / "notes.txt"
    path.write_bytes(ENCODINGS[encoding](BEFORE))
    assert "    1  café one\n    2  two\n" in t_read_file({"path": "notes.txt"}, ctx)

    out = tool({"path": "notes.txt", **EDITS[tool]}, ctx)

    assert out.startswith("OK"), out
    assert path.read_bytes() == ENCODINGS[encoding](AFTER)
    assert _revert_edits(ctx.state.edit_history) == (1, [])
    assert path.read_bytes() == ENCODINGS[encoding](BEFORE)


def test_undo_knows_the_encoding_after_the_last_accent_is_gone(ctx):
    path = ctx.root / "notes.txt"
    path.write_bytes("café\n".encode("cp1252"))
    t_read_file({"path": "notes.txt"}, ctx)
    t_edit_file({"path": "notes.txt", "old_string": "café", "new_string": "bar"}, ctx)
    _revert_edits(ctx.state.edit_history)
    assert path.read_bytes() == "café\n".encode("cp1252")


def test_windows_own_programs_read_the_letters_of_a_new_file(ctx):
    """PowerShell and Excel take UTF-8 without a mark for the computer's old code page."""
    script, table = 'Write-Host "Done – café"\n', "Name,Stadt\nMüller,Köln\n"
    for name, text in (("tidy.ps1", script), ("people.csv", table)):
        said = t_write_file({"path": name, "content": text}, ctx)
        path = ctx.root / name
        assert path.read_bytes() == text.encode("utf-8-sig"), name
        assert ("utf-8-sig" in said) == name.endswith(".csv")
        old = text.split()[-1]
        t_edit_file({"path": name, "old_string": old, "new_string": "Işık"}, ctx)
        assert path.read_bytes() == text.replace(old, "Işık").encode("utf-8-sig"), name
        assert "\ufeff" not in t_read_file({"path": name}, ctx)
    said = t_write_file({"path": "tidy.bat", "content": "echo café\n"}, ctx)
    assert "`chcp 65001 >nul`" in said
    assert (ctx.root / "tidy.bat").read_bytes() == "echo café\r\n".encode()
    said = t_write_file({"path": "tidy2.bat", "content": "chcp 65001 >nul\necho café\n"}, ctx)
    assert "NOTE" not in said


@pytest.mark.skipif(os.name != "nt" or not shutil.which("powershell"), reason="PowerShell 5.1")
def test_the_powershell_of_every_pc_runs_a_script_we_wrote(ctx):
    """A "–" ends in a quotation mark in the old code page: "unexpected token 'all'"."""
    script = 'Write-Host "Done – all moved to Şubat ✓"\nexit 7\n'
    t_write_file({"path": "tidy.ps1", "content": script}, ctx)
    run = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "tidy.ps1"]
    done = subprocess.run(run, cwd=ctx.root, capture_output=True, timeout=60)
    assert (done.returncode, done.stderr) == (7, b"") and b"all moved to" in done.stdout


def test_a_file_for_other_programs_gets_no_mark(ctx):
    (ctx.root / "project" / ".git").mkdir(parents=True)
    for name, text in (
        ("notes.md", "café\n"),
        ("plain.ps1", "Write-Host hello\n"),
        ("plain.csv", "a,b\n1,2\n"),
        ("for_unix.ps1", "#!/usr/bin/env pwsh\n'café'\n"),  # the kernel wants "#!" first
        ("project/people.csv", "Name\nMüller\n"),
    ):
        said = t_write_file({"path": name, "content": text}, ctx)
        assert (ctx.root / name).read_bytes() == text.encode(), name
        assert "NOTE" not in said


@pytest.mark.parametrize(
    ("signs", "said"),
    [
        ((",", "."), ""),
        ((";", ","), " In a .csv, Excel here wants ; between columns and 12,50 for numbers."),
        ((";", "."), " In a .csv, Excel here wants ; between columns."),  # Switzerland
    ],
)
def test_the_model_knows_how_excel_reads_a_table_here(monkeypatch, signs, said):
    """In a country with a comma in its numbers, a table with commas stood in one column."""
    monkeypatch.setattr(tools, "_WINDOWS", True)
    monkeypatch.setattr(tools, "_signs_of_the_country", lambda: signs)
    for compact in (True, False):
        told = {
            schema["function"]["name"]: schema["function"]["description"]
            for schema in tools._cached_tool_schemas.__wrapped__(frozenset({"files"}), compact)
        }
        assert told["write_file"].endswith(f"=SUM(B2:B9) in cells.{said}")
        assert "Excel here" not in told["edit_file"]


def test_a_script_gets_its_mark_with_its_first_letter_and_the_undo_takes_it_away(ctx):
    path = ctx.root / "tidy.ps1"
    path.write_bytes(b"'done'\r\n")
    t_read_file({"path": "tidy.ps1"}, ctx)
    t_edit_file({"path": "tidy.ps1", "old_string": "done", "new_string": "fertig ✓"}, ctx)
    assert path.read_bytes() == "'fertig ✓'\r\n".encode("utf-8-sig")
    _revert_edits(ctx.state.edit_history)
    assert path.read_bytes() == b"'done'\r\n"
    path.write_bytes("'é'\r\n".encode())  # somebody has it like this, whatever for
    t_read_file({"path": "tidy.ps1"}, ctx)
    t_edit_file({"path": "tidy.ps1", "old_string": "é", "new_string": "è"}, ctx)
    assert path.read_bytes() == "'è'\r\n".encode()


def test_a_letter_the_encoding_does_not_have_never_costs_the_file(ctx):
    path = ctx.root / "notes.txt"
    path.write_bytes("café\n".encode("cp1252"))
    t_read_file({"path": "notes.txt"}, ctx)
    out = t_edit_file({"path": "notes.txt", "old_string": "café", "new_string": "café ✓"}, ctx)
    assert "now UTF-8" in out
    assert path.read_text(encoding="utf-8") == "café ✓\n"


def test_utf8_with_one_damaged_byte_is_not_taken_for_a_code_page(ctx):
    path = ctx.root / "notes.txt"
    path.write_bytes("naïve café, two".encode() + b"\xe9\n")
    assert "naïve café" in t_read_file({"path": "notes.txt"}, ctx)
    t_edit_file({"path": "notes.txt", "old_string": "two", "new_string": "2"}, ctx)
    assert path.read_bytes() == "naïve café, 2".encode() + b"\xe9\n"


def test_a_file_that_holds_no_text_is_said_to_be_one(ctx):
    path = ctx.root / "tool.dat"
    path.write_bytes(bytes(range(256)))
    assert "not a text file" in t_read_file({"path": "tool.dat"}, ctx)
    out = t_write_file({"path": "tool.dat", "content": "x"}, ctx)
    assert out.startswith("ERROR"), out
    assert path.read_bytes() == bytes(range(256))


def test_line_numbers_are_the_ones_an_editor_shows(ctx):
    # splitlines() also breaks at a form feed, and then line 2 was a different line in read_file,
    # in replace_lines and in the person's editor.
    path = ctx.root / "old.c"
    path.write_text("a\fb\nc\nd\n", encoding="utf-8", newline="")
    assert "    2  c\n" in t_read_file({"path": "old.c"}, ctx)
    t_replace_lines({"path": "old.c", "start_line": 2, "end_line": 2, "new_content": "C"}, ctx)
    assert path.read_bytes() == b"a\fb\nC\nd\n"


def test_grep_reads_them_too(ctx, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    (ctx.root / "a.txt").write_bytes("x\r\ncafé\r\n".encode("utf-16"))
    (ctx.root / "b.txt").write_bytes("café\n".encode("cp1252"))
    assert t_grep({"pattern": "café"}, ctx).splitlines() == ["a.txt:2: café", "b.txt:1: café"]


def test_a_write_that_fails_leaves_the_file_as_it_was(ctx, monkeypatch):
    path = ctx.root / "notes.txt"
    path.write_bytes(b"one\n")
    t_read_file({"path": "notes.txt"}, ctx)
    really = text_files._put

    def full_disk(path, data, exists):
        """Room for what was there, not for more."""
        really(path, data[:2], exists)
        if data != b"one\n":
            raise OSError(28, "No space left on device")
        really(path, data, exists)

    monkeypatch.setattr(text_files, "_put", full_disk)
    out = t_edit_file({"path": "notes.txt", "old_string": "one", "new_string": "two"}, ctx)
    assert "No space left" in out
    assert path.read_bytes() == b"one\n"


def test_a_hidden_file_can_be_changed_on_windows(ctx, monkeypatch):
    """Windows says "permission denied" when a hidden file is opened for overwriting."""
    path = ctx.root / ".env"
    path.write_bytes(b"MODE=one\n")
    t_read_file({"path": ".env"}, ctx)
    really = open

    def windows(file, mode="r", *args, **kwargs):
        if "w" in mode and str(file).endswith(".env") and path.exists():
            raise PermissionError(13, "Permission denied", str(file))
        return really(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", windows)
    monkeypatch.setattr("io.open", windows)
    out = t_edit_file({"path": ".env", "old_string": "one", "new_string": "two"}, ctx)
    monkeypatch.undo()
    assert out.startswith("OK"), out
    assert path.read_bytes() == b"MODE=two\n"


def test_a_file_that_another_program_opens_for_a_moment_is_still_changed(ctx, monkeypatch):
    """OneDrive and virus scanners look at a file that was just saved, and Windows lets nobody
    write it meanwhile: the model's second edit of a file failed, and it told the person to close
    a program that nobody had opened."""
    monkeypatch.setattr(text_files, "_IN_USE", (0.01, 0.01, 0.01))
    path = ctx.root / "notes.txt"
    path.write_bytes(b"one\n")
    refusals = ["OneDrive", "OneDrive"]
    really = open

    def held(file, mode="r", *args, **kwargs):
        if "+" in mode and str(file).endswith("notes.txt") and refusals:
            refusals.pop()
            raise PermissionError(13, "Permission denied", str(file))
        return really(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", held)
    text_files.save(path, "two\n")
    assert path.read_bytes() == b"two\n" and not refusals
    refusals += ["Word"] * 9  # one that keeps it is still said
    with pytest.raises(PermissionError):
        text_files.save(path, "three\n")
    monkeypatch.undo()
    assert path.read_bytes() == b"two\n"


def test_a_file_is_changed_in_place(ctx, tmp_path):
    """A shorter text leaves nothing of the longer one, and a link stays a link."""
    path = ctx.root / "real.txt"
    path.write_bytes(b"a long line\n")
    path.chmod(0o640)
    try:
        (ctx.root / "link.txt").symlink_to(path)
    except OSError:
        pytest.skip("no links here")
    mode = path.stat().st_mode
    t_read_file({"path": "link.txt"}, ctx)
    out = t_edit_file({"path": "link.txt", "old_string": "a long line", "new_string": "x"}, ctx)
    assert out.startswith("OK"), out
    assert path.read_bytes() == b"x\n"
    assert (ctx.root / "link.txt").is_symlink() and path.stat().st_mode == mode


def test_an_attached_file_is_read_in_its_own_encoding_too(ctx):
    from cagentic.engine import process_user_input

    (ctx.root / "a.txt").write_bytes("Grüße\r\n".encode("cp1252"))
    (ctx.root / "b.txt").write_bytes(b"\xff\xfe" + "Grüße\r\n".encode("utf-16-le"))
    (ctx.root / "c.txt").write_bytes("Grüße\n".encode())
    (ctx.root / "d.dat").write_bytes(b"\x00\x01")
    message = process_user_input("compare @a.txt @b.txt @c.txt @d.dat", ctx.root, ctx.root)
    assert message["content"].count("    1  Grüße") == 3
    assert "There is no text in this file" in message["content"]


def _pdf(pages: int) -> bytes:
    """A PDF with "This is page N" and a few hundred words on every page."""
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(pages))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for n in range(pages):
        rows = [f"This is page {n + 1}"] + ["words " * 16] * 30
        text = "BT /F1 9 Tf 40 800 Td 11 TL " + " ".join(f"({row}) Tj T*" for row in rows) + " ET"
        page = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {5 + 2 * n} 0 R"
        objects += [
            f"{page} /Resources << /Font << /F1 3 0 R >> >> >>",
            f"<< /Length {len(text)} >>\nstream\n{text}\nendstream",
        ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    return (
        out
        + (
            f"xref\n0 {size}\n0000000000 65535 f \n{table}"
            f"trailer << /Size {size} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n"
        ).encode()
    )


def test_a_long_pdf_can_be_read_to_its_last_page(ctx):
    """It stopped around page 40, called that all there was, and said to "ask for a page"."""
    pytest.importorskip("pypdf")
    (ctx.root / "book.pdf").write_bytes(_pdf(90))
    seen, start = "", 1
    for _ in range(40):
        part = t_read_file({"path": "book.pdf", "start_line": start}, ctx)
        seen += part
        if "[There is more. Read on with start_line=" not in part:
            break
        start = int(part.rpartition("start_line=")[2].strip(".]"))
    assert all(f"This is page {n}\n" in seen for n in range(1, 91))


def test_a_long_document_says_how_to_read_on_from_where_it_stops(ctx):
    """The header said "1105 lines total" about the first 24 of 120 pages."""
    pytest.importorskip("pypdf")
    (ctx.root / "book.pdf").write_bytes(_pdf(90))
    (ctx.root / "notes.txt").write_text("one\ntwo\n", "utf-8")
    sent = process_user_input("@book.pdf @notes.txt", workspace=ctx.root, home=ctx.root)["content"]
    assert "(2 lines total)" in sent
    said = re.search(r"the first (\d+) lines, read_file shows more from start_line=(\d+)", sent)
    last, start = int(said[1]), int(said[2])
    page = int(re.findall(r"This is page (\d+)\n", sent)[-1])
    assert start == last + 1 and 1 < page < 90
    rest = t_read_file({"path": "book.pdf", "start_line": start}, ctx).split("\n")
    assert rest[1] == f"{start:>5}  [page {page + 1} of 90]"


def test_a_file_that_the_system_keeps_back_is_not_called_unknown_errors(ctx, tmp_path, monkeypatch):
    """A workbook open in Excel was "[Errno 13] Permission denied: 'C:\\\\Users\\\\..."."""
    import zipfile

    book = tmp_path / "costs.xlsx"
    book.write_bytes(b"PK")
    refused: list[OSError] = [PermissionError(13, "Permission denied", str(book))]

    def opened(*args, **kwargs):
        raise refused[0]

    monkeypatch.setattr(zipfile, "ZipFile", opened)
    said = t_read_file({"path": "costs.xlsx"}, ctx)
    assert said.startswith("ERROR: ") and "open in another program" in said
    assert "Errno" not in said and str(tmp_path) not in said
    # What Python makes of Windows' "The cloud file provider is not running".
    refused[0] = OSError(22, "Invalid argument", str(book))
    monkeypatch.setattr(text_files, "elsewhere", lambda info: True)
    said = t_read_file({"path": "costs.xlsx"}, ctx)
    assert "costs.xlsx is only online" in said and "internet" in said and "argument" not in said


def test_what_windows_calls_not_found_when_a_file_is_saved(ctx, monkeypatch):
    """A name that is too long, and a folder it guards against ransomware."""
    import cagentic.tools as tools

    def put(path, data, exists):
        raise FileNotFoundError(2, "No such file or directory", str(path))

    monkeypatch.setattr(tools, "_WINDOWS", True)
    monkeypatch.setattr(text_files, "_put", put)
    said = t_write_file({"path": "plan.md", "content": "x"}, ctx)
    assert "Controlled folder access" in said and "No such file" not in said
    said = t_write_file({"path": "a" * 200 + "/" + "b" * 200 + ".md", "content": "x"}, ctx)
    assert "too long for Windows" in said
