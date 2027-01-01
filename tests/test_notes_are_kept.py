"""Notes: a title in any language is a note of its own, and none is replaced by accident.

File names kept a-z only, so every title in Russian or Chinese was "untitled.md" and each new
note took the place of the last. The model's note_write replaced a note without a word as well.
"""

from __future__ import annotations

import os

import pytest

from cagentic import notes
from cagentic.permissions import auto_deny_resolver, can_use_tool
from cagentic.state import AppState
from cagentic.tools import ToolContext, dispatch


@pytest.fixture(autouse=True)
def _config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def _call(tool: str, **args) -> str:
    return dispatch(tool, args, ToolContext(root=notes.notes_dir()))


def test_titles_in_any_language_are_notes_of_their_own() -> None:
    titles = [
        "Şarkılar",
        "Ödev",
        "İstanbul gezisi",
        "Покупки",
        "Рецепты",
        "买东西",
        "食谱",
        "हिन्दी",
    ]
    for title in titles:
        assert _call("note_write", name=title, body=f"about {title}").startswith("OK: saved")
    assert len(notes.list_all()) == len(titles)
    for title in titles:
        assert notes.get(title).body.strip() == f"about {title}"
        assert notes.get(title.upper()).body.strip() == f"about {title}"
    assert notes.get("istanbul gezisi").name == "istanbul-gezisi"
    assert notes.get("odev") == notes.get("Ödev")  # typed without the dots


def test_a_note_is_not_replaced_unless_that_was_meant() -> None:
    _call("note_write", name="Shopping list", body="eggs\nbread")
    out = _call("note_write", name="shopping-list", body="milk")
    assert out.startswith("ERROR") and "append=true" in out and "overwrite=true" in out
    assert notes.get("shopping list").body == "eggs\nbread\n"
    assert _call("note_write", name="shopping list", body="milk", append=True).startswith(
        "OK: added to note"
    )
    assert "eggs" in notes.get("shopping list").body and "milk" in notes.get("shopping list").body
    assert _call("note_write", name="shopping list", body="tea", overwrite=True).startswith(
        "OK: replaced"
    )
    assert notes.get("shopping list").body == "tea\n"
    assert _call("note_delete", name="Shopping List") == "OK: deleted note 'shopping-list'"
    assert _call("note_delete", name="Shopping List").startswith("ERROR")


def test_a_note_somebody_put_there_can_be_opened_and_keeps_its_file() -> None:
    folder = notes.notes_dir()
    (folder / "Packing List.md").write_bytes("Zürich\r\nsocks\r\n".encode("cp1252"))
    assert notes.get("packing list").body == "Zürich\nsocks\n"
    notes.write("packing list", "hat", append=True)
    kept = (folder / "Packing List.md").read_bytes().decode("cp1252")
    assert "hat" in kept and "Zürich" in kept
    assert [n.name for n in notes.list_all()] == ["Packing List"]
    # Written when only a-z was kept of a name.
    (folder / "ark-lar.md").write_text("Sezen Aksu", encoding="utf-8")
    assert notes.get("Şarkılar").body == "Sezen Aksu"


@pytest.mark.parametrize("name", ["con", "AUX", "com1.txt", "a/../../b", "x" * 400, "ş" * 400, "?"])
def test_a_title_no_file_can_have_still_works(name) -> None:
    notes.write(name, "text")
    (file,) = notes.notes_dir().glob("*.md")
    assert file.stem.split(".")[0] not in ("con", "aux", "com1")
    assert len(os.fsencode(file.name)) <= 255
    assert notes.get(name).body == "text\n"


def test_search_finds_a_note_by_its_name_and_by_words_apart() -> None:
    notes.write("pasta-sauce", "Tomatoes\nBasil")
    notes.write("dinner", "Ideas:\nA sauce for the pasta\nSoup")
    notes.write("Şarkılar", "Gülümse")
    assert {n.name for n, _ in notes.search("pasta sauce")} == {"pasta-sauce", "dinner"}
    assert dict((n.name, lines) for n, lines in notes.search("pasta sauce"))["dinner"] == [
        "A sauce for the pasta"
    ]
    assert [n.name for n, _ in notes.search("sarkilar")] == ["şarkılar"]
    assert [n.name for n, _ in notes.search("GULUMSE")] == ["şarkılar"]
    assert notes.search("pasta soap") == [] and notes.search(" ") == []


def test_reading_notes_needs_no_approval(tmp_path) -> None:
    state = AppState(workspace=tmp_path, home=tmp_path, tool_groups={"notes"})
    assert can_use_tool("note_get", {"name": "x"}, state, auto_deny_resolver)[0]
    assert not can_use_tool("note_write", {"name": "x", "body": "y"}, state, auto_deny_resolver)[0]


def test_a_note_that_is_not_there_names_those_that_are() -> None:
    """A model makes the name up from what the person said, and "no such note" was the end of it."""
    assert "no notes at all" in _call("note_get", name="heating")
    _call("note_write", name="Boiler", body="Vaillant, filled to 1.5 bar")
    assert "Vaillant" in _call("note_get", name="boiler.md")
    for tool in ("note_get", "note_delete"):
        assert "The notes there are: boiler" in _call(tool, name="heating")


def test_a_note_named_like_its_file_is_that_note() -> None:
    """ "profile.md" was written to profile.md.md, and the profile was still empty."""
    assert notes.write("profile.md", "Plays soccer.").path.name == "profile.md"
    assert notes.get("profile") and notes.profile()
    (notes.notes_dir() / "profile.md").rename(notes.notes_dir() / "profile.md.md")
    assert notes.get("profile").body.strip() == "Plays soccer."
    assert notes.write("profile", "Plays chess.").path.name == "profile.md.md"
    assert len(notes.list_all()) == 1
