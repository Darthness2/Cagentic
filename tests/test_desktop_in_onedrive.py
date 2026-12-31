"""On most Windows 11 computers the Desktop isn't in the home folder but in OneDrive, and there in
the person's language. "Put it on my desktop" made a second folder called Desktop, in which nobody
looks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from cagentic import known_folders, permissions
from cagentic.engine import fetch_system_prompt_parts, process_user_input
from cagentic.state import AppState
from cagentic.tools import ToolContext, t_list_dir, t_read_file, t_set_workspace, t_write_file


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    home = (tmp_path / "Ada").resolve()
    desktop = home / "OneDrive" / "Masaüstü"
    desktop.mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE" if sys.platform == "win32" else "HOME", str(home))
    registered = {"Desktop": str(desktop), "Downloads": str(home / "Downloads")}
    monkeypatch.setattr(known_folders, "_registered", lambda: registered)
    return home


def at(folder: Path) -> ToolContext:
    return ToolContext(root=folder, state=AppState(workspace=folder, home=folder), read_cache={})


def test_a_file_for_the_desktop_gets_there(home) -> None:
    said = t_write_file({"path": "Desktop/list.txt", "content": "milk\n"}, at(home))
    assert said.startswith("OK"), said
    assert (home / "OneDrive" / "Masaüstü" / "list.txt").read_text() == "milk\n"
    assert not (home / "Desktop").exists()
    assert "list.txt" in t_list_dir({"path": "~/Desktop"}, at(home))
    # Downloads is where everybody expects it, and only these folders are meant.
    t_write_file({"path": "Downloads/a.txt", "content": "x"}, at(home))
    t_write_file({"path": "Desktops/b.txt", "content": "x"}, at(home))
    assert (home / "Downloads" / "a.txt").is_file() and (home / "Desktops" / "b.txt").is_file()


def test_a_file_named_in_a_message_is_found_there(home) -> None:
    (home / "OneDrive" / "Masaüstü" / "list.txt").write_text("milk")
    for named in ("@Desktop/list.txt", "@~/Desktop/list.txt"):
        said = process_user_input(f"What is in {named}?", home, home)["content"]
        assert "milk" in said, named


def test_what_is_left_at_the_old_place_can_still_be_used(home) -> None:
    old = home / "Desktop"
    old.mkdir()
    (old / "old.txt").write_text("from before")
    assert "from before" in t_read_file({"path": "Desktop/old.txt"}, at(home))
    # Somebody who works in there means that one.
    assert t_write_file({"path": "new.txt", "content": "x"}, at(old)).startswith("OK")
    assert (old / "new.txt").is_file()


def test_what_is_forbidden_on_the_desktop_stays_forbidden(home) -> None:
    """The person writes the rule for ~/Desktop, and the file is in OneDrive: whatever the two are
    called, it is the same folder."""
    real = home / "OneDrive" / "Masaüstü"
    names = ["~/Desktop", "Desktop", f"{home}/Desktop", str(real), "OneDrive/Masaüstü"]
    for forbidden in names:
        for asked in names:
            covered = permissions._deny_rule_covers(
                f"read_file({forbidden}/*)", "read_file", {"path": f"{asked}/a.txt"}, home
            )
            assert covered, (forbidden, asked)
    elsewhere = {"path": "OneDrive/a.txt"}
    assert not permissions._deny_rule_covers("read_file(~/Desktop/*)", "read_file", elsewhere, home)
    # What is allowed is allowed for the folder the file really is in.
    args = {"path": "Desktop/a.txt", "content": ""}
    assert permissions._allow_rule_covers(f"write_file({real}/*)", "write_file", args, home)
    assert not permissions._allow_rule_covers("write_file(~/Desktop/*)", "write_file", args, home)


def test_the_model_hears_where_the_folders_are(home, monkeypatch) -> None:
    def told() -> str:
        return fetch_system_prompt_parts(AppState(workspace=home, home=home), groups={"files"})

    desktop = home / "OneDrive" / "Masaüstü"
    assert f"- Their folders:  Desktop is {desktop}\n" in told()
    monkeypatch.setattr(known_folders, "_registered", lambda: {"Desktop": str(home / "Desktop")})
    assert "Their folders" not in told()


def test_another_folder_is_left_for_the_desktop(home, tmp_path) -> None:
    work = tmp_path.resolve() / "work"
    work.mkdir()
    context = at(work)
    # Its own folder of that name is that.
    assert t_write_file({"path": "Desktop/x.txt", "content": "x"}, context).startswith("OK")
    assert (work / "Desktop" / "x.txt").is_file()
    said = t_set_workspace({"path": "~/Desktop"}, context)
    assert said.endswith("Masaüstü"), said
