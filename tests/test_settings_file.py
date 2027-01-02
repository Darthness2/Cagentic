"""config.json survives what happens to it: a hand edit, a power cut, a second Cagentic.

`load` used to answer any trouble with the shipped defaults and say nothing, and `save` wrote
everything in memory over the file. Together that turned one missing comma, or a file saved from
Notepad, into a wiped name, instructions and API keys at the next saved setting, and made an open
terminal and the app undo each other's changes.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cagentic import config


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(config, "_problem", "")
    config.config_dir().mkdir(parents=True)
    return tmp_path


def on_disk() -> dict:
    return json.loads(config.config_path().read_text(encoding="utf-8"))


def write(text: str, encoding: str = "utf-8") -> None:
    config.config_path().write_bytes(text.encode(encoding))


GOOD = {
    "user_name": "Mete",
    "system_prompt": "Be brief.",
    "providers": {"openai": {"api_key": "k"}},
}


# -- a file that can't be read ------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_a_file_saved_from_notepad_or_powershell_is_read(encoding):
    write(json.dumps(GOOD), encoding)

    assert config.load()["user_name"] == "Mete"
    assert config.file_problem() == ""


def test_a_mistake_in_the_file_falls_back_to_the_last_saved_settings():
    write(json.dumps(GOOD))
    cfg = config.load()
    config.set_value(cfg, "effort", "high")
    config.save(cfg)
    edited = (
        config.config_path()
        .read_text(encoding="utf-8")
        .replace('"effort": "high"', '"effort" "high"')
    )
    write(edited)

    cfg = config.load()

    assert (cfg["user_name"], cfg["effort"]) == ("Mete", "high")
    assert "has a mistake near line" in config.file_problem()
    assert "last settings it saved" in config.file_problem()
    assert config.config_path().read_text(encoding="utf-8") == edited, "reading must not repair"


def test_the_first_save_after_a_mistake_keeps_the_edited_file():
    # The edit may be twenty lines of MCP servers with one comma missing.
    edited = '{"user_name": "Mete",\n "mcp": {"servers": {"notion": {"command": ["npx"]}}\n'
    write(edited)

    cfg = config.load()
    cfg["temperature"] = 0.9
    config.save(cfg)

    assert on_disk()["temperature"] == 0.9
    kept = list(config.config_dir().glob("config.damaged-*.json"))
    assert [p.read_text(encoding="utf-8") for p in kept] == [edited]
    assert str(kept[0]) in config.file_problem()
    assert "started with the standard settings" in config.file_problem()


def test_starting_again_with_the_same_mistake_keeps_one_copy():
    write("{ nope")
    for _ in range(3):
        config.load()
    assert len(list(config.config_dir().glob("config.damaged-*.json"))) == 1


@pytest.mark.parametrize("raw", [b"", b"\n", b"\0" * 400])
def test_an_empty_file_is_not_worth_a_copy(raw):
    config.save(config.load())
    config.config_path().write_bytes(raw)

    config.load()

    assert "is empty" in config.file_problem()
    assert not list(config.config_dir().glob("config.damaged-*"))


def test_a_removed_key_is_gone_from_the_spare_copy_too():
    cfg = config.load()
    config.set_value(cfg, "providers.openai.api_key", "sk-to-be-removed")
    config.save(cfg)
    config.set_value(cfg, "providers.openai.api_key", None)
    config.save(cfg)

    for path in config.config_dir().iterdir():
        assert b"sk-to-be-removed" not in path.read_bytes(), path.name


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_every_copy_stays_private():
    write("{ nope")
    os.chmod(config.config_path(), 0o644)  # an editor's idea of a new file
    config.save(config.load())

    names = set()
    for path in config.config_dir().glob("config*.json"):
        assert path.stat().st_mode & 0o077 == 0, path.name
        names.add(path.name.partition("-")[0])
    assert names == {"config.json", "config.backup.json", "config.damaged"}


def test_text_where_a_group_belongs_is_skipped_not_fatal_and_not_lost():
    write(json.dumps({**GOOD, "github": "ghp_abc", "proactive": None, "mcp": {"servers": "x"}}))

    cfg = config.load()

    assert cfg["github"] == {"token": None}
    assert cfg["proactive"]["enabled"] is True
    assert cfg["mcp"] == {"servers": {}}
    assert '"github", "mcp.servers"' in config.file_problem()
    cfg["effort"] = "low"
    config.save(cfg)
    assert on_disk()["github"] == "ghp_abc", "it may be the token, in the wrong place"


def test_a_file_that_cannot_be_opened_is_never_overwritten(monkeypatch):
    write(json.dumps(GOOD))
    real = Path.read_bytes

    def denied(self):
        if self == config.config_path():
            raise PermissionError(13, "Permission denied")
        return real(self)

    monkeypatch.setattr(config.time, "sleep", lambda _s: None)
    monkeypatch.setattr(Path, "read_bytes", denied)
    cfg = config.load()
    assert "can't be opened (Permission denied)" in config.file_problem()
    with pytest.raises(PermissionError):
        config.save(cfg)
    monkeypatch.setattr(Path, "read_bytes", real)
    assert on_disk() == GOOD


# -- two Cagentics, one file --------------------------------------------------------------------


def test_the_terminal_and_the_app_keep_each_others_changes():
    app, terminal = config.load(), config.load()

    terminal["user_name"] = "Mete"
    config.set_value(terminal, "proactive.enabled", False)
    config.save(terminal)
    app["response_style"] = "concise"
    config.set_value(app, "proactive.interval", 300)
    config.save(app)

    stored = on_disk()
    assert stored["user_name"] == "Mete"
    assert stored["response_style"] == "concise"
    assert stored["proactive"] == {
        "enabled": False,
        "interval": 300,
        "desktop_notifications": True,
    }


def test_a_hand_edit_made_while_the_app_runs_is_kept():
    app = config.load()
    config.save(app)
    server = {"notion": {"command": ["npx", "-y", "x"], "enabled": True}}
    write(json.dumps({**on_disk(), "mcp": {"servers": server}, "from_a_newer_version": [1]}))

    app["temperature"] = 0.7
    config.save(app)

    assert on_disk()["mcp"]["servers"] == server
    assert on_disk()["from_a_newer_version"] == [1]


def test_removing_a_setting_removes_it_from_the_file():
    cfg = config.load()
    config.set_value(cfg, "ollama.top_k", 40)
    config.save(cfg)
    del cfg["ollama"]["top_k"]
    config.save(cfg)
    assert "top_k" not in on_disk()["ollama"]


def test_a_changed_copy_saves_its_change_and_the_original_does_not_undo_it():
    # `cagentic --login` works on a copy, and /login in a session does too.
    cfg = config.load()
    working = copy.deepcopy(cfg)
    config.set_value(working, "github.token", "ghp_new")
    config.save(working)
    cfg["effort"] = "low"
    config.save(cfg)
    assert config.load()["github"]["token"] == "ghp_new"  # the file itself has it sealed


def test_a_change_made_while_saving_is_still_written_next_time(monkeypatch):
    cfg = config.load()
    real = config._write

    def slow(path, data):
        cfg["user_name"] = "Mete"  # another thread, between the copy and the write
        real(path, data)

    monkeypatch.setattr(config, "_write", slow)
    config.save(cfg)
    monkeypatch.setattr(config, "_write", real)
    config.save(cfg)
    assert on_disk()["user_name"] == "Mete"


def test_a_reset_in_the_terminal_is_not_undone_by_the_app():
    write(json.dumps(GOOD))
    app = config.load()
    config.config_path().unlink()
    app["temperature"] = 0.9
    config.save(app)
    assert on_disk()["temperature"] == 0.9
    assert on_disk()["user_name"] is None
    assert on_disk()["providers"]["openai"]["api_key"] is None


def test_a_setting_for_this_run_is_not_saved_with_the_next_one():
    # `cagentic -m tiny` "for this session" became the default as soon as /effort was used.
    write(json.dumps({"model": "qwen3:14b"}))
    cfg = config.load()
    config.set_for_this_run(cfg, "model", "tiny")
    cfg["effort"] = "low"
    config.save(cfg)
    assert (cfg["model"], on_disk()["model"]) == ("tiny", "qwen3:14b")
    cfg["model"] = "llama3.2"  # picked, not passed: this one is meant
    config.save(cfg)
    assert on_disk()["model"] == "llama3.2"


def test_a_projects_model_does_not_become_everyones(tmp_path):
    from cagentic.project_scope import apply_project_settings
    from cagentic.state import AppState

    write(json.dumps({"model": "qwen3:14b"}))
    folder = tmp_path / "repo" / ".cagentic"
    folder.mkdir(parents=True)
    (folder / "settings.local.json").write_text(
        json.dumps({"model": "tiny", "mcp": {"servers": {"here.only": {"command": ["x"]}}}})
    )
    cfg = config.load()
    apply_project_settings(AppState(workspace=tmp_path / "repo", home=tmp_path), cfg)
    assert cfg["model"] == "tiny" and "here.only" in cfg["mcp"]["servers"]

    cfg["effort"] = "low"
    config.save(cfg)

    assert on_disk()["model"] == "qwen3:14b"
    assert on_disk()["mcp"]["servers"] == {}


def test_a_secret_this_account_cannot_open_stays_in_the_file(monkeypatch):
    # After an update nothing changes, but a reset Windows password can leave DPAPI unable to
    # open a key. It reads as empty; saving any other setting used to write that emptiness back.
    from cagentic import secret_store

    sealed = "dpapi:b3BhcXVl"
    write(json.dumps({"providers": {"openai": {"api_key": sealed}}}))
    monkeypatch.setattr(secret_store, "_open", lambda data: (_ for _ in ()).throw(OSError("no")))
    cfg = config.load()
    assert cfg["providers"]["openai"]["api_key"] == ""
    cfg["effort"] = "low"
    config.save(cfg)
    assert on_disk()["providers"]["openai"]["api_key"] == sealed


@pytest.mark.parametrize(("each", "disk"), [(20, 0), (5, 0.12)], ids=["fast disk", "slow disk"])
def test_processes_saving_at_the_same_moment_lose_nothing(tmp_path, each, disk):
    # Four processes, several settings each, all at once: a real lock, not a lucky schedule. On a
    # slow disk one had waited for its turn in vain and saved over what another had just written.
    script = (
        "import os, sys, time\n"
        "from cagentic import config\n"
        "me = sys.argv[1]\n"
        "sync = os.fsync\n"
        f"os.fsync = lambda fd: (time.sleep({disk}), sync(fd))\n"
        "cfg = config.load()\n"
        f"for n in range({each}):\n"
        "    config.set_value(cfg, 'race.' + me + str(n), n)\n"
        "    config.save(cfg)\n"
    )
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path)}
    root = str(Path(config.__file__).resolve().parent.parent)
    running = [
        subprocess.Popen([sys.executable, "-c", script, me], env=env, cwd=root) for me in "abcd"
    ]
    assert [p.wait(timeout=60) for p in running] == [0, 0, 0, 0]
    assert len(on_disk()["race"]) == 4 * each
