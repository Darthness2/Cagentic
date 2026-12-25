"""The app opens whatever has happened to its database, and says what happened.

state.sqlite3 holds everything Cagentic knows. One bad page in it, a power cut that left it full of
zeros, or a full disk, and the app ended every start with "file is not a database" or "disk I/O
error", next to seven daily backups that nothing ever read.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import sqlite3
import sys
import time

import pytest

from cagentic import (
    __version__,
    cli,
    config,
    diagnostics,
    gateway,
    memory,
    paired_devices,
    personal_os,
    projects,
    reminders,
    sessions,
    storage,
    tasks,
)
from cagentic.agent import Agent


class _NullClient:
    def list_models(self):
        return []


@pytest.fixture(autouse=True)
def _own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(storage, "_problem", "")


def _chat(*texts: str, title: str = "a chat") -> dict:
    chat = sessions.make("model", title=title)
    chat["messages"] = [{"role": "user", "content": text} for text in texts]
    sessions.save(chat)
    return chat


def _damage(how: str) -> None:
    path = storage.database_path()
    data = bytearray(path.read_bytes())
    if how == "header":
        data[:100] = b"\x13" * 100
    elif how == "zeros":
        data[:] = bytes(len(data))
    elif how == "half":
        del data[len(data) // 2 + 100 :]
    elif how == "a page":
        data[4096:8192] = b"\x77" * 4096
    elif how == "empty":
        data.clear()
    path.write_bytes(data)
    if how == "missing":
        path.unlink()


def _titles() -> set[str]:
    return {chat["title"] for chat in sessions.list_all()}


@pytest.mark.parametrize("how", ["header", "zeros", "half", "a page", "empty", "missing"])
def test_a_damaged_database_is_put_right_from_the_backup(tmp_path, how):
    memory.remember("Sam is allergic to peanuts", "about")
    personal_os.create_goal("run a 10k")
    chat = _chat("the first question")
    assert storage.backup_now() is not None
    # Said after the backup was made. A chat has a file of its own, so it is not lost with it.
    chat["messages"].append({"role": "user", "content": "the second question"})
    sessions.save(chat)
    _chat("another one", title="after the backup")

    _damage(how)

    assert [m.text for m in memory.list_memories(everything=True)] == ["Sam is allergic to peanuts"]
    assert [goal["title"] for goal in personal_os.list_goals()] == ["run a 10k"]
    assert _titles() == {"a chat", "after the backup"}
    stored = sessions.load(chat["id"])
    assert stored is not None
    assert [m["content"] for m in stored["messages"]] == [
        "the first question",
        "the second question",
    ]
    # And it is a normal database again.
    memory.remember("Sam lives in Ghent", "about")
    assert storage._sound(storage.database_path())

    said = storage.problem()
    assert "went back to the copy from" in said
    aside = list(storage.database_path().parent.glob("state.damaged-*"))
    if how in ("empty", "missing"):
        assert aside == [] and "was gone" in said  # there is nothing in it to keep
    else:
        assert len(aside) == 1 and str(aside[0]) in said


def test_without_a_backup_the_chats_come_back_and_it_says_so(tmp_path):
    _chat("hello")
    projects.create("Garden")
    reminders.add("water the plants")
    task = tasks.TaskGraph().create("buy seeds")
    _damage("header")

    assert _titles() == {"a chat"}
    assert [p["name"] for p in projects.list_all()] == ["Garden"]
    assert [r.text for r in reminders._load_all()] == ["water the plants"]
    assert [t.id for t in tasks.TaskGraph().list()] == [task.id]
    assert "there was no copy to go back to" in storage.problem()


def test_what_can_still_be_read_is_newer_than_the_backup(tmp_path):
    """One bad page doesn't take a whole day with it: the other pages are read all the same."""
    storage.put("notes", "n0", {"text": "old"}, 1)
    storage.backup_now()
    for i in range(60):
        storage.put("notes", f"n{i}", {"text": f"new {i} " + "x" * 900}, 100 + i)
    path = storage.database_path()
    data = bytearray(path.read_bytes())
    data[-3 * 4096 : -2 * 4096] = b"\x55" * 4096
    path.write_bytes(data)
    assert not storage._sound(path)

    storage._rebuild()

    texts = [note["text"] for note in storage.list_values("notes")]
    assert len(texts) >= 50
    assert all(text.startswith("new") for text in texts)


def test_what_was_deleted_since_the_backup_stays_deleted(tmp_path):
    _chat("keep me", title="kept")
    gone = _chat("forget me", title="deleted")
    cut = _chat("cut in half", title="its file is damaged")
    token, _device = paired_devices.pair("a phone that was removed")
    storage.backup_now()
    sessions.delete(gone["id"])
    paired_devices.remove_all()
    sessions._path(cut["id"]).write_text('{"id": "', encoding="utf-8")
    _damage("zeros")

    assert _titles() == {"kept", "its file is damaged"}
    paired_devices.forget_cache()
    assert not paired_devices.token_is_paired(token)


def test_a_database_in_use_is_not_taken_for_a_damaged_one(tmp_path, monkeypatch):
    storage.put("notes", "n", {"text": "still here"})
    storage.backup_now()
    storage.put("notes", "n", {"text": "newer"})
    connect = sqlite3.connect
    with contextlib.closing(connect(storage.database_path(), isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(sqlite3, "connect", lambda path, timeout=0: connect(path, timeout=0))
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            storage._rebuild()
        other.execute("ROLLBACK")
    assert storage.get("notes", "n") == {"text": "newer"}
    assert storage.problem() == ""


def test_a_damaged_database_never_replaces_a_good_backup(tmp_path):
    storage.put("notes", "n", {"text": "good"})
    day = 86400
    start = time.time() - 20 * day
    good = [storage.backup_now(start + i * day) for i in range(3)]
    _damage("a page")
    made = storage.backup_now(start + 4 * day)  # it is put right first
    assert made is not None
    assert all(storage._sound(b) for b in storage.list_backups())
    assert storage.list_backups()[:3] == good


def test_a_backup_that_could_not_be_finished_is_not_one(tmp_path, monkeypatch):
    storage.put("notes", "n", {"text": "good"})
    monkeypatch.setattr(storage, "_sound", lambda path: path.suffix != ".part")
    assert storage.maybe_backup() is None
    assert storage.list_backups() == []
    assert list(storage.backups_dir().iterdir()) == []


@pytest.mark.skipif(
    sys.platform == "win32", reason="a limit on file sizes stands in for a full disk"
)
@pytest.mark.parametrize("older_version", [False, True])
def test_everything_can_be_read_on_a_full_disk(tmp_path, older_version):
    import resource

    chat = _chat("hello")
    if older_version:  # it kept a write-ahead log, which needs room even for reading
        with contextlib.closing(sqlite3.connect(storage.database_path())) as db:
            db.execute("PRAGMA journal_mode=WAL")
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, limits[1]))
    try:
        titles, stored, said = _titles(), sessions.load(chat["id"]), storage.problem()
        with pytest.raises((sqlite3.Error, OSError)):
            sessions.save(
                {**chat, "messages": [*chat["messages"], {"role": "user", "content": "x"}]}
            )
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert titles == {"a chat"}
    assert stored is not None and stored["messages"] == chat["messages"]
    assert "nothing new is saved" in said or "can't save anything new" in said
    assert storage.problem() == ""


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can always write")
@pytest.mark.parametrize("older_version", [False, True])
def test_everything_can_be_read_where_nothing_can_be_written(tmp_path, older_version):
    chat = _chat("hello")
    path = storage.database_path()
    if older_version:  # SQLite wants to lock a database with a write-ahead log even for reading
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
    os.chmod(path, 0o400)
    os.chmod(path.parent, 0o500)
    try:
        assert _titles() == {"a chat"}
        assert sessions.load(chat["id"])["messages"] == chat["messages"]
        with pytest.raises((sqlite3.Error, OSError)):
            storage.put("notes", "n", {"text": "new"})
        if sys.platform != "win32":  # a folder on Windows has no such switch
            assert "nothing new is saved" in storage.problem()
    finally:
        os.chmod(path.parent, 0o700)
        os.chmod(path, 0o600)
    storage.put("notes", "n", {"text": "new"})
    assert storage.get("notes", "n") == {"text": "new"}


def test_no_connection_stays_open(tmp_path):
    """Each one did until the garbage collector came by. The app had a hundred of them, a Mac
    allows it 256 files, and Windows neither replaces nor deletes a file that is open."""

    def still_open() -> int:
        return sum(isinstance(o, sqlite3.Connection) for o in gc.get_objects())

    gc.collect()
    gc.disable()
    try:
        before = still_open()
        for i in range(5):
            storage.put("notes", f"n{i}", {"text": "hi"})
            storage.list_values("notes")
        storage.backup_now()
        assert still_open() == before
    finally:
        gc.enable()


def test_the_database_is_one_file_with_everything_in_it(tmp_path):
    path = storage.database_path()
    storage.put("notes", "a", {"n": 1})
    with contextlib.closing(sqlite3.connect(path)) as older:  # a version that kept a log beside it
        older.execute("PRAGMA journal_mode=WAL")
        older.execute("INSERT INTO objects VALUES('notes', 'b', '{\"n\": 2}', 0)")
        older.commit()
        assert len(storage.list_values("notes")) == 2  # both can be open at the same time
    assert len(storage.list_values("notes")) == 2
    assert [p.name for p in path.parent.glob("state*")] == ["state.sqlite3"]
    assert b'"n": 2' in path.read_bytes()


def test_a_deleted_record_is_not_left_in_the_file(tmp_path):
    chat = _chat("a very private matter " * 400)
    assert b"a very private matter" in storage.database_path().read_bytes()
    sessions.delete(chat["id"])
    assert b"a very private matter" not in storage.database_path().read_bytes()


def test_half_an_emoji_can_be_stored_and_imported(tmp_path):
    storage.put("notes", "n", {"text": "cut \ud83d"})
    assert storage.get("notes", "n") == {"text": "cut \ud83d"}
    folder = sessions.sessions_dir()
    chat = sessions.make("model", title="cut \ud83d")
    (folder / f"{chat['id']}.json").write_text(json.dumps(chat), encoding="utf-8")
    assert _titles() == {"cut \ud83d"}


def test_the_page_says_it_and_erasing_takes_the_damaged_file_along(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "_warm_model_cache", lambda _cfg: None)
    _chat("hello")
    _damage("header")
    agent = Agent(_NullClient(), "test-model", tmp_path, stream=True)
    gw = gateway.Gateway(agent, config.load(), port=18987)
    settings = gw.bootstrap()["settings"]
    assert "saved data was damaged" in settings["data_problem"]
    root = config.config_dir()
    assert list(root.glob("state.damaged-*"))
    assert gw.erase_all_data()["left_behind"] == []
    assert not list(root.glob("state.damaged-*"))
    assert gw.get_settings()["data_problem"] == ""


def _checks() -> dict[str, dict]:
    return {check["name"]: check for check in diagnostics.run({})["checks"]}


def test_whoever_asks_what_is_wrong_hears_about_the_database(tmp_path, monkeypatch, capsys):
    # "--doctor" had a tick beside "sqlite" while it was being put together again, the terminal
    # said nothing, and no diagnosis named the version.
    monkeypatch.setattr(gateway, "_warm_model_cache", lambda _cfg: None)
    _chat("hello")
    assert _checks()["sqlite"]["ok"]
    _damage("header")
    checks = _checks()
    assert not checks["sqlite"]["ok"] and "was damaged" in checks["sqlite"]["detail"]
    assert __version__ in checks["version"]["detail"]

    agent = Agent(_NullClient(), "test-model", tmp_path, stream=True)
    cli._settle_in(agent)
    assert "was damaged" in " ".join(capsys.readouterr().out.split())
    said = gateway.Gateway(agent, config.load(), port=18987).handle_cmd("diag")["text"]
    assert __version__ in said and "was damaged" in said


def test_a_database_that_another_program_holds_is_said_in_words(tmp_path, monkeypatch, capsys):
    # "database is locked" was all there was, and "--doctor" itself died of it.
    monkeypatch.setattr(storage, "_WAIT", 0.05)
    _chat("hello")
    with contextlib.closing(sqlite3.connect(storage.database_path())) as other:
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(storage.InUse, match="Another program is using"):
            sessions.list_all()
        checks = _checks()
        assert not checks["sqlite"]["ok"]
        assert "Another program is using" in checks["sqlite"]["detail"]
        assert "git" in checks  # the rest of it comes all the same
        capsys.readouterr()
        assert cli.main(["--sessions"]) == 1
        said = capsys.readouterr().err
        assert "Another program is using" in said and "unexpected" not in said
    assert _titles() == {"a chat"}
