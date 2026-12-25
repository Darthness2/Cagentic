"""Settings says what is so, and does what it says (Dec 2026).

Three people used the app for an hour each and wrote down what annoyed them. Around Settings it
was sentences that weren't true (what is deleted, whether commands are confined), switches that
did nothing yet, a permission that stayed on for good without a sign of it, and words that need
the app's inside to be understood.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from cagentic import config, sessions, storage
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway

DAY = 24 * 3600


class _NullClient:
    def chat(self, _model, _messages, **_kwargs):
        return {"content": ""}

    def chat_stream(self, _model, _messages, **_kwargs):
        yield ""

    def list_models(self):
        return []


@pytest.fixture
def make_gateway(tmp_path, monkeypatch):
    """A gateway of its own settings folder, working in tmp_path/work."""
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    work = tmp_path / "work"
    work.mkdir()

    def make(cfg: dict | None = None) -> Gateway:
        agent = Agent(_NullClient(), "test-model", work, stream=True)
        return Gateway(agent, {} if cfg is None else cfg, port=18974)

    return make


# -- backups go by age ---------------------------------------------------------


def _backup_ages(now: float) -> list[int]:
    return [round((now - storage._made_at(copy)) / DAY) for copy in storage.list_backups()]


def test_somebody_who_opens_the_app_once_a_week_keeps_no_old_chats(tmp_path, monkeypatch):
    # Seven copies were kept, whatever their age: 42 days for one start a week, while the page
    # says that a deleted chat is out of the backups after 7 days.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    start = time.time()

    for week in range(7):
        now = start + week * 7 * DAY + week * 60
        assert storage.maybe_backup(now) is not None
        assert max(_backup_ages(now)) <= 7

    assert _backup_ages(now) == [0]


def test_old_backups_go_also_on_a_day_that_makes_none(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    storage.backup_now(now - 9 * DAY)
    storage.backup_now(now - 3600)

    assert storage.maybe_backup(now) is None, "an hour ago is recent enough"
    assert _backup_ages(now) == [0]


def test_the_newest_backup_is_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    for age in (30, 20):
        storage.backup_now(now - age * DAY)
    monkeypatch.setattr(storage, "backup_now", lambda _now=None: 1 / 0)

    assert storage.maybe_backup(now) is None
    assert _backup_ages(now) == [20]


def test_a_copy_somebody_made_by_hand_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    storage.backups_dir().mkdir()
    own = storage.backups_dir() / "state-before-the-trip.sqlite3"
    own.write_bytes(b"mine")

    storage.maybe_backup(time.time())

    assert own.read_bytes() == b"mine"
    assert own not in storage.list_backups()


def test_a_backup_made_while_the_clock_was_wrong_holds_nothing_up(tmp_path, monkeypatch):
    # It counted as the newest one until 2031, so no copy was made any more.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    storage.backup_now(now + 5 * 365 * DAY)

    assert storage.maybe_backup(now) is not None
    assert _backup_ages(now) == [0]


def test_half_a_backup_does_not_count_as_one(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    real = sqlite3.connect

    class Full:
        """The database as it is when the disk is full: it can't be copied."""

        def __init__(self, db):
            self.db = db

        def backup(self, _target):
            raise sqlite3.OperationalError("database or disk is full")

        def close(self):
            self.db.close()

    def connect(path, **kw):
        db = real(path, **kw)
        return Full(db) if kw and path == storage.database_path() else db

    monkeypatch.setattr(storage.sqlite3, "connect", connect)
    assert storage.maybe_backup() is None
    assert storage.list_backups() == []


# -- deleting says exactly what happens ----------------------------------------


def test_a_deleted_chat_is_only_in_the_backups(make_gateway):
    # The page says it is deleted. Its words could still be read in the database file, where
    # SQLite had only marked their place as free.
    gw = make_gateway()
    for word in ("walrus", "ocelot"):
        chat = sessions.make("test")
        chat["id"] = word
        for turn in range(3):  # saved again and again, as a chat is
            chat["messages"] = [{"role": "user", "content": f"the {word} plan {turn} " * 400}]
            sessions.save(chat)
    storage.backup_now()

    assert "error" not in gw.delete_chat("walrus")

    holding = {
        path.name
        for path in config.config_dir().rglob("*")
        if path.is_file() and b"walrus" in path.read_bytes()
    }
    assert holding == {copy.name for copy in storage.list_backups()}
    assert sessions.load("ocelot")["messages"][0]["content"].startswith("the ocelot plan 2")
