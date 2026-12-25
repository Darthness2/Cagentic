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

from cagentic import config, personal_os, proactive, reminders, sessions, storage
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


# -- notices say what they are about -------------------------------------------


@pytest.fixture
def own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


def _afternoon() -> float:
    """14:05 today, so that no minute or two of a test crosses midnight."""
    today = time.localtime()
    return time.mktime((today.tm_year, today.tm_mon, today.tm_mday, 14, 5, 0, 0, 0, -1))


def test_a_reminder_goes_off_in_its_own_words(own_store):
    # The notice said "1 overdue deadline", and with a second one "2 overdue deadlines" and the
    # words of the first: what the second was about was never said.
    now = _afternoon()
    reminders.add("Call the landlord", due_at=now)
    reminders.add("Send the invoice", due_at=now + 120)

    (first,) = proactive.scan(now=now)
    assert first["title"] == "Call the landlord"
    assert first["body"] == "Cagentic reminder, due at 14:05"
    assert proactive.scan(now=now + 60) == []
    (second,) = proactive.scan(now=now + 120)
    assert second["title"] == "Send the invoice"
    assert proactive.scan(now=now + 180) == []


def test_a_reminder_that_is_not_done_comes_back_the_next_day(own_store):
    now = _afternoon()
    call = reminders.add("Call the landlord", due_at=now)
    bins = reminders.add("Take the bins out", due_at=now + 60)
    assert len(proactive.scan(now=now + 60)) == 2

    reminders.update(bins.id, status="done")
    assert proactive.scan(now=now + 60 + DAY - 120) == [], "not at midnight, and not before"
    (again,) = proactive.scan(now=now + DAY)
    assert (again["title"], again["body"]) == (
        "Call the landlord",
        "Cagentic reminder, due yesterday at 14:05",
    )

    # Put off to another time: it comes then, and says that time.
    later = now + 2 * DAY + 600
    reminders.update(call.id, due_at=later)
    assert proactive.scan(now=later - 600) == []
    (moved,) = proactive.scan(now=later)
    assert moved["body"] == time.strftime("Cagentic reminder, due at %H:%M", time.localtime(later))

    reminders.update(call.id, status="cancelled", due_at=now + 3 * DAY)
    assert proactive.scan(now=now + 3 * DAY) == []


def test_a_pile_of_reminders_is_one_notice_with_all_their_words(own_store):
    now = _afternoon()
    for n, words in enumerate(("Water the plants", "Pay the rent", "Call Ada", "Buy milk")):
        reminders.add(words, due_at=now - (4 - n) * DAY)

    (notice,) = proactive.scan(now=now)
    assert notice["title"] == "4 reminders are due"
    assert notice["body"] == "Water the plants \u00b7 Pay the rent \u00b7 Call Ada \u00b7 Buy milk"
    assert proactive.scan(now=now + 60) == []


def test_a_long_reminder_is_readable_to_its_end(own_store):
    now = _afternoon()
    words = "Ask the landlord about the heating, the window in the kitchen and the second key"
    reminders.add(words, due_at=now)

    (notice,) = proactive.scan(now=now)
    assert notice["title"] == words
    assert notice["body"].startswith(words + "\n")


def test_an_event_is_announced_once_and_not_every_minute(own_store):
    # "Dentist starts in 40 min", "in 39 min", "in 38 min": sixty notices for one event.
    now = _afternoon()
    personal_os.create_event("Dentist", start_at=now + 40 * 60, end_at=now + 70 * 60)

    told = [item for minute in range(41) for item in proactive.scan(now=now + minute * 60)]

    assert [(item["title"], item["body"]) for item in told] == [
        ("Dentist starts in 40 min", "At 14:45.")
    ]


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_a_reminder_in_any_language_reaches_the_screen(monkeypatch, platform):
    ran: list[list[str]] = []
    monkeypatch.setattr(proactive.sys, "platform", platform)
    monkeypatch.setattr(proactive.os, "name", "posix")
    monkeypatch.setattr(proactive.subprocess, "run", lambda cmd, **_kw: ran.append(cmd))

    proactive._desktop_notify({"title": '-- "M\u00fcll" rausbringen', "body": "a\nb"})

    if platform == "darwin":  # a string AppleScript can read: it knows \" and \n, not \u00fc
        assert ran[0][-1] == (
            'display notification "a\\nb" with title "-- \\"M\u00fcll\\" rausbringen"'
        )
    else:
        assert ran[0] == ["notify-send", "--", '-- "M\u00fcll" rausbringen', "a\nb"]
