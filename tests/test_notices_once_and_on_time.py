"""What Cagentic says by itself comes once, at its time, and under its own name.

Two reminders were "2 overdue deadlines" with the text of the first one. A meeting was announced
every minute for an hour, everything overdue again at midnight, and a birthday "overlapped" the gym.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta

import pytest

from cagentic import engine, personal_os, proactive, reminders, storage, when

MONDAY = datetime(2027, 3, 1)


@pytest.fixture(autouse=True)
def _own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


def _at(hour: int, minute: int = 0, day: int = 0) -> float:
    return (MONDAY + timedelta(days=day, hours=hour, minutes=minute)).timestamp()


def _between(start: float, end: float, step: int = 60) -> list[tuple[str, str, str]]:
    """What comes up while the clock runs, as (when, title, text)."""
    said = []
    for now in range(int(start), int(end), step):
        for item in proactive.scan(now=float(now)):
            when = datetime.fromtimestamp(now).strftime("%a %H:%M")
            said.append((when, item["title"], item["body"]))
    return said


def test_every_reminder_comes_under_its_own_name_and_once():
    reminders.add("Call the dentist", due_at=_at(9))
    reminders.add("Pay rent", due_at=_at(9))
    # Until Wednesday morning: past midnight, twice.
    assert _between(_at(8), _at(9, day=2), step=300) == [
        ("Mon 09:00", "Call the dentist", "Reminder for 09:00."),
        ("Mon 09:00", "Pay rent", "Reminder for 09:00."),
    ]


def test_one_that_was_missed_comes_once_and_says_so():
    reminders.add("Call the dentist", due_at=_at(9))
    ((_, title, text),) = _between(_at(12, day=1), _at(13, day=1))
    assert (title, text) == ("Call the dentist", "This was due yesterday at 09:00.")


def test_one_that_comes_back_does_so_every_time_and_once_after_a_break():
    daily = {"days": list(range(7)), "time": "21:00"}
    kept = reminders.add("Pills", due_at=_at(21), repeat=daily)
    assert [w for w, *_ in _between(_at(20), _at(22, day=1), step=300)] == [
        "Mon 21:00",
        "Tue 21:00",
    ]
    # Four days with the computer off.
    assert _between(_at(10, day=6), _at(11, day=6)) == [
        ("Sun 10:00", "Pills", "This was due yesterday at 21:00.")
    ]
    assert reminders.get(kept.id).status == "pending"


def test_one_that_stays_open_is_mentioned_again_each_morning():
    """It stood behind the bell, and nobody was told again."""

    def again(at: float) -> list[tuple[str, str]]:
        return [(item["title"], item["body"]) for item in proactive.still_open(at)]

    kept = reminders.add("Call the dentist", due_at=_at(15))
    hidden = reminders.add("Pay rent", due_at=_at(15))
    reminders.add("Pills", due_at=_at(15), repeat={"days": list(range(7)), "time": "15:00"})
    first = {item["title"]: item["id"] for item in proactive.scan(now=_at(15))}
    proactive.dismiss(first["Pay rent"])
    assert again(_at(23)) == again(_at(0, 1, day=1)) == []  # not at midnight
    said = [("Call the dentist", "Still open. It was due yesterday at 15:00.")]
    assert again(_at(9, day=1)) == said
    assert again(_at(9, 1, day=1)) == again(_at(20, day=1)) == []
    assert [title for title, _ in again(_at(12, day=2))] == ["Call the dentist"]
    # It is the same line at the bell, new again, and gone once it is dealt with.
    items = {item["id"]: item for item in proactive.list_notifications(include_dismissed=True)}
    assert len(items) == 3 and not items[first["Call the dentist"]]["read"]
    reminders.done(kept.id)
    assert again(_at(9, day=3)) == [] and reminders.get(hidden.id).status == "pending"


def test_a_long_one_can_be_read_to_its_end():
    words = "Ask the landlord about the heating, the kitchen window and the second key"
    # The title of a message gets one line there, and is cut off wherever that ends.
    assert proactive.on_screen({"title": words, "body": "Due today", "kind": "reminder"}) == (
        "Reminder",
        f"{words}\nDue today",
    )
    assert proactive.on_screen({"title": "Call mum", "body": ""}) == ("Call mum", "")


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_one_in_any_language_reaches_the_screen(monkeypatch, platform):
    ran: list[list[str]] = []
    monkeypatch.setattr(proactive.sys, "platform", platform)
    monkeypatch.setattr(proactive.os, "name", "posix")
    monkeypatch.setattr(proactive.subprocess, "run", lambda cmd, **_kw: ran.append(cmd))
    proactive._desktop_notify({"title": '-- "Müll" rausbringen', "body": "a\nb"})
    if platform == "darwin":  # a string AppleScript can read: it knows \" and \n, not \u00fc
        assert ran[0][-1] == (
            'display notification "a\\nb" with title "Cagentic" '
            'subtitle "-- \\"Müll\\" rausbringen"'
        )
    else:
        assert ran[0][-3:] == ["--", '-- "Müll" rausbringen', "a\nb"]


def test_a_clock_set_back_does_not_ring_twice():
    reminders.add("Call the dentist", due_at=_at(9))
    assert len(_between(_at(8, 30), _at(9, 30))) == 1
    assert _between(_at(8), _at(10)) == []


def test_a_meeting_is_announced_once_before_it_starts():
    personal_os.create_event("Team meeting", start_at=_at(15), location="Room 2")
    assert _between(_at(13), _at(17)) == [
        ("Mon 14:45", "Team meeting", "Today at 15:00 to 16:00 · Room 2")
    ]


def test_a_meeting_that_began_while_the_app_was_closed():
    personal_os.create_event("Team meeting", start_at=_at(15))
    personal_os.create_event("Lunch", start_at=_at(12))
    # Ten minutes late is worth knowing, two hours is not.
    assert [title for _, title, _ in _between(_at(15, 10), _at(16))] == ["Team meeting"]


def test_an_event_that_lasts_all_day_comes_in_the_morning_and_overlaps_nothing():
    personal_os.create_event("Mum's birthday", start_at="2027-03-01")
    personal_os.create_event("Gym", start_at=_at(18))
    assert _between(_at(20, day=-1), _at(23), step=300) == [
        ("Mon 09:00", "Mum's birthday", "Today, all day"),
        ("Mon 17:45", "Gym", "Today at 18:00 to 19:00"),
    ]


def test_two_events_at_the_same_time_are_named_once():
    personal_os.create_event("Team meeting", start_at=_at(15))
    personal_os.create_event("Dentist", start_at=_at(15, 30))
    # The same meeting from two calendars is one meeting.
    personal_os.create_event("Dentist", start_at=_at(15, 30), source="ical:1", external_id="d")
    said = [row for row in _between(_at(9, day=-1), _at(9), step=300) if "same time" in row[1]]
    assert {row[2] for row in said} == {"Team meeting and Dentist overlap tomorrow at 15:30."}


def test_a_goal_is_brought_up_once_and_not_right_after_it_was_made():
    goal = personal_os.create_goal("Learn Spanish", target_at=_at(9, day=5), progress=20)
    storage.put("os_goals", goal["id"], {**goal, "created_at": _at(0, day=-20)})
    fresh = personal_os.create_goal("Run", target_at=_at(9, day=5))
    storage.put("os_goals", fresh["id"], {**fresh, "created_at": _at(8)})
    said = _between(_at(8), _at(8, day=1), step=600)
    assert [title for _, title, _ in said] == ["Learn Spanish"]
    assert "at 20% and due on Saturday 6 March" in said[0][2]


def test_a_notice_leaves_the_list_when_its_reminder_is_dealt_with():
    due = time.time() - 60
    for text in ("done", "moved", "deleted", "open"):
        reminders.add(text, due_at=due)
    proactive.scan()
    assert len(proactive.list_notifications()) == 4
    by_text = {r.text: r.id for r in reminders.list_all()}
    reminders.done(by_text["done"])
    reminders.snooze(by_text["moved"], time.time() + 3600)
    reminders.delete(by_text["deleted"])
    assert [n["title"] for n in proactive.list_notifications()] == ["open"]


def test_an_overview_of_0_7_0_is_not_shown_beside_what_it_was_about():
    # After the update "1 overdue deadline: Pay the rent" stood at the bell under the reminder
    # itself, and stayed there for two days after that was done.
    now = time.time()
    reminders.add("Pay the rent", due_at=now - 60)
    proactive.create_notification(
        "1 overdue deadline", "Pay the rent", fingerprint="9f35275df6", expires_at=now + 2 * 86400
    )
    proactive.create_notification(
        "Morning plan", "The rent comes first.", fingerprint="routine:uc5fc9e63:2026-12-26"
    )
    proactive.scan()
    assert {n["title"] for n in proactive.list_notifications()} == {"Pay the rent", "Morning plan"}
    assert proactive.unread_count() == 2


def test_after_some_days_away_what_is_nearest_stands_first():
    """All of it is noticed in one moment, and the bell had it in any order."""
    now = time.time()
    for hours in (30, 2, 50, 8, 90):
        reminders.add(f"{hours} hours ago", due_at=now - hours * 3600)
    personal_os.create_event("Dentist", start_at=now + 600, end_at=now + 4200)
    proactive.scan(now=now)
    shown = [item["title"].split(" in ")[0] for item in proactive.board()["items"]]
    assert "Dentist" in shown[0]
    assert shown[1:] == [f"{hours} hours ago" for hours in (2, 8, 30, 50, 90)]


def test_a_snoozed_reminder_rings_again_at_its_new_time():
    kept = reminders.add("Call the dentist", due_at=_at(9))
    assert len(_between(_at(9), _at(9, 5))) == 1
    reminders.snooze(kept.id, _at(9, 30))
    assert [when for when, *_ in _between(_at(9, 5), _at(12))] == ["Mon 09:30"]


def test_snoozing_one_that_comes_back_leaves_its_times_alone():
    daily = {"days": list(range(7)), "time": "21:00"}
    kept = reminders.add("Pills", due_at=time.time() - 60, repeat=daily)
    later = reminders.snooze(kept.id, time.time() + 600)
    assert later.id != kept.id and later.repeat is None
    assert reminders.get(kept.id).repeat == daily
    assert reminders.get(kept.id).due_at > time.time()


def test_many_at_once_are_one_message(monkeypatch):
    shown: list[dict] = []
    monkeypatch.setattr(proactive, "_desktop_notify", shown.append)
    now = time.time()  # read once: where saving took seconds, they came due in another order
    for n in range(5):
        reminders.add(f"Thing {n}", due_at=now - 60 - n)
    monitor = proactive.ProactiveMonitor({})
    monitor.look()
    assert shown == [
        {"title": "5 things are waiting", "body": "Thing 4, Thing 3, Thing 2 and 2 more"}
    ]
    assert len(proactive.list_notifications()) == 5


def test_after_a_flight_the_clock_is_the_one_of_the_place(monkeypatch):
    """The app stays in the tray for weeks. "At 15:00" went on meaning 15:00 at home."""
    monkeypatch.setenv("TZ", "UTC0")
    when.follow_the_zone()
    monitor = proactive.ProactiveMonitor({})
    monkeypatch.setattr(monitor, "look", list)
    try:
        assert time.localtime(0).tm_hour == 0
        monkeypatch.setenv("TZ", "JST-9")
        monitor.start()
        end = time.monotonic() + 5
        while time.localtime(0).tm_hour != 9 and time.monotonic() < end:
            time.sleep(0.02)
        assert time.localtime(0).tm_hour == datetime.fromtimestamp(0).hour == 9
        monkeypatch.setenv("TZ", "UTC0")
        engine._today()  # the terminal has no such monitor, and asks for the date in every turn
        assert time.localtime(0).tm_hour == 0
    finally:
        monitor.stop()
        monkeypatch.undo()
        when.follow_the_zone()


def test_old_notices_are_forgotten_but_never_ring_again():
    reminders.add("still open", due_at=_at(9))
    gone = reminders.add("done long ago", due_at=_at(9))
    assert len(proactive.scan(now=_at(9))) == 2
    reminders.done(gone.id)
    later = _at(9, day=60)
    assert proactive.prune(later) == 1
    assert proactive.scan(now=later) == []


def test_a_reminder_rings_to_the_second_even_while_a_calendar_hangs(monkeypatch):
    """They shared a thread: a calendar that didn't answer, or a routine that took minutes on a
    local model, held up every reminder. And the next look was up to a minute away."""
    shown: list[tuple[float, str]] = []
    rang, let_go = threading.Event(), threading.Event()

    def notify(item: dict) -> None:
        shown.append((time.time(), item["title"]))
        rang.set()

    monkeypatch.setattr(proactive, "_desktop_notify", notify)
    monkeypatch.setattr(proactive.integrations, "sync_due", lambda **_: let_go.wait(20) and [])
    monitor = proactive.ProactiveMonitor({})
    monitor.start()
    try:
        time.sleep(0.3)  # it is asleep by now, for up to a minute
        due = time.time() + 0.7
        reminders.add("Tea is ready", due_at=due)
        assert rang.wait(5)
        assert shown[0][1] == "Tea is ready"
        assert 0 <= shown[0][0] - due < 2
    finally:
        let_go.set()
        monitor.stop()
    assert not monitor.running


def test_a_second_reminder_does_not_wait_while_the_first_is_shown(monkeypatch):
    """It fell due while the message for the first was on its way out, and then came with the next
    look, half a minute later."""
    shown: list[tuple[float, str]] = []

    def slow(item: dict) -> None:
        shown.append((time.time(), item["title"]))
        time.sleep(0.6)

    monkeypatch.setattr(proactive, "_desktop_notify", slow)
    now = time.time()
    reminders.add("first", due_at=now - 1)
    second = reminders.add("second", due_at=now + 0.4)
    monitor = proactive.ProactiveMonitor({})
    monitor.start()
    try:
        end = time.monotonic() + 5
        while len(shown) < 2 and time.monotonic() < end:
            time.sleep(0.05)
    finally:
        monitor.stop()
    assert [title for _, title in shown] == ["first", "second"]
    assert shown[1][0] - second.due_at < 1.5


def test_the_buttons_of_a_notice():
    due = time.time() - 60
    for text in ("ticked off", "put off", "hidden"):
        reminders.add(text, due_at=due)
    proactive.scan()
    by_title = {n["title"]: n["id"] for n in proactive.board()["items"]}
    assert proactive.board()["unread"] == 3
    assert proactive.answer(by_title["ticked off"], "done") == "Done."
    assert "rings again tomorrow at 09:00" in proactive.answer(
        by_title["put off"], "later", "tomorrow at 9:00"
    )
    assert proactive.answer(by_title["hidden"], "dismiss") == ""
    assert proactive.board()["items"] == []
    # Hiding the notice is not ticking off the reminder.
    assert {r.text: r.status for r in reminders.list_all(include_done=True)} == {
        "ticked off": "done",
        "put off": "snoozed",
        "hidden": "pending",
    }
    for bad in (("nothing", "done"), (by_title["hidden"], "explode")):
        with pytest.raises(ValueError):
            proactive.answer(*bad)


def test_a_notice_does_not_outlive_what_it_says():
    start = time.time() + 600
    first = personal_os.create_event("Team meeting", start_at=start - 300, end_at=start + 3600)
    second = personal_os.create_event("Dentist", start_at=start, end_at=start + 3600)
    proactive.scan()
    titles = {n["title"] for n in proactive.board()["items"]}
    assert titles == {"Team meeting", "Dentist", "Two events at the same time"}
    # Moved to another day, there is nothing to announce and no clash.
    personal_os.update_event(second["id"], start_at=start + 86400, end_at=start + 90000)
    assert [n["title"] for n in proactive.board()["items"]] == ["Team meeting"]
    personal_os.delete_event(first["id"])
    assert proactive.board()["items"] == []


def test_a_message_of_the_system_shows_no_formatting():
    text = (
        "## Today\n\n- **Call** the [dentist](https://x.example/1)\n- `git push`\n\n```\ncode\n```"
    )
    assert proactive.plain(text) == "Today\n• Call the dentist\n• git push"
    assert proactive.plain("2 * 3 * 4 and snake_case_name") == "2 * 3 * 4 and snake_case_name"


def test_one_notice_that_cannot_be_read_does_not_empty_the_bell():
    """A time that is no number, or no title, as another version may write it: the bell stayed empty,
    and nothing rang any more."""
    now = time.time()
    reminders.add("Call Ben", due_at=now - 60)
    proactive.scan(now=now)
    (good,) = proactive.list_notifications()
    for field, wrong in (
        ("created_at", "soon"),
        ("expires_at", {"at": 1}),
        ("at", [1]),
        ("title", None),
        ("id", ""),
        ("body", None),
        ("kind", 7),
        ("fingerprint", None),
    ):
        odd = {**good, "id": "nodd", "kind": "routine", "ref": "gone", field: wrong}
        storage.put("os_notifications", "nodd", odd, now)
        assert "Call Ben" in [item["title"] for item in proactive.board()["items"]], field
        assert proactive.unread_count() >= 1
        proactive.still_open(now + 86400)
        proactive.prune(now)
