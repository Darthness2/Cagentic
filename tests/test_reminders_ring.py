"""A reminder rings, at the time that was said, and says what it was for.

"Remind me tomorrow at 9am" was saved without a time, because only "tomorrow" alone was understood.
The note about that went to the model, the reminder never rang, and nobody found out. One that did
ring said "1 overdue deadline".
"""

import time

import pytest

from cagentic import personal_os, proactive, reminders, tools
from cagentic.state import AppState
from cagentic.when import parse_when, say_when


def at(year, month, day, hour=0, minute=0):
    return time.mktime((year, month, day, hour, minute, 0, 0, 0, -1))


NOW = at(2026, 12, 25, 14, 10)  # a Friday


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture
def ctx(tmp_path):
    state = AppState(workspace=tmp_path, home=tmp_path)
    return tools.ToolContext(root=state.workspace, state=state)


@pytest.mark.parametrize(
    ("said", "means"),
    [
        # What it knew before.
        ("in 10m", (2026, 12, 25, 14, 20)),
        ("in 3 days", (2026, 12, 28, 14, 10)),
        ("tomorrow", (2026, 12, 26, 9)),
        ("tonight", (2026, 12, 25, 20)),
        ("2026-12-26 09:00", (2026, 12, 26, 9)),
        # A day and a time.
        ("tomorrow 9am", (2026, 12, 26, 9)),
        ("Tomorrow, at 9:30 AM", (2026, 12, 26, 9, 30)),
        ("9am tomorrow", (2026, 12, 26, 9)),
        ("today at 5pm", (2026, 12, 25, 17)),
        ("tomorrow evening at 8", (2026, 12, 26, 20)),
        ("tonight at 1", (2026, 12, 26, 1)),
        ("noon on friday", (2027, 1, 1, 12)),
        ("friday 15:00", (2026, 12, 25, 15)),
        ("friday 14:00", (2027, 1, 1, 14)),
        ("next monday at 9am", (2026, 12, 28, 9)),
        ("tuesday next week at 4pm", (2026, 12, 29, 16)),
        # A time without its day, or without its half of the day, is the next one.
        ("at 17:30", (2026, 12, 25, 17, 30)),
        ("09:00", (2026, 12, 26, 9)),
        ("at 9", (2026, 12, 25, 21)),
        ("half past nine", (2026, 12, 25, 21, 30)),
        ("tomorrow at 3", (2026, 12, 26, 15)),
        # From now on.
        ("in an hour", (2026, 12, 25, 15, 10)),
        ("in half an hour", (2026, 12, 25, 14, 40)),
        ("in 1h30m", (2026, 12, 25, 15, 40)),
        ("in twenty five minutes", (2026, 12, 25, 14, 35)),
        ("2 weeks from now", (2027, 1, 8, 14, 10)),
        ("in 3 days at 9am", (2026, 12, 28, 9)),
        ("in 5 months", (2027, 5, 25, 14, 10)),
        # Dates.
        ("2026-12-26", (2026, 12, 26, 9)),
        ("2026-12-26T09:00:00", (2026, 12, 26, 9)),
        ("2 january", (2027, 1, 2, 9)),
        ("december 26th, 2026 at 9:00 am", (2026, 12, 26, 9)),
        ("26.12.2026", (2026, 12, 26, 9)),
        ("12/26/2026 9am", (2026, 12, 26, 9)),
        ("the 3rd at 8pm", (2027, 1, 3, 20)),
        ("29 february", (2028, 2, 29, 9)),
    ],
)
def test_a_time_is_read_the_way_people_say_it(said, means):
    assert say_when(parse_when(said, NOW), NOW) == say_when(at(*means), NOW)


@pytest.mark.parametrize(
    "said",
    "every friday|every day at 9|after lunch|soon|in 5 decades|before friday|friday or saturday|"
    "4/5|30 february|25:00|13pm|tomorrow at 9:75|in 3 hours at 9am|next weekend|may|am|||".split(
        "|"
    ),
)
def test_half_an_understanding_is_none(said):
    """ "every friday" read as "friday" would ring once and then never again."""
    assert parse_when(said, NOW) is None


def test_a_time_with_a_zone_is_that_moment():
    assert parse_when("2026-12-26T09:00:00Z", NOW) == parse_when("2026-12-26T10:00+01:00", NOW)


def test_a_time_is_said_so_that_a_wrong_one_is_seen():
    assert say_when(at(2026, 12, 25, 17, 5), NOW) == "today at 17:05"
    assert say_when(at(2026, 12, 26, 9), NOW) == "tomorrow at 9:00"
    assert say_when(at(2026, 12, 24, 9), NOW) == "yesterday at 9:00"
    assert say_when(at(2026, 12, 31, 9), NOW) == "Thu 31 Dec at 9:00"
    assert say_when(at(2027, 1, 2, 9), NOW) == "Sat 2 Jan 2027 at 9:00"


def test_the_tool_saves_the_time_and_says_it_back(ctx):
    answer = tools.dispatch("reminder_add", {"text": "call mum", "when": "tomorrow 9am"}, ctx)
    assert answer.endswith("call mum  (tomorrow at 9:00)")
    assert reminders.list_all()[0].due_at == parse_when("tomorrow at 9:00")


@pytest.mark.parametrize(
    ("when", "says"),
    [
        ("after lunch", "can't read the time 'after lunch'"),
        ("every day at 9", "a reminder rings once"),
        ("2025-12-26 09:00", "that time is over: Fri 26 Dec 2025 at 9:00"),
    ],
)
def test_a_time_it_cant_use_saves_nothing(ctx, when, says):
    """It was saved without its time, which no person ever saw."""
    answer = tools.dispatch("reminder_add", {"text": "drink", "when": when}, ctx)
    assert answer.startswith("ERROR: " + says) and answer.endswith("Nothing was saved.")
    assert reminders.list_all() == []

    due = parse_when("tomorrow at 9:00")
    kept = reminders.add("call mum", due_at=due)
    answer = tools.dispatch("reminder_update", {"id": kept.id, "when": when}, ctx)
    assert answer.endswith("Nothing was changed.")
    assert reminders.list_all()[0].due_at == due


def test_an_empty_time_takes_the_time_away(ctx):
    kept = reminders.add("call mum", due_at=parse_when("tomorrow at 9:00"))
    tools.dispatch("reminder_update", {"id": kept.id, "when": ""}, ctx)
    assert reminders.list_all()[0].due_at is None


def alerts(now):
    return [(item["title"], item["body"]) for item in proactive.scan(now=now)]


def test_a_reminder_rings_once_with_its_own_words():
    reminders.add("Renew the passport", due_at=NOW - 3600)
    reminders.add("Call mum", due_at=NOW + 60)
    assert alerts(NOW) == [("Renew the passport", "Your Cagentic reminder for today at 13:10")]
    # The older one is still open, and it was the only one that "2 overdue deadlines" named.
    assert alerts(NOW + 60) == [("Call mum", "Your Cagentic reminder for today at 14:11")]
    assert alerts(NOW + 120) == []


def test_one_that_stays_open_comes_back_in_the_morning():
    kept = reminders.add("Call mum", due_at=NOW)
    assert len(alerts(NOW)) == 1
    assert alerts(at(2026, 12, 26, 0, 1)) == []  # not at midnight
    body = "This Cagentic reminder is still open, since yesterday at 14:10"
    assert alerts(at(2026, 12, 26, 9)) == [("Call mum", body)]
    assert alerts(at(2026, 12, 26, 15)) == []
    # A new time makes it a new reminder, and one that is done is silent.
    reminders.update(kept.id, due_at=at(2026, 12, 26, 16))
    assert len(alerts(at(2026, 12, 26, 16))) == 1
    reminders.update(kept.id, status="done")
    assert alerts(at(2026, 12, 27, 9)) == []


def test_many_at_once_are_one_notification():
    for n in range(7):
        reminders.add(f"thing {n}", due_at=NOW - 60 + n)
    title = "7 reminders are due"
    assert alerts(NOW) == [(title, "thing 0, thing 1, thing 2, thing 3, thing 4 and 2 more")]


def test_a_reminder_rings_at_its_minute_however_rarely_the_rest_is_looked_at():
    monitor = proactive.ProactiveMonitor({"proactive": {"interval": 3600}})
    assert monitor._until_next() == 3600
    reminders.add("Call mum", due_at=time.time() + 30)
    assert 25 < monitor._until_next() <= 30


def test_an_event_ends_after_it_starts(ctx):
    """ "16:00" was read from now on, so an event tomorrow at 15:00 ended before it began."""
    tomorrow = parse_when("tomorrow at 15:00")
    event = personal_os.create_event("Dentist", start_at="tomorrow at 15:00", end_at="16:00")
    assert (event["start_at"], event["end_at"]) == (tomorrow, tomorrow + 3600)
    event = personal_os.create_event("Match", start_at="tomorrow at 15:00", end_at="2 hours")
    assert event["end_at"] == tomorrow + 7200
    answer = tools.dispatch(
        "calendar_event_add", {"title": "Dentist", "start": "tomorrow at 15:00"}, ctx
    )
    assert answer.endswith("Dentist  (tomorrow at 15:00)")
    answer = tools.dispatch(
        "calendar_event_add", {"title": "Dentist", "start": "tomorrow", "end": "later on"}, ctx
    )
    assert "can't read the end time 'later on'" in answer


def test_a_long_reminder_is_readable_to_its_end():
    words = "Ask the landlord about the heating, the window in the kitchen and the second key"
    reminders.add(words, due_at=NOW)

    # A title gets one line, and is cut off wherever that ends.
    ((title, body),) = alerts(NOW)
    assert title == words and body.startswith(words + "\n")


def test_an_event_is_announced_once_and_not_every_minute():
    # "Dentist starts in 40 min", "in 39 min", "in 38 min": sixty notices for one event.
    personal_os.create_event("Dentist", start_at=NOW + 40 * 60, end_at=NOW + 70 * 60)

    told = [alert for minute in range(41) for alert in alerts(NOW + minute * 60)]

    assert told == [("Dentist starts in 40 min", "At 14:50.")]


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
