"""A reminder or an event is for the moment the person named, or the model hears that it isn't.

"Tomorrow 9am", "Friday", "morgen" and "yarın 9'da" weren't understood. The reminder was saved
without a time, the model read "OK" and said it was set, and nothing ever rang.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from cagentic import cli, permissions, personal_os, reminders, storage, tools, when

# A Friday, 17:27.
NOW = datetime(2026, 12, 25, 17, 27, 46).timestamp()


def _read(text: str) -> str:
    moment = when.parse(text, NOW)
    if moment is None:
        return "?"
    at = datetime.fromtimestamp(moment.at)
    return f"{at:%Y-%m-%d %H:%M}" if moment.timed else f"{at:%Y-%m-%d}"


@pytest.mark.parametrize(
    ("said", "meant"),
    [
        ("tomorrow 9am", "2026-12-26 09:00"),
        ("tomorrow at 9 a.m.", "2026-12-26 09:00"),
        ("Tomorrow at 9", "2026-12-26 09:00"),
        ("tomorrow at 3", "2026-12-26 15:00"),
        ("tomorrow evening at 8", "2026-12-26 20:00"),
        ("tomorrow", "2026-12-26"),
        ("2026-12-26T09:00:00Z", "2026-12-26 09:00"),
        ("2026-12-26 9 pm", "2026-12-26 21:00"),
        ("26 December 9:00", "2026-12-26 09:00"),
        ("Dec 26, 2026 9:00 AM", "2026-12-26 09:00"),
        ("Saturday, December 26 at 9:00", "2026-12-26 09:00"),
        ("26.12. um 9 Uhr", "2026-12-26 09:00"),
        ("12/26/2026 09:00", "2026-12-26 09:00"),
        ("3 January", "2027-01-03"),
        ("Friday", "2027-01-01"),
        ("friday at three", "2027-01-01 15:00"),
        ("friday 18:00", "2026-12-25 18:00"),
        ("friday 10:00", "2027-01-01 10:00"),
        ("next monday 10:00", "2026-12-28 10:00"),
        ("next month", "2027-01-01"),
        ("in 20 minutes", "2026-12-25 17:47"),
        ("in twenty minutes", "2026-12-25 17:47"),
        ("20 minutes from now", "2026-12-25 17:47"),
        ("in an hour and a half", "2026-12-25 18:57"),
        ("in 1h30m", "2026-12-25 18:57"),
        ("in 2 weeks", "2027-01-08 17:27"),
        ("at 9", "2026-12-25 21:00"),
        ("at 5", "2026-12-26 17:00"),
        ("at 09:00", "2026-12-26 09:00"),
        ("5pm", "2026-12-26 17:00"),
        ("half past 6", "2026-12-25 18:30"),
        ("tonight at 9", "2026-12-25 21:00"),
        ("noon", "2026-12-26 12:00"),
        ("morgen um 15.30 Uhr", "2026-12-26 15:30"),
        ("morgen früh um 7", "2026-12-26 07:00"),
        ("übermorgen um halb 9", "2026-12-27 08:30"),
        ("in einer halben Stunde", "2026-12-25 17:57"),
        ("nächsten Freitag um 15 Uhr", "2027-01-01 15:00"),
        ("yarın 9'da", "2026-12-26 09:00"),
        ("yarın akşam 8'de", "2026-12-26 20:00"),
        ("cuma günü saat 15:00'te", "2027-01-01 15:00"),
        ("yirmi dakika sonra", "2026-12-25 17:47"),
        ("in twenty five minutes", "2026-12-25 17:52"),
        ("in fünfundzwanzig Minuten", "2026-12-25 17:52"),
        ("yirmi beş dakika sonra", "2026-12-25 17:52"),
        ("in a couple of hours", "2026-12-25 19:27"),
        ("in a few minutes", "2026-12-25 17:30"),
        ("in 3 days at 9am", "2026-12-28 09:00"),
        ("in 5 months", "2027-05-25 17:27"),
        ("at nine thirty", "2026-12-25 21:30"),
        ("nine thirty pm", "2026-12-25 21:30"),
        ("noon on friday", "2027-01-01 12:00"),
        ("tonight at 1", "2026-12-26 01:00"),
        ("first thing tomorrow", "2026-12-26 09:00"),
        ("later today", "2026-12-25"),
        ("tuesday next week at 4pm", "2026-12-29 16:00"),
        ("december 26th, 2026 at 9:00 am", "2026-12-26 09:00"),
        ("the 3rd at 8pm", "2027-01-03 20:00"),
        ("29 february", "2028-02-29"),
        ("12/27/26", "2026-12-27"),
        ("27.12.26 um 15 Uhr", "2026-12-27 15:00"),
        ("yesterday at 15:00", "2026-12-24 15:00"),
        ("now", "2026-12-25 17:27"),
        (str(int(NOW * 1000)), "2026-12-25 17:27"),
        # Never a guess: the caller asks for a date instead.
        ("3/4 09:00", "?"),
        ("Friday, December 26 at 9:00", "?"),
        ("31 February", "?"),
        ("in 5", "?"),
        ("every day at 9", "?"),
        ("someday", "?"),
        ("25:00", "?"),
        ("13pm", "?"),
        ("tomorrow at 9:75", "?"),
        ("in 3 hours at 9am", "?"),
        ("in 5 decades", "?"),
        ("friday or saturday", "?"),
        ("after lunch", "?"),
        ("next weekend", "?"),
        ("may", "?"),
        ("am", "?"),
        ("", "?"),
    ],
)
def test_what_people_and_models_write(said, meant):
    assert _read(said) == meant


@pytest.mark.parametrize(
    ("said", "meant"),
    [
        ("every weekday at 8", "every weekday at 08:00"),
        ("every day at 9pm", "every day at 21:00"),
        ("Mondays and Thursdays at 10", "every Monday and Thursday at 10:00"),
        ("every friday at 3", "every Friday at 15:00"),
        ("jeden Morgen um 7", "every day at 07:00"),
        ("her pazartesi 10:00", "every Monday at 10:00"),
        ("every 2 hours", ""),
        ("monthly on the 1st", ""),
        ("friday at 3", ""),
    ],
)
def test_what_comes_back(said, meant):
    rhythm = when.parse_repeat(said)
    assert (when.say_repeat(rhythm.days, rhythm.clock) if rhythm else "") == meant


@pytest.mark.parametrize(
    ("sentence", "rest", "time"),
    [
        ("Call the dentist tomorrow at 9am", "Call the dentist", "tomorrow at 9am"),
        ("in 20 minutes take the bread out", "take the bread out", "in 20 minutes"),
        ("dişçiyi ara yarın 9'da", "dişçiyi ara", "yarın 9'da"),
        ("Read chapter 9", "Read chapter 9", ""),
        ("Wait 5 minutes", "Wait 5 minutes", ""),
        ("Prepare for tomorrow", "Prepare for tomorrow", ""),
        ("Call Dr. May", "Call Dr. May", ""),
    ],
)
def test_the_time_in_a_sentence(sentence, rest, time):
    assert when.split(sentence, NOW) == (rest, time)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows can't switch its time zone here")
def test_the_hour_stays_when_the_clocks_change(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        # The clocks go forward in the night to Sunday, 28 March 2027.
        saturday = datetime(2027, 3, 27, 10, 0).timestamp()
        for said in ("tomorrow at 9", "in 1 day at 9:00", "sunday 9:00"):
            assert when.parse(said, saturday).at == datetime(2027, 3, 28, 9, 0).timestamp()
        daily = when.parse_repeat("every day at 9")
        sunday = daily.after(datetime(2027, 3, 27, 9, 0).timestamp())
        assert sunday - datetime(2027, 3, 27, 9, 0).timestamp() == 23 * 3600
        assert daily.before(sunday + 1) == sunday
        # "In 24 hours" is 24 hours all the same.
        assert when.parse("in 24 hours", saturday).at == saturday + 24 * 3600
    finally:
        monkeypatch.undo()
        time.tzset()


# ---- the tools ----------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


def _call(tool: str, **args) -> str:
    return tools.dispatch(tool, tools.tidy_arguments(tool, args), None)


def _clock(at: float) -> str:
    return f"{datetime.fromtimestamp(at):%H:%M}"


def test_a_reminder_says_when_it_rings():
    said = _call("reminder_add", text="Call the dentist", when="tomorrow 9am")
    (kept,) = reminders.list_all()
    assert _clock(kept.due_at) == "09:00"
    assert "tomorrow at 09:00" in said and kept.id in said


def test_the_time_that_is_left_is_the_time_that_was_asked_for():
    """ "in 2 hours" came back with "in 1h": a blink later 1 hour and 59 minutes are left."""
    for said, left in (
        ("in 2 hours", "in 2h"),
        ("in 110 minutes", "in 1h 50m"),
        ("in 5 min", "5m"),
    ):
        assert _call("reminder_add", text=said, when=said).endswith(f"{left})"), said


def test_a_time_that_is_not_understood_saves_nothing_and_says_how():
    for said in ("whenever", "every 2 hours", "2023-12-26 09:00"):
        answer = _call("reminder_add", text="Call the dentist", when=said)
        assert answer.startswith("ERROR: nothing was saved")
        # The model isn't told the hour anywhere else.
        assert f"It is now {when.say_now()}" in answer
    assert reminders.list_all() == []


def test_a_reminder_without_a_time_says_that_it_will_not_ring():
    assert "will not ring" in _call("reminder_add", text="Buy milk")


def test_a_fresh_install_can_set_a_reminder():
    """The tools for it were switched off at first: "remind me tomorrow" got a settings page."""
    assert "reminders" in tools.DEFAULT_GROUPS


def test_a_reminder_that_will_stay_silent_says_so():
    def answer(**settings) -> str:
        ctx = SimpleNamespace(engine=SimpleNamespace(config={"proactive": settings}))
        return tools.dispatch("reminder_add", {"text": "Tea", "when": "in 2 hours"}, ctx)

    assert "will NOT ring" in answer(enabled=False)
    assert "only shows inside Cagentic" in answer(desktop_notifications=False)
    assert "ring" not in answer() and "only shows" not in answer()


def test_the_time_is_found_where_a_small_model_puts_it():
    _call("reminder_add", text="Call the dentist tomorrow at 15:00")
    _call("reminder_add", reminder="Water the plants", date="tomorrow", time="18:00")
    _call("reminder_add", text="Call mum at 3pm", when="tomorrow")
    assert [(r.text, _clock(r.due_at)) for r in reminders.list_all()] == [
        ("Call the dentist", "15:00"),
        ("Call mum", "15:00"),
        ("Water the plants", "18:00"),
    ]


def test_the_same_call_twice_is_one_reminder():
    for _ in range(2):
        _call("reminder_add", text="Call the dentist", when="tomorrow at 9")
    assert len(reminders.list_all()) == 1


def test_a_reminder_that_comes_back():
    said = _call("reminder_add", text="Take the pills", when="every day at 9pm")
    assert "every day at 21:00" in said
    (kept,) = reminders.list_all()
    first = kept.due_at
    assert _clock(first) == "21:00"
    if datetime.fromtimestamp(first).date() == datetime.now().date():
        assert "next" in _call("reminder_done", id="pills")
        assert reminders.get(kept.id).due_at == kept.rhythm().after(first)
    # Ticked off a second time it is still there tomorrow.
    tomorrow = kept.rhythm().after(first)
    reminders.update(kept.id, due_at=tomorrow)
    _call("reminder_done", id="pills")
    (kept,) = reminders.list_all()
    assert (kept.status, kept.due_at) == ("pending", tomorrow)


def test_a_new_time_that_is_not_understood_keeps_the_old_one():
    _call("reminder_add", text="Call the dentist", when="tomorrow at 9")
    before = reminders.list_all()[0].due_at
    assert _call("reminder_update", id="dentist", when="sometime").startswith("ERROR")
    assert reminders.list_all()[0].due_at == before
    assert _call("reminder_update", id="dentist", when="").startswith("OK")
    assert reminders.list_all()[0].due_at is None


def test_made_up_states_do_not_leave_a_reminder_ringing():
    _call("reminder_add", text="Call the dentist", when="tomorrow at 9")
    assert _call("reminder_update", id="dentist", status="weird").startswith("ERROR")
    assert _call("reminder_update", id="dentist", status="completed").startswith("OK")
    assert reminders.list_all() == []
    # "Remind me again on Monday" brings it back.
    _call("reminder_update", id="dentist", when="monday 9:00")
    assert [r.status for r in reminders.list_all()] == ["pending"]


def test_a_reminder_is_found_by_its_words_and_never_the_wrong_one():
    _call("reminder_add", text="Call the dentist", when="tomorrow at 9")
    _call("reminder_add", text="Call mum", when="tomorrow at 10")
    answer = _call("reminder_delete", id="call")
    assert answer.startswith("ERROR") and "Call the dentist" in answer and "Call mum" in answer
    assert "Call mum" in _call("reminder_done", id="the vet")
    assert _call("reminder_delete", id="mum") == "OK: deleted: Call mum"
    assert [r.text for r in reminders.list_all()] == ["Call the dentist"]


def test_an_event_lasts_as_long_as_it_was_said_to():
    for args, span in (
        ({"start": "2027-01-04 15:00"}, ("15:00", "16:00", False)),
        ({"start": "2027-01-04 15:00", "end": "16:30"}, ("15:00", "16:30", False)),
        ({"start": "2027-01-04 15:00", "end": "2027-01-04 15:00"}, ("15:00", "16:00", False)),
        ({"start": "2027-01-04 15:00", "end": "15:00"}, ("15:00", "16:00", False)),
        ({"start": "2027-01-04 22:00", "end": "6:00"}, ("22:00", "06:00", False)),
        ({"start": "2027-01-04 15:00", "duration": 45}, ("15:00", "15:45", False)),
        ({"start": "2027-01-04 15:00", "duration": "2 hours"}, ("15:00", "17:00", False)),
        ({"start": "2027-01-04"}, ("00:00", "00:00", True)),
        ({"date": "2027-01-04", "start_time": "9:00"}, ("09:00", "10:00", False)),
    ):
        assert _call("calendar_event_add", title="Meeting", **args).startswith("OK"), args
        (event,) = personal_os.list_events()
        found = (_clock(event["start_at"]), _clock(event["end_at"]), event["all_day"])
        assert found == span, args
        personal_os.delete_event(event["id"])


def test_an_event_does_not_end_before_it_starts():
    for end in ("14:00", "2027-01-04 14:00", "2027-01-03"):
        answer = _call("calendar_event_add", title="Meeting", start="2027-01-04 15:00", end=end)
        assert answer.startswith("ERROR") and "after its start" in answer, end


def test_an_event_without_a_readable_start_is_refused_with_the_reason():
    answer = _call("calendar_event_add", title="Meeting", start="soonish")
    assert "no time could be read from the start 'soonish'" in answer
    assert personal_os.list_events() == []


def test_an_event_in_the_past_is_pointed_out():
    """A model writes the year it was trained in."""
    assert "in the past" in _call("calendar_event_add", title="Dentist", start="2024-12-26 9:00")


def test_a_moved_event_keeps_its_length_and_its_day():
    _call("calendar_event_add", title="Meeting", start="2027-01-04 15:00", end="16:30")

    def moved(**changes) -> str:
        assert _call("calendar_event_update", id="meeting", **changes).startswith("OK")
        (event,) = personal_os.list_events()
        return personal_os.say_span(event, NOW)

    assert moved(start="17:00") == "on Monday 4 January at 17:00 to 18:30"
    assert moved(start="2027-01-05") == "on Tuesday 5 January at 17:00 to 18:30"
    assert moved(end="18:00") == "on Tuesday 5 January at 17:00 to 18:00"
    assert moved(all_day=True) == "on Tuesday 5 January, all day"
    assert moved(start="2027-01-06") == "on Wednesday 6 January, all day"
    assert moved(start="2027-01-06 09:00") == "on Wednesday 6 January at 09:00 to 10:00"


def test_today_is_a_whole_day_in_the_calendar():
    """From "today" to "today" was no time at all, and nothing was ever on."""
    today = datetime.now().replace(hour=23, minute=30, second=0, microsecond=0)
    personal_os.create_event("Late call", start_at=today.timestamp())
    assert "Late call" in _call("calendar_event_list", start="today", end="today")
    assert "Late call" in _call("calendar_event_list", start="this week")
    assert "tomorrow" in _call("calendar_event_list", start="tomorrow", end="tomorrow")


def _days(**args) -> int:
    return _call("calendar_event_list", **args).count("Event ")


def test_a_week_that_is_asked_about_has_all_its_days():
    """ "What do I have next week?" was answered from its Monday, "this weekend" from the Saturday
    and "next month" from the first."""
    noon = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    for n in range(70):
        personal_os.create_event(f"Event {n}", start_at=(noon + timedelta(days=n)).timestamp())
    for said, days in (("next week", 7), ("nächste Woche", 7), ("weekend", 2), ("tomorrow", 1)):
        assert _days(start=said) == _days(start=said, end=said) == days, said
    assert _days(start="today", end="next week") == 14 - noon.weekday()
    assert _days(start="next month") == when.period("next month")[1] in (28, 29, 30, 31)
    assert when.period("next month", datetime(2027, 1, 31, 12).timestamp())[1] == 28
    # To set something to next week is still to set it to one day.
    assert "Monday" in _call("calendar_event_add", title="Dentist", start="next week")
    assert "Those days weren't understood" in _call("calendar_event_list", start="last week")
    assert "Those days" not in _call("calendar_event_list", start="next week")


def test_a_goal_says_what_is_wrong_with_it():
    assert "by Monday 1 March 2027" in _call(
        "goal_create", title="Learn Spanish", deadline="2027-03-01", progress="20%"
    )
    assert _call("goal_create", title="Run", target="someday").startswith(
        "ERROR: nothing was saved"
    )
    assert "50%" in _call("goal_update", title="learn spanish", progress=0.5)
    assert "completed)" in _call("goal_update", id="spanish", status="done")
    assert [g["title"] for g in personal_os.list_goals()] == ["Learn Spanish"]


def test_the_card_shows_what_is_agreed_to():
    """It asked about "id: rc3e8f7b5" and "start: friday"."""

    def card(tool: str, **args) -> str:
        return permissions.describe_request(tool, tools.tidy_arguments(tool, args))

    assert card("reminder_add", text="Call mum at 3pm", when="tomorrow") == (
        "text: Call mum\nwhen: tomorrow at 15:00"
    )
    _call("reminder_add", text="Call the dentist", when="tomorrow at 9")
    (kept,) = reminders.list_all()
    assert "Call the dentist" in card("reminder_delete", id=kept.id)
    assert "every weekday at 08:00" in card("reminder_update", id=kept.id, when="weekdays at 8")
    assert "on Monday 4 January at 15:00 to 16:00" in card(
        "calendar_event_add", title="Meeting", start="2027-01-04 15:00"
    )
    event = personal_os.create_event("Meeting", start_at="2027-01-04 15:00")
    assert "when: on Monday 4 January at 17:00 to 18:00" in card(
        "calendar_event_update", id=event["id"], start="17:00"
    )
    # What can't be read is shown as it came.
    assert card("reminder_add", text="Call mum", when="soonish") == "text: Call mum\nwhen: soonish"


def test_the_app_and_the_terminal_do_not_undo_each_other(monkeypatch):
    """Each wrote back the whole list it had read a moment before."""
    reminders.add("from the app")
    read, tried = reminders._read, []

    def between(raw):
        # Where the other program wrote: after the list was read, before it is written back.
        other = sqlite3.connect(storage.database_path(), timeout=0, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            tried.append("got in")
        except sqlite3.OperationalError:
            tried.append("had to wait")
        finally:
            other.close()
        return read(raw)

    monkeypatch.setattr(reminders, "_read", between)
    reminders.add("from the terminal")
    assert tried == ["had to wait"]


def test_a_reminder_from_a_newer_version_survives_a_change():
    storage.put("reminders", "all", [{"id": "r1", "text": "Old one", "colour": "blue"}])
    reminders.add("another")
    assert {r.text for r in reminders.list_all()} == {"Old one", "another"}


def test_the_terminal_reads_times_the_same_way(tmp_path, monkeypatch, capsys):
    from test_cli_experience import _agent, _ScriptedPrompt

    agent = _agent(tmp_path, monkeypatch)
    lines = ("/remind add call mom tomorrow at 9", "/remind add buy milk @ friday 10:00", "/quit")
    monkeypatch.setattr(cli, "Prompt", lambda: _ScriptedPrompt(*lines))
    assert cli.repl(agent, {}) == 0
    assert {(r.text, _clock(r.due_at)) for r in reminders.list_all()} == {
        ("call mom", "09:00"),
        ("buy milk", "10:00"),
    }
    assert "tomorrow at 09:00" in capsys.readouterr().out


def test_january_said_in_december_is_the_next_one():
    """A small model takes the year from the date it was told, and the appointment on the 5th was
    saved eleven months in the past."""
    for said, meant in (
        ("2026-01-05 14:30", "2027-01-05 14:30"),
        ("Jan 5, 2026", "2027-01-05 09:00"),
        ("2026-12-24 15:00", "2026-12-24 15:00"),  # yesterday
        ("2026-09-01", "2026-09-01 09:00"),  # nearer than the next one
        ("2027-01-05", "2027-01-05 09:00"),
        ("2024-12-26", "2024-12-26 09:00"),
    ):
        moment = when.parse(said, NOW)
        assert moment is not None
        at = datetime.fromtimestamp(when.coming(moment, NOW).at)
        assert f"{at:%Y-%m-%d %H:%M}" == meant, said


def test_an_appointment_with_the_wrong_year_is_still_announced():
    gone = datetime.fromtimestamp(time.time() - 330 * 86400).replace(hour=14, minute=30)
    gone = gone.replace(day=min(gone.day, 28), second=0, microsecond=0)
    start, end = f"{gone:%Y-%m-%d %H:%M}", f"{gone:%Y-%m-%d} 16:00"
    said = _call("calendar_event_add", title="Dentist", start=start, end=end)
    assert said.startswith("OK") and "in the past" not in said
    event = personal_os.list_events()[0]
    assert event["start_at"] == gone.replace(year=gone.year + 1).timestamp()
    assert event["end_at"] - event["start_at"] == 90 * 60
    assert _call("reminder_add", text="Call the dentist", when=start).startswith("OK")
    assert reminders.list_all()[0].due_at == event["start_at"]
    # Over new year, with one year for both.
    trip = personal_os.event_span("2028-12-30", "2028-01-02")
    assert [datetime.fromtimestamp(at).strftime("%Y-%m-%d") for at in trip[:2]] == [
        "2028-12-30",
        "2029-01-03",
    ]
    # What was asked about the past stays in the past.
    personal_os.create_event("Long ago", start_at=gone.timestamp())
    month = _call("calendar_event_list", start=f"{gone:%Y-%m-%d}", end=f"{gone:%Y-%m-%d}")
    assert "Long ago" in month and "Dentist" not in month
