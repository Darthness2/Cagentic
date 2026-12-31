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
        # As a model or a program writes it.
        ("+30m", "2026-12-25 17:57"),
        ("PT1H30M", "2026-12-25 18:57"),
        ("27-12-2026 09:00", "2026-12-27 09:00"),
        ("2026-12-27 0900", "2026-12-27 09:00"),
        ("at 1930", "2026-12-25 19:30"),
        # Longer than a day: the first one of it, and the last one of what ends.
        ("in april", "2027-04-01"),
        ("June 2027", "2027-06-01"),
        ("next year", "2027-01-01"),
        ("end of the month", "2026-12-31"),
        ("Ende April", "2027-04-30"),
        ("by the end of the week", "2026-12-25"),
        ("end of next week", "2027-01-01"),
        ("new year's eve at 6pm", "2026-12-31 18:00"),
        # Half past five on Christmas Day.
        ("christmas", "2026-12-25"),
        ("this afternoon", "2026-12-25 17:59"),
        ("this evening", "2026-12-25 19:00"),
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
        ("this week", "?"),
        ("last month", "?"),
        ("in 2008", "?"),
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
        ("every week on Tuesday at 10", "every Tuesday at 10:00"),
        ("Tuesday and Thursday evenings at 7", "every Tuesday and Thursday at 19:00"),
        ("every mon/wed/fri 7am", "every Monday, Wednesday and Friday at 07:00"),
        ("Friday to Sunday at 9", "every Friday, Saturday and Sunday at 09:00"),
        ("hafta içi her gün 8'de", "every weekday at 08:00"),
        ("0 8 * * 1-5", "every weekday at 08:00"),
        ("30 7 * * 1,3,7", "every Monday, Wednesday and Sunday at 07:30"),
        ("0 9 * * *", "every day at 09:00"),
        ("0 9 1 * *", ""),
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
        ("Finish it by the end of the week", "Finish it", "by the end of the week"),
        # What it is about, and no time to ring at.
        ("Read about the crisis in 2008", "Read about the crisis in 2008", ""),
        ("Ask Ben about the trip in March", "Ask Ben about the trip in March", ""),
        ("Take a pill at 8 am and 8 pm", "Take a pill at 8 am and 8 pm", ""),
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
    assert "Those days weren't understood" in _call("calendar_event_list", start="some day")
    assert "Those days" not in _call("calendar_event_list", start="next week")


@pytest.mark.parametrize(
    ("said", "first", "days"),
    [
        ("this week", "2026-12-21", 7),
        ("letzte Woche", "2026-12-14", 7),
        ("this month", "2026-12-01", 31),
        ("last month", "2026-11-01", 30),
        ("the next 5 days", "2026-12-25", 5),
        ("past 3 days", "2026-12-22", 4),
        ("next weekend", "2027-01-02", 2),
        # The nearest one: March is ahead, and November has just been.
        ("March", "2027-03-01", 31),
        ("november", "2026-11-01", 30),
        ("2027", "2027-01-01", 365),
        ("friday", "", 0),
    ],
)
def test_days_that_are_asked_about(said, first, days):
    """ "What was on last week?" was answered with the month to come."""
    found = when.period(said, NOW)
    assert (found and (f"{found[0]}", found[1])) == ((first, days) if first else None)


def test_the_calendar_tells_what_is_over_and_what_comes_later():
    now = time.time()
    personal_os.create_event("Meeting", start_at=now - 7200, end_at=now - 3600)
    personal_os.create_event("Dentist", start_at=now + 50 * 86400)
    listed = _call("calendar_event_list", start="yesterday", end="tomorrow")
    assert "over)" in listed and "Dentist" not in listed
    # "When is my dentist appointment?" was looked up in the next 30 days: there is none.
    assert "After that comes Dentist" in _call("calendar_event_list")


def test_monday_to_friday_is_one_week_whatever_day_it_is():
    """On a Wednesday the Friday came first, and the days "weren't understood"."""
    start, end = personal_os.asked_span("monday", "friday")
    assert round((end - start) / 86400) == 5
    assert datetime.fromtimestamp(start).weekday() == 0


def test_from_when_to_when_in_one_piece():
    """ "Thursday 14:00-15:00" was no time at all."""
    for said, meant in (
        ("2027-01-07 14:00-15:30", "on Thursday 7 January at 14:00 to 15:30"),
        ("7 January 2027 2-3pm", "on Thursday 7 January at 14:00 to 15:00"),
        ("7 January 2027 11-1pm", "on Thursday 7 January at 11:00 to 13:00"),
        ("2027-01-10 to 2027-01-14", "on Sunday 10 January to Thursday 14 January, all day"),
        ("from 14:00 to 15:00 on 2027-01-07", "on Thursday 7 January at 14:00 to 15:00"),
    ):
        both = when.from_to(said, NOW)
        assert both, said
        start, end, all_day = personal_os.event_span(*both)
        event = {"start_at": start, "end_at": end, "all_day": all_day}
        assert personal_os.say_span(event, NOW) == meant, said
    assert when.from_to("2027-01-07 14:00", NOW) is None
    assert "14:00 to 15:30" in _call(
        "calendar_event_add", title="Meeting", start="2027-01-07 14:00-15:30"
    )


def test_an_event_that_should_come_back_is_said_to_be_once():
    """It was saved once under an "OK", and the person was told that it is every week."""
    answer = _call("calendar_event_add", title="Gym", start="every monday at 18:00")
    assert answer.startswith("ERROR") and "reminder_add" in answer
    assert personal_os.list_events() == []
    answer = _call("calendar_event_add", title="Mum", start="2027-03-03", recurrence="yearly")
    assert answer.startswith("OK") and "doesn't come back ('yearly')" in answer
    assert "come back" not in _call(
        "calendar_event_add", title="Dad", start="2027-03-04", repeat=False
    )


def test_an_event_told_twice_is_one_with_what_is_new_in_it():
    _call("calendar_event_add", title="Dentist", start="2027-01-04 15:00")
    again = _call("calendar_event_add", title="dentist", start="2027-01-04T15:00:00")
    assert again.startswith("OK") and "it was there already" in again
    more = _call(
        "calendar_event_add",
        title="Dentist",
        start="2027-01-04 15:00",
        end="16:30",
        location="Main Street 4",
    )
    assert "15:00 to 16:30, Main Street 4" in more
    (event,) = personal_os.list_events()
    assert event["location"] == "Main Street 4"


def test_a_new_time_leaves_what_it_does_not_name():
    """ "Make it 10:00" about the one on Monday set it to ten in the evening of today, "Tuesday"
    lost its hour, and one that comes back every day rang at the new hour once."""

    def moved(said: str) -> datetime:
        assert _call("reminder_update", id="ben", when=said).startswith("OK"), said
        return datetime.fromtimestamp(reminders.list_all()[0].due_at)

    day = datetime.now() + timedelta(days=20)
    _call("reminder_add", text="Call Ben", when=f"{day:%Y-%m-%d} 15:00")
    assert moved("10:00") == day.replace(hour=10, minute=0, second=0, microsecond=0)
    assert f"{moved('monday'):%A %H:%M}" == "Monday 10:00"
    then = moved(f"{day:%Y-%m-%d} 15:00")
    assert moved("an hour later") == then + timedelta(hours=1)
    assert moved("2 days earlier") == then + timedelta(hours=1, days=-2)
    assert _call("reminder_update", id="ben", when="90 days earlier").startswith("ERROR")

    _call("reminder_add", text="Pills", when="every day at 21:00")
    assert "every day at 22:00" in _call("reminder_update", id="pills", when="22:00")
    assert "every weekday at 22:00" in _call("reminder_update", id="pills", when="every weekday")
    assert "every weekday at 08:00" in _call("reminder_update", id="pills", when="8 am")


def test_an_event_moved_by_an_hour():
    _call("calendar_event_add", title="Meeting", start="2027-01-04 15:00", end="16:30")
    later = _call("calendar_event_update", id="meeting", start="an hour later")
    assert "16:00 to 17:30" in later
    assert "16:00 to 18:00" in _call("calendar_event_update", id="meeting", end="30 min later")
    # The day for both of them, as small models give it: how long it takes wasn't said.
    moved = _call("calendar_event_update", id="meeting", start="2027-01-05", end="2027-01-05")
    assert "Tuesday 5 January" in moved and "16:00 to 18:00" in moved


def test_a_goal_says_what_is_wrong_with_it():
    far = datetime(datetime.now().year + 1, 3, 1)  # only a day of another year is told with it
    assert f"by {far:%A} 1 March {far.year}" in _call(
        "goal_create", title="Learn Spanish", deadline=f"{far:%Y-%m-%d}", progress="20%"
    )
    assert _call("goal_create", title="Run", target="someday").startswith(
        "ERROR: nothing was saved"
    )
    assert "50%" in _call("goal_update", title="learn spanish", progress=0.5)
    assert "25%" in _call("goal_update", title="learn spanish", progress="3 of 12 lessons")
    assert "percentage" in _call("goal_update", title="learn spanish", progress="6 km")
    assert "nothing to change" in _call("goal_update", title="learn spanish")
    assert "completed)" in _call("goal_update", id="spanish", status="done")
    assert [g["title"] for g in personal_os.list_goals()] == ["Learn Spanish"]


def test_a_goal_by_april_is_over_when_april_begins():
    def day(said: str) -> str:
        return f"{datetime.fromtimestamp(personal_os.target_day(said)):%m-%d}"

    assert (day("by April"), day("April"), day("this year")) == ("04-01", "04-30", "12-31")


def test_the_same_goal_twice_is_one():
    """After that every change by its name failed: "matches 2"."""
    _call("goal_create", title="Run 10 km", target="2027-04-01")
    assert "it was there already" in _call("goal_create", title="run 10 km", target="2027-05-01")
    (goal,) = personal_os.list_goals()
    assert f"{datetime.fromtimestamp(goal['target_at']):%Y-%m-%d}" == "2027-05-01"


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
    assert "when: tomorrow at 10:00" in card("reminder_update", id=kept.id, when="an hour later")
    assert "when: in 20 minutes" in card("reminder_update", id=kept.id, when="in 20 minutes")
    assert "without a time" in card("reminder_update", id=kept.id, when="")
    # As it will be kept, with the year of the next one. In a month, whenever this runs: with a date
    # written down it failed from nine o'clock on that day on.
    soon = datetime.now() + timedelta(days=30)
    day = min(soon.day, 28)
    said = f"{day} {soon:%b} {soon.year - 1}"
    tidied = card("reminder_add", text="Remind me to pay.", when=said)
    assert tidied.startswith("text: Pay\nwhen: ") and str(soon.year - 1) not in tidied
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
        # Today, in the afternoon. A reminder for it was refused as long over, and on the last day
        # of the year the test of the card failed from nine o'clock on.
        ("25 dec 2025", "2026-12-25 18:27"),
        ("2025-12-25 15:00", "2025-12-25 15:00"),
    ):
        moment = when.parse(said, NOW)
        assert moment is not None
        at = datetime.fromtimestamp(when.coming(moment, NOW).at)
        assert f"{at:%Y-%m-%d %H:%M}" == meant, said


def test_today_with_last_years_year_is_today_also_after_nine():
    for clock, meant in ((8, "09:00"), (15, "16:00"), (23, "23:59")):
        now = datetime(2026, 12, 31, clock).timestamp()
        moment = when.parse("31 dec 2025", now)
        assert moment is not None
        at = datetime.fromtimestamp(when.coming(moment, now).at)
        assert f"{at:%Y-%m-%d %H:%M}" == f"2026-12-31 {meant}"
        # One that was named with its time is over.
        timed = when.parse("31 dec 2025 at 7:15", now)
        assert timed is not None and when.coming(timed, now) == timed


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
