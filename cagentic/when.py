"""Reads a time the way people and models write it, and says one back.

"tomorrow at 9am", "friday 14:00", "in half an hour", "2 January at noon". Reminders knew only
"tomorrow", "in 10m" and plain dates, so "tomorrow 9am" was saved without a time: the reminder stood
in the list, never rang, and nobody found out until it was too late.

The prompt gives a model today's date and never the clock (`engine._today`), so it passes on the
words it was told instead of working out a time. Whatever isn't understood as a whole is None, and
the tools refuse it: half an understanding ("every friday" read as "friday") would be the same
silent failure again.
"""

from __future__ import annotations

import calendar
import re
import time
from datetime import date, datetime
from typing import Any, NamedTuple

_ONES = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_NUMBERS = {word: n for n, word in enumerate(_ONES, 1)}
for _n, _ten in enumerate("twenty thirty forty fifty sixty".split(), 2):
    _NUMBERS[_ten] = _n * 10
    _NUMBERS |= {
        f"{_ten}{gap}{one}": _n * 10 + i for i, one in enumerate(_ONES[:9], 1) for gap in " -"
    }
_NUMBER = re.compile(r"\b(?:" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")\b")

# Said one way and read another, after the numbers: "half past nine" is "half past 9" by then.
_SAID_AS = (
    (r"\bhalf an hour\b|\ba half hour\b", "30 minutes"),
    (r"\b(?:an|1) hour and a half\b", "90 minutes"),
    (r"\b(?:a )?quarter of an hour\b", "15 minutes"),
    (r"\b(\d+) and a half\b", r"\1.5"),
    (r"\ba couple(?: of)?\b", "2"),
    (r"\ba few\b", "3"),
    (r"\b(\d+) ?h ?(\d{1,2})$", r"\1h \2m"),
    (r"\bhalf past (\d{1,2})\b", r"\1:30"),
    (r"\b(?:a )?quarter past (\d{1,2})\b", r"\1:15"),
    (r"\b(\d|1[0-2]) (15|30|45)(?= ?[ap]\.?m\b|$)", r"\1:\2"),  # nine thirty
    (r"(\d{4}-\d{1,2}-\d{1,2})t(?=\d)", r"\1 "),
)

_SPAN = re.compile(
    r"(?P<n>\d+(?:[.,]\d+)? ?|an? )(?:"
    r"(?P<s>s|secs?|seconds?)|(?P<min>m|mins?|minutes?)|(?P<h>h|hrs?|hours?)|"
    r"(?P<d>d|days?)|(?P<w>w|wks?|weeks?)|(?P<mon>months?)|(?P<y>y|yrs?|years?)"
    r")(?![a-z]),? ?(?:and )?"
)

_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WEEKDAY = (
    r"(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:rs?(?:day)?)?|fri(?:day)?|"
    r"sat(?:urday)?|sun(?:day)?)"
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (
    r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
_YEAR = r"(?:,? (?P<year>\d{4})\b)?"

_MORNING = 9  # when a day is named and no hour
_PARTS = {"morning": _MORNING, "afternoon": 14, "evening": 19, "night": 20}
_FILLER = re.compile(
    r"\b(?:at|on|by|around|about|the|this|coming|in|sharp|later|first thing|o['\u2019]?clock)\b|[,@~]"
)


def parse_when(said: Any, now: float | None = None) -> float | None:
    """The moment *said* means, as a unix time, or None for what it can't read as a whole.

    A date can lie in the past, and what that means is up to the caller. A clock time without a
    day, or without its half of the day, is the next one that comes.
    """
    now = time.time() if now is None else now
    text = " ".join(str(said or "").lower().split()).strip(" .!\"'")
    if text in ("now", "right now"):
        return now
    if re.fullmatch(r"\d{10}(?:\.\d+)?|\d{13}", text):
        return float(text) / (1000 if len(text) == 13 else 1)
    text = _NUMBER.sub(lambda word: str(_NUMBERS[word[0]]), text)
    for pattern, words in _SAID_AS:
        text = re.sub(pattern, words, text)
    try:
        return _with_zone(text) or _from_now(text, now) or _on_a_day(text, now)
    except (ValueError, OverflowError):  # the 30th of February, 25:00, the year 99999
        return None


def say_when(at: float, now: float | None = None) -> str:
    """Such as "today at 17:30", "tomorrow at 9:00" or "Fri 8 Jan at 14:00"."""
    then, today = time.localtime(at), time.localtime(now)
    days = date(*then[:3]).toordinal() - date(*today[:3]).toordinal()
    day = {-1: "yesterday", 0: "today", 1: "tomorrow"}.get(days)
    if day is None:
        day = f"{time.strftime('%a', then)} {then.tm_mday} {time.strftime('%b', then)}"
        day += f" {then.tm_year}" if then.tm_year != today.tm_year else ""
    return f"{day} at {then.tm_hour}:{then.tm_min:02d}"


def _with_zone(text: str) -> float | None:
    """2026-12-26T09:00:00Z, or with an offset."""
    zoned = re.fullmatch(
        r"(\d{4}-\d\d-\d\d) (\d\d:\d\d(?::\d\d)?)(?:\.\d+)? ?(z|[+-]\d\d:?\d\d)", text
    )
    if not zoned:
        return None
    zone = "+00:00" if zoned[3] == "z" else f"{zoned[3][:3]}:{zoned[3][-2:]}"
    return datetime.fromisoformat(f"{zoned[1]}T{zoned[2]}{zone}").timestamp()


def _from_now(text: str, now: float) -> float | None:
    """ "in 10m", "in 1h 30m", "2 weeks from now", "in 3 days at 9am"."""
    text = re.sub(r"^(?:in|after) | (?:from now|later)$", "", text)
    seconds, days, months, end = 0.0, 0, 0, 0
    while span := _SPAN.match(text, end):
        n = 1.0 if span["n"][0] == "a" else float(span["n"].replace(",", "."))
        if span["mon"] or span["y"]:
            months += int(n * (12 if span["y"] else 1))
        elif span["d"] or span["w"]:
            whole = int(n * (7 if span["w"] else 1))
            days, seconds = days + whole, seconds + (n * (7 if span["w"] else 1) - whole) * 86400
        else:
            seconds += n * (3600 if span["h"] else 60 if span["min"] else 1)
        end = span.end()
    if not end:
        return None
    today = time.localtime(now)
    year, month = divmod(today.tm_year * 12 + today.tm_mon - 1 + months, 12)
    # A month after the 31st of January is the last day of February.
    day = min(today.tm_mday, calendar.monthrange(year, month + 1)[1]) + days
    if rest := text[end:]:
        clock, left = _clock(rest)
        if seconds or clock is None or _FILLER.sub("", left).strip():
            return None
        return _moment(year, month + 1, day, *clock.on_another_day())
    if not months and not days:
        return now + seconds
    # The same time of day, also when the clocks change in between.
    return _moment(year, month + 1, day, *today[3:6]) + seconds


def _on_a_day(text: str, now: float) -> float | None:
    """ "tomorrow at 9am", "friday 14:00", "at 17:30", "2 January"."""
    named = _day(text, date(*time.localtime(now)[:3]))
    if named is None:
        return None
    clock, left = _clock(named.left)
    if _FILLER.sub("", left).strip() or clock is None and named.how == "":
        return None
    year, month, day = named.day.year, named.day.month, named.day.day
    if clock is None:
        at = _moment(year, month, day, 18 if named.how == "today" else _MORNING, 0)
        if at > now or named.how == "date":
            return at
        return now + 3600 if named.how == "today" else _moment(year, month, day + 7, _MORNING, 0)
    if named.how == "date":
        return _moment(year, month, day, *clock.on_another_day())
    for hour in clock.hours():
        at = _moment(year, month, day, hour, clock.minute)
        if at > now:
            return at
    if named.how == "today":  # "tonight" can be said at 23:00
        return now + 3600 if clock.how == "late" else at
    after = 7 if named.how == "weekday" else 1
    return _moment(year, month, day + after, *clock.on_another_day())


class _Clock(NamedTuple):
    """A time of day. `how` it was said: "sure", "written" (9:30), "bare" (9) or "late" (tonight)."""

    hour: int
    minute: int = 0
    how: str = "sure"

    def hours(self) -> list[int]:
        """What it can mean today, where the next one counts."""
        either = self.how in ("written", "bare") and 1 <= self.hour < 12
        return [self.hour, self.hour + 12] if either else [self.hour]

    def on_another_day(self) -> tuple[int, int]:
        # "friday at 3" is the afternoon. From 6 on it can be either, and a reminder that comes too
        # early does less harm than one that comes too late.
        return self.hour + (12 if self.how == "bare" and 1 <= self.hour <= 5 else 0), self.minute


def _clock(text: str) -> tuple[_Clock | None, str]:
    """The time of day in *text*, and what is left of the text without it."""
    part = next((part for part in _PARTS if re.search(rf"\b(?:to)?{part}\b", text)), "")
    text = re.sub(r"\b(?:tonight|morning|afternoon|evening|night)\b", " ", text)
    hour, minute = 0, 0
    if found := re.search(r"\b(noon|midday|midnight)\b", text):
        clock = _Clock(24 if found[1] == "midnight" else 12)
    elif found := re.search(r"\b(\d{1,2})(?:[:.](\d\d)(?::\d\d)?)? ?([ap])\.?m\b\.?", text):
        hour, minute = int(found[1]), int(found[2] or 0)
        if not 1 <= hour <= 12:
            raise ValueError(text)
        clock = _Clock(hour % 12 + (12 if found[3] == "p" else 0), minute)
    elif found := re.search(r"\b(\d{1,2}):(\d\d)(?::\d\d(?:\.\d+)?)?(?![\d:])", text) or re.search(
        r"(?<![\d.:/-])\b(\d{1,2})()\b(?![\d.:/-])", text
    ):
        hour, minute = int(found[1]), int(found[2] or 0)
        clock = _Clock(hour, minute, "written" if found[2] else "bare")
        if found[1][0] == "0":
            clock = _Clock(hour, minute)
        elif part and hour <= 12:
            # "at 8 in the evening", and "tonight at 1", which is after midnight.
            after_midnight = part == "night" and hour in (12, 1, 2, 3, 4)
            noon = 24 if after_midnight else 0 if part == "morning" else 12
            clock = _Clock(hour % 12 + noon, minute)
    elif part:
        return _Clock(_PARTS[part], 0, "late" if part in ("evening", "night") else "sure"), text
    else:
        return None, text
    if minute > 59 or hour > 24:
        raise ValueError(text)
    return clock, text[: found.start()] + " " + text[found.end() :]


class _Day(NamedTuple):
    """A day, `how` it was named, and what is `left` of the text.

    "date" can be only that day. "weekday" is today's own name, which can also mean the one in a
    week. "" is no day at all.
    """

    day: date
    how: str
    left: str


def _day(text: str, today: date) -> _Day | None:
    """The day in *text*, or None for one that can be read in two ways."""

    def ahead(days: int) -> date:
        return date.fromordinal(today.toordinal() + days)

    def named(found: re.Match[str], day: date, how: str = "date") -> _Day:
        return _Day(day, how, text[: found.start()] + " " + text[found.end() :])

    if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text):
        return named(m, date(int(m[1]), int(m[2]), int(m[3])))
    if m := re.search(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4}|\d\d(?!\d))?", text):
        return named(m, _dated(today, int(m[1]), int(m[2]), m[3]))
    if m := re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d\d))?\b", text):
        # 12/26 can only be one day. 4/5 is in April in one country and in May in the next.
        one, two = int(m[1]), int(m[2])
        if one != two and max(one, two) <= 12:
            return None
        return named(m, _dated(today, max(one, two), min(one, two), m[3]))
    for pattern in (
        rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH}{_YEAR}",
        rf"\b{_MONTH} (?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?!:| ?[ap]\.?m\b){_YEAR}",
    ):
        if m := re.search(pattern, text):
            month = _MONTHS.index(m["month"][:3]) + 1
            return named(m, _dated(today, int(m["day"]), month, m["year"]))
    if m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b", text):
        month = today.month + (int(m[1]) < today.day)
        return named(m, date(today.year + month // 13, (month - 1) % 12 + 1, int(m[1])))
    if m := re.search(r"\bday after tomorrow\b", text):
        return named(m, ahead(2))
    if m := re.search(r"\b(?:tomorrow|tmrw|tmr)\b", text):
        return named(m, ahead(1))
    if m := re.search(r"\btoday\b", text):
        return named(m, today, "today")
    monday = 7 - today.weekday()  # the next one
    if m := re.search(rf"\bnext week,?(?: on)? {_WEEKDAY}\b|\b{_WEEKDAY} next week\b", text):
        weekday = m[0].replace("next week", "").replace(" on ", "").strip(" ,")
        return named(m, ahead(monday + _WEEKDAYS.index(weekday[:3])))
    if m := re.search(rf"\b(next )?({_WEEKDAY})\b", text):
        days = (_WEEKDAYS.index(m[2][:3]) - today.weekday()) % 7
        return named(m, ahead(days or 7)) if days or m[1] else named(m, today, "weekday")
    if m := re.search(r"\bnext week\b", text):
        return named(m, ahead(monday))
    if m := re.search(r"(?<!next )\bweekend\b", text):
        return named(m, ahead(max(0, 5 - today.weekday())))
    if m := re.search(r"\bnext month\b", text):
        year, month = today.year + today.month // 12, today.month % 12 + 1
        return named(m, date(year, month, min(today.day, calendar.monthrange(year, month)[1])))
    here = re.search(r"\btonight\b|\bthis (?:morning|afternoon|evening|night)\b", text)
    return _Day(today, "today" if here else "", text)


def _dated(today: date, day: int, month: int, year: str | None) -> date:
    if year:
        return date(int(year) + (2000 if len(year) == 2 else 0), month, day)
    # Without a year the next one counts: 2 January, said in December, is in a week. The next
    # 29 February can be eight years away.
    for ahead in range(9):
        if month == 2 and day == 29 and not calendar.isleap(today.year + ahead):
            continue
        if (then := date(today.year + ahead, month, day)) >= today:
            return then
    raise ValueError(f"{day}.{month}.")


def _moment(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> float:
    """mktime carries over: the 32nd of January is the 1st of February, and 24:00 the next day."""
    return time.mktime((year, month, day, hour, minute, second, 0, 0, -1))
