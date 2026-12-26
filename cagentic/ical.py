"""Calendar files as Google, Outlook, Apple and CalDAV servers hand them out (RFC 5545).

A meeting that is every Monday stands in such a file once, with a rule beside it, and what was moved
or left out stands next to that. Without the rule it was one meeting, on the first Monday there ever
was, and a connected calendar was missing nearly everything a week holds. `read` gives every single
time something happens.

An hour in it is an hour on the clock of some place. The file describes that clock itself
(VTIMEZONE), and it is needed where this computer doesn't know the place: Python finds no list of
places on Windows, and Outlook uses names that are on no list ("W. Europe Standard Time").

What isn't a calendar, or only the first half of one, is refused (`NotACalendar`). A sign-in page was
taken for an empty calendar, and an empty calendar means that everything was called off.
"""

from __future__ import annotations

import calendar
import contextlib
import hashlib
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

DAY = 86400.0
# Something that repeats has no end as a rule. Around a year each way covers what anybody asks for.
BACK = 366 * DAY
AHEAD = 400 * DAY
_EPOCH = datetime(1970, 1, 1)
# The lengths `personal_os` keeps, so that what is stored can be compared with what a file says.
TITLE, TEXT, PLACE = 240, 4000, 400


class NotACalendar(ValueError):
    """What came isn't a calendar, or not all of one. The words are for the person."""


# --------------------------------------------------------- lines and boxes ----


class _Line(NamedTuple):
    params: dict[str, str]
    value: str


@dataclass
class _Box:
    """Everything between a BEGIN and its END. An alarm inside an event has a text of its own."""

    name: str
    said: dict[str, list[_Line]] = field(default_factory=dict)
    boxes: list[_Box] = field(default_factory=list)

    def line(self, name: str) -> _Line | None:
        return self.said.get(name, [None])[0]

    def text(self, name: str, most: int = TEXT) -> str:
        line = self.line(name)
        return plain(line.value).strip()[:most].strip() if line else ""

    def all(self, name: str) -> Iterator[_Box]:
        return (box for box in self.boxes if box.name == name)


_PARAM = re.compile(r';([^=;:"]+)=("[^"]*"|[^;]*)')


def decoded(data: bytes, charset: str = "") -> str:
    """Bytes as text. A calendar is UTF-8 whatever the server says, or forgets to say.

    Long lines are put together first: some programs cut them between the two bytes of a "ş".
    """
    data = re.sub(rb"\r?\n[ \t]", b"", data)
    for name in ("utf-8-sig", charset or "cp1252"):
        try:
            return data.decode(name)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("latin-1")


def unfolded(text: str) -> list[str]:
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n[ \t]", "", text).split("\n")


def _split(line: str) -> tuple[str, _Line] | None:
    head, colon, value = line.partition(":")
    if '"' in head:  # the zone's name may hold the colon: TZID="(UTC+01:00) Berlin"
        found = re.match(r'(?:[^":]|"[^"]*")*:', line)
        if not found:
            return None
        head, value = line[: found.end() - 1], line[found.end() :]
    if not colon:
        return None
    name, semicolon, _ = head.partition(";")
    params = _PARAM.findall(head[len(name) :]) if semicolon else ()
    return name.strip().upper(), _Line({k.upper(): v.strip('"') for k, v in params}, value)


def _boxes(text: str) -> list[_Box]:
    """The calendars of a file, each with what is in it."""
    everything = _Box("")
    within = [everything]
    for raw in unfolded(text):
        split = _split(raw)
        if split is None:
            continue
        name, line = split
        if name == "BEGIN":
            box = _Box(line.value.strip().upper())
            within[-1].boxes.append(box)
            within.append(box)
        elif name == "END":
            ended = line.value.strip().upper()
            if any(box.name == ended for box in within[1:]):
                while within.pop().name != ended:
                    pass
        else:
            within[-1].said.setdefault(name, []).append(line)
    found = list(everything.all("VCALENDAR"))
    if not found:
        if re.search(r"<(?:!doctype\s+)?html", text[:2000], re.IGNORECASE):
            raise NotACalendar("that address opens a web page, not a calendar")
        raise NotACalendar("what came from that address is not a calendar")
    if len(within) > 1:
        raise NotACalendar("only a part of the calendar arrived")
    return found


_ESCAPED = re.compile(r"\\(.)", re.DOTALL)


def plain(value: str) -> str:
    """A text without its backslashes. One before any other letter is a path, like C:\\temp."""

    def one(match: re.Match[str]) -> str:
        letter = match[1]
        if letter in "nN":
            return "\n"
        return letter if letter in '\\;,":' else match[0]

    return _ESCAPED.sub(one, value)


def escaped(value: Any) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    for sign, instead in (("\\", "\\\\"), ("\n", "\\n"), (",", "\\,"), (";", "\\;")):
        text = text.replace(sign, instead)
    return text


# ------------------------------------------------------------------ clocks ----


@dataclass
class _Change:
    """When a clock was put on or back, once or every year."""

    first: datetime
    before: timedelta
    after: timedelta
    rule: Rule | None
    more: list[datetime]

    def times(self, year: int) -> Iterator[datetime]:
        if self.rule is None:
            yield from (at for at in (self.first, *self.more) if at.year == year)
            return
        since, last = datetime(year, 1, 1), datetime(year, 12, 31, 23, 59)
        yield from repeated(self.first, self.rule, since, last, self._stamp)

    def _stamp(self, wall: datetime) -> float:
        return (wall - self.before - _EPOCH).total_seconds()


class _Clock(tzinfo):
    """The clock of a place as the file describes it."""

    def __init__(self, box: _Box) -> None:
        self.name = box.text("TZID")
        self.changes: list[_Change] = []
        for part in (*box.all("STANDARD"), *box.all("DAYLIGHT")):
            first, after = _when(part.line("DTSTART"), {}), _offset(part.text("TZOFFSETTO"))
            if first is None or after is None:
                continue
            before = _offset(part.text("TZOFFSETFROM"))
            rules, dates = part.line("RRULE"), part.said.get("RDATE", [])
            self.changes.append(
                _Change(
                    first.wall,
                    after if before is None else before,
                    after,
                    rule_of(rules.value) if rules else None,
                    [when.wall for line in dates for when in _whens(line, {})],
                )
            )
        if not self.changes:
            raise ValueError("a clock without a time")
        self._years: dict[int, list[tuple[datetime, timedelta, timedelta]]] = {}

    def _in(self, year: int) -> list[tuple[datetime, timedelta, timedelta]]:
        if year not in self._years:
            self._years[year] = sorted(
                (at, change.before, change.after)
                for change in self.changes
                for at in change.times(year)
            )
        return self._years[year]

    def _last(self, wall: datetime) -> tuple[datetime, timedelta, timedelta] | None:
        """The latest change before *wall*: this year's or last year's, or one from long ago."""
        begin = max(min(c.first.year for c in self.changes), wall.year - 100)
        for year in range(wall.year, begin - 1, -1):
            if past := [change for change in self._in(year) if change[0] <= wall]:
                return max(past)
        # Outlook's clocks begin in the year 1601.
        fixed = [(c.first, c.before, c.after) for c in self.changes if c.first <= wall]
        return max(fixed, default=None)

    def utcoffset(self, moment: datetime | None) -> timedelta:
        wall = (moment or _EPOCH).replace(tzinfo=None)
        last = self._last(wall)
        if last is None:
            return min(self.changes, key=lambda change: change.first).before
        at, before, after = last
        # The hour that is skipped in spring counts from the clock before the change.
        return before if wall < at + (after - before) else after

    def dst(self, moment: datetime | None) -> timedelta:
        return timedelta(0)

    def tzname(self, moment: datetime | None) -> str:
        return self.name


def _offset(text: str) -> timedelta | None:
    found = re.fullmatch(r"([+-]?)(\d\d):?(\d\d):?(\d\d)?", text.strip())
    if not found:
        return None
    hours, minutes, seconds = (int(part or 0) for part in found.groups()[1:])
    away = timedelta(hours=hours, minutes=minutes, seconds=seconds)
    if away >= timedelta(days=1):
        return None
    return -away if found[1] == "-" else away


Clocks = dict[str, "tzinfo | None"]


def _clock_of(name: str, clocks: Clocks) -> tzinfo | None:
    """The clock a name stands for, or None for this computer's own."""
    if not name:
        return None
    if f"known:{name}" in clocks:
        return clocks[f"known:{name}"]
    # Some programs put their own name before the place: /mozilla.org/20071231_1/Europe/Berlin
    parts = name.strip("/").split("/")
    found: tzinfo | None = clocks.get(name)
    for place in (name, "/".join(parts[-3:]), "/".join(parts[-2:])):
        try:
            found = ZoneInfo(place)
            break
        except (KeyError, ValueError, OSError):  # "Europe" alone is a folder
            continue
    clocks[f"known:{name}"] = found
    return found


class When(NamedTuple):
    wall: datetime  # as the clock on the wall there shows it
    clock: tzinfo | None  # None is this computer's own
    day: bool  # a whole day, without an hour

    def at(self) -> float:
        return stamp(self.wall, self.clock)


def stamp(wall: datetime, clock: tzinfo | None) -> float:
    """Seconds since 1970. ValueError for what came before: Windows can't show such a day."""
    try:
        at = wall.replace(tzinfo=clock).timestamp()
    except (OSError, OverflowError) as exc:
        raise ValueError("a time before 1970") from exc
    if at < 0:
        raise ValueError("a time before 1970")
    return at


def _whens(line: _Line, clocks: Clocks) -> list[When]:
    """The times of a line, which may hold several, and periods ("from/until")."""
    found = []
    for value in line.value.split(","):
        when = _when(_Line(line.params, value.partition("/")[0]), clocks)
        if when is not None:
            found.append(when)
    return found


def _when(line: _Line | None, clocks: Clocks) -> When | None:
    if line is None:
        return None
    digits = re.fullmatch(
        r"(\d{4})(\d\d)(\d\d)(?:T(\d\d)(\d\d)(\d\d)?(?:\.\d+)?(Z?))?",
        re.sub(r"[-:\s]", "", line.value).upper(),
    )
    if digits is None:
        return None
    try:
        day = datetime(int(digits[1]), int(digits[2]), int(digits[3]))
        if digits[4] is None or line.params.get("VALUE", "").upper() == "DATE":
            return When(day, None, True)
        wall = day.replace(
            hour=int(digits[4]), minute=int(digits[5]), second=min(59, int(digits[6] or 0))
        )
    except ValueError:
        return None
    clock = timezone.utc if digits[7] else _clock_of(line.params.get("TZID", ""), clocks)
    return When(wall, clock, False)


# -------------------------------------------------------- what comes again ----

_WEEK = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")


@dataclass
class Rule:
    """RRULE: how often something comes again. Days are numbers, Monday is 0."""

    often: str
    every: int = 1
    times: int | None = None
    until: str = ""
    months: tuple[int, ...] = ()
    days: tuple[int, ...] = ()  # of the month, from its end when negative
    weekdays: tuple[tuple[int, int], ...] = ()  # (1, 0) is the first Monday, (0, 0) every one
    days_of_year: tuple[int, ...] = ()
    weeks: tuple[int, ...] = ()
    picked: tuple[int, ...] = ()  # BYSETPOS: "the last weekday of the month"
    hours: tuple[int, ...] = ()
    minutes: tuple[int, ...] = ()
    week_begins: int = 0


def rule_of(value: str) -> Rule | None:
    """None for a rule that isn't about days: nothing in a calendar comes every ten seconds."""
    parts = {}
    for part in value.upper().split(";"):
        key, _, said = part.partition("=")
        parts[key.strip()] = said.strip()

    def numbers(key: str) -> tuple[int, ...]:
        return tuple(int(number) for number in parts.get(key, "").split(",") if number)

    try:
        weekdays = tuple(
            (int(day[:-2] or 0), _WEEK.index(day[-2:]))
            for day in parts.get("BYDAY", "").replace(" ", "").split(",")
            if day
        )
        if parts.get("FREQ") not in ("DAILY", "WEEKLY", "MONTHLY", "YEARLY"):
            return None
        return Rule(
            parts["FREQ"],
            max(1, int(parts.get("INTERVAL") or 1)),
            int(parts["COUNT"]) if parts.get("COUNT") else None,
            parts.get("UNTIL", ""),
            numbers("BYMONTH"),
            numbers("BYMONTHDAY"),
            weekdays,
            numbers("BYYEARDAY"),
            numbers("BYWEEKNO"),
            numbers("BYSETPOS"),
            numbers("BYHOUR"),
            numbers("BYMINUTE"),
            _WEEK.index(parts.get("WKST") or "MO"),
        )
    except ValueError:
        return None


def _month(year: int, month: int, rule: Rule, otherwise: int) -> list[date]:
    """The days of one month a rule names. A month without a 31st is left out, not rounded."""
    first, length = calendar.monthrange(year, month)
    named: set[int] | None = None
    if rule.days:
        named = {day if day > 0 else length + 1 + day for day in rule.days}
    if rule.weekdays:
        by_name: set[int] = set()
        for nth, weekday in rule.weekdays:
            by_name.update(_nth(list(range(1 + (weekday - first) % 7, length + 1, 7)), nth))
        named = by_name if named is None else named & by_name
    if named is None:
        named = {otherwise}
    return [date(year, month, day) for day in sorted(named) if 1 <= day <= length]


def _nth(days: list[Any], nth: int) -> list[Any]:
    if nth == 0:
        return days
    return days[nth - 1 : nth] if nth > 0 else days[nth : nth + 1 or None]


def _year(year: int, rule: Rule, start: datetime) -> list[date]:
    if rule.months:
        days = [day for m in rule.months for day in _month(year, m, rule, start.day)]
    elif rule.days_of_year or rule.weeks:
        first, length = date(year, 1, 1), 366 if calendar.isleap(year) else 365
        days = [
            first + timedelta((n if n > 0 else length + 1 + n) - 1)
            for n in rule.days_of_year
            if 1 <= abs(n) <= length
        ]
        weekdays = [weekday for _, weekday in rule.weekdays] or [start.weekday()]
        last = date(year, 12, 28).isocalendar()[1]
        for week in (n if n > 0 else last + 1 + n for n in rule.weeks):
            if 1 <= week <= last:
                days += [date.fromisocalendar(year, week, weekday + 1) for weekday in weekdays]
    elif rule.days:
        days = [day for m in range(1, 13) for day in _month(year, m, rule, start.day)]
    elif rule.weekdays:
        days = []
        for nth, weekday in rule.weekdays:
            first = date(year, 1, 1)
            first += timedelta((weekday - first.weekday()) % 7)
            days += _nth(
                [d for n in range(53) if (d := first + timedelta(7 * n)).year == year], nth
            )
    else:
        days = _month(year, start.month, rule, start.day)
    return days


def _periods(start: datetime, rule: Rule, since: datetime) -> Iterator[tuple[date, list[date]]]:
    """Day by day, week by week and so on: when it begins, and the days in it the rule names.

    With a number of times it is counted from the first; otherwise what is long over is jumped.
    """
    first, every = start.date(), rule.every
    jump = 0 if rule.times is not None else max(0, (since.date() - first).days)
    named = {weekday for _, weekday in rule.weekdays}
    if rule.often == "DAILY":
        day = first + timedelta(jump // every * every)
        while True:
            of_month = _month(day.year, day.month, rule, day.day) if rule.days else [day]
            good = day in of_month and (not named or day.weekday() in named)
            yield day, [day] if good and (not rule.months or day.month in rule.months) else []
            day += timedelta(every)
    elif rule.often == "WEEKLY":
        week = first - timedelta((first.weekday() - rule.week_begins) % 7)
        week += timedelta(jump // (7 * every) * 7 * every)
        offsets = sorted((d - rule.week_begins) % 7 for d in named or {first.weekday()})
        while True:
            days = [week + timedelta(offset) for offset in offsets]
            yield week, [d for d in days if not rule.months or d.month in rule.months]
            week += timedelta(7 * every)
    elif rule.often == "MONTHLY":
        count = first.year * 12 + first.month - 1 + max(0, jump // 31 // every - 1) * every
        while True:
            year, month = divmod(count, 12)
            fits = not rule.months or month + 1 in rule.months
            days = _month(year, month + 1, rule, first.day) if fits else []
            yield date(year, month + 1, 1), days
            count += every
    else:
        year = first.year + max(0, jump // 366 // every - 1) * every
        while True:
            yield date(year, 1, 1), _year(year, rule, start)
            year += every


def repeated(
    start: datetime,
    rule: Rule,
    since: datetime,
    last: datetime,
    at: Callable[[datetime], float],
) -> Iterator[datetime]:
    """Every time from *since* to *last*, in order, as the clock on the wall shows it."""
    ends = _end_of(rule, at)
    clocks = [
        (hour, minute)
        for hour in sorted(set(rule.hours)) or [start.hour]
        for minute in sorted(set(rule.minutes)) or [start.minute]
        if 0 <= hour < 24 and 0 <= minute < 60
    ]
    count = 1
    if since <= start <= last:
        yield start  # it counts, also where its own rule doesn't name it
    try:
        for begins, days in _periods(start, rule, since):
            if begins > last.date() or (rule.times is not None and count >= rule.times):
                return
            found = [
                datetime(d.year, d.month, d.day, hour, minute, start.second)
                for d in sorted(set(days))
                for hour, minute in clocks
            ]
            if rule.picked:
                found = sorted({f for n in rule.picked if n for f in _nth(found, n)})
            for wall in found:
                if wall <= start:
                    continue
                count += 1
                if wall > last or ends(wall) or (rule.times is not None and count > rule.times):
                    return
                if wall >= since:
                    yield wall
    except (OverflowError, ValueError):
        return  # the year 10000


def _end_of(rule: Rule, at: Callable[[datetime], float]) -> Callable[[datetime], bool]:
    until = _when(_Line({}, rule.until), {}) if rule.until else None
    if until is None:
        return lambda wall: False
    if until.day:  # the day itself still counts
        return lambda wall: wall.date() > until.wall.date()
    if until.clock is None:
        return lambda wall: wall > until.wall
    return lambda wall: at(wall) > until.at()


# ------------------------------------------------------------------ events ----

STATUSES = ("confirmed", "tentative", "cancelled")
_LENGTH = re.compile(
    r"([+-]?)P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", re.IGNORECASE
)


def _length(text: str) -> timedelta | None:
    found = _LENGTH.fullmatch(text.strip())
    if not found or found[1] == "-":
        return None
    weeks, days, hours, minutes, seconds = (int(part or 0) for part in found.groups()[1:])
    return timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes, seconds=seconds)


@dataclass
class _Event:
    box: _Box
    start: When
    length: float  # seconds; days for one that takes whole days
    uid: str
    version: int

    def says(self) -> dict[str, Any]:
        status = self.box.text("STATUS").lower()
        return {
            "title": self.box.text("SUMMARY", TITLE) or "Untitled event",
            "description": self.box.text("DESCRIPTION", TEXT),
            "location": self.box.text("LOCATION", PLACE),
            "status": status if status in STATUSES else "confirmed",
        }

    def on(self, wall: datetime) -> dict[str, Any]:
        """The event at this time on its clock."""
        if self.start.day:
            ends = datetime.combine(wall.date() + timedelta(int(self.length)), datetime.min.time())
            span = stamp(wall, None), stamp(ends, None)
        else:
            begins = stamp(wall, self.start.clock)
            span = begins, begins + self.length
        return {"start_at": span[0], "end_at": span[1], "all_day": self.start.day}

    def key(self, when: When) -> str:
        """What names one time of many. It stays when that one is moved."""
        if self.start.day or when.day:
            return when.wall.strftime("%Y%m%d")
        return datetime.fromtimestamp(when.at(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _event(box: _Box, clocks: Clocks) -> _Event | None:
    start = _when(box.line("DTSTART"), clocks)
    if start is None:
        return None
    end, length = _when(box.line("DTEND"), clocks), _length(box.text("DURATION"))
    if box.text("X-MICROSOFT-CDO-ALLDAYEVENT").upper() == "TRUE" and not start.day:
        # Outlook writes a whole day as from midnight to midnight, on the clock of its owner.
        start = When(start.wall.replace(hour=0, minute=0, second=0), None, True)
        end = When(end.wall.replace(hour=0, minute=0, second=0), None, True) if end else None
    if start.day:
        days = (end.wall.date() - start.wall.date()).days if end else length.days if length else 1
        long = float(max(1, days))
    elif end is not None:
        try:
            long = max(0.0, end.at() - start.at())
        except ValueError:  # it began before 1970, and may come again every year
            long = max(0.0, (end.wall - start.wall).total_seconds())
    else:
        long = length.total_seconds() if length else 0.0  # "ends when it begins", says the standard
    uid = box.text("UID")
    if not uid:  # named by what it is: by its place in the file it became another at every change
        said = f"{box.line('DTSTART')}{box.text('SUMMARY')}"
        uid = "event-" + hashlib.sha1(said.encode()).hexdigest()[:16]
    version = box.text("SEQUENCE")
    return _Event(box, start, long, uid, int(version) if version.isdecimal() else 0)


def _named(uid: str, key: str = "") -> str:
    """The name one event is stored under. Outlook's own are longer than what is kept of a name."""
    name = f"{uid}/{key}" if key else uid
    if len(name) <= TITLE:
        return name
    return "sha256:" + hashlib.sha256(name.encode()).hexdigest()


class Calendar(NamedTuple):
    name: str  # what the calendar calls itself, if it does
    events: list[dict[str, Any]]
    unknown: list[str]  # places whose clock nobody here knows; their hours are taken as they stand


def read(text: str, now: float | None = None) -> Calendar:
    """Everything in a calendar. What repeats is given for each time around now.

    The `uid` of an event names this one, and stays when it is moved. `series` names the whole for
    one of many, and is "" for an event of its own.
    """
    now = time.time() if now is None else now
    found: list[dict[str, Any]] = []
    name, unknown = "", []
    for box in _boxes(text):
        name = name or box.text("X-WR-CALNAME", 120)
        clocks: Clocks = {}
        for zone in box.all("VTIMEZONE"):
            try:
                clock = _Clock(zone)
            except (ValueError, OverflowError):
                continue
            clocks[clock.name] = clock
        whole: dict[str, _Event] = {}
        moved: list[tuple[_Event, When]] = []
        for part in box.all("VEVENT"):
            event = _event(part, clocks)
            if event is None:
                continue
            if instead := _when(part.line("RECURRENCE-ID"), clocks):
                moved.append((event, instead))
            elif event.uid not in whole or event.version >= whole[event.uid].version:
                whole[event.uid] = event
        single: dict[str, dict[str, _Event]] = {}
        for event, instead in moved:
            try:
                key = whole.get(event.uid, event).key(instead)
            except ValueError:
                continue
            same = single.setdefault(event.uid, {})
            if key not in same or event.version >= same[key].version:
                same[key] = event
        for uid in dict.fromkeys([*whole, *single]):
            found.extend(_times(uid, whole.get(uid), single.get(uid, {}), clocks, now))
        unknown += [
            name[6:] for name, clock in clocks.items() if name[:6] == "known:" and not clock
        ]
    return Calendar(name, found, unknown)


def _times(
    uid: str, event: _Event | None, moved: dict[str, _Event], clocks: Clocks, now: float
) -> Iterator[dict[str, Any]]:
    since, until = now - BACK, now + AHEAD
    if event is not None:
        rule = event.box.line("RRULE")
        dates = [w for line in event.box.said.get("RDATE", []) for w in _whens(line, clocks)]
        if rule is None and not dates and not moved:
            try:
                yield {
                    "uid": _named(uid),
                    "series": "",
                    **event.says(),
                    **event.on(event.start.wall),
                }
            except ValueError:
                pass
            return
        said = event.says()
        left_out = [w for line in event.box.said.get("EXDATE", []) for w in _whens(line, clocks)]
        gone = set(moved)
        for when in left_out:
            try:
                gone.add(event.key(when))
            except ValueError:
                continue
        for wall in _walls(event, rule, dates, since, until):
            try:
                one, key = event.on(wall), event.key(When(wall, event.start.clock, event.start.day))
            except ValueError:
                continue
            if key in gone or f"{wall:%Y%m%d}" in gone or said["status"] == "cancelled":
                continue
            if one["end_at"] >= since and one["start_at"] <= until:
                yield {"uid": _named(uid, key), "series": _named(uid), **said, **one}
    for key, other in moved.items():
        try:
            one, said = other.on(other.start.wall), other.says()
        except ValueError:
            continue
        if one["end_at"] >= since and said["status"] != "cancelled":
            yield {"uid": _named(uid, key), "series": _named(uid), **said, **one}


def _walls(
    event: _Event, rule: _Line | None, dates: list[When], since: float, until: float
) -> Iterable[datetime]:
    """Each time an event begins, on its own clock."""
    start = event.start
    walls = {start.wall}
    parsed = rule_of(rule.value) if rule else None
    if parsed:
        # A day more on both sides: the clock over there may be up to 14 hours off.
        first = _EPOCH + timedelta(seconds=since - DAY) - _long(event)
        last = _EPOCH + timedelta(seconds=until + DAY)
        walls.update(repeated(start.wall, parsed, first, last, lambda w: stamp(w, start.clock)))
    for when in dates:
        if when.day or when.clock is start.clock:
            wall = when.wall
        else:  # written in UTC as a rule, and it has to stand on the event's own clock
            wall = datetime.fromtimestamp(when.at(), start.clock).replace(tzinfo=None)
        walls.add(wall.replace(hour=0, minute=0, second=0) if start.day else wall)
    return sorted(walls)


def _long(event: _Event) -> timedelta:
    return timedelta(days=event.length) if event.start.day else timedelta(seconds=event.length)


# ----------------------------------------------------------------- writing ----


def folded(line: str) -> str:
    """At most 75 bytes to a line, as the standard has it, and never within a letter."""
    data = line.encode("utf-8", "replace")
    if len(data) <= 75:
        return line
    pieces, begin, room = [], 0, 75
    while begin < len(data):
        end = min(len(data), begin + room)
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        pieces.append(data[begin:end].decode("utf-8"))
        begin, room = end, 74  # the space that says "goes on" counts too
    return "\r\n ".join(pieces)


def _utc(at: float) -> str:
    return (_EPOCH + timedelta(seconds=round(at))).strftime("%Y%m%dT%H%M%SZ")


def _said(event: dict) -> dict[str, str]:
    """What an event of ours says, as the lines of a calendar file."""
    start = float(event.get("start_at") or 0)
    end = float(event.get("end_at") or start + 3600)
    if event.get("all_day"):
        begins, ends = (time.strftime("%Y%m%d", time.localtime(at)) for at in (start, end))
        lines = {
            "DTSTART": f"DTSTART;VALUE=DATE:{begins}",
            "DTEND": f"DTEND;VALUE=DATE:{ends}",
        }
    else:
        lines = {"DTSTART": f"DTSTART:{_utc(start)}", "DTEND": f"DTEND:{_utc(end)}"}
    lines["SUMMARY"] = f"SUMMARY:{escaped(event.get('title') or 'Untitled event')}"
    for name in ("description", "location"):
        if event.get(name):
            lines[name.upper()] = f"{name.upper()}:{escaped(event[name])}"
    status = str(event.get("status") or "confirmed").upper()
    if status != "CONFIRMED":
        lines["STATUS"] = f"STATUS:{status}"
    return lines


def write(events: Iterable[dict], *, name: str = "") -> str:
    """Events of ours as a calendar file."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Cagentic//Personal OS//EN"]
    if name:
        lines.append(f"X-WR-CALNAME:{escaped(name)}")
    for event in events:
        uid = event.get("external_id") or uid_of(event)
        lines += ["BEGIN:VEVENT", f"UID:{escaped(uid)}", f"DTSTAMP:{_utc(time.time())}"]
        lines += [*_said(event).values(), "END:VEVENT"]
    return "\r\n".join([*map(folded, lines), "END:VCALENDAR", ""])


def uid_of(event: dict) -> str:
    return f"{event['id']}@cagentic.local"


def changed_at(text: str) -> float:
    """When another program last changed its copy of an event, or 0 when it doesn't say."""
    for box in _boxes(text):
        for event in box.all("VEVENT"):
            at = _when(event.line("LAST-MODIFIED") or event.line("DTSTAMP"), {})
            with contextlib.suppress(ValueError):
                return at.at() if at else 0.0
    return 0.0


def rewritten(text: str, event: dict, fields: Iterable[str]) -> str:
    """Another program's copy of an event with *fields* of ours in it.

    Whatever else stands in it stays: an alarm set on the phone was gone after every change here.
    """
    names = {
        "title": ("SUMMARY",),
        "start_at": ("DTSTART", "DTEND", "DURATION"),
        "end_at": ("DTSTART", "DTEND", "DURATION"),
        "all_day": ("DTSTART", "DTEND", "DURATION"),
        "description": ("DESCRIPTION", "STYLED-DESCRIPTION", "X-ALT-DESC"),
        "location": ("LOCATION",),
        "status": ("STATUS",),
    }
    ours = {name for key in fields for name in names[key]}
    ours |= {"DTSTAMP", "LAST-MODIFIED", "SEQUENCE"}
    now = _utc(time.time())
    said = {**_said(event), "DTSTAMP": f"DTSTAMP:{now}", "LAST-MODIFIED": f"LAST-MODIFIED:{now}"}
    out: list[str] = []
    within: list[str] = []
    version = 0
    for line in unfolded(text):
        split = _split(line)
        if split is None:
            continue
        name, value = split[0], split[1].value.strip().upper()
        if name == "BEGIN":
            within.append(value)
        elif name == "END":
            if within[-1:] == ["VEVENT"]:
                out += [said[key] for key in said if key in ours]
                out.append(f"SEQUENCE:{version + 1}")
            if within:
                within.pop()
        elif within[-1:] == ["VEVENT"] and name in ours:
            if name == "SEQUENCE" and value.isdecimal():
                version = int(value)
            continue
        out.append(line)
    return "\r\n".join([*map(folded, out), ""])
