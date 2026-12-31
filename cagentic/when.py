"""What time somebody means: "tomorrow at 9", "Friday 15:00", "in 20 minutes", "yarın 9'da".

Reminders and events get their time from a model, and a model passes on what the person said, in the
person's words or as a date. Four spellings were understood; every other one was saved without a
time, under a cheerful "OK", and the reminder never rang.

English, German and Turkish are understood, and dates in every usual spelling. What isn't fully
understood is None, never a guess: "every day at 9" must not become one reminder at nine, and the
caller can still ask for a date. Everything is local time, on the clock of this computer.
"""

from __future__ import annotations

import calendar
import contextlib
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

MORNING = 9  # when only a day is named


def follow_the_zone() -> None:
    """Take over the time zone the computer has now.

    On Windows and on Linux a program goes on with the one it was started in, and the app is in the
    tray for weeks: after a flight, "at 15:00" still meant 15:00 at home.
    """
    if sys.platform != "win32":
        time.tzset()
        return
    import ctypes

    with contextlib.suppress(AttributeError, OSError):
        ctypes.CDLL("ucrtbase")._tzset()  # which Python only offers elsewhere


@dataclass(frozen=True)
class Moment:
    at: float
    # False when only a day was named: an event then lasts all day.
    timed: bool = True
    # "clock" (15:00) and "offset" (in an hour) count from another moment, "day" doesn't.
    kind: str = "day"


def _words(table: dict[int, str]) -> dict[str, int]:
    return {word: value for value, words in table.items() for word in words.split()}


_NUMBERS = _words(
    {
        1: "one eins ein eine einem einer einen bir",
        2: "two zwei iki",
        3: "three drei uc",
        4: "four vier dort",
        5: "five funf bes",
        6: "six sechs alti",
        7: "seven sieben yedi",
        8: "eight acht sekiz",
        9: "nine neun dokuz",
        10: "ten zehn",
        11: "eleven elf",
        12: "twelve zwolf",
        15: "fifteen funfzehn",
        20: "twenty zwanzig yirmi",
        30: "thirty dreissig otuz",
        40: "forty vierzig kirk",
        50: "fifty funfzig elli",
    }
)
_ONES = "|".join(word for word, n in _NUMBERS.items() if 1 <= n <= 9)
_TENS = "|".join(word for word, n in _NUMBERS.items() if n in (20, 30, 40, 50))
_UNITS = {
    word: unit
    for unit, words in {
        "seconds": "s sec secs second seconds sekunde sekunden saniye",
        "minutes": "m min mins minute minutes minuten dakika dk",
        "hours": "h hr hrs hour hours stunde stunden std saat",
        "days": "d day days tag tage tagen gun",
        "weeks": "w week weeks woche wochen hafta",
        "months": "month months monat monate monaten ay",
        "years": "year years jahr jahre jahren yil",
    }.items()
    for word in words.split()
}
_WEEKDAYS = _words(
    {
        0: "monday mon montag pazartesi",
        1: "tuesday tue tues dienstag sali",
        2: "wednesday wed mittwoch carsamba",
        3: "thursday thu thur thurs donnerstag persembe",
        4: "friday fri freitag cuma",
        5: "saturday sat samstag sonnabend cumartesi",
        6: "sunday sun sonntag pazar",
    }
)
_MONTHS = _words(
    {
        1: "january jan januar janner ocak",
        2: "february feb februar subat",
        3: "march mar marz mart",
        4: "april apr nisan",
        5: "may mai mayis",
        6: "june jun juni haziran",
        7: "july jul juli temmuz",
        8: "august aug agustos",
        9: "september sep sept eylul",
        10: "october oct oktober okt ekim",
        11: "november nov kasim",
        12: "december dec dezember dez aralik",
    }
)
# The hour a part of the day stands for when no other is given.
_PARTS = {
    "morning": 9,
    "noon": 12,
    "afternoon": 15,
    "workday": 17,
    "evening": 19,
    "tonight": 20,
    "night": 22,
    "midnight": 24,
}
# Phrases that say something the word by word reading below would get wrong, longest first.
_PHRASES = tuple(
    (re.compile(rf"\b(?:{phrase})\b"), f" {plain} ")
    for phrase, plain in (
        (r"([ap]) ?\. ?m\b\.?", r"\1m"),
        (r"(?:the )?day after tomorrow|ubermorgen|obur gun|yarindan sonra(?:ki gun)?", "today2"),
        (
            r"(?:an?|1) hour and a half|1 and a half hours?|(?:anderthalb|eineinhalb) stunden",
            "90 m",
        ),
        (r"(?:1 )?bucuk saat", "90 m"),
        (r"(?:a )?half (?:an )?hour|(?:1 )?halben? stunde|yarim saat", "30 m"),
        (r"(?:a )?quarter (?:of an )?hour|(?:1 )?viertelstunde", "15 m"),
        (r"a couple(?: of)?|(?:1 )?paar|birkac", "2"),
        (r"a few|(?:1 )?wenigen?", "3"),
        # Nine thirty. Not before a unit: "in 1 30 minute steps" is nothing.
        (r"(\d|1[0-2]) (15|30|45)(?= (?:am|pm|today|tomorrow|tonight|on)\b|$)", r"\1:\2"),
        (r"later today|today later|spater heute|heute spater", "today"),
        (r"first thing(?: in the morning)?", "morning"),
        (r"end of (?:the )?day|end of (?:the )?workday|eod|feierabend", "workday"),
        (r"mitternachts?|gece yarisi", "midnight"),
        (r"ogleden sonra|nachmittags?", "afternoon"),
        (r"midday|lunch ?time|lunch|mittags?|oglen?|ogleyin", "noon"),
        (r"(?:heute|bugun|today) (?:abend|aksam)|bu aksam", "today evening"),
        (r"heute nacht|bu gece", "today night"),
        (r"heute (?:morgen|fruh)|bu sabah", "today morning"),
        (r"morgen (?:fruh|vormittag)", "tomorrow morning"),
        (r"vormittags?|fruh|sabah(?:leyin)?", "morning"),
        (r"abends?|aksam(?:leyin)?", "evening"),
        (r"nachts?|gece", "night"),
        (r"at night", "night"),
        (r"this (morning|afternoon|evening)", r"today \1"),
        (r"heute|bugun", "today"),
        (r"gestern|dun", "yesterday"),
        (r"yarin|tmrw|tomorow|tommorow|tommorrow", "tomorrow"),
        (
            r"(?:next|nachste[rn]?|kommende[rn]?|gelecek|onumuzdeki) (?:week|woche|hafta)",
            "nextweek",
        ),
        (r"haftaya", "nextweek"),
        (r"(?:next|nachste[rn]?|kommende[rn]?|gelecek|onumuzdeki) (?:month|monat|ay)", "nextmonth"),
        (r"(?:the |this )?weekend|(?:dieses |am )?wochenende|(?:bu )?hafta sonu", "weekend"),
    )
)
_REPEATS = re.compile(
    r"\b(?:every|each|daily|weekly|monthly|yearly|hourly|weekdays|jede[nrsm]?|taglich|wochentlich"
    r"|monatlich|werktags|her|hergun|hafta ici)\b"
)
# What may be left over without changing the meaning.
_FILLER = frozenset(
    "at on in the this coming of by around about um am im den dem der gegen ca saat gunu uhr clock"
    " oclock o and und ve sharp local time please bitte diesen kommenden bu onumuzdeki".split()
)


def _plain(text: str) -> str:
    """Small letters without accents, one space between words and between "9" and "am"."""
    text = str(text).strip().lower().replace("ı", "i").replace("ß", "ss").replace("’", "'")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    # The endings Turkish puts on a time: 9'da, 15:30'a, cuma'ya.
    text = re.sub(r"(?<=\w)'(?:y?[aeiu]|[dt][ae]n?|n?[iu]n|s)\b", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"[,;!?()\"'@]|(?<=[a-z])\.(?![a-z])|(?<=\d)\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def repeats(text: str) -> bool:
    """Whether this names something that comes back ("every Monday"), which is no moment."""
    return bool(_REPEATS.search(_plain(text)))


def _any(words) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


class _Reader:
    """Takes what it understands out of a text; what stays was not understood."""

    def __init__(self, text: str) -> None:
        self.rest = text

    def take(self, pattern: str) -> re.Match[str] | None:
        found = re.search(pattern, self.rest)
        if found:
            self.rest = f"{self.rest[: found.start()]} {self.rest[found.end() :]}"
            self.rest = re.sub(r"\s+", " ", self.rest).strip()
        return found

    def word(self, words: dict[str, int], before: str = "") -> int | None:
        found = self.take(rf"\b{before}(?P<word>{_any(words)})\b")
        return words[found["word"]] if found else None


def parse(text: str, now: float | None = None) -> Moment | None:
    """The moment *text* names, seen from *now*, or None when it isn't fully understood."""
    base = datetime.fromtimestamp(time.time() if now is None else now)
    plain = _plain(text or "")
    if re.fullmatch(r"\d{10}(?:\.\d+)?|\d{13}", plain):
        return Moment(float(plain) / (1000 if len(plain) == 13 else 1))
    if re.fullmatch(r"(?:right )?now|jetzt|sofort|simdi|hemen", plain):
        return Moment(base.timestamp(), kind="offset")
    if not plain or _REPEATS.search(plain):
        return None
    try:
        return _read(plain, base)
    except (ValueError, OverflowError, OSError):
        return None  # the 31st of February, or a year no clock knows


def lasts(text: str, now: float | None = None) -> int:
    """How many days what *text* names has: more than one for next week, a weekend, next month."""
    word = " ".join(w for w in _normal(_plain(text or "")).split() if w not in _FILLER)
    if word == "nextmonth" and (first := parse(word, now)):
        day = datetime.fromtimestamp(first.at)
        return calendar.monthrange(day.year, day.month)[1]
    return {"nextweek": 7, "weekend": 2}.get(word, 1)


def coming(moment: Moment, now: float | None = None) -> Moment:
    """The 5th of January, said in December, is the next one: a model adds the year it was told.

    Only when that is nearer than the one that is over, so that yesterday stays yesterday.
    """
    base = datetime.fromtimestamp(time.time() if now is None else now)
    day = datetime.fromtimestamp(moment.at)
    later = _in_month(day, day.year + 1, day.month)
    if moment.kind == "day" and timedelta(0) <= later - base < base - day:
        return replace(moment, at=later.timestamp())
    return moment


def _normal(plain: str) -> str:
    """Numbers as digits, and one word for what each language says in its own way."""
    plain = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", plain)
    # Twenty-five, fünfundzwanzig, yirmi beş.
    plain = re.sub(rf"\b({_TENS})[ -]?({_ONES})\b", _added, plain)
    plain = re.sub(rf"\b({_ONES})und({_TENS})\b", _added, plain)
    # Turkish "on" is ten, English "on" is not: only a unit behind it tells them apart.
    plain = re.sub(r"\bon (?=(?:dakika|dk|saat|gun|hafta|ay)\b)", "10 ", plain)
    plain = " ".join(_digits(word) for word in plain.split())
    for phrase, meaning in _PHRASES:
        plain = " ".join(phrase.sub(meaning, plain).split())
    return plain


def _read(plain: str, base: datetime) -> Moment | None:
    read = _Reader(plain)
    day = _iso_day(read)
    if day and (
        exact := read.take(r"^t?(\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(z|[+-]\d{2}:?\d{2})?$")
    ):
        return _exact(day, exact)
    read.rest = _normal(read.rest)

    offset = None if day else _offset(read, base)
    if offset and offset[1]:  # minutes or hours from now: nothing can be added to that
        return Moment(offset[0].timestamp(), kind="offset") if _all_read(read) else None
    named = _fitting(read, day) if day else offset[0].date() if offset else _day(read, base)
    part = read.take(rf"\b({'|'.join(_PARTS)})\b")
    clock = _clock(read, part[1] if part else "", bool(named))
    if not _all_read(read) or not (named or clock or part):
        return None
    if offset and not clock and not part:
        return Moment(offset[0].timestamp(), kind="offset")
    if clock is None and part:
        clock = (_PARTS[part[1]] * 60, False)
    if clock is None:
        assert named is not None
        return _day_only(named, base)
    minutes, twice = clock
    if named:
        # "Friday at three" is the afternoon. Nobody asks for three in the morning like that.
        if twice and minutes < 6 * 60:
            minutes += 12 * 60
        moment = _at(named, minutes)
        if isinstance(named, _Weekday):
            if moment <= base:  # "Friday 10:00", said on a Friday evening
                moment += timedelta(days=7)
        elif twice and minutes < 12 * 60 and named == base.date() and moment <= base:
            moment += timedelta(hours=12)
        return Moment(moment.timestamp())
    return Moment(_next(minutes, twice, base).timestamp(), kind="clock")


def _added(number: re.Match[str]) -> str:
    return str(_NUMBERS[number[1]] + _NUMBERS[number[2]])


def _digits(word: str) -> str:
    """ "nine", and "dokuzda" (at nine), as "9"."""
    number = _NUMBERS.get(word) or _NUMBERS.get(re.sub(r"[dt][ae]$", "", word))
    return str(number) if number else word


def _all_read(read: _Reader) -> bool:
    return all(word in _FILLER for word in read.rest.split())


def _at(day: date, minutes: int) -> datetime:
    return datetime(day.year, day.month, day.day) + timedelta(minutes=minutes)


def _next(minutes: int, twice: bool, base: datetime) -> datetime:
    """The next time a clock shows this. "At 5" is five in the afternoon, never in the morning."""
    for days in (0, 1):
        for hours in (0, 12) if twice else (0,):
            moment = _at(base.date() + timedelta(days=days), minutes + hours * 60)
            if moment > base and not (twice and moment.hour < 6):
                return moment
    return _at(base.date() + timedelta(days=1), minutes + (12 * 60 if twice else 0))


def _day_only(day: date, base: datetime) -> Moment:
    if isinstance(day, _Weekday) and day == base.date():
        day += timedelta(days=7)  # "Friday", said on a Friday
    moment = _at(day, MORNING * 60)
    if moment <= base and day == base.date():
        # "Remind me today", in the afternoon.
        moment = min(base + timedelta(hours=1), _at(day, 23 * 60 + 59)).replace(second=0)
    return Moment(moment.timestamp(), timed=False)


def _exact(day: date, clock: re.Match[str]) -> Moment:
    moment = datetime(day.year, day.month, day.day, int(clock[1]), int(clock[2]))
    zone = (clock[3] or "z").replace(":", "")
    if zone == "z" or not int(zone[1:]):
        # A "Z" is meant as decoration: the model is never told the time zone, so it can't have
        # worked out UTC. Taken at its word, "tomorrow at 9" rang at noon in Istanbul.
        return Moment(moment.timestamp())
    ahead = timedelta(hours=int(zone[1:3]), minutes=int(zone[3:])) * (-1 if zone[0] == "-" else 1)
    return Moment((moment - ahead - datetime(1970, 1, 1)).total_seconds())


def _iso_day(read: _Reader) -> date | None:
    found = read.take(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?=\b|t)")
    return date(int(found[1]), int(found[2]), int(found[3])) if found else None


def _offset(read: _Reader, base: datetime) -> tuple[datetime, bool] | None:
    """How far from now, and whether that was in hours or less."""
    unit = _any(_UNITS)
    amount = rf"(?:\d+(?:\.\d+)?|an?) (?:{unit})"
    found = read.take(
        rf"^(?:in |after |nach )?(?:about |etwa |ca )?({amount}(?: (?:and |und |ve )?{amount})*)"
        r"(?: (?:from now|later|sonra|icinde))?(?= |$)"
    )
    if not found:
        return None
    moment, small = base, False
    for number, name in re.findall(rf"(\d+(?:\.\d+)?|an?) ({unit})(?= |$)", found[1]):
        count = 1.0 if number.startswith("a") else float(number)
        kind = _UNITS[name]
        if kind in ("months", "years"):
            months = moment.month - 1 + round(count * (12 if kind == "years" else 1))
            moment = _in_month(moment, moment.year + months // 12, months % 12 + 1)
        elif kind in ("days", "weeks"):
            # On the calendar, not 24 hours: "in 3 days" keeps its hour when the clocks change.
            moment += timedelta(days=round(count * (7 if kind == "weeks" else 1)))
        else:
            seconds = count * {"seconds": 1, "minutes": 60, "hours": 3600}[kind]
            moment, small = datetime.fromtimestamp(moment.timestamp() + seconds), True
    return moment, small


def _in_month(moment: datetime, year: int, month: int) -> datetime:
    """The same day in another month, or its last one: a month from January 31 is February 28."""
    after = date(year + month // 12, month % 12 + 1, 1)
    return moment.replace(year=year, month=month, day=min(moment.day, (after - timedelta(1)).day))


class _Weekday(date):
    """A day named by its weekday: when its time has passed today, the next one is meant."""


def _day(read: _Reader, base: datetime) -> date | None:
    today = base.date()
    if read.take(r"\btoday2\b"):
        return today + timedelta(days=2)
    for word, days in (("today", 0), ("tonight", 0), ("tomorrow", 1), ("yesterday", -1)):
        if read.take(rf"\b{word}\b"):
            if word == "tonight" and not re.search(rf"\b(?:{'|'.join(_PARTS)})\b", read.rest):
                read.rest += " tonight"  # the hour it stands for is still to be read
            return today + timedelta(days=days)
    if dated := _dated(read, today):
        return _fitting(read, dated)
    following = bool(read.take(r"\bnextweek\b"))
    later = bool(re.search(rf"\b(?:next|nachste[nr]?|gelecek) (?:{_any(_WEEKDAYS)})\b", read.rest))
    weekday = read.word(_WEEKDAYS, before=r"(?:next |nachste[nr]? |gelecek )?")
    if weekday is not None:
        # In German "morgen" is tomorrow, but "Freitag morgen" is Friday morning.
        read.rest = re.sub(r"\bmorgens?\b", "morning", read.rest)
        monday = today - timedelta(days=today.weekday())
        found = monday + timedelta(days=weekday + (7 if following else 0))
        if found < today or (later and found == today):
            found += timedelta(days=7)
        return _Weekday(found.year, found.month, found.day)
    if following:
        return today + timedelta(days=7 - today.weekday())
    if read.take(r"\bnextmonth\b"):
        return _in_month(base.replace(day=1), today.year + today.month // 12, today.month % 12 + 1)
    if read.take(r"\bweekend\b"):
        return today + timedelta(days=(5 - today.weekday()) % 7)
    if read.take(r"\bmorgen\b"):
        return today + timedelta(days=1)
    return None


def _fitting(read: _Reader, day: date) -> date:
    """*day*, when the weekday beside it is the right one. Models get that wrong, and then nobody
    knows which of the two was meant."""
    weekday = read.word(_WEEKDAYS)
    if weekday is not None and weekday != day.weekday():
        raise ValueError("the date is another day of the week")
    return day


def _dated(read: _Reader, today: date) -> date | None:
    """ "26 December", "Dec 26th, 2026", "26.12.", "12/26/2026"."""
    month = _any(_MONTHS)
    ordinal = r"(?: (?:st|nd|rd|th))?"
    year = r"(?: (\d{4}))?"
    if found := read.take(rf"\b(\d{{1,2}}){ordinal} (?:of )?({month}){year}(?= |$)"):
        day, number, full = int(found[1]), _MONTHS[found[2]], found[3]
    elif found := read.take(rf"\b({month}) (\d{{1,2}}){ordinal}{year}(?= |$)(?! ?:)"):
        day, number, full = int(found[2]), _MONTHS[found[1]], found[3]
    elif found := read.take(
        r"(?<!um )(?<!at )(?<!saat )\b(\d{1,2})\.(\d{1,2})(?:\.(\d{4}|\d{2}))?(?= |$)"
    ):
        day, number, full = int(found[1]), int(found[2]), found[3]
        if number > 12:  # 15.30 is a time
            read.rest = f"{found[0]} {read.rest}".strip()
            return None
    elif found := read.take(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?(?= |$)"):
        first, second, full = int(found[1]), int(found[2]), found[3]
        if first <= 12 and second <= 12 and first != second:
            raise ValueError("3/4 is March 4 for some and 3 April for others")
        day, number = (second, first) if second > 12 else (first, second)
    elif found := read.take(r"\b(?:on )?the (\d{1,2}) (?:st|nd|rd|th)\b"):
        day, number, full = int(found[1]), today.month, None
        if day < today.day:
            number = today.month % 12 + 1
    else:
        return None
    if full:
        return date(int(full) + (2000 if len(full) == 2 else 0), number, day)
    # The next one. For the 29th of February that can be eight years away.
    for ahead in range(9):
        this = today.year + ahead
        if (number, day) == (2, 29) and not calendar.isleap(this):
            continue
        if (then := date(this, number, day)) >= today:
            return then
    return None


def _clock(read: _Reader, part: str, has_day: bool) -> tuple[int, bool] | None:
    """Minutes since midnight, and whether it could also be twelve hours later."""
    before = r"(?:(?:at|um|saat|gegen|around|by) )?"
    half = 0
    if found := read.take(
        rf"\b{before}(?:half past|(?P<halb>halb)|(?P<q>quarter past|viertel nach)|(?P<to>quarter to|viertel vor)) (\d{{1,2}})(?= |$)"
    ):
        half = -30 if found["halb"] else 15 if found["q"] else -15 if found["to"] else 30
        hour, minute, suffix, written = int(found[4]), 0, "", False
    elif found := read.take(rf"\b{before}(\d{{1,2}}) bucuk(?:ta)?\b"):
        hour, minute, suffix, half, written = int(found[1]), 0, "", 30, False
    elif found := read.take(
        rf"\b{before}(\d{{1,2}})[:.](\d{{2}})(?::\d{{2}})?(?: (am|pm|uhr|h))?(?= |$)"
    ):
        hour, minute, suffix = int(found[1]), int(found[2]), found[3] or ""
        written = found[1][0] == "0"
    elif found := read.take(rf"\b{before}(\d{{1,2}}) (am|pm)(?= |$)"):
        hour, minute, suffix, written = int(found[1]), 0, found[2], False
    elif found := read.take(rf"\b{before}(\d{{1,2}}) (uhr|h|o ?clock)(?: (\d{{1,2}}))?(?= |$)"):
        hour, minute, suffix, written = int(found[1]), int(found[3] or 0), "", False
    elif found := read.take(r"\b(?:at|um|saat|gegen|around|by) (\d{1,2})(?= |$)"):
        hour, minute, suffix, written = int(found[1]), 0, "", found[1][0] == "0"
    elif has_day or part or read.rest.isdigit():
        found = read.take(r"(?:^| )(\d{1,2})(?= |$)")
        if not found:
            return None
        hour, minute, suffix, written = int(found[1]), 0, "", found[1][0] == "0"
    else:
        return None
    if hour > 24 or minute > 59 or (suffix in ("am", "pm") and not 1 <= hour <= 12):
        raise ValueError("no such time")
    if suffix in ("am", "pm"):
        return (hour % 12 + (12 if suffix == "pm" else 0)) * 60 + minute, False
    if part:
        if part == "tonight" and hour < 5:
            hour += 24
        elif part in ("afternoon", "evening", "tonight", "workday") and hour < 12:
            hour += 12
        elif part == "noon" and hour < 6:
            hour += 12
        elif part in ("night", "midnight"):
            # Eleven at night is today, two at night is after midnight.
            hour += 12 if 6 <= hour <= 12 else 24 if hour < 6 else 0
        return hour * 60 + minute + half, False
    exact = written or hour == 0 or hour > 12 or (has_day and minute > 0)
    return hour * 60 + minute + half, not exact and hour < 12


_EVERY = r"(?:every|each|jede[nrsm]?|her)"
_NAMED_DAYS = rf"(?:{_any(_WEEKDAYS)})(?:s|l[ae]ri?)?"


@dataclass(frozen=True)
class Repeat:
    """Days of the week (0 is Monday) and the minutes after midnight."""

    days: tuple[int, ...]
    minutes: int
    # False when only days were named, and the time is the one that stands for a morning.
    timed: bool = field(default=True, compare=False)

    @property
    def clock(self) -> str:
        return f"{self.minutes // 60:02d}:{self.minutes % 60:02d}"

    def _on(self, day: date) -> float:
        return datetime(day.year, day.month, day.day, *divmod(self.minutes, 60)).timestamp()

    def after(self, moment: float) -> float:
        """The first time it comes round after *moment*."""
        first = datetime.fromtimestamp(moment).date()
        days = (first + timedelta(days=ahead) for ahead in range(8))
        return min(
            at for day in days if day.weekday() in self.days and (at := self._on(day)) > moment
        )

    def before(self, moment: float) -> float:
        """The last time it came round, up to *moment*."""
        first = datetime.fromtimestamp(moment).date()
        days = (first - timedelta(days=back) for back in range(8))
        return max(
            at for day in days if day.weekday() in self.days and (at := self._on(day)) <= moment
        )


def parse_repeat(text: str) -> Repeat | None:
    """ "every weekday at 8", "daily 21:00", "mondays and thursdays at 10", or None."""
    read = _Reader(re.sub(r"\bjeden morgen\b", "every morning", _plain(text or "")))
    read.rest = re.sub(
        r"\b(?:hafta ici|is gunu|werktags?|work(?:ing )?days?)\b", "weekday", read.rest
    )
    read.rest = re.sub(r"\b(?:weekends|hafta sonlari)\b", "every weekend", read.rest)
    read.rest = _normal(read.rest)
    days: tuple[int, ...]
    if read.take(
        rf"\b(?:{_EVERY} |on )?weekdays?\b"
        r"|\b(?:monday|mon|montag|pazartesi) ?(?:to|through|bis|-) ?(?:friday|fri|freitag|cuma)\b"
    ):
        days = (0, 1, 2, 3, 4)
    elif read.take(rf"\b{_EVERY} weekend\b"):
        days = (5, 6)
    elif found := read.take(
        rf"\b{_EVERY} {_NAMED_DAYS}(?: (?:(?:and|und|ve|{_EVERY}) )*{_NAMED_DAYS})*(?= |$)"
        rf"|\b(?:on |weekly on |weekly )?{_NAMED_DAYS}(?: (?:(?:and|und|ve) )?{_NAMED_DAYS})*(?= |$)"
    ):
        names = re.findall(rf"\b({_any(_WEEKDAYS)})(?:s|l[ae]ri?)?\b", found[0])
        single = not re.search(rf"\b{_EVERY}\b|weekly|s$|l[ae]ri?$", found[0])
        if len(names) == 1 and single:
            return None  # "Friday at 3" is one Friday
        days = tuple(sorted({_WEEKDAYS[name] for name in names}))
    elif read.take(rf"\b(?:{_EVERY} (?:single )?(?:day|tag|gun)|daily|everyday|taglich|hergun)\b"):
        days = tuple(range(7))
    elif read.take(rf"\b{_EVERY}\b(?= (?:{'|'.join(_PARTS)})\b)"):
        days = tuple(range(7))
    else:
        return None
    try:
        part = read.take(rf"\b({'|'.join(_PARTS)})\b")
        clock = _clock(read, part[1] if part else "", True)
    except ValueError:
        return None
    if not _all_read(read):
        return None
    if clock is None:
        minutes = (_PARTS[part[1]] if part else MORNING) * 60
    else:
        minutes = clock[0] + (12 * 60 if clock[1] and clock[0] < 5 * 60 else 0)
    return Repeat(days, minutes % (24 * 60), timed=bool(clock or part))


# What has to be in a piece of a sentence before it counts as its time: "Read chapter 9" and
# "Wait 5 minutes" hold numbers, not times.
_SAYS_WHEN = re.compile(
    r"\d[:.]\d\d|\d ?(?:am|pm|uhr)\b|\b(?:at|um|saat|gegen) \d|^(?:in|nach) \S+|\b(?:sonra|from now|later)$"
    r"|\b(?:tomorrow|tonight|today|today2|noon|midnight)\b|\b\d{4}-\d"
    r"|^(?:on|by|next|this|am|nachste[nr]?|kommende[nr]?|bu|gelecek|every|each|jede[nrsm]?|her|daily)\b"
)
_DANGLING = frozenset(
    "for before until till about from to of the a on in at fur bis vor von zu".split()
)


def split(text: str, now: float | None = None) -> tuple[str, str]:
    """A sentence apart from the time in it: ("Call mum", "tomorrow at 9"), or (text, "").

    A small model puts the time in the text of the reminder, and people type it that way.
    """
    words = str(text).split()
    for size in range(len(words) - 1, 0, -1):
        for phrase, rest in (
            (words[-size:], words[:-size]),
            (words[:size], words[size:]),
        ):
            said = " ".join(phrase)
            if not _SAYS_WHEN.search(_normal(_plain(said))):
                continue
            if parse(said, now) is None and parse_repeat(said) is None:
                continue
            if _plain(rest[-1]) in _DANGLING:
                return str(text), ""  # "Prepare for tomorrow": the day belongs to the sentence
            return " ".join(rest).strip(" ,;:-"), said.strip(" ,;.")
    return str(text), ""


def say_repeat(days, clock: str) -> str:
    """ "every weekday at 08:00"."""
    days = sorted({int(day) for day in days})
    if len(days) == 7:
        named = "day"
    elif days == [0, 1, 2, 3, 4]:
        named = "weekday"
    else:
        names = [_DAY_NAMES[day] for day in days]
        named = " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)
    return f"every {named} at {clock}"


def clock(at: float) -> str:
    return f"{datetime.fromtimestamp(at):%H:%M}"


def say_now() -> str:
    """ "Friday 2026-12-25 17:27". The model is told the date, but not the hour: that would change its
    instructions with every message, and a local model reads the whole chat again then."""
    now = datetime.now()
    return f"{_DAY_NAMES[now.weekday()]} {now:%Y-%m-%d %H:%M}"


def say(at: float, now: float | None = None, *, timed: bool = True, fixed: bool = False) -> str:
    """ "tomorrow at 09:00", "on Friday 1 January at 15:00": what a person and a model both read.

    *fixed* is for what is read again on another day, when "tomorrow" is no longer right.
    """
    base = datetime.fromtimestamp(time.time() if now is None else now)
    moment = datetime.fromtimestamp(at)
    days = (moment.date() - base.date()).days
    if days in (-1, 0, 1) and not fixed:
        day = ("yesterday", "today", "tomorrow")[days + 1]
    else:
        day = f"on {_DAY_NAMES[moment.weekday()]} {moment.day} {_MONTH_NAMES[moment.month - 1]}"
        if moment.year != base.year and not -60 < days < 60:
            day += f" {moment.year}"
    return f"{day} at {moment:%H:%M}" if timed else day


# Not strftime's: those follow the language of Windows, and the rest of the sentence is English.
_DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTH_NAMES = (
    "January February March April May June July August September October November December"
).split()
