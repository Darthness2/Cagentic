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
# When a part of the day is over. Until then "this evening", said at eight, still lies ahead.
_PART_ENDS = {
    "morning": 12,
    "noon": 14,
    "afternoon": 18,
    "workday": 18,
    "evening": 23,
    "tonight": 24,
    "night": 24,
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
            r"(?:next|nachstes|kommendes) (?:weekend|wochenende)|(?:gelecek|onumuzdeki) hafta sonu",
            "nextweekend",
        ),
        (
            r"(?:next|coming|nachste[rn]?|kommende[rn]?|gelecek|onumuzdeki) (?:week|woche|hafta)",
            "nextweek",
        ),
        (r"haftaya", "nextweek"),
        (
            r"(?:next|coming|nachste[rn]?|kommende[rn]?|gelecek|onumuzdeki) (?:month|monat|ay)",
            "nextmonth",
        ),
        (r"(?:next|nachstes|kommendes|gelecek|onumuzdeki) (?:year|jahr|yil)", "nextyear"),
        (r"(?:the |this )?weekend|(?:dieses |am )?wochenende|(?:bu )?hafta sonu", "weekend"),
        (r"monatsende|ay sonu", "endof month"),
        (r"jahresende|yil sonu", "endof year"),
        (r"woche|hafta|eow", "week"),
        (r"monate?s?|ay", "month"),
        (r"jahr(?:es)?|yil", "year"),
        (r"(?:the )?end of(?: the| this)?|ende(?: des| der| dieses| dieser)?", "endof"),
        (r"new years? eve|silvester|yilbasi gecesi", "31 december"),
        (r"new years? day|new year|neujahr|yilbasi", "1 january"),
        (r"christmas eve|heiligabend", "24 december"),
        (r"christmas(?: day)?|xmas|weihnachten", "25 december"),
        (r"halloween", "31 october"),
        (r"valentines? day|valentinstag|sevgililer gunu", "14 february"),
    )
)
_REPEATS = re.compile(
    r"\b(?:every|each|daily|weekly|monthly|yearly|hourly|weekdays|jede[nrsm]?|taglich|wochentlich"
    r"|monatlich|werktags|her|hergun|hafta ici)\b"
)
# What may be left over without changing the meaning.
_FILLER = frozenset(
    "at on in the this coming of by around about um am im den dem der gegen ca saat gunu uhr clock"
    " oclock o and und ve sharp local time please bitte diesen kommenden bu onumuzdeki"
    " diese dieser dieses".split()
)


def _plain(text: str) -> str:
    """Small letters without accents, one space between words and between "9" and "am"."""
    text = str(text).strip().lower().replace("ı", "i").replace("ß", "ss").replace("’", "'")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    # The endings Turkish puts on a time: 9'da, 15:30'a, cuma'ya.
    text = re.sub(r"(?<=\w)'(?:y?[aeiu]|[dt][ae]n?|n?[iu]n|s)\b", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b", r"\1/\2/\3", text)
    text = re.sub(r"\b(at|um|saat|\d{4}-\d\d-\d\d) ([01]\d|2[0-3])([0-5]\d)\b", r"\1 \2:\3", text)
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
    plain = re.sub(r"^(?:\+ ?|pt(?=\d))", "in ", _plain(text or ""))  # "+30m", and "PT30M"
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


def period(text: str, now: float | None = None) -> tuple[date, int] | None:
    """The first day and the number of days in what is more than one of them: "this week",
    "the last 5 days", "March 2027". None for a day, and for anything else."""
    today = datetime.fromtimestamp(time.time() if now is None else now).date()
    plain = _normal(_plain(text or "")).split()
    words = " ".join(word for word in plain if word == "coming" or word not in _FILLER)
    monday = today - timedelta(days=today.weekday())
    weeks = {"week": 0, "nextweek": 7, "weekend": 5, "nextweekend": 12}
    if words in weeks:
        return monday + timedelta(days=weeks[words]), 2 if words.endswith("weekend") else 7
    this = today.year * 12 + today.month - 1  # the months, counted through
    if words in ("month", "nextmonth"):
        return _whole_month(this + (words != "month"))
    if words in ("year", "nextyear") or re.fullmatch(r"20\d\d", words):
        year = int(words) if words.isdigit() else today.year + (words != "year")
        return date(year, 1, 1), 365 + calendar.isleap(year)
    if (found := re.fullmatch(r"(20\d\d)[-/](\d{1,2})", words)) and 1 <= int(found[2]) <= 12:
        return _whole_month(int(found[1]) * 12 + int(found[2]) - 1)
    if found := re.fullmatch(rf"({_any(_MONTHS)})(?: (20\d\d))?", words):
        month = _MONTHS[found[1]] - 1
        if found[2]:
            return _whole_month(int(found[2]) * 12 + month)
        # The nearest one: in December, March is ahead and November has just been.
        ahead = (month - this) % 12
        return _whole_month(this + (ahead if ahead < 7 else ahead - 12))
    if found := re.fullmatch(rf"(?:({_BACK})|(?:{_ON}))(?: (\d+))? ({_any(_UNITS)})", words):
        unit, count, over = _UNITS[found[3]], int(found[2] or 1), bool(found[1])
        if over and not found[2] and unit == "weeks":
            return monday - timedelta(days=7), 7
        if over and not found[2] and unit == "months":
            return _whole_month(this - 1)
        if days := count * {"days": 1, "weeks": 7, "months": 30, "years": 365}.get(unit, 0):
            return today - timedelta(days=days if over else 0), days + over
    return None


_BACK = r"last|past|previous|letzte[nrs]?|vergangene[nrs]?|gecen|son"
_ON = r"next|coming|following|nachste[nrs]?|kommende[nrs]?|gelecek"


def _whole_month(number: int) -> tuple[date, int]:
    year, month = divmod(number, 12)
    return date(year, month + 1, 1), calendar.monthrange(year, month + 1)[1]


def coming(moment: Moment, now: float | None = None) -> Moment:
    """The 5th of January, said in December, is the next one: a model adds the year it was told.

    Only when that is nearer than the one that is over, so that yesterday stays yesterday.
    """
    base = datetime.fromtimestamp(time.time() if now is None else now)
    day = datetime.fromtimestamp(moment.at)
    later = _in_month(day, day.year + 1, day.month)
    if not moment.timed and later.date() == base.date():
        # Today, with last year's year: its morning was over, so it stayed a year in the past.
        later = _some_time(later.date(), base)
    if moment.kind == "day" and timedelta(0) <= later - base < base - day:
        return replace(moment, at=later.timestamp())
    return moment


_BETWEEN = re.compile(r"\s*(?:[-\u2013\u2014]|\b(?:to|until|till|bis|and|und)\b)\s*", re.I)
_FROM = re.compile(r"\b(?:from|between|von|vom|zwischen)\b", re.I)


def from_to(text: str, now: float | None = None) -> tuple[str, str] | None:
    """ "Thursday 14:00-15:00", "10 to 14 January" as two times, or None for one."""
    if parse(text, now):
        return None
    for cut in _BETWEEN.finditer(text):
        first, last = _FROM.sub("", text[: cut.start()]).strip(), text[cut.end() :].strip()
        half = re.search(r"\b[ap]\.?m\b", last, re.I)
        # "2-3pm" is two in the afternoon, "11-1pm" is not eleven at night.
        halves = [first] if not half or re.search(r"[ap]\.?m\b", first, re.I) else ["pm", "am"]
        tries = []
        for part in halves:
            begin = first if part == first else f"{first} {part}"
            end = last
            if begin.isdigit() and (whole := parse(end, now)) and not whole.timed:
                begin = re.sub(r"\d{1,2}", begin, end, count=1)  # the 10th of that month
            one = parse(begin, now)
            if one and not one.timed and end.isdigit():
                end = re.sub(r"\d{1,2}(?!.*\d)", end, begin, count=1)
            other = parse(end, one.at if one else now)
            if one and other and one.kind == "clock" and other.kind == "day" and other.timed:
                begin = f"{datetime.fromtimestamp(other.at):%Y-%m-%d} {begin}"  # the day came last
                one = parse(begin, now)
            if one and other and one.timed == other.timed and 0 < other.at - one.at:
                tries.append((other.at - one.at, begin, end))
        if tries:
            return min(tries)[1:]
    return None


_SHIFT = re.compile(
    r"(?:by )?(?P<by>.+?) (?:(?P<on>later|spater|sonra|after)|earlier|sooner|before|fruher|once)"
    r"|\+ ?(?P<plus>.+)"
)


def shifted(text: str, at: float) -> float | None:
    """*at* moved by what *text* says, "an hour later" or "2 days earlier", or None for any other."""
    found = _SHIFT.fullmatch(_plain(text or ""))
    by = parse(f"in {found['by'] or found['plus']}", at) if found else None
    if by is None or by.kind != "offset":
        return None
    if found and (found["on"] or found["plus"]):
        return by.at
    # On the clock on the wall: a day earlier is the same hour, also when the clocks change.
    return (datetime.fromtimestamp(at) - timedelta(seconds=round(by.at - at))).timestamp()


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
    if day and re.fullmatch(r"\d{1,2}:\d\d ?- ?\d{1,2}:\d\d", read.rest):
        return None  # "2027-01-07 14:00-15:30" is from when to when, and no time zone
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
        if named == base.date():
            begun = base.hour * 60 + base.minute
            ends = _PART_ENDS.get(part[1], 0) * 60 - 1
            if clock[0] <= begun < ends:
                clock = (min(begun + 60, ends), False)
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
    return Moment(_some_time(day, base).timestamp(), timed=False)


def _some_time(day: date, base: datetime) -> datetime:
    """When something is due on a day that was named without a time."""
    moment = _at(day, MORNING * 60)
    if moment <= base and day == base.date():
        # "Remind me today", in the afternoon.
        moment = min(base + timedelta(hours=1), _at(day, 23 * 60 + 59)).replace(second=0)
    return moment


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
    today, month = base.date(), _any(_MONTHS)
    if read.take(r"\btoday2\b"):
        return today + timedelta(days=2)
    if whole := read.take(
        rf"\bendof ((?:next)?(?:week|month|year)|(?:{month})(?: 20\d\d)?|20\d\d(?:-\d\d)?)(?= |$)"
    ):
        span = period(whole[1], base.timestamp())
        assert span is not None
        ends = span[0] + timedelta(days=span[1] - 1)
        if whole[1].endswith("week") and ends - timedelta(days=2) >= today:
            ends -= timedelta(days=2)  # the end of a week of work
        return ends if ends >= today else ends.replace(year=ends.year + 1)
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
    if read.take(r"\bnextyear\b"):
        return date(today.year + 1, 1, 1)
    if read.rest != "may" and (
        named := read.take(
            rf"\b(?:({month})(?: (20\d\d))?|(20\d\d)[-/](\d{{1,2}})|(20\d\d))(?= |$)"
        )
    ):
        # "In April" is its first day, or today when it has begun.
        number = _MONTHS[named[1]] if named[1] else int(named[4] or 1)
        year = int(named[2] or named[3] or named[5] or today.year + (number < today.month))
        if named[5] and year <= today.year:
            return None  # "in 2008" is what somebody reads about, and no time to be reminded at
        day = date(year, number, 1)
        return today if (day.year, day.month) == (today.year, today.month) else day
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


def _of_cron(minute: str, hour: str, on: str) -> Repeat | None:
    """ "0 8 * * 1-5": how a model that knows servers writes a time that comes back."""
    days: set[int] = set(range(7)) if on == "*" else set()
    for part in re.split(r"[. ]", on) if on != "*" else ():  # between numbers, "," is "." by now
        ends = [
            _WEEKDAYS.get(end, int(end) - 1 if end.isdigit() else None) for end in part.split("-")
        ]
        if None in ends or len(ends) > 2:
            return None
        first, last = int(ends[0] or 0) % 7, int(ends[-1] or 0) % 7
        days |= {day % 7 for day in range(first, last + 1 + (7 if last < first else 0))}
    if int(minute) > 59 or int(hour) > 23:
        return None
    return Repeat(tuple(sorted(days)), int(hour) * 60 + int(minute))


def parse_repeat(text: str) -> Repeat | None:
    """ "every weekday at 8", "daily 21:00", "mondays and thursdays at 10", or None."""
    plain = _plain(text or "")
    if cron := re.fullmatch(r"(\d{1,2}) (\d{1,2}) \* \* (\*|[0-7a-z][0-7a-z. -]*)", plain):
        return _of_cron(*cron.groups())
    plain = re.sub(rf"(?<=[a-z])/(?=(?:{_any(_WEEKDAYS)})\b)", " ", plain)
    read = _Reader(re.sub(r"\bjeden morgen\b", "every morning", plain))
    read.rest = re.sub(
        r"\b(?:hafta ici|is gunu|werktags?|work(?:ing )?days?)\b", "weekday", read.rest
    )
    read.rest = re.sub(r"\b(?:weekends|hafta sonlari)\b", "every weekend", read.rest)
    read.rest = re.sub(r"\b(?:every|each|once a|once every) week on\b", "weekly on", read.rest)
    read.rest = re.sub(r"\b(morning|afternoon|evening|night)s\b", r"\1", read.rest)
    read.rest = _normal(read.rest)
    days: tuple[int, ...]
    if read.take(
        rf"\b(?:{_EVERY} |on )?weekdays?\b"
        r"|\b(?:monday|mon|montag|pazartesi) ?(?:to|through|bis|-) ?(?:friday|fri|freitag|cuma)\b"
    ):
        days = (0, 1, 2, 3, 4)
        read.take(rf"\b{_EVERY} (?:day|tag|gun)\b")  # "hafta içi her gün"
    elif found := read.take(
        rf"\b(?:{_EVERY} )?({_any(_WEEKDAYS)}) ?(?:to|through|bis|-) ?({_any(_WEEKDAYS)})\b"
    ):
        first, last = _WEEKDAYS[found[1]], _WEEKDAYS[found[2]]
        days = tuple(sorted({day % 7 for day in range(first, last + 1 + 7 * (last < first))}))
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
            if period(said, now):
                continue  # "Ask Ben about the trip in March" is not for the first of March
            if rest[-1].isdigit() and re.match(r"(?:am|pm|uhr)\b", said, re.I):
                return str(text), ""  # "at 8 am and 8 pm" are two, and "8" belongs to the first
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
