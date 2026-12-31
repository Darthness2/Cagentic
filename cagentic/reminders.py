"""Persistent reminders — to-dos that survive across sessions.

Stored as a single JSON list at ~/.config/cagentic/reminders.json. Each
reminder has an id, text, optional due timestamp, and status. Differs from
state.todos (which is per-session scratch): these are meant to live for
days/weeks until you mark them done.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import stat
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeVar

from . import storage, when
from .config import config_dir
from .fmt import fmt_left, status_mark

_T = TypeVar("_T")
# Set by every change, so that what rings them doesn't sleep past a reminder for half a minute
# from now.
changed = threading.Event()
OPEN = ("pending", "snoozed")
# What a model calls the states of a reminder. Anything it made up was stored as it came, and a
# "completed" reminder went on ringing.
STATUSES = {
    word: status
    for status, words in {
        "pending": "pending open active todo new",
        "done": "done completed complete finished ticked",
        "snoozed": "snoozed snooze postponed",
        "cancelled": "cancelled canceled deleted removed",
    }.items()
    for word in words.split()
}


def _path() -> Path:
    return config_dir() / "reminders.json"


def _new_id() -> str:
    return "r" + secrets.token_hex(4)


@dataclass
class Reminder:
    id: str
    text: str
    status: str = "pending"  # pending | done | snoozed | cancelled
    due_at: float | None = None  # unix timestamp; None = no specific time
    tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    # {"days": [0, 1], "time": "09:00"} for one that comes back, 0 being Monday. due_at is then
    # the next time, or the last one while nobody has ticked it off.
    repeat: dict | None = None

    def to_dict(self) -> dict:
        stored = asdict(self)
        if not self.repeat:
            # A version before this field leaves out a reminder that has it.
            del stored["repeat"]
        return stored

    def rhythm(self) -> when.Repeat | None:
        try:
            hour, minute = str((self.repeat or {})["time"]).split(":")
            days = tuple(int(day) for day in (self.repeat or {})["days"] if 0 <= int(day) <= 6)
            return when.Repeat(days, int(hour) * 60 + int(minute)) if days else None
        except (TypeError, KeyError, ValueError):
            return None

    def short(self) -> str:
        mark = status_mark(self.status)
        tags = f"  [{','.join(self.tags)}]" if self.tags else ""
        due = self.due()
        return f"  [{mark}] {self.id}  {self.text}{tags}{f'  ({due})' if due else ''}"

    def due(self) -> str:
        """When it rings, in words, or "" for one that doesn't."""
        if not self.due_at or self.status not in OPEN:
            return ""
        now = time.time()
        if rhythm := self.rhythm():
            often = when.say_repeat(rhythm.days, rhythm.clock)
            if self.due_at > now:
                return f"{often}, next {when.say(self.due_at)}"
            return f"{often}, last {when.say(max(self.due_at, rhythm.before(now)))}"
        if self.due_at < now:
            return f"overdue: it was due {when.say(self.due_at)}"
        left = self.due_at - now
        return when.say(self.due_at) + (f", in {fmt_left(left)}" if left < 86400 else "")


def _read(raw: object) -> list[Reminder]:
    known = {f.name for f in fields(Reminder)}
    out: list[Reminder] = []
    for item in raw if isinstance(raw, list) else []:
        try:
            # Without what a newer version added: the whole reminder used to be left out, and
            # the next change wrote the list back without it.
            one = Reminder(**{k: v for k, v in item.items() if k in known})
        except (TypeError, AttributeError):
            continue
        one.due_at = _moment(one.due_at)
        out.append(one)
    return out


def _moment(value: object) -> float | None:
    """A time as it stands in the file, or None. People edit that file, and "2026-03-05 09:00" where
    a number belongs kept the app from opening."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip()).timestamp()
        except (ValueError, OverflowError, OSError):
            return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return float(value) if 0 < value < 4e9 else None  # 4e9: the year 2096


def _stored_file() -> object:
    try:
        return json.loads(_path().read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return []


def _load_all() -> list[Reminder]:
    stored = storage.get("reminders", "all")
    if not isinstance(stored, list):
        stored = _stored_file()
    return _read(stored)


def _edit(change: Callable[[list[Reminder]], _T]) -> _T:
    """Read the list, change it and write it back in one step.

    The app and the terminal are two programs on one list. Each wrote back the whole list it had
    read a moment before, without what the other one had added in between.
    """
    results: list[_T] = []
    written: list[dict] = []

    def rows(stored: str | None) -> list[tuple[str, str, float]]:
        try:
            rems = _read(json.loads(stored) if stored is not None else _stored_file())
        except json.JSONDecodeError:
            rems = _read(_stored_file())
        results.append(change(rems))
        written[:] = [r.to_dict() for r in rems]
        return [("all", json.dumps(written, ensure_ascii=False), time.time())]

    storage.edit("reminders", "all", rows)
    _write_file(written)
    changed.set()
    return results[0]


def _write_file(rems: list[dict]) -> None:
    """The copy an older version reads."""
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rems, indent=2), encoding="utf-8")
    tmp.replace(p)
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def add(
    text: str,
    *,
    due_at: float | None = None,
    tags: list[str] | None = None,
    repeat: dict | None = None,
) -> Reminder:
    r = Reminder(
        id=_new_id(), text=text.strip(), due_at=due_at, tags=list(tags or []), repeat=repeat
    )

    def change(rems: list[Reminder]) -> Reminder:
        for known in rems:
            # A model that repeats its call would have it ring twice.
            if known.status in OPEN and known.text.casefold() == r.text.casefold():
                if known.repeat == repeat and abs((known.due_at or 0) - (due_at or 0)) < 60:
                    return known
        rems.append(r)
        return r

    return _edit(change)


def time_of(said: str) -> tuple[float, dict | None]:
    """When *said* is, and the days it comes back on. ValueError says what is wrong with it."""
    if rhythm := when.parse_repeat(said):
        return rhythm.after(time.time()), {"days": list(rhythm.days), "time": rhythm.clock}
    if when.repeats(said):
        raise ValueError(
            f"a reminder can't repeat like '{said}'. It can come back on days of the week: "
            "'every day at 21:00', 'every weekday at 8:30', 'every monday at 9:00'"
        )
    moment = when.parse(said)
    if moment is None:
        raise ValueError(
            f"no time could be read from '{said}'. Write it as YYYY-MM-DD HH:MM, "
            "'friday 15:00' or 'in 2 hours'"
        )
    moment = when.coming(moment)
    if moment.at < time.time() - 60:
        raise ValueError(f"'{said}' is {when.say(moment.at).removeprefix('on ')}, which is over")
    return moment.at, None


def moved(known: Reminder, said: str) -> tuple[float, dict | None]:
    """The new time of a reminder, and its new days when it comes back. What isn't said stays.

    "Make it 10:00" about the one on Friday set it to ten in the evening of today, "Monday" lost
    its hour, and one that comes back every day at nine rang at ten once.
    """
    now, old, rhythm = time.time(), known.due_at, known.rhythm()
    if new := when.parse_repeat(said):
        clock = rhythm.clock if rhythm else when.clock(old) if old else ""
        if clock and not new.timed:
            new = when.parse_repeat(f"{said} at {clock}") or new
        return new.after(now), {"days": list(new.days), "time": new.clock}
    if old and (at := when.shifted(said, max(old, now))):
        if at <= now:
            raise ValueError(f"'{said}' would be {when.say(at).removeprefix('on ')}, which is over")
        return at, None
    moment = when.parse(said)
    if moment is None or moment.kind == "offset" or not old:
        return time_of(said)
    if rhythm and moment.kind == "clock":
        new = when.parse_repeat(f"every day at {said}")
        if new and new.timed:
            new = when.Repeat(rhythm.days, new.minutes)
            return new.after(now), {"days": list(new.days), "time": new.clock}
    if moment.kind == "clock" or not moment.timed:
        day, clock = (old, said) if moment.kind == "clock" else (moment.at, when.clock(old))
        there = when.parse(f"{datetime.fromtimestamp(day):%Y-%m-%d} {clock}")
        if there and there.at > now:
            return there.at, None
    return time_of(said)


def _same_time(first: str, second: str) -> bool:
    one, other = when.parse(first), when.parse(second)
    if one and other:
        return abs(one.at - other.at) < 60
    rhythm = when.parse_repeat(first)
    return rhythm is not None and rhythm == when.parse_repeat(second)


def apart(text: str, said: str) -> tuple[str, str]:
    """What to remind of, and when, for a reminder that has its time in the sentence as well."""
    rest, phrase = when.split(text)
    if phrase and not said:
        text, said = rest, phrase
    elif phrase:
        both = f"{said} {phrase}"  # "tomorrow", and "Call the dentist at 3pm"
        if when.parse(both) or when.parse_repeat(both):
            text, said = rest, both
        elif _same_time(said, phrase):
            text = rest  # "tomorrow" would be wrong by the time it is read
    return text, said


def add_said(text: str, said: str = "", *, tags: list[str] | None = None) -> Reminder:
    """A new reminder the way somebody put it.

    ValueError when its time isn't clear: saved without one it never rang, and the person had been
    told it was set.
    """
    text, said = apart(text, said)
    due_at, repeat = time_of(said) if said else (None, None)
    return add(thing(text), due_at=due_at, tags=tags, repeat=repeat)


_ASKED = re.compile(
    r"(?:(?i:please )?(?i:remind) (?:me|the user|user|him|her|them)(?: (?:to|that|about))?|to) (?=\w)"
)


def thing(text: str) -> str:
    """What to do, out of "Remind me to call the bank.": that is how a small model passes it on, and
    how the reminder then rang. The same one told twice is one, whichever way."""
    text = " ".join(text.split())
    said = _ASKED.sub("", text, count=1) if _ASKED.match(text) else text
    said = said[:1].upper() + said[1:] if said != text and text[:1].isupper() else said
    return said[:-1] if said.endswith(".") and not said.endswith("..") else said


def _match(rems: list[Reminder], rid: str) -> Reminder | None:
    """Find the one reminder `rid` identifies, or None.

    An exact id always wins. A prefix is accepted only when it is unambiguous:
    ids all start with "r", so a short prefix like "r" or "r1" can match several
    reminders, and acting on "the first one" silently hit the wrong entry.
    Nor may an empty id match anything: every id starts with "", so it changed
    the first reminder and deleted all of them.
    """
    if not rid:
        return None
    for r in rems:
        if r.id == rid:
            return r
    hits = [r for r in rems if r.id.startswith(rid)]
    return hits[0] if len(hits) == 1 else None


def get(rid: str) -> Reminder | None:
    return _match(_load_all(), rid)


def update(rid: str, **changes) -> Reminder | None:
    def change(rems: list[Reminder]) -> Reminder | None:
        target = _match(rems, rid)
        if target is None:
            return None
        for k, v in changes.items():
            if hasattr(target, k):
                setattr(target, k, v)
        target.updated_at = time.time()
        return target

    return _edit(change)


def done(rid: str) -> Reminder | None:
    """Tick one off. One that comes back goes on to its next time."""

    def change(rems: list[Reminder]) -> Reminder | None:
        target = _match(rems, rid)
        if target is None:
            return None
        rhythm = target.rhythm()
        if rhythm and target.due_at:
            # Only the one of today: ticked off twice, tomorrow's would not ring.
            if datetime.fromtimestamp(target.due_at).date() <= datetime.now().date():
                target.due_at = rhythm.after(max(time.time(), target.due_at))
        else:
            target.status = "done"
        target.updated_at = time.time()
        return target

    return _edit(change)


def snooze(rid: str, until: float) -> Reminder | None:
    """Let one ring again at *until*."""
    found = _match(_load_all(), rid)
    if found is None:
        return None
    if found.rhythm():
        # Its own times stay what they are; this once it rings later.
        done(found.id)
        return add(found.text, due_at=until, tags=found.tags)
    return update(found.id, due_at=until, status="snoozed")


def due(now: float) -> list[Reminder]:
    """The open ones whose time has come. One that comes back stands at its latest time: after a
    week with the computer off it is due once, not seven times."""
    ready = [r for r in list_all() if r.due_at and r.due_at <= now]
    for r in ready:
        rhythm = r.rhythm()
        if rhythm and (latest := rhythm.before(now)) > (r.due_at or 0):
            update(r.id, due_at=latest)
            r.due_at = latest
    return ready


def delete(rid: str) -> bool:
    def change(rems: list[Reminder]) -> bool:
        target = _match(rems, rid)
        if target is None:
            return False
        rems.remove(target)
        return True

    return _edit(change)


def list_all(*, status: str | None = None, include_done: bool = False) -> list[Reminder]:
    rems = _load_all()
    if status:
        rems = [r for r in rems if r.status == status]
    elif not include_done:
        # A cancelled one counted as open, and rang.
        rems = [r for r in rems if r.status in OPEN]

    # Active first (pending), then snoozed, then done; within each, due soonest first
    def _key(r: Reminder) -> tuple:
        order = {"pending": 0, "snoozed": 1, "done": 2, "cancelled": 3}.get(r.status, 4)
        due = r.due_at if r.due_at is not None else float("inf")
        return (order, due, r.created_at)

    rems.sort(key=_key)
    return rems


def parse_when(text: str) -> float | None:
    """The unix time *text* names ("tomorrow at 9", "in 20 minutes"), or None. See when.py."""
    moment = when.parse(text)
    return moment.at if moment else None
