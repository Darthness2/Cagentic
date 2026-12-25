"""Persistent reminders — to-dos that survive across sessions.

Stored as a single JSON list at ~/.config/cagentic/reminders.json. Each
reminder has an id, text, optional due timestamp, and status. Differs from
state.todos (which is per-session scratch): these are meant to live for
days/weeks until you mark them done.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import storage
from .config import config_dir
from .fmt import status_mark
from .when import say_when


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

    def to_dict(self) -> dict:
        return asdict(self)

    def short(self) -> str:
        mark = status_mark(self.status)
        when = ""
        if self.due_at:
            # The time itself, not "in 9h": whoever set it has to see if it was understood.
            over = "was due " if self.due_at < time.time() else ""
            when = f"  ({over}{say_when(self.due_at)})"
        tags = f"  [{','.join(self.tags)}]" if self.tags else ""
        return f"  [{mark}] {self.id}  {self.text}{tags}{when}"


def _load_all() -> list[Reminder]:
    p = _path()
    stored = storage.get("reminders", "all")
    if isinstance(stored, list):
        raw = stored
    elif not p.exists():
        return []
    else:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            storage.put("reminders", "all", raw, time.time())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return []
    out: list[Reminder] = []
    if isinstance(raw, list):
        for item in raw:
            try:
                out.append(Reminder(**item))
            except TypeError:
                continue
    return out


def _save_all(rems: list[Reminder]) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([r.to_dict() for r in rems], indent=2), encoding="utf-8")
    tmp.replace(p)
    try:
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    storage.put("reminders", "all", [r.to_dict() for r in rems], time.time())


def add(text: str, *, due_at: float | None = None, tags: list[str] | None = None) -> Reminder:
    rems = _load_all()
    r = Reminder(id=_new_id(), text=text.strip(), due_at=due_at, tags=list(tags or []))
    rems.append(r)
    _save_all(rems)
    return r


def _match(rems: list[Reminder], rid: str) -> Reminder | None:
    """Find the one reminder `rid` identifies, or None.

    An exact id always wins. A prefix is accepted only when it is unambiguous:
    ids all start with "r", so a short prefix like "r" or "r1" can match several
    reminders, and acting on "the first one" silently hit the wrong entry.
    """
    if not rid:
        return None
    for r in rems:
        if r.id == rid:
            return r
    hits = [r for r in rems if r.id.startswith(rid)]
    return hits[0] if len(hits) == 1 else None


def update(rid: str, **changes) -> Reminder | None:
    # Guard against an empty id: every id starts with "", so startswith("")
    # would match the first reminder and silently mutate it.
    if not rid:
        return None
    rems = _load_all()
    matches = [r for r in rems if r.id == rid or r.id.startswith(rid)]
    if len(matches) != 1:
        return None
    target = matches[0]
    for k, v in changes.items():
        if hasattr(target, k):
            setattr(target, k, v)
    target.updated_at = time.time()
    _save_all(rems)
    return target


def delete(rid: str) -> bool:
    # Guard against an empty id: every id starts with "", so startswith("")
    # would match (and delete) every reminder — catastrophic data loss.
    if not rid:
        return False
    rems = _load_all()
    matches = [r for r in rems if r.id == rid or r.id.startswith(rid)]
    if len(matches) != 1:
        return False
    target = matches[0]
    rems = [r for r in rems if r.id != target.id]
    _save_all(rems)
    return True


def names(rems: list[Reminder], at_most: int = 5) -> str:
    """ "call mum, renew passport and 3 more"."""
    said = ", ".join(r.text for r in rems[:at_most])
    return said + (f" and {len(rems) - at_most} more" if len(rems) > at_most else "")


def due(now: float) -> list[Reminder]:
    """The ones whose time has come and that nobody has dealt with, the oldest first."""
    return [
        r
        for r in list_all()
        if r.status in ("pending", "snoozed") and r.due_at is not None and r.due_at <= now
    ]


def list_all(*, status: str | None = None, include_done: bool = False) -> list[Reminder]:
    rems = _load_all()
    if status:
        rems = [r for r in rems if r.status == status]
    elif not include_done:
        rems = [r for r in rems if r.status != "done"]

    # Active first (pending), then snoozed, then done; within each, due soonest first
    def _key(r: Reminder) -> tuple:
        order = {"pending": 0, "snoozed": 1, "done": 2, "cancelled": 3}.get(r.status, 4)
        due = r.due_at if r.due_at is not None else float("inf")
        return (order, due, r.created_at)

    rems.sort(key=_key)
    return rems
