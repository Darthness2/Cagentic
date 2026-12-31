"""Jobs Cagentic does by itself at set times: a plan every morning, the news every weekday at eight.

One is due when a time of its own has come round since it was last run, made or changed. A time that
was missed because Cagentic was closed still counts, once, as long as it is nearer than the next one:
nobody wants the plan for the morning at ten in the evening.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from typing import Any

from . import inbox, storage, when

_NS = "os_routines"
KINDS = {"daily_plan", "inbox_digest", "weekly_review", "custom"}
DEFAULT_PROMPTS = {
    "daily_plan": "Create a concise, realistic plan for today. Prioritize urgent deadlines, calendar commitments, one meaningful goal action, and protected focus time.",
    "inbox_digest": "Triage my unified inbox. Summarize what is urgent, what can wait, and the three next actions that would reduce the most mental load.",
    "weekly_review": "Review my week across goals, deadlines, calendar, and inbox. Celebrate progress, identify drift, and propose the most useful adjustments for next week.",
    "custom": "Review my personal OS and tell me what deserves attention.",
}
# A result this much after its time says so.
LATE = 1800

# Set by every change, so that what runs them looks at once.
changed = threading.Event()
# "Run now". Not stored: pressed just before the app was closed, it would run some days later.
_asked: set[str] = set()


def _match(routine_id: str) -> dict | None:
    if not routine_id:
        return None
    exact = storage.get(_NS, routine_id)
    if isinstance(exact, dict):
        return exact
    matches = [
        item
        for item in storage.list_values(_NS)
        if isinstance(item, dict) and str(item.get("id", "")).startswith(routine_id)
    ]
    return matches[0] if len(matches) == 1 else None


def _edit(routine_id: str, changes: dict) -> dict | None:
    """Change what is stored now. One that was deleted while it ran must not come back with it."""
    known = _match(routine_id)
    if known is None:
        return None
    after: dict = {}

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        if stored is None:
            return []
        after.update(json.loads(stored), **changes)
        return [(known["id"], json.dumps(after, ensure_ascii=False), time.time())]

    storage.edit(_NS, known["id"], change)
    changed.set()
    return _public(after) if after else None


def times_of(said: str, known: dict | None = None) -> tuple[list[int], str]:
    """The days and the time in "every weekday at 8". ValueError says what can't be done.

    What *said* leaves out stays as it is in the *known* routine: "make it 9:00" moved one for
    the working days to every day of the week.
    """
    known = known or {}
    if rhythm := when.parse_repeat(said):
        clock = rhythm.clock if rhythm.timed else known.get("schedule_time") or rhythm.clock
        return list(rhythm.days), clock
    if rhythm := when.parse_repeat(f"every day at {said}"):
        return list(known.get("days") or rhythm.days), rhythm.clock
    if when.parse(said):
        raise ValueError(f"'{said}' is one time, and a routine comes back. A reminder rings once")
    raise ValueError(
        f"a routine can't run '{said}'. It runs once a day, on the days of the week you name: "
        "'every day at 21:00', 'every weekday at 8:30', 'every monday at 9:00'"
    )


def _clean_time(value: Any) -> str:
    rhythm = when.parse_repeat(f"every day at {str(value or '08:00').strip()}")
    if rhythm is None:
        raise ValueError(f"no time could be read from '{value}'. Write it as HH:MM")
    return rhythm.clock


def _clean_days(value: Any) -> list[int]:
    if value in (None, "", []):
        return list(range(7))
    given = value if isinstance(value, (list, tuple, set)) else [value]
    if all(str(day).strip().isdigit() for day in given):
        days = sorted({int(day) for day in given})
        if days[-1] > 6:
            raise ValueError("a day is its name, or 0 for Monday to 6 for Sunday")
        return days
    named = " ".join(str(day) for day in given)
    rhythm = when.parse_repeat(f"every {named}") or when.parse_repeat(named)
    if rhythm is None:
        raise ValueError(f"no days of the week could be read from '{named}'")
    return list(rhythm.days)


def _rhythm(routine: dict) -> when.Repeat:
    hour, minute = str(routine.get("schedule_time") or "08:00").split(":")
    days = tuple(int(day) for day in routine.get("days") or range(7))
    return when.Repeat(days, int(hour) * 60 + int(minute))


def create_routine(
    name: str,
    *,
    kind: str = "daily_plan",
    schedule_time: str = "08:00",
    days: Any = None,
    prompt: str = "",
    enabled: bool = True,
    web: bool = False,
) -> dict:
    clean_name = str(name or "").strip()
    clean_kind = str(kind or "daily_plan").lower()
    if not clean_name:
        raise ValueError("routine name is required")
    if clean_kind not in KINDS:
        raise ValueError(f"invalid routine kind: {clean_kind}")
    now = time.time()
    routine = {
        "id": "u" + secrets.token_hex(4),
        "name": clean_name[:160],
        "kind": clean_kind,
        "schedule_time": _clean_time(schedule_time),
        "days": _clean_days(days),
        "prompt": str(prompt or DEFAULT_PROMPTS[clean_kind]).strip()[:8000],
        "enabled": bool(enabled),
        # It may search the web, and is shown nothing of the person's (routine_agent.py).
        "web": bool(web),
        "last_run_key": "",
        "last_run_at": None,
        "last_output": "",
        "last_error": "",
        "chat": "",
        "created_at": now,
        "updated_at": now,
    }
    for known in list_routines():
        # A model that repeats its call would have it run twice every morning, also when it only
        # adds the second time that the web is needed.
        if known["name"].casefold() != clean_name[:160].casefold():
            continue
        if any(known.get(key) != routine[key] for key in ("schedule_time", "days")):
            continue
        if known.get("prompt") != routine["prompt"]:
            raise ValueError(
                f"there is a routine '{known['name']}' at that time already. To change what it "
                f"does, call routine_update with id={known['id']}. A second one needs another name"
            )
        on, uses_web = known.get("enabled", True), bool(known.get("web"))
        if on and uses_web == routine["web"]:
            return known
        return update_routine(known["id"], enabled=True, web=routine["web"]) or known
    storage.put(_NS, str(routine["id"]), routine, now)
    changed.set()
    return _public(routine)


def _public(routine: dict, now: float | None = None) -> dict:
    on = routine.get("enabled", True)
    upcoming = _rhythm(routine).after(time.time() if now is None else now) if on else None
    return {**routine, "next_run_at": upcoming}


def list_routines(*, include_disabled: bool = True, now: float | None = None) -> list[dict]:
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    if not include_disabled:
        items = [item for item in items if item.get("enabled", True)]
    items.sort(key=lambda item: (str(item.get("schedule_time") or ""), str(item.get("name") or "")))
    shown = []
    for item in items:
        try:
            if item["id"] and item["name"]:
                shown.append(_public(item, now=now))
        except (KeyError, TypeError, ValueError):
            continue  # one of another version ended this list, and with it the start of the app
    return shown


def get_routine(routine_id: str, *, now: float | None = None) -> dict | None:
    routine = _match(routine_id)
    return _public(routine, now=now) if routine else None


def update_routine(routine_id: str, **changes: Any) -> dict | None:
    routine = _match(routine_id)
    if routine is None:
        return None
    new: dict[str, Any] = {}
    if "name" in changes:
        new["name"] = str(changes["name"] or "").strip()[:160]
        if not new["name"]:
            raise ValueError("routine name is required")
    if "kind" in changes:
        new["kind"] = str(changes["kind"] or "custom").lower()
        if new["kind"] not in KINDS:
            raise ValueError(f"invalid routine kind: {new['kind']}")
    if "schedule_time" in changes:
        new["schedule_time"] = _clean_time(changes["schedule_time"])
    if "days" in changes:
        new["days"] = _clean_days(changes["days"])
    if "prompt" in changes:
        new["prompt"] = str(changes["prompt"] or "").strip()[:8000]
    for flag in ("enabled", "web"):
        if flag in changes:
            new[flag] = bool(changes[flag])
    if any(new.get(key, routine.get(key)) != routine.get(key) for key in _WHEN):
        # The times before this are over: moved to eight at ten, or switched on again, it ran
        # at once.
        new["since"] = time.time()
    return _edit(routine["id"], {**new, "updated_at": time.time()})


_WHEN = ("schedule_time", "days", "enabled")


def delete_routine(routine_id: str) -> bool:
    routine = _match(routine_id)
    changed.set()
    return bool(routine and storage.delete(_NS, str(routine["id"])))


def run_now(routine_id: str) -> dict | None:
    """Have it run at the next look, whatever its times are."""
    routine = get_routine(routine_id)
    if routine:
        _asked.add(routine["id"])
        changed.set()
    return routine


def not_now(routine_id: str) -> None:
    """Take a "Run now" back that hasn't begun."""
    _asked.discard(routine_id)


def is_asked(routine_id: str) -> bool:
    return routine_id in _asked


def _missed(routine: dict, now: float) -> float | None:
    """The time of its own that has come round and wasn't run."""
    if not routine.get("enabled", True):
        return None
    rhythm = _rhythm(routine)
    at = rhythm.before(now)
    for key in ("created_at", "since", "last_run_at"):
        done = float(routine.get(key) or 0)
        # From a clock that was days ahead and has been put right: it isn't waited for.
        if at <= done < now + 86400:
            return None
    return at if now - at < rhythm.after(now) - now else None


def is_due(routine: dict, now: float | None = None) -> bool:
    return _missed(routine, time.time() if now is None else now) is not None


def due_routines(now: float | None = None) -> list[dict]:
    """What is to run: `due_at` is the time it is for, `asked` that somebody pressed "Run now"."""
    now = time.time() if now is None else now
    due = []
    for routine in list_routines(now=now):
        asked, at = routine["id"] in _asked, _missed(routine, now)
        if asked or at is not None:
            due.append({**routine, "due_at": at, "asked": asked})
    return sorted(due, key=lambda routine: (not routine["asked"], routine["due_at"] or 0))


def mark_run(
    routine_id: str, *, output: str = "", error: str = "", now: float | None = None
) -> dict | None:
    now = time.time() if now is None else now
    _asked.discard(routine_id)
    return _edit(
        routine_id,
        {
            # What an older version goes by.
            "last_run_key": time.strftime("%Y-%m-%d", time.localtime(now)),
            "last_run_at": now,
            "last_output": str(output or "")[:12000],
            "last_error": str(error or "")[:1000],
            "updated_at": now,
        },
    )


def keep_chat(routine_id: str, chat_id: str) -> None:
    """Remember the chat its results are kept in."""
    _edit(routine_id, {"chat": chat_id})


def late(routine: dict, now: float | None = None) -> str:
    """ "It was due today at 08:00.", for one that runs long after its time, or ""."""
    now, at = time.time() if now is None else now, routine.get("due_at")
    return f"It was due {when.say(at, now)}." if at and now - at > LATE else ""


def build_prompt(routine: dict) -> str:
    from . import plans  # it lists the routines too

    task = str(
        routine.get("prompt")
        or DEFAULT_PROMPTS.get(str(routine.get("kind")), DEFAULT_PROMPTS["custom"])
    )
    parts = [task, f"It is {when.say_now()}. {late(routine)}".strip()]
    if not routine.get("web"):
        parts += [
            plans.overview() or "Nothing is planned and there are no active goals.",
            inbox.system_context() or "The inbox is empty.",
        ]
    return "\n\n".join(parts)


def say_times(routine: dict) -> str:
    """ "every weekday at 08:00"."""
    return when.say_repeat(routine.get("days") or range(7), _rhythm(routine).clock)
