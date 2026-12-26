"""Persistent personal-OS data and deterministic proactive briefings.

The gateway and the agent tools share this module so goals and calendar
events are real user data rather than UI-only state.  Reminders remain the
single source of truth for deadlines; this module combines all three into a
small, local-first planning view.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from . import mcp_config, reminders, storage, when

GOAL_STATUSES = {"active", "paused", "completed", "cancelled"}
EVENT_STATUSES = {"confirmed", "tentative", "cancelled"}
_STATUS_WORDS = {
    "done": "completed",
    "complete": "completed",
    "finished": "completed",
    "achieved": "completed",
    "canceled": "cancelled",
    "open": "active",
    "in progress": "active",
    "in_progress": "active",
    "on hold": "paused",
}


def _status(value: Any, known: set[str], usual: str) -> str:
    said = str(value or usual).strip().lower()
    status = _STATUS_WORDS.get(said, said)
    if status not in known:
        raise ValueError(f"the status '{said}' is not one of {', '.join(sorted(known))}")
    return status


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(4)


def read_time(
    value: Any, name: str, now: float | None = None, *, ahead: bool = False
) -> when.Moment | None:
    """A number as it is, words as the time they mean, None for nothing at all.

    ValueError for words that can't be read: a goal lost its date without a word, and an event was
    refused with "start time is required" although it had one.
    """
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return when.Moment(float(value))
    moment = when.parse(str(value), now)
    if moment is None:
        raise ValueError(
            f"no time could be read from the {name} '{value}'. Write it as YYYY-MM-DD HH:MM"
        )
    return when.coming(moment, now) if ahead else moment


def parse_timestamp(value: Any, name: str = "time") -> float | None:
    """Unix seconds from a number, a date, or words such as "friday at 15:00"."""
    moment = read_time(value, name, ahead=True)
    return moment.at if moment else None


def target_day(value: Any) -> float | None:
    """The day a goal is for. "April" is the whole of it, "by April" is over when it begins."""
    said = str(value or "").strip()
    named = re.sub(r"^(?:by|before|until|till|bis)\s+", "", said, flags=re.I)
    if named == said and when.period(said) and (end := when.parse(f"end of {said}")):
        return end.at
    return parse_timestamp(named if isinstance(value, str) else value, "target")


def _midnight(at: float, days: int = 0) -> float:
    """The start of the day *at* is in, or of one *days* later, whatever the clocks do between."""
    day = datetime.fromtimestamp(at).date() + timedelta(days=days)
    return datetime(day.year, day.month, day.day).timestamp()


def event_span(
    start_at: Any, end_at: Any = None, *, length: Any = None, all_day: bool = False, ahead=True
) -> tuple[float, float, bool]:
    """From when until when an event is, and whether it takes whole days."""
    first = read_time(start_at, "start", ahead=ahead)
    if first is None:
        raise ValueError("event start time is required")
    return _until(first, end_at, length, all_day)


def _until(
    first: when.Moment, end_at: Any, length: Any, all_day: bool
) -> tuple[float, float, bool]:
    first = replace(first, at=first.at - first.at % 60)  # "in an hour" is no matter of seconds
    last = read_time(end_at, "end")
    if (
        last
        and first.timed
        and not last.timed
        and not all_day
        and _midnight(last.at) == _midnight(first.at)
    ):
        last = None  # "tomorrow at 15:00" to "tomorrow": the day a second time
    if last and last.kind != "day":
        last = read_time(end_at, "end", first.at)  # "16:00" and "in an hour" count from the start
    elif last and last.at < first.at:
        # From December 30 to January 2, or Monday to Friday when it is Wednesday.
        last = read_time(end_at, "end", first.at, ahead=True)
    if last and last.kind == "clock":
        if last.at - first.at > 23 * 3600 and when.clock(last.at) == when.clock(first.at):
            last = None  # a small model repeats the start: 15:00 to 15:00 is not a whole day
        elif last.at - first.at > 18 * 3600:
            raise ValueError("event end time must be after its start time")
    if last is None and length not in (None, ""):
        count = str(length).strip()
        if count.replace(".", "", 1).isdigit():
            # Nobody has a meeting of two minutes, or one of 45 hours.
            count += " hours" if float(count) < 10 else " minutes"
        last = read_time(f"in {count}", "duration", first.at)
    if last and last.at < _midnight(first.at):
        raise ValueError("event end time must be after its start time")
    if all_day or (not first.timed and not (last and last.timed)):
        # "The 26th" has no hour. It became an event at nine, or at midnight.
        if last and last.timed and last.at > first.at and last.at == _midnight(last.at):
            return _midnight(first.at), last.at, True  # a calendar file ends it a day later
        return _midnight(first.at), _midnight(last.at if last else first.at, 1), True
    end = last.at if last else first.at + 3600
    if end < first.at:
        raise ValueError("event end time must be after its start time")
    if end == first.at and isinstance(end_at, str):
        end += 3600  # a small model repeats the start
    return first.at, end, False


def asked_span(start_at: Any, end_at: Any = None) -> tuple[float, float]:
    """The whole days that somebody asks about.

    "Next week" is its Monday when something is set to it. Asked about, it is all seven days:
    "nothing next week" was said with a meeting on the Tuesday.
    """
    first = when.period(str(start_at))
    last = when.period(str(end_at)) if end_at else None
    if first:
        start_at = first[0].isoformat()
    if last:
        end_at = (last[0] + timedelta(days=last[1] - 1)).isoformat()
    # Not only what is ahead: last January can be asked for.
    start, end, _ = event_span(start_at, end_at, all_day=True, ahead=False)
    return start, end if end_at or not first else _midnight(start, first[1])


def moved_span(event: dict, changes: dict) -> tuple[float, float, bool]:
    """The new times of an event. What isn't named stays as it was, its length too."""
    begin, close = float(event["start_at"]), float(event.get("end_at") or 0)
    old = datetime.fromtimestamp(begin)
    whole = bool(event.get("all_day"))
    all_day = bool(changes.get("all_day", whole))
    end = changes.get("end_at")
    if isinstance(end, str) and not whole and (later := when.shifted(end, close)):
        end = later  # "an hour later" is from where it ends now
    if at := when.shifted(str(changes.get("start_at") or ""), begin):
        first: when.Moment | None = when.Moment(at, timed=not whole)
    else:
        first = read_time(changes.get("start_at"), "start", ahead=True)
    if first and first.kind == "clock":
        # "Move it to 17:00" is about the day it is on, not about today.
        first = read_time(f"{old:%Y-%m-%d} {changes['start_at']}", "start")
    if first and not first.timed and not all_day:
        day = datetime.fromtimestamp(first.at)
        first = when.Moment(day.replace(hour=old.hour, minute=old.minute).timestamp())
    if first and first.timed and whole and "all_day" not in changes:
        all_day = False
    if whole and not all_day and not (first and first.timed):
        raise ValueError("give the start time too")
    first = first or when.Moment(begin)
    if isinstance(end, str) and first.timed and (to := when.parse(end)) and not to.timed:
        if _midnight(to.at) == _midnight(first.at):
            end = None  # "tomorrow" for both of them: how long it takes wasn't said
    if end in (None, "") and changes.get("length") in (None, "") and all_day == whole and close:
        if all_day:
            end = _midnight(first.at, max(1, round((close - begin) / 86400)))
        else:
            end = first.at + close - begin
    return _until(first, end, changes.get("length"), all_day)


def say_span(event: dict, now: float | None = None, *, fixed: bool = False) -> str:
    """ "tomorrow at 15:00 to 16:00", "on Friday 1 January, all day"."""
    start, end = float(event.get("start_at") or 0), float(event.get("end_at") or 0)
    all_day = bool(event.get("all_day"))
    last = end - 1 if all_day else end
    said = when.say(start, now, timed=not all_day, fixed=fixed)
    if datetime.fromtimestamp(max(start, last)).date() != datetime.fromtimestamp(start).date():
        to = when.say(last, now, timed=not all_day, fixed=fixed)
        said += f" to {to.removeprefix('on ')}"
    elif not all_day and end > start:
        said += f" to {datetime.fromtimestamp(end):%H:%M}"
    return said + (", all day" if all_day else "")


def _readable(namespace: str, *times: str) -> list[dict]:
    """The entries stored there, but for those that can't be read. One of another version, with a
    time that is no number, ended every list it was in."""
    return [
        item
        for item in storage.list_values(namespace)
        if isinstance(item, dict)
        and item.get("id")
        and isinstance(item.get("title"), str)
        and all(isinstance(item.get(name) or 0.0, (int, float)) for name in times)
    ]


def _match(namespace: str, item_id: str) -> dict | None:
    if not item_id:
        return None
    exact = storage.get(namespace, item_id)
    if isinstance(exact, dict):
        return exact
    matches = [
        item
        for item in storage.list_values(namespace)
        if isinstance(item, dict) and str(item.get("id", "")).startswith(item_id)
    ]
    return matches[0] if len(matches) == 1 else None


@dataclass
class Goal:
    id: str
    title: str
    description: str = ""
    status: str = "active"
    progress: int = 0
    target_at: float | None = None
    category: str = "personal"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CalendarEvent:
    id: str
    title: str
    start_at: float
    end_at: float
    description: str = ""
    location: str = ""
    all_day: bool = False
    status: str = "confirmed"
    source: str = "cagentic"
    external_id: str = ""
    series: str = ""  # one of many: what the meeting that is every Monday is called over there
    color: str = "#858585"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


def _percent(value: Any) -> int:
    """40, "40%" and 0.4 are all forty percent, and "3 of 12" is a quarter."""
    said = str(value or 0).strip()
    if part := re.fullmatch(r"(\d+(?:\.\d+)?) ?(?:/|of|out of) ?(\d+(?:\.\d+)?).*", said):
        said = str(float(part[1]) / (float(part[2]) or 1) * 100)
    try:
        number = float(re.sub(r" ?(?:%|percent|prozent)$", "", said))
    except ValueError:
        raise ValueError(f"progress is a percentage from 0 to 100, and not '{said}'") from None
    return max(0, min(100, round(number * 100 if 0 < number < 1 else number)))


def create_goal(
    title: str,
    *,
    description: str = "",
    target_at: Any = None,
    category: str = "personal",
    progress: Any = 0,
) -> dict:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("goal title is required")
    goal = Goal(
        id=_new_id("g"),
        title=clean_title[:240],
        description=str(description or "").strip()[:4000],
        target_at=target_day(target_at),
        category=str(category or "personal").strip()[:48] or "personal",
        progress=_percent(progress),
    )
    if goal.progress >= 100:
        goal.status = "completed"
    storage.put("os_goals", goal.id, goal.to_dict(), goal.updated_at)
    return goal.to_dict()


def list_goals(*, include_completed: bool = True) -> list[dict]:
    goals = _readable("os_goals", "target_at", "updated_at")
    if not include_completed:
        goals = [g for g in goals if g.get("status") not in ("completed", "cancelled")]
    status_order = {"active": 0, "paused": 1, "completed": 2, "cancelled": 3}
    goals.sort(
        key=lambda g: (
            status_order.get(str(g.get("status")), 4),
            g.get("target_at") if g.get("target_at") is not None else float("inf"),
            -float(g.get("updated_at") or 0),
        )
    )
    return goals


def get_goal(goal_id: str) -> dict | None:
    return _match("os_goals", goal_id)


def update_goal(goal_id: str, **changes: Any) -> dict | None:
    current = _match("os_goals", goal_id)
    if current is None:
        return None
    if "title" in changes:
        title = str(changes["title"] or "").strip()
        if not title:
            raise ValueError("goal title is required")
        current["title"] = title[:240]
    if "description" in changes:
        current["description"] = str(changes["description"] or "").strip()[:4000]
    if "category" in changes:
        current["category"] = str(changes["category"] or "personal").strip()[:48]
    if "target_at" in changes:
        current["target_at"] = target_day(changes["target_at"])
    if "progress" in changes:
        current["progress"] = _percent(changes["progress"])
        if current["progress"] >= 100:
            current["status"] = "completed"
        elif current.get("status") == "completed":
            current["status"] = "active"
    if "status" in changes:
        status = _status(changes["status"], GOAL_STATUSES, "active")
        current["status"] = status
        if status == "completed":
            current["progress"] = 100
    current["updated_at"] = time.time()
    storage.put("os_goals", str(current["id"]), current, float(current["updated_at"]))
    return current


def delete_goal(goal_id: str) -> bool:
    current = _match("os_goals", goal_id)
    return bool(current and storage.delete("os_goals", str(current["id"])))


def create_event(
    title: str,
    *,
    start_at: Any,
    end_at: Any = None,
    description: str = "",
    location: str = "",
    all_day: bool = False,
    source: str = "cagentic",
    external_id: str = "",
    color: str = "#858585",
    length: Any = None,
) -> dict:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("event title is required")
    start, end, all_day = event_span(start_at, end_at, length=length, all_day=bool(all_day))
    # Imported calendars can safely upsert the same external event.
    clean_source = str(source or "cagentic").strip()[:80] or "cagentic"
    clean_external = str(external_id or "").strip()[:240]
    if clean_external:
        for item in storage.list_values("os_events"):
            if (
                isinstance(item, dict)
                and item.get("source") == clean_source
                and item.get("external_id") == clean_external
            ):
                return (
                    update_event(
                        str(item["id"]),
                        title=clean_title,
                        start_at=start,
                        end_at=end,
                        description=description,
                        location=location,
                        all_day=all_day,
                        color=color,
                    )
                    or item
                )
    event = CalendarEvent(
        id=_new_id("e"),
        title=clean_title[:240],
        start_at=start,
        end_at=end,
        description=str(description or "").strip()[:4000],
        location=str(location or "").strip()[:400],
        all_day=bool(all_day),
        source=clean_source,
        external_id=clean_external,
        color=str(color or "#858585")[:24],
    )
    storage.put("os_events", event.id, event.to_dict(), event.updated_at)
    return event.to_dict()


def list_events(
    *, start_at: float | None = None, end_at: float | None = None, include_cancelled: bool = False
) -> list[dict]:
    events = _readable("os_events", "start_at", "end_at")
    if not include_cancelled:
        events = [event for event in events if event.get("status") != "cancelled"]
    if start_at is not None:
        # One that ends as the day begins, like yesterday's birthday, is over.
        events = [
            event
            for event in events
            if float(event.get("end_at") or 0) > start_at
            or float(event.get("start_at") or 0) >= start_at
        ]
    if end_at is not None:
        events = [event for event in events if float(event.get("start_at") or 0) <= end_at]
    events.sort(key=lambda event: (float(event.get("start_at") or 0), event.get("title", "")))
    return events


def get_event(event_id: str) -> dict | None:
    return _match("os_events", event_id)


def update_event(event_id: str, **changes: Any) -> dict | None:
    current = _match("os_events", event_id)
    if current is None:
        return None
    for field_name, limit in (
        ("title", 240),
        ("description", 4000),
        ("location", 400),
        ("source", 80),
        ("external_id", 240),
        ("color", 24),
    ):
        if field_name in changes:
            value = str(changes[field_name] or "").strip()[:limit]
            if field_name == "title" and not value:
                raise ValueError("event title is required")
            current[field_name] = value
    if any(key in changes for key in ("start_at", "end_at", "length", "all_day")):
        current["start_at"], current["end_at"], current["all_day"] = moved_span(current, changes)
    if "status" in changes:
        current["status"] = _status(changes["status"], EVENT_STATUSES, "confirmed")
    current["updated_at"] = time.time()
    storage.put("os_events", str(current["id"]), current, float(current["updated_at"]))
    return current


def delete_event(event_id: str) -> bool:
    current = _match("os_events", event_id)
    return bool(current and storage.delete("os_events", str(current["id"])))


# What another calendar says about an event, and a copy of it here has to say as well.
SHARED = ("title", "start_at", "end_at", "all_day", "description", "location", "status")


def import_events(
    source: str, events: list[dict], since: float, now: float | None = None
) -> tuple[int, int, int]:
    """Make the copy of an outside calendar say what it says now: (new, changed, gone).

    What repeats is given from *since* on. One transaction, and only what differs is written: a
    calendar of two thousand events was written anew every quarter of an hour, one by one, and each
    of them looked through all the others first.
    """
    now = time.time() if now is None else now
    told = {str(event["uid"]): event for event in events}
    many = {str(event["series"]) for event in events if event.get("series")}
    earliest = min((float(event["start_at"]) for event in events), default=None)
    new = changed = gone = 0

    def still_true(old: dict) -> bool:
        """Whether an event the calendar no longer names did happen: many only tell of the last
        weeks, and that is no reason to forget what was before them."""
        start = float(old.get("start_at") or 0)
        name = str(old.get("external_id"))
        if name in many or float(old.get("end_at") or 0) > now:
            return False
        if name.endswith("@cagentic.local"):  # our own, which used to come back as a second event
            return False
        if old.get("series") and start < since:
            return True
        return earliest is None or start < earliest

    def change(stored: dict[str, str]) -> tuple[list[tuple[str, str, float]], list[str]]:
        nonlocal new, changed, gone
        new = changed = gone = 0  # a repaired database is asked a second time
        written: dict[str, tuple[str, str, float]] = {}
        deleted: list[str] = []
        kept: dict[str, dict] = {}

        def write(item: dict) -> None:
            written[item["id"]] = (item["id"], json.dumps(item, ensure_ascii=False), now)

        for key, text in stored.items():
            try:
                item = json.loads(text)
            except ValueError:
                continue
            if not isinstance(item, dict) or item.get("source") != source:
                continue
            if str(item.get("external_id")) in kept:
                deleted.append(key)
            else:
                kept[str(item.get("external_id"))] = item
        for uid, event in told.items():
            said: dict[str, Any] = {name: event[name] for name in SHARED}
            said["series"] = str(event["series"])
            old = kept.pop(uid, None)
            if old is None:
                new += 1
                name = _new_id("e")
                while name in stored or name in written:
                    name = _new_id("e")
                item = CalendarEvent(
                    id=name,
                    source=source,
                    external_id=uid,
                    color="#9f8cff",
                    created_at=now,
                    updated_at=now,
                    **said,
                )
                write(item.to_dict())
            elif any((old.get(name) or "") != (value or "") for name, value in said.items()):
                changed += 1
                write({**old, **said, "updated_at": now})
        for old in kept.values():
            if old.get("status") == "cancelled" or still_true(old):
                continue
            gone += 1
            if old.get("series") or str(old.get("external_id")) in many:
                deleted.append(str(old["id"]))
            else:
                write({**old, "status": "cancelled", "updated_at": now})
        return list(written.values()), deleted

    storage.edit_all("os_events", change)
    return new, changed, gone


def forget_events(source: str) -> int:
    """Delete the copies of an outside calendar. How many of them were still to be seen."""
    seen = 0

    def change(stored: dict[str, str]) -> tuple[list[tuple[str, str, float]], list[str]]:
        nonlocal seen
        seen, keys = 0, []
        for key, text in stored.items():
            try:
                item = json.loads(text)
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("source") == source:
                keys.append(key)
                seen += item.get("status") != "cancelled"
        return [], keys

    storage.edit_all("os_events", change)
    return seen


def take_over(event_id: str, said: dict) -> None:
    """Let an event of ours say what the copy of it in another calendar says."""
    now = time.time()

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        if stored is None:
            return []
        item = json.loads(stored)
        item |= {name: said[name] for name in SHARED if name in said} | {"updated_at": now}
        return [(event_id, json.dumps(item, ensure_ascii=False), now)]

    storage.edit("os_events", event_id, change)


def integration_summary(config: dict, *, browser_connected: bool = False) -> list[dict]:
    items: list[dict] = []
    for name, spec in sorted(mcp_config.servers_in(config).items()):
        enabled = mcp_config.switched_on(spec)
        items.append(
            {
                "id": f"mcp:{name}",
                "name": str(name).replace("-", " ").title(),
                "kind": "MCP",
                "connected": enabled,
                "detail": "Enabled" if enabled else "Disabled",
            }
        )
    items.append(
        {
            "id": "browser",
            "name": "Chrome",
            "kind": "Browser",
            "connected": bool(browser_connected),
            "detail": "Extension connected" if browser_connected else "Extension available",
        }
    )
    github_ready = bool((config.get("github") or {}).get("token"))
    items.append(
        {
            "id": "github",
            "name": "GitHub",
            "kind": "Developer",
            "connected": github_ready,
            "detail": "Authenticated" if github_ready else "Not configured",
        }
    )
    for name, spec in sorted((config.get("providers") or {}).items()):
        if isinstance(spec, dict) and spec.get("api_key"):
            items.append(
                {
                    "id": f"provider:{name}",
                    "name": str(name).title(),
                    "kind": "AI provider",
                    "connected": True,
                    "detail": "Configured",
                }
            )
    return items


def briefing(
    config: dict | None = None,
    *,
    now: float | None = None,
    browser_connected: bool = False,
) -> dict:
    """Combine life data into a useful, zero-network proactive briefing."""
    now = float(now or time.time())
    day_start, day_end, week_end = _midnight(now), _midnight(now, 1), _midnight(now, 7)
    goals = list_goals(include_completed=True)
    active_goals = [g for g in goals if g.get("status") == "active"]
    events = list_events(start_at=day_start, end_at=week_end)
    today_events = [e for e in events if float(e.get("start_at") or 0) < day_end]
    pending_reminders = reminders.list_all(include_done=False)
    deadline_items = [r.to_dict() for r in pending_reminders]
    insights: list[dict] = []

    overdue = [r for r in pending_reminders if r.due_at is not None and r.due_at < now]
    if overdue:
        insights.append(
            {
                "id": "overdue",
                "severity": "urgent",
                "title": f"{len(overdue)} overdue reminder{'s' if len(overdue) != 1 else ''}",
                "body": ", ".join(
                    f"{r.text} (due {when.say(r.due_at or now, now)})" for r in overdue[:5]
                ),
                "action": "Review deadlines",
                "action_prompt": "Help me triage my overdue deadlines and make a realistic plan.",
            }
        )

    timed = [e for e in events if not e.get("all_day")]
    upcoming = [e for e in timed if now <= float(e.get("start_at") or 0) <= now + 3600]
    if upcoming:
        event = upcoming[0]
        mins = max(0, int((float(event["start_at"]) - now) / 60))
        insights.append(
            {
                "id": "starting-soon",
                "severity": "attention",
                "title": f"{event['title']} starts in {mins} min",
                "body": event.get("location") or "Your next event is approaching.",
                "action": "Prepare with Cagentic",
                "action_prompt": f"Help me prepare for {event['title']}.",
            }
        )

    # A birthday lasts all day and is in nobody's way.
    ordered_today = [e for e in timed if e in today_events]
    conflicts = []
    for previous, current in zip(ordered_today, ordered_today[1:]):
        if float(current.get("start_at") or 0) < float(previous.get("end_at") or 0):
            conflicts.append((previous, current))
    if conflicts:
        first, second = conflicts[0]
        insights.append(
            {
                "id": "conflict",
                "severity": "urgent",
                "title": "Schedule conflict detected",
                "body": f"{first['title']} overlaps {second['title']}.",
                "action": "Resolve conflict",
                "action_prompt": "Help me resolve today's calendar conflict.",
            }
        )

    at_risk = [
        g
        for g in active_goals
        if g.get("target_at")
        and float(g["target_at"]) < now + 7 * 86400
        and int(g.get("progress") or 0) < 80
    ]
    if at_risk:
        goal = at_risk[0]
        insights.append(
            {
                "id": f"goal:{goal['id']}",
                "severity": "attention",
                "title": "Goal needs attention",
                "body": f"{goal['title']} is {goal.get('progress', 0)}% complete and due soon.",
                "action": "Make a recovery plan",
                "action_prompt": f"Make a practical recovery plan for my goal: {goal['title']}.",
            }
        )

    if not insights:
        if today_events:
            insights.append(
                {
                    "id": "steady-day",
                    "severity": "calm",
                    "title": "Your day is on track",
                    "body": f"You have {len(today_events)} event{'s' if len(today_events) != 1 else ''} today and no detected conflicts.",
                    "action": "Plan my day",
                    "action_prompt": "Help me plan my day around my calendar and goals.",
                }
            )
        else:
            insights.append(
                {
                    "id": "open-day",
                    "severity": "calm",
                    "title": "You have an open day",
                    "body": "No calendar events are scheduled. This is a good focus window.",
                    "action": "Choose a focus",
                    "action_prompt": "Look at my goals and help me choose the best focus for today.",
                }
            )

    agenda: list[dict] = []
    for event in events:
        agenda.append({"kind": "event", **event})
    for reminder in pending_reminders:
        if reminder.due_at is not None and reminder.due_at <= week_end:
            agenda.append(
                {
                    "kind": "deadline",
                    "id": reminder.id,
                    "title": reminder.text,
                    "start_at": reminder.due_at,
                    "end_at": reminder.due_at,
                    "status": reminder.status,
                    "tags": reminder.tags,
                }
            )
    agenda.sort(key=lambda item: float(item.get("start_at") or float("inf")))

    hour = time.localtime(now).tm_hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    integrations = integration_summary(config or {}, browser_connected=browser_connected)
    completed_goals = len([g for g in goals if g.get("status") == "completed"])
    return {
        "generated_at": now,
        "greeting": greeting,
        "date_label": time.strftime("%A, %B %d", time.localtime(now)),
        "stats": {
            "events_today": len(today_events),
            "open_deadlines": len(pending_reminders),
            "overdue": len(overdue),
            "active_goals": len(active_goals),
            "completed_goals": completed_goals,
            "connected_services": len([i for i in integrations if i.get("connected")]),
        },
        "insights": insights[:5],
        "agenda": agenda,
        "events": events,
        "deadlines": deadline_items,
        "goals": goals,
        "integrations": integrations,
    }
