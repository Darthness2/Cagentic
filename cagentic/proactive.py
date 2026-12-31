"""What Cagentic says by itself: a reminder that is due, an event that starts, a routine's result.

Every notice is about one thing, under its own name, and comes once. They used to be made from the
day's overview, so two reminders were "2 overdue deadlines" with the text of the first one, the
minutes in "starts in 14 min" made a new one every minute, and all of them came again at midnight.

A notice stays in the list until it is dealt with. One about a reminder goes away by itself when
that reminder is done, deleted or set to another time, and until then it is mentioned again once each
morning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable, Iterator

from . import inbox, integrations, personal_os, processes, reminders, routines, storage, when

_log = logging.getLogger(__name__)
_NS = "os_notifications"
EVENT_LEAD = 15 * 60  # an event is announced this long before it starts
LATE = 10 * 60  # past this a reminder says when it was due
KEEP_DAYS = 30


@dataclass
class Notification:
    id: str
    title: str
    body: str
    severity: str = "attention"
    action_prompt: str = ""
    fingerprint: str = ""
    read: bool = False
    dismissed: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    kind: str = ""  # reminder | event | conflict | goal | routine
    ref: str = ""  # the id of what it is about
    at: float | None = None  # the moment it is about

    def to_dict(self) -> dict:
        return asdict(self)


def _stored() -> list[dict]:
    """Every notice, but for those that can't be read. One of another version, with a time that is
    no number or without a title, left the bell empty and silent for all the others."""
    return [
        item
        for item in storage.list_values(_NS)
        if isinstance(item, dict)
        and item.get("id")
        and isinstance(item.get("title"), str)
        and all(isinstance(item.get(name) or 0, (int, float)) for name in _TIMES)
    ]


_TIMES = ("created_at", "expires_at", "at", "told")


def _match(notification_id: str) -> dict | None:
    if not notification_id:
        return None
    exact = storage.get(_NS, notification_id)
    if isinstance(exact, dict):
        return exact
    matches = [
        item
        for item in storage.list_values(_NS)
        if isinstance(item, dict) and str(item.get("id", "")).startswith(notification_id)
    ]
    return matches[0] if len(matches) == 1 else None


def create_notification(
    title: str,
    body: str,
    *,
    severity: str = "attention",
    action_prompt: str = "",
    fingerprint: str = "",
    expires_at: float | None = None,
    now: float | None = None,
    kind: str = "",
    ref: str = "",
    at: float | None = None,
) -> dict | None:
    """Persist one notification, returning None when its fingerprint exists."""
    now = float(now or time.time())
    # The fingerprint is the key, so that two programs can't both be the first.
    name = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest() if fingerprint else ""
    item = Notification(
        id="n" + (name[:12] or secrets.token_hex(4)),
        title=str(title or "Cagentic noticed something")[:160],
        body=str(body or "")[:12000],
        severity=str(severity or "attention"),
        action_prompt=str(action_prompt or "")[:2000],
        fingerprint=str(fingerprint or "")[:160],
        created_at=now,
        updated_at=now,
        expires_at=expires_at,
        kind=kind,
        ref=ref,
        at=at,
    ).to_dict()
    is_new: list[bool] = []

    def first(stored: str | None) -> list[tuple[str, str, float]]:
        is_new.append(stored is None)
        return [(item["id"], json.dumps(item, ensure_ascii=False), now)] if is_new[0] else []

    storage.edit(_NS, item["id"], first)
    return item if is_new[0] else None


def _clash_text(first: dict, second: dict, now: float) -> str:
    start = when.say(float(second["start_at"]), now)
    return f"{first['title']} and {second['title']} overlap {start}."


def _goal_text(goal: dict, now: float) -> str:
    due = when.say(float(goal["target_at"]), now, timed=False)
    return f"This goal is at {goal.get('progress', 0)}% and due {due}."


def _event_text(event: dict, now: float) -> str:
    said = personal_os.say_span(event, now)
    place = f" · {event['location']}" if event.get("location") else ""
    return f"{said[0].upper()}{said[1:]}{place}"


def _still_true(item: dict, now: float) -> str | None:
    """What the notice says today, or None when it has been dealt with.

    "Tomorrow at 15:30" is wrong the next morning, and a clash is none any more once one of the two
    events was moved.
    """
    expires = item.get("expires_at")
    if item.get("dismissed") or (expires is not None and float(expires) < now):
        return None
    kind, ref, at = item.get("kind"), str(item.get("ref") or ""), item.get("at")
    if not kind and not str(item.get("fingerprint")).startswith("routine:"):
        return None  # an overview of 0.7.0; what it was about has a notice of its own now
    if kind == "reminder":
        r = reminders.get(ref)
        if r is None or r.status not in reminders.OPEN or r.due_at != at:
            return None
        rhythm = r.rhythm()
        often = f" · {when.say_repeat(rhythm.days, rhythm.clock)}" if rhythm else ""
        return f"Due {when.say(r.due_at or now, now)}{often}"
    if kind in ("event", "conflict"):
        events = [personal_os.get_event(part) for part in ref.split("+")]
        real = [e for e in events if e and e.get("status") != "cancelled"]
        if len(real) < len(events) or float(real[-1]["start_at"]) != at:
            return None
        if kind == "event":
            return _event_text(real[0], now)
        first, second = real
        return _clash_text(first, second, now) if float(first.get("end_at") or 0) > at else None
    if kind == "goal":
        goal = personal_os.get_goal(ref)
        open_ = goal and goal.get("status") == "active" and int(goal.get("progress") or 0) < 80
        return _goal_text(goal, now) if goal and open_ and goal.get("target_at") == at else None
    if kind == "routine":
        # This morning's plan takes the place of yesterday's.
        routine = routines.get_routine(ref)
        if routine is None or routine.get("last_run_at") != at:
            return None
    return str(item.get("body") or "")


def list_notifications(*, include_dismissed: bool = False, limit: int = 50) -> list[dict]:
    now = time.time()
    items = _stored()
    # All that came due while the app was closed is noticed in one moment. The nearest to now stands
    # first then: an appointment in ten minutes was anywhere among last week's reminders.
    items.sort(
        key=lambda item: (
            float(item.get("created_at") or 0),
            -abs(float(item.get("at") or 0) - now),
        ),
        reverse=True,
    )
    if include_dismissed:
        return items[: max(1, min(200, int(limit)))]
    current: list[dict] = []
    for item in items:
        if len(current) >= limit:
            break
        try:
            said = _still_true(item, now)
        except (TypeError, ValueError, OverflowError, OSError):
            continue  # a day no calendar has
        if said is not None:
            current.append({**item, "body": said})
    return current


def unread_count() -> int:
    return len([item for item in list_notifications(limit=200) if not item.get("read")])


def mark_read(notification_id: str, *, read: bool = True) -> dict | None:
    item = _match(notification_id)
    if item is None:
        return None
    item["read"] = bool(read)
    item["updated_at"] = time.time()
    storage.put(_NS, str(item["id"]), item, float(item["updated_at"]))
    return item


def answer(notification_id: str, action: str, until: str = "") -> str:
    """What the buttons of a notice do, and what to say about it. ValueError when it can't be."""
    item = _match(notification_id)
    if item is None:
        raise ValueError("That notice is gone.")
    if action == "dismiss":
        dismiss(notification_id)
        return ""
    ref = str(item.get("ref") or "")
    if item.get("kind") == "routine" and action == "again":
        if routines.run_now(ref) is None:
            raise ValueError("That routine is gone.")
        dismiss(notification_id)
        return "It runs now. The result shows up here."
    if item.get("kind") != "reminder" or action not in ("done", "later"):
        raise ValueError("That can't be done with this notice.")
    if action == "done":
        found = reminders.done(ref)
        back = found.due_at if found and found.repeat else None
        said = f"Done. It comes back {when.say(back)}." if back else "Done."
    else:
        moment = when.parse(until or "in 1 hour")
        if moment is None or moment.at <= time.time():
            raise ValueError("That time isn't clear, or it is over.")
        found = reminders.snooze(ref, moment.at)
        said = f"It rings again {when.say(moment.at)}."
    dismiss(notification_id)
    if found is None:
        raise ValueError("That reminder is gone.")
    return said


_FORMATTING = (
    (re.compile(r"```.*?(?:```|\Z)", re.S), " "),
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^[ \t]{0,3}(?:#{1,6}|>)[ \t]*", re.M), ""),
    (re.compile(r"^[ \t]*[-*+][ \t]+", re.M), "• "),
    (re.compile(r"\*\*|__|~~|`"), ""),
    (re.compile(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)"), ""),
    (re.compile(r"\n\s*\n+"), "\n"),
)


def plain(markdown: str) -> str:
    """The words of a model's answer, for a message of the system, which shows no formatting."""
    for pattern, instead in _FORMATTING:
        markdown = pattern.sub(instead, markdown)
    return markdown.strip()


def _beginning(text: str, room: int = 220) -> str:
    if len(text) <= room:
        return text
    return text[:room].rsplit(maxsplit=1)[0].rstrip(" ,;:") + "…"


def _for_the_bell(item: dict) -> dict:
    shown = {
        "id": item["id"],
        "kind": item.get("kind") or "",
        "title": item["title"],
        "detail": _beginning(plain(item["body"])),
        "unread": not item.get("read"),
    }
    if item.get("kind") == "routine":
        routine = routines.get_routine(str(item.get("ref") or "")) or {}
        failed = bool(routine.get("last_error"))
        shown |= {"failed": failed, "chat": "" if failed else str(routine.get("chat") or "")}
    elif item.get("kind") == "background":
        shown["chat"], _, shown["job"] = str(item.get("ref") or "").partition("#")
    return shown


def board() -> dict:
    """What the bell in the app shows, and in how many seconds that may change."""
    now = time.time()
    items = [_for_the_bell(item) for item in list_notifications()]
    return {
        "items": items,
        "unread": sum(item["unread"] for item in items),
        "next": round(next_moment(now) - now, 1),
    }


def mark_all_read() -> int:
    changed = 0
    for item in list_notifications(limit=200):
        if not item.get("read") and mark_read(str(item["id"])):
            changed += 1
    return changed


def dismiss(notification_id: str) -> bool:
    item = _match(notification_id)
    if item is None:
        return False
    item["dismissed"] = True
    item["read"] = True
    item["updated_at"] = time.time()
    storage.put(_NS, str(item["id"]), item, float(item["updated_at"]))
    return True


def dismiss_about(kind: str, ref: str = "", gone: bool = False) -> None:
    """Take away the notices about something the person has looked at by now, or that is *gone*,
    with everything in it (`ref#part`). Without *ref*, all of that kind."""
    for item in list_notifications(limit=200):
        about = str(item.get("ref") or "")
        its = ref in ("", about) or gone and about.startswith(f"{ref}#")
        if its and item.get("kind") == kind:
            dismiss(str(item["id"]))


def prune(now: float) -> int:
    """Forget old notices, except where a reminder is still open: without it, it would ring again."""
    waiting = {r.id for r in reminders.list_all()}
    old = [
        str(item["id"])
        for item in _stored()
        if float(item.get("created_at") or 0) < now - KEEP_DAYS * 86400
        and item.get("ref") not in waiting
    ]
    return sum(storage.delete(_NS, key) for key in old)


def _due_reminders(now: float) -> Iterator[dict]:
    for r in reminders.due(now):
        at = r.due_at or now
        yield {
            "kind": "reminder",
            "ref": r.id,
            "at": at,
            "title": r.text,
            "body": f"This was due {when.say(at, now)}."
            if now - at > LATE
            else f"Reminder for {datetime.fromtimestamp(at):%H:%M}.",
            "severity": "urgent",
        }


def _starting_events(events: list[dict], now: float) -> Iterator[dict]:
    for event in events:
        start, end = float(event["start_at"]), float(event.get("end_at") or 0)
        if event.get("all_day"):
            # In the morning of its first day. It "started" at midnight, and was announced at eleven
            # in the evening before.
            told = datetime.fromtimestamp(start).replace(hour=when.MORNING).timestamp()
            over = start + 86400
        else:
            told, over = start - EVENT_LEAD, max(start + 60, min(end, start + 1800))
        if told <= now < over:
            yield {
                "kind": "event",
                "ref": event["id"],
                "at": start,
                "title": event["title"],
                "body": _event_text(event, now),
                "expires_at": max(end, over),
            }


def _clashes(events: list[dict], now: float) -> Iterator[dict]:
    """Two events at the same time, a day before. A birthday that lasts all day is in nobody's way."""
    timed = [e for e in events if not e.get("all_day") and e.get("status") == "confirmed"]
    for i, first in enumerate(timed):
        for second in timed[i + 1 :]:
            start = float(second["start_at"])
            same = (first["title"], first["start_at"]) == (second["title"], second["start_at"])
            if start < float(first.get("end_at") or 0) and start > now and not same:
                yield {
                    "kind": "conflict",
                    "ref": f"{first['id']}+{second['id']}",
                    "at": start,
                    "title": "Two events at the same time",
                    "body": _clash_text(first, second, now),
                    "expires_at": start,
                    "action_prompt": "Help me sort out two events that overlap.",
                }


def _goals_at_risk(now: float) -> Iterator[dict]:
    for goal in personal_os.list_goals(include_completed=False):
        target, progress = float(goal.get("target_at") or 0), int(goal.get("progress") or 0)
        # Not the moment it is made: whoever just wrote down a goal for Friday knows about it.
        fresh = float(goal.get("created_at") or 0) > now - 86400
        if goal.get("status") == "active" and progress < 80 and not fresh:
            if target - 7 * 86400 <= now <= target:
                yield {
                    "kind": "goal",
                    "ref": goal["id"],
                    "at": target,
                    "title": goal["title"],
                    "body": _goal_text(goal, now),
                    "expires_at": target + 86400,
                    "action_prompt": f"Make a practical plan for my goal: {goal['title']}.",
                }


def scan(
    config: dict | None = None,
    *,
    now: float | None = None,
    browser_connected: bool = False,
) -> list[dict]:
    """The notices that are new at this moment, each stored so that it never comes twice."""
    now = float(now or time.time())
    events = personal_os.list_events(start_at=now - 3600, end_at=now + 86400)
    created: list[dict] = []
    for notices in (
        _due_reminders(now),
        _starting_events(events, now),
        _clashes(events, now),
        _goals_at_risk(now),
    ):
        for notice in notices:
            fingerprint = f"{notice['kind']}:{notice['ref']}:{int(notice['at'])}"
            item = create_notification(
                notice.pop("title"), notice.pop("body"), fingerprint=fingerprint, now=now, **notice
            )
            if item is not None:
                created.append(item)
    return created


def still_open(now: float) -> list[dict]:
    """Reminders that rang on another day and that nobody has dealt with, once each morning.

    What was missed is easily forgotten behind a bell. One that comes back anyway needs no second
    voice, and one whose notice was put away stays silent.
    """
    today = datetime.fromtimestamp(now)
    waiting = {r.id for r in reminders.list_all() if not r.repeat}
    if today.hour < when.MORNING or not waiting:
        return []
    again: list[dict] = []

    def once_more(stored: str | None) -> list[tuple[str, str, float]]:
        item = json.loads(stored) if stored else {}
        told = datetime.fromtimestamp(float(item.get("told") or item.get("created_at") or now))
        if told.date() >= today.date() or _still_true(item, now) is None:
            return []
        item |= {"told": now, "read": False, "updated_at": now}
        since = when.say(float(item["at"]), now)
        again.append({**item, "body": f"Still open. It was due {since}."})
        return [(str(item["id"]), json.dumps(item, ensure_ascii=False), now)]

    for item in list_notifications(include_dismissed=True, limit=200):
        if item.get("kind") == "reminder" and item.get("ref") in waiting:
            # In one step, so that the app and the terminal don't both say it.
            storage.edit(_NS, str(item["id"]), once_more)
    return sorted(again, key=lambda item: float(item["at"]))


def next_moment(now: float) -> float:
    """When there is something to say again: a reminder for 9:00 came up to a minute later."""
    moments = [r.due_at for r in reminders.list_all() if r.due_at and r.due_at > now]
    events = personal_os.list_events(start_at=now, end_at=now + 3600)
    moments += [float(event["start_at"]) - EVENT_LEAD for event in events]
    return min((at for at in moments if at > now), default=now + 3600)


def together(created: list[dict]) -> dict:
    """One message for many: after a week away nobody wants twelve of them in a row."""
    names = [str(item["title"]) for item in created]
    rest = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return {"title": f"{len(names)} things are waiting", "body": ", ".join(names[:3]) + rest}


# Windows toast through PowerShell's WinRT bridge — no dependency, nothing to
# install. Two choices worth knowing about:
# * The app id is Windows PowerShell's own registered AppUserModelID. A toast
#   from an id with no Start-menu shortcut behind it is silently dropped on
#   Windows 10/11, and registering one means writing a shortcut; borrowing
#   PowerShell's means the toast says "Windows PowerShell" but actually shows.
#   The app has a better way (`DesktopApp.announce`), and this for when there
#   is no tray icon to show it.
# * Title and body travel in environment variables and become XML text nodes
#   inside the script, never spliced into the command line — they come from
#   inbox items and model output, i.e. other people's text.
_WINDOWS_TOAST_APP_ID = (
    "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe"
)
_WINDOWS_TOAST_SCRIPT = (
    "$ErrorActionPreference='Stop';"
    "[void][Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime];"
    "[void][Windows.Data.Xml.Dom.XmlDocument,Windows.Data.Xml.Dom,ContentType=WindowsRuntime];"
    "$t=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
    "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
    "$n=$t.GetElementsByTagName('text');"
    "[void]$n.Item(0).AppendChild($t.CreateTextNode($env:CAGENTIC_TOAST_TITLE));"
    "[void]$n.Item(1).AppendChild($t.CreateTextNode($env:CAGENTIC_TOAST_BODY));"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
    "$env:CAGENTIC_TOAST_APP).Show([Windows.UI.Notifications.ToastNotification]::new($t))"
)


def _windows_toast_command() -> list[str]:
    # Windows PowerShell 5.1 specifically: the WinRT type accelerators above
    # are gone in PowerShell 7 (pwsh), and 5.1 ships with every Windows 10/11.
    return [
        processes.program("powershell") or "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-Command",
        _WINDOWS_TOAST_SCRIPT,
    ]


# A title gets one line, and is cut off wherever that ends.
_ONE_LINE = 48


def on_screen(item: dict) -> tuple[str, str]:
    """The title and the text for a message of the system, in which nothing gets lost."""
    title, body = str(item.get("title") or "Cagentic"), plain(str(item.get("body") or ""))
    if len(title) > _ONE_LINE:
        title, body = str(item.get("kind") or "Cagentic").capitalize(), f"{title}\n{body}"
    return title, _beginning(body, 500)


def reply_done(chat: str, name: str, text: str, problem: str = "") -> dict:
    """What the system says about a long reply that came while the person did something else."""
    how = "wasn't answered" if problem else "is answered"
    # A table says nothing in one line.
    words = problem or re.sub(r"^\s*\|.*$", "", text, flags=re.M)
    return {
        "title": f"“{_beginning(name, 28)}” {how}",
        "body": _beginning(" ".join(plain(words).split()), 160),
        "chat": chat,
    }


def _desktop_notify(item: dict) -> None:
    title, body = on_screen(item)
    try:
        if sys.platform == "darwin":
            # It comes from "Script Editor", so the name of the app has to be in the text. The app
            # sends its own (desktop_macos.notify) and needs this one where macOS doesn't take that.
            script = (
                f"display notification {json.dumps(body, ensure_ascii=False)} "
                f'with title "Cagentic" subtitle {json.dumps(title, ensure_ascii=False)}'
            )
            subprocess.run(
                ["osascript", "-e", script],
                check=False,
                timeout=5,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif os.name == "nt":
            env = dict(os.environ)
            env.update(
                CAGENTIC_TOAST_TITLE=title,
                CAGENTIC_TOAST_BODY=body,
                CAGENTIC_TOAST_APP=_WINDOWS_TOAST_APP_ID,
            )
            subprocess.run(
                _windows_toast_command(),
                check=False,
                timeout=10,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # No console window flashing up behind a background daemon.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        elif sys.platform.startswith("linux"):
            subprocess.run(
                ["notify-send", "-a", "Cagentic", "--", title, body],
                check=False,
                timeout=5,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except (OSError, subprocess.SubprocessError):
        _log.debug("desktop notification delivery failed", exc_info=True)


def announce(created: list[dict]) -> None:
    for item in created if len(created) <= 3 else [together(created)]:
        _desktop_notify(item)


# A routine that fails is tried again for so long before anyone is told: Ollama may still be
# starting, or a game may have the memory. A model that was deleted doesn't come back by itself.
PATIENCE = 20 * 60
TRY_AGAIN = 5 * 60  # not more often: some fail only after minutes of loading
_LASTING = ("not_installed", "cant_run", "stopped")


class ProactiveMonitor:
    """Says what is due on time, and does the slower work beside it."""

    def __init__(
        self,
        config: dict,
        *,
        browser_connected: Callable[[], bool] | None = None,
        on_notification: Callable[[dict], None] | None = None,
        # Returns what the routine has to say, or None to be asked again later
        # (the gateway does that while the person is chatting).
        on_routine: Callable[[dict], str | None] | None = None,
    ) -> None:
        raw_proactive_cfg = config.get("proactive")
        proactive_cfg = raw_proactive_cfg if isinstance(raw_proactive_cfg, dict) else {}
        self.config = config
        raw_enabled = proactive_cfg.get("enabled", True)
        self.enabled = raw_enabled if isinstance(raw_enabled, bool) else True
        try:
            raw_interval = proactive_cfg.get("interval", 60)
            interval = 0 if isinstance(raw_interval, bool) else int(raw_interval)
        except (TypeError, ValueError):
            interval = 0
        self.interval = max(30, min(3600, interval or 60))
        raw_notifications = proactive_cfg.get("desktop_notifications", True)
        self.desktop_notifications = (
            raw_notifications if isinstance(raw_notifications, bool) else True
        )
        self.browser_connected = browser_connected or (lambda: False)
        self.on_notification = on_notification
        self.on_routine = on_routine
        # The app's window replaces these two. It knows whether somebody is looking at it.
        self.in_front: Callable[[], bool] = lambda: False
        self.announce: Callable[[list[dict]], None] = announce
        self.for_the_page: set[str] = set()  # what the system hasn't shown, so that the page does
        # Routines that are being tried again: since when, when last, and what is in the way.
        self.failing: dict[str, tuple[float, float, str]] = {}
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def running(self) -> bool:
        return any(thread.is_alive() for thread in self._threads)

    def start(self) -> None:
        if not self.enabled or (self.running and not self._stop.is_set()):
            return
        # An event of their own: one that is still finishing a routine must not go on beside them.
        self._stop = stop = threading.Event()
        self._threads = [
            threading.Thread(target=run, args=(stop,), name=name, daemon=True)
            for run, name in (
                (self._run, "cagentic-proactive"),
                (self._run_sync, "cagentic-sync"),
                (self._run_routines, "cagentic-routines"),
            )
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        reminders.changed.set()
        routines.changed.set()
        patience = time.monotonic() + 2
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=max(0, patience - time.monotonic()))
        self._threads = []

    def tick(self) -> dict:
        """Everything once, in one go."""
        return {
            "notifications": self.look(),
            **self.sync(),
            "routine_results": self.run_routines(),
        }

    def look(self) -> list[dict]:
        """Say what is due now."""
        now = time.time()
        created = scan(self.config, now=now) + still_open(now)
        self._announce(created)
        for item in created:
            self._tell(item)
        return created

    def _announce(self, created: list[dict]) -> None:
        """Have the system show them, or leave it to the page that the person is looking at."""
        if not created:
            return
        if self.desktop_notifications and not self.in_front():
            self.announce(created)
        else:
            self.for_the_page.update(str(item["id"]) for item in created)

    def _tell(self, item: dict) -> None:
        if self.on_notification:
            try:
                self.on_notification(item)
            except Exception:
                _log.warning("proactive notification callback failed", exc_info=True)

    def sync(self) -> dict:
        insecure = bool(self.config.get("insecure_ssl"))
        return {
            "sync_results": integrations.sync_due(insecure=insecure),
            "email_results": inbox.sync_due_email(insecure=insecure),
        }

    def run_routines(self) -> list[dict]:
        """Run what is due. One that is put off, or fails for now, is still due at the next look."""
        results = (self._run_routine(routine) for routine in routines.due_routines())
        return [result for result in results if result]

    def _run_routine(self, routine: dict) -> dict | None:
        if self.on_routine is None:
            return None
        rid, error, code = str(routine["id"]), "", ""
        since, last, _ = self.failing.get(rid, (time.time(), 0.0, ""))
        if time.time() - last < TRY_AGAIN and not routine.get("asked"):
            return None
        output: str | None = None
        try:
            output = self.on_routine(routine)
            if output is None:
                return None
        except Exception as exc:
            code = str(getattr(exc, "code", ""))
            error = str(exc) if code else f"Something went wrong in Cagentic: {exc}"
            _log.warning("routine %s didn't run: %s", rid, exc, exc_info=not code)
            waits = code not in _LASTING and not routine.get("asked")
            if waits and time.time() - since < PATIENCE:
                self.failing[rid] = (since, time.time(), error)
                return None
        self.failing.pop(rid, None)
        done = routines.mark_run(rid, output=output or "", error=error)
        if done is None:
            return None  # deleted while it ran
        # The canned "Your day is on track" used to stand here when nothing had run at all.
        body = f"This didn't run. {error}" if error else output or ""
        if code != "stopped":
            self._show(
                create_notification(
                    str(routine.get("name") or "Routine"),
                    "\n".join(part for part in (routines.late(routine), body) if part),
                    severity="attention" if error else "info",
                    fingerprint=f"routine:{rid}:{done['last_run_at']}",
                    expires_at=time.time() + 7 * 86400,
                    kind="routine",
                    ref=rid,
                    at=done["last_run_at"],
                )
            )
        return {"id": rid, "ok": not error, "error": error or None}

    def _show(self, notice: dict | None) -> None:
        if notice:
            self._announce([notice])
            self._tell(notice)

    def _run(self, stop: threading.Event) -> None:
        while True:
            reminders.changed.clear()
            if stop.is_set():
                return
            pause, seen = 60.0, time.time()
            when.follow_the_zone()
            try:
                self.look()
                # From before that: one that fell due while the last was being shown would wait.
                pause = max(0.2, min(60.0, self.interval, next_moment(seen) - time.time()))
            except Exception:
                _log.warning("looking for what is due failed", exc_info=True)
            reminders.changed.wait(pause)

    def _run_sync(self, stop: threading.Event) -> None:
        # Apart from the rest: a calendar that doesn't answer held up every reminder.
        while not stop.is_set():
            try:
                self.sync()
                prune(time.time())
            except Exception:
                _log.warning("proactive monitor tick failed", exc_info=True)
            stop.wait(self.interval)

    def _run_routines(self, stop: threading.Event) -> None:
        # Apart as well: one takes minutes on a local model, and waits while the person is chatting.
        while True:
            routines.changed.clear()
            if stop.is_set():
                return
            pause = 60.0
            try:
                self.run_routines()
                now = time.time()
                coming = (r["next_run_at"] for r in routines.list_routines(include_disabled=False))
                pause = max(0.2, min(60.0, self.interval, *(at - now for at in coming)))
            except Exception:
                _log.warning("running the routines failed", exc_info=True)
            routines.changed.wait(pause)
