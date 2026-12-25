"""What Cagentic says by itself: a reminder that is due, an event that starts, a routine's result.

Every notice is about one thing, under its own name, and comes once. They used to be made from the
day's overview, so two reminders were "2 overdue deadlines" with the text of the first one, the
minutes in "starts in 14 min" made a new one every minute, and all of them came again at midnight.

A notice stays in the list until it is dealt with. One about a reminder goes away by itself when
that reminder is done, deleted or set to another time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable, Iterator

from . import inbox, integrations, personal_os, reminders, routines, storage, when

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


def _still_current(item: dict, now: float, waiting: dict[str, float]) -> bool:
    expires = item.get("expires_at")
    if item.get("dismissed") or (expires is not None and float(expires) < now):
        return False
    return item.get("kind") != "reminder" or waiting.get(str(item.get("ref"))) == item.get("at")


def list_notifications(*, include_dismissed: bool = False, limit: int = 50) -> list[dict]:
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    if not include_dismissed:
        waiting = {r.id: r.due_at for r in reminders.list_all() if r.due_at}
        items = [item for item in items if _still_current(item, time.time(), waiting)]
    items.sort(key=lambda item: float(item.get("created_at") or 0), reverse=True)
    return items[: max(1, min(200, int(limit)))]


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


def prune(now: float) -> int:
    """Forget old notices, except where a reminder is still open: without it, it would ring again."""
    waiting = {r.id for r in reminders.list_all()}
    old = [
        str(item["id"])
        for item in storage.list_values(_NS)
        if isinstance(item, dict)
        and float(item.get("created_at") or 0) < now - KEEP_DAYS * 86400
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
            said = personal_os.say_span(event, now)
            place = f" · {event['location']}" if event.get("location") else ""
            yield {
                "kind": "event",
                "ref": event["id"],
                "at": start,
                "title": event["title"],
                "body": f"{said[0].upper()}{said[1:]}{place}",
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
                    "body": f"{first['title']} and {second['title']} overlap {when.say(start, now)}.",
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
                    "body": f"This goal is at {progress}% and due {when.say(target, now, timed=False)}.",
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


def _next_moment(now: float) -> float:
    """When there is something to say again: a reminder for 9:00 came up to a minute later."""
    moments = [r.due_at for r in reminders.list_all() if r.due_at and r.due_at > now]
    events = personal_os.list_events(start_at=now, end_at=now + 3600)
    moments += [float(event["start_at"]) - EVENT_LEAD for event in events]
    return min((at for at in moments if at > now), default=now + 3600)


def _together(created: list[dict]) -> dict:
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
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-Command",
        _WINDOWS_TOAST_SCRIPT,
    ]


def _desktop_notify(item: dict) -> None:
    title = str(item.get("title") or "Cagentic")[:120]
    body = str(item.get("body") or "")[:500]
    try:
        if sys.platform == "darwin":
            # It comes from "Script Editor", so the name of the app has to be in the text.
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


class ProactiveMonitor:
    """Says what is due on time, and does the slower work beside it."""

    def __init__(
        self,
        config: dict,
        *,
        browser_connected: Callable[[], bool] | None = None,
        on_notification: Callable[[dict], None] | None = None,
        # Returns the routine's output, or None to defer it to a later tick
        # (the gateway does that while a chat turn is running).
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
                (self._run_work, "cagentic-routines"),
            )
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        reminders.changed.set()
        patience = time.monotonic() + 2
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=max(0, patience - time.monotonic()))
        self._threads = []

    def tick(self) -> dict:
        """Everything once, in one go."""
        return {"notifications": self.look(), **self.work()}

    def look(self) -> list[dict]:
        """Say what is due now."""
        created = scan(self.config)
        if self.desktop_notifications and created:
            for item in created if len(created) <= 3 else [_together(created)]:
                _desktop_notify(item)
        for item in created:
            self._tell(item)
        return created

    def _tell(self, item: dict) -> None:
        if self.on_notification:
            try:
                self.on_notification(item)
            except Exception:
                _log.warning("proactive notification callback failed", exc_info=True)

    def work(self) -> dict:
        """Calendars, mail and routines: what takes a while."""
        sync_results = integrations.sync_due()
        email_results = inbox.sync_due_email()
        routine_results: list[dict] = []
        for routine in routines.due_routines():
            output: str | None = ""
            error = ""
            try:
                output = (
                    self.on_routine(routine)
                    if self.on_routine
                    else routines.fallback_output(routine)
                )
                if output is None:
                    # Deferred, not run: leave last_run_key alone so the next
                    # tick picks it up again.
                    continue
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                output = routines.fallback_output(routine)
                _log.warning("proactive routine failed", exc_info=True)
            completed = routines.mark_run(str(routine["id"]), output=output, error=error)
            notice = create_notification(
                str(routine.get("name") or "Proactive routine"),
                output,
                severity="attention" if error else "info",
                action_prompt="Help me act on this proactive briefing.",
                fingerprint=f"routine:{routine['id']}:{completed.get('last_run_key') if completed else ''}",
                expires_at=time.time() + 7 * 86400,
                kind="routine",
                ref=str(routine["id"]),
                at=time.time(),
            )
            if notice:
                if self.desktop_notifications:
                    _desktop_notify(notice)
                self._tell(notice)
            routine_results.append(
                {"id": routine["id"], "ok": not bool(error), "error": error or None}
            )
        return {
            "sync_results": sync_results,
            "email_results": email_results,
            "routine_results": routine_results,
        }

    def _run(self, stop: threading.Event) -> None:
        while True:
            reminders.changed.clear()
            if stop.is_set():
                return
            pause = 60.0
            try:
                self.look()
                now = time.time()
                pause = max(0.5, min(60.0, self.interval, _next_moment(now) - now))
            except Exception:
                _log.warning("looking for what is due failed", exc_info=True)
            reminders.changed.wait(pause)

    def _run_work(self, stop: threading.Event) -> None:
        # Apart from the rest: a calendar that doesn't answer, or a routine that takes minutes on a
        # local model, held up every reminder.
        while not stop.is_set():
            try:
                self.work()
                prune(time.time())
            except Exception:
                _log.warning("proactive monitor tick failed", exc_info=True)
            stop.wait(self.interval)
