"""Background proactive monitoring and a persistent notification inbox."""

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
from typing import Callable

from . import inbox, integrations, personal_os, reminders, routines, storage

_log = logging.getLogger(__name__)
_NS = "os_notifications"


@dataclass
class Notification:
    id: str
    title: str
    body: str
    severity: str = "attention"
    action_prompt: str = ""
    fingerprint: str = ""
    covers: list[str] = field(default_factory=list)  # fingerprints told in this one as well
    read: bool = False
    dismissed: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    expires_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _new_id() -> str:
    return "n" + secrets.token_hex(4)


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


def _told() -> set[str]:
    """The fingerprints of everything a notice was made for."""
    told: set[str] = set()
    for item in storage.list_values(_NS):
        if isinstance(item, dict):
            told.update(str(mark) for mark in (item.get("fingerprint"), *item.get("covers", ())))
    return told - {"", "None"}


def create_notification(
    title: str,
    body: str,
    *,
    severity: str = "attention",
    action_prompt: str = "",
    fingerprint: str = "",
    covers: list[str] | None = None,
    expires_at: float | None = None,
    now: float | None = None,
) -> dict | None:
    """Persist one notification, returning None when its fingerprint exists."""
    now = float(now or time.time())
    if fingerprint and fingerprint in _told():
        return None
    item = Notification(
        id=_new_id(),
        title=str(title or "Cagentic noticed something")[:160],
        body=str(body or "")[:12000],
        severity=str(severity or "attention"),
        action_prompt=str(action_prompt or "")[:2000],
        fingerprint=str(fingerprint or "")[:160],
        covers=list(covers or ()),
        created_at=now,
        updated_at=now,
        expires_at=expires_at,
    ).to_dict()
    storage.put(_NS, str(item["id"]), item, now)
    return item


def list_notifications(*, include_dismissed: bool = False, limit: int = 50) -> list[dict]:
    now = time.time()
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    if not include_dismissed:
        items = [item for item in items if not item.get("dismissed")]
    items = [
        item
        for item in items
        if item.get("expires_at") is None or float(item.get("expires_at") or 0) >= now
    ]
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


def _fingerprint(insight: dict, now: float) -> str:
    # A daily bucket allows persistent conditions to resurface tomorrow while
    # preventing a one-minute monitor loop from spamming the same alert.
    #
    # What an insight is about, rather than what it says, where the words count down: "Dentist
    # starts in 40 min" was a new one every minute, sixty notices for one event (Dec 2026).
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    about = insight.get("about")
    said = (about,) if about else (insight.get("title"), insight.get("body"))
    payload = "|".join(str(part or "") for part in (day, insight.get("id"), *said))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def scan(
    config: dict | None = None,
    *,
    now: float | None = None,
    browser_connected: bool = False,
) -> list[dict]:
    """Turn what is due and actionable into durable, deduplicated alerts."""
    now = float(now or time.time())
    briefing = personal_os.briefing(config or {}, now=now, browser_connected=browser_connected)
    known = _told()
    created = _remind(now, known)
    for insight in briefing.get("insights") or []:
        if insight.get("id") == "overdue":
            continue  # a notice of its own for each reminder, above
        if insight.get("severity") not in ("urgent", "attention"):
            continue
        fingerprint = _fingerprint(insight, now)
        if fingerprint in known:
            continue
        item = create_notification(
            str(insight.get("title") or "Cagentic noticed something"),
            str(insight.get("body") or ""),
            severity=str(insight.get("severity") or "attention"),
            action_prompt=str(insight.get("action_prompt") or ""),
            fingerprint=fingerprint,
            expires_at=now + 2 * 86400,
            now=now,
        )
        if item is None:
            continue
        created.append(item)
        known.add(fingerprint)
    return created


# More than this at once, after a holiday for instance, and they share one notice.
_REMINDERS_EACH = 3


def _remind(now: float, told: set[str]) -> list[dict]:
    """A notice in its own words for each reminder that has come due.

    They all shared "2 overdue deadlines" with the words of the oldest, so what the second one
    was about was never said (Dec 2026). One that isn't done comes back a day later at the same
    time; one that was moved comes when it is due again.
    """
    due: dict[str, reminders.Reminder] = {}
    for item in reminders.list_all():
        if item.due_at is None or item.due_at > now or item.status not in ("pending", "snoozed"):
            continue
        days = int((now - item.due_at) // 86400)
        mark = f"reminder|{item.id}|{item.due_at}|{days}"
        mark = hashlib.sha256(mark.encode("utf-8")).hexdigest()[:24]
        if mark not in told:
            due[mark] = item

    notices: list[tuple[str, str, list[str]]] = []
    if len(due) > _REMINDERS_EACH:
        listed = " \u00b7 ".join(item.text for item in due.values())
        notices.append((f"{len(due)} reminders are due", listed, list(due)))
    else:
        for mark, item in due.items():
            when = f"Cagentic reminder, due {_when(item.due_at or now, now)}"
            # A title gets one line, and is cut wherever that ends.
            body = f"{item.text}\n{when}" if len(item.text) > 60 else when
            notices.append((item.text, body, [mark]))
    made = (
        create_notification(
            title,
            body,
            severity="urgent",
            action_prompt=f"Help me with what is due: {title}",
            fingerprint=marks[0],
            covers=marks[1:],
            expires_at=now + 2 * 86400,
            now=now,
        )
        for title, body, marks in notices
    )
    return [notice for notice in made if notice]


def _when(due: float, now: float) -> str:
    """ "at 14:05", "yesterday at 14:05", "12 Dec at 14:05"."""
    then, today = time.localtime(due), time.localtime(now)
    at = time.strftime("at %H:%M", then)
    if then[:3] == today[:3]:
        return at
    if then[:3] == time.localtime(now - 86400)[:3]:
        return f"yesterday {at}"
    return f"{then.tm_mday} {time.strftime('%b', then)} {at}"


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
            # AppleScript doesn't know JSON's \u escapes: "Müll rausbringen" was a syntax error,
            # and that notice never came.
            said, about = (json.dumps(text, ensure_ascii=False) for text in (body, title))
            script = f"display notification {said} with title {about}"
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
                ["notify-send", "--", title, body],  # words somebody wrote, not options
                check=False,
                timeout=5,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except (OSError, subprocess.SubprocessError):
        _log.debug("desktop notification delivery failed", exc_info=True)


class ProactiveMonitor:
    """Runs low-cost local checks and due calendar sync in one daemon thread."""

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
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if not self.enabled or self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="cagentic-proactive", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)
        self._thread = None

    def tick(self) -> dict:
        created = scan(
            self.config,
            browser_connected=bool(self.browser_connected()),
        )
        for item in created:
            if self.desktop_notifications:
                _desktop_notify(item)
            if self.on_notification:
                try:
                    self.on_notification(item)
                except Exception:
                    _log.warning("proactive notification callback failed", exc_info=True)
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
            )
            if notice:
                created.append(notice)
                if self.desktop_notifications:
                    _desktop_notify(notice)
                if self.on_notification:
                    try:
                        self.on_notification(notice)
                    except Exception:
                        _log.warning("proactive notification callback failed", exc_info=True)
            routine_results.append(
                {"id": routine["id"], "ok": not bool(error), "error": error or None}
            )
        return {
            "notifications": created,
            "sync_results": sync_results,
            "email_results": email_results,
            "routine_results": routine_results,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                _log.warning("proactive monitor tick failed", exc_info=True)
            if self._stop.wait(self.interval):
                break
