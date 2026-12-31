"""Calendars from elsewhere: a feed that is only read, or a CalDAV calendar, which goes both ways.

Open standards and no vendor's service. Google, Outlook and Apple hand out the address of a feed
(iCalendar); iCloud, Fastmail, Nextcloud and most mail providers speak CalDAV, with a user name and a
password. What the files say is `ical`'s work, talking to a CalDAV server is `caldav`'s, and here is
what is connected, when it is read, and what becomes of it.

- The private address of a feed is a password: whoever has it reads everything. It is sealed like
  one, and nothing here shows it again. It used to stand in the note about a failed update, in the
  list the model reads, and in the log.
- Another calendar's events are copies. What it no longer names goes away here too, and changing the
  copy would be undone a quarter of an hour later, so the tools say where to change it.
- An event made here goes to the CalDAV calendar once, and again when it changed. It was written
  anew at every update, came back as a second event beside the first, undid what was changed on the
  phone, and brought back what was deleted there.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import secrets
import threading
import time
import traceback
from collections.abc import Iterator
from typing import Any, NamedTuple
from urllib.parse import unquote, urlsplit, urlunsplit

import requests

from . import __version__, caldav, hang_up, ical, personal_os, secret_store, storage, web, when
from .fmt import fmt_bytes
from .steps import STOPPED

_log = logging.getLogger(__name__)

KINDS = {"ical", "caldav"}
DIRECTIONS = {"pull", "push", "both"}
EVERY = 900  # seconds from one update to the next
CHANGED = "If you changed it there, type the new one in Settings > Tools."
LATER = 6 * 3600  # until a password that was refused is tried again: some lock the account
_NS = "os_integrations"
_LOCKS: dict[str, threading.Lock] = {}
_MOST = 30_000_000  # bytes of a feed
_SECONDS = 180.0  # for one update, all its requests together
# Read as a whole once a day even when nothing changed: what repeats is only kept for a year ahead.
_WHOLE_AGAIN = 20 * 3600.0


def parse_ical(text: str, now: float | None = None) -> list[dict]:
    """The events of a calendar file."""
    return ical.read(text, now).events


def export_calendar(events: list[dict] | None = None, *, name: str = "Cagentic") -> str:
    items = events if events is not None else personal_os.list_events(include_cancelled=False)
    return ical.write(items, name=name)


class Problem(ValueError):
    """Why a calendar can't be read, in words for the person."""


class Stopped(Problem):
    """The person ended the reply this was for."""

    def __init__(self) -> None:
        super().__init__(STOPPED)


# ------------------------------------------------------- what is connected ----


def source_of(connection: dict) -> str:
    """What the copies of its events are marked with."""
    return f"calendar:{connection['id']}"


def _match(connection_id: str) -> dict | None:
    """A connection by its id, the beginning of it, or its name."""
    asked = str(connection_id or "").strip()
    if not asked:
        return None
    exact = storage.get(_NS, asked)
    if isinstance(exact, dict):
        return exact
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    for fits in (
        lambda item: str(item.get("id", "")).startswith(asked),
        lambda item: str(item.get("name", "")).casefold() == asked.casefold(),
    ):
        matches = [item for item in items if fits(item)]
        if len(matches) == 1:
            return matches[0]
    return None


def _parted(typed: str) -> tuple[str, str, str]:
    """An address the way it was pasted: with webcal://, without a beginning, with a sign-in in it."""
    text = re.sub(r"[\r\n\t]+ *", "", str(typed or "").strip()).strip("<>\"'")
    text = re.sub(r"^(?:webcals?|caldavs?|feed)://", "https://", text, flags=re.IGNORECASE)
    if text and "://" not in text:
        text = "https://" + text
    try:
        parts = urlsplit(text)
        port = f":{parts.port}" if parts.port else ""
        host = parts.hostname or ""
    except ValueError:
        host = ""
    if not host or " " in text or parts.scheme.lower() not in ("http", "https"):
        raise ValueError("a calendar's address begins with https:// or webcal://")
    host = f"[{host}]" if ":" in host else host
    clean = urlunsplit((parts.scheme.lower(), host + port, parts.path or "/", parts.query, ""))
    return clean, unquote(parts.username or ""), unquote(parts.password or "")


def _address(connection: dict) -> str:
    return str(secret_store.unprotect(connection.get("url")) or "")


def host_of(connection: dict) -> str:
    """All of an address that may be shown."""
    return urlsplit(_address(connection)).hostname or "calendar"


def _public(connection: dict) -> dict:
    kind = str(connection.get("kind") or "ical")
    status = str(connection.get("status") or "not_synced")
    problem = str(connection.get("problem") or "")
    read = connection.get("last_synced_at")
    count = int(connection.get("events") or 0)
    detail = "It hasn't been read yet"
    if read:
        said = f"{count} event{'s' if count != 1 else ''}, read {when.say(float(read))}"
        if connection.get("direction") == "push":
            said = f"last written to {when.say(float(read))}"
        detail = f"{problem} It was last read {when.say(float(read))}." if problem else said
    elif problem:
        detail = problem
    return {
        "id": connection.get("id"),
        "name": connection.get("name"),
        "kind": "CalDAV" if kind == "caldav" else "Calendar feed",
        "adapter": kind,
        "managed": True,
        "connected": status == "synced",
        "status": status,
        "detail": detail,
        "note": str(connection.get("note") or ""),
        "endpoint": host_of(connection),
        "direction": connection.get("direction", "pull"),
        "auto_sync": bool(connection.get("auto_sync", True)),
        "sync_interval": int(connection.get("sync_interval") or EVERY),
        "last_synced_at": read,
        "last_error": problem,
        "refused": bool(connection.get("refused")),
        "created_at": connection.get("created_at"),
        "updated_at": connection.get("updated_at"),
    }


def _whole_seconds(value: Any) -> int:
    try:
        seconds = int(value or EVERY)
    except (TypeError, ValueError):
        seconds = EVERY
    return max(300, min(86400, seconds))


def _kind(kind: str, url: str, password: str) -> str:
    """Which of the two it is. The model says "ical" about everything, iCloud included."""
    said = str(kind or "").strip().lower().replace("icalendar", "ical").replace("ics", "ical")
    parts = urlsplit(url)
    dav = "dav" in f"{parts.hostname}{parts.path}".lower()
    if said in ("", "ical") and password and not parts.path.lower().endswith((".ics", ".ical")):
        return "caldav" if dav or not said else said
    return said or "ical"


def create_connection(
    name: str,
    kind: str,
    url: str,
    *,
    username: str = "",
    password: str = "",
    direction: str | None = None,
    auto_sync: bool = True,
    sync_interval: Any = EVERY,
    verify_ssl: bool = True,
) -> dict:
    """Note a calendar down. `connect` also looks whether it can be read."""
    address, its_user, its_password = _parted(url)
    username, password = str(username or its_user).strip(), clean(password or its_password)
    clean_kind = _kind(kind, address, password)
    if clean_kind not in KINDS:
        raise ValueError(f"a calendar is 'ical' (a feed) or 'caldav', not '{clean_kind}'")
    clean_direction = str(direction or ("both" if clean_kind == "caldav" else "pull")).lower()
    if clean_direction not in DIRECTIONS:
        raise ValueError(f"the direction is 'pull', 'push' or 'both', not '{clean_direction}'")
    if clean_kind == "ical" and clean_direction != "pull":
        raise ValueError("a feed can only be read. Writing to a calendar takes CalDAV")
    clean_name = str(name or "").strip() or urlsplit(address).hostname or "Calendar"
    now = time.time()
    connection = {
        "id": "i" + secrets.token_hex(4),
        "name": clean_name[:120],
        "kind": clean_kind,
        # Sealed to the Windows account where it can be (secret_store.py).
        "url": secret_store.protect(address),
        "username": username.strip()[:240],
        "password": secret_store.protect(password[:2000]),
        "direction": clean_direction,
        "auto_sync": bool(auto_sync),
        "sync_interval": _whole_seconds(sync_interval),
        "verify_ssl": bool(verify_ssl),
        "status": "not_synced",
        "last_synced_at": None,
        "last_attempt_at": None,
        "problem": "",
        "created_at": now,
        "updated_at": now,
    }
    storage.put(_NS, str(connection["id"]), connection, now)
    return _public(connection)


def connect(
    name: str,
    url: str,
    *,
    kind: str = "",
    session: Any = None,
    insecure: bool = False,
    **more: Any,
) -> dict:
    """Connect a calendar and read it at once. One that can't be read isn't kept.

    It was only noted down, under a cheerful "OK", and nobody heard that the password was wrong.
    """
    address, user, _ = _parted(url)
    user = str(more.get("username") or user).strip()
    for item in storage.list_values(_NS):
        if isinstance(item, dict) and (_address(item), item.get("username")) == (address, user):
            password = clean(more.get("password"))
            if password in ("", secret_store.unprotect(item.get("password"))):
                raise Problem(f"This calendar is already connected, as '{item.get('name')}'.")
            return _with_new_password(item, password, session, insecure)
    made = create_connection(name, kind, url, **more)
    try:
        _no_way_in(made)
        result = sync_connection(str(made["id"]), session=session, insecure=insecure)
    except BaseException:
        delete_connection(str(made["id"]), remove_imported_events=True)
        raise
    if not result["ok"]:
        delete_connection(str(made["id"]), remove_imported_events=True)
        raise Problem(str(result["error"]))
    if not str(name or "").strip():
        host = f".{made['endpoint']}"
        known = [called for ends, called in _CALLED.items() if host.endswith(ends)]
        for called in [result["called"], *known]:
            if called:
                update_connection(str(made["id"]), name=called)
                break
    return {**result, "connection": _public(_match(str(made["id"])) or {})}


# An account has many calendars, so none of their names is its own.
_CALLED = {".icloud.com": "iCloud", ".fastmail.com": "Fastmail", ".yahoo.com": "Yahoo"}


def _with_new_password(known: dict, password: str, session: Any, insecure: bool) -> dict:
    """The same calendar connected once more, because its password has changed."""
    cid = str(known["id"])
    update_connection(cid, password=password)
    result = sync_connection(cid, session=session, insecure=insecure)
    if not result["ok"]:
        _note(cid, password=known.get("password"))
        raise Problem(str(result["error"]))
    return result


def new_password(connection_id: str, password: str, *, insecure: bool = False) -> dict:
    """Go on with a calendar whose password has changed."""
    known = _match(connection_id)
    if known is None:
        raise Problem("There is no such calendar any more.")
    if not clean(password):
        raise Problem("Type the new password first.")
    return _with_new_password(known, clean(password), None, insecure)


def clean(typed: Any) -> str:
    """What was typed, without what is copied along with it: a line break at the end of a password.
    In the name of a mail folder one would begin a command of its own."""
    return re.sub(r"[\x00-\x1f\x7f\u200b-\u200f\ufeff]", "", str(typed or "")).strip()


def _no_way_in(made: dict) -> None:
    """Services that let no program in with a password, and what works with them instead."""
    if made["adapter"] != "caldav":
        return
    host = str(made["endpoint"])
    if host.endswith(("google.com", "googleusercontent.com", "googleapis.com")):
        raise Problem(f"Google lets no other program into a calendar with a password. {_GOOGLE}")
    if host.endswith(("outlook.com", "office365.com", "office.com", "live.com")):
        raise Problem(f"Outlook lets no other program into a calendar with a password. {_OUTLOOK}")


_GOOGLE = (
    "Its secret address works: open Google Calendar in the browser, then Settings, choose the "
    "calendar on the left, and copy 'Secret address in iCal format'."
)
_OUTLOOK = (
    "Its published address works: open Outlook in the browser, then Settings, Calendar, Shared "
    "calendars, publish the calendar, and copy the ICS link."
)
_ICLOUD = (
    "In the Calendar app, share the calendar as a public one and copy its link, or connect "
    "caldav.icloud.com with your Apple account and an app-specific password."
)


def list_connections() -> list[dict]:
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    items.sort(key=lambda item: str(item.get("name") or "").casefold())
    return [_public(item) for item in items]


def update_connection(connection_id: str, **changes: Any) -> dict | None:
    current = _match(connection_id)
    if current is None:
        return None
    new: dict[str, Any] = {}
    if "name" in changes:
        new["name"] = str(changes["name"] or "").strip()[:120]
        if not new["name"]:
            raise ValueError("a calendar needs a name")
    if "url" in changes:
        new["url"] = secret_store.protect(_parted(str(changes["url"]))[0])
        new |= {"home": "", "tags": {}, "etag": "", "modified": ""}
    if changes.get("username") is not None:
        new["username"] = str(changes["username"])[:240]
    if changes.get("password") is not None:
        new["password"] = secret_store.protect(clean(changes["password"])[:2000])
    if "direction" in changes:
        new["direction"] = str(changes["direction"] or "pull").lower()
        if new["direction"] not in DIRECTIONS:
            raise ValueError(f"the direction is 'pull', 'push' or 'both', not '{new['direction']}'")
        if current.get("kind") == "ical" and new["direction"] != "pull":
            raise ValueError("a feed can only be read")
    for key in ("auto_sync", "verify_ssl"):
        if key in changes:
            new[key] = bool(changes[key])
    if "sync_interval" in changes:
        new["sync_interval"] = _whole_seconds(changes["sync_interval"])
    stored = _note(str(current["id"]), **new)
    return _public(stored) if stored else None


def _note(connection_id: str, **new: Any) -> dict | None:
    # An older version kept the whole address in "last_error".
    return storage.amend(_NS, connection_id, new, forget=("last_error",))


def delete_connection(connection_id: str, *, remove_imported_events: bool = False) -> bool:
    current = _match(connection_id)
    if current is None or not storage.delete(_NS, str(current["id"])):
        return False
    if remove_imported_events:
        personal_os.forget_events(source_of(current))
    return True


def names() -> dict[str, str]:
    """What the calendars are called, by the mark their events carry."""
    items = [item for item in storage.list_values(_NS) if isinstance(item, dict)]
    return {source_of(item): str(item.get("name") or "") for item in items}


def behind(now: float | None = None) -> list[str]:
    """Calendars that couldn't be read for a while, a line each. "You have nothing on Thursday" was
    said with a calendar that had been out of reach since Monday."""
    now = time.time() if now is None else now
    lines = []
    for item in list_connections():
        read = float(item["last_synced_at"] or 0)
        if item["last_error"] and item["direction"] != "push" and now - read > 3 * 3600:
            lines.append(
                f"The calendar '{item['name']}' was last read {when.say(read, now)}, so this may be "
                f"out of date. {item['last_error']}"
            )
    return lines


# ----------------------------------------------------------------- reading ----


class _Read(NamedTuple):
    events: list[dict] | None  # None: nothing has changed since the last time
    remember: dict[str, Any]
    pushed: int = 0
    called: str = ""
    note: str = ""


def _signed_in(connection: dict) -> tuple[str, str] | None:
    if not (connection.get("username") or connection.get("password")):
        return None
    password = str(secret_store.unprotect(connection.get("password")) or "")
    # As bytes: `requests` makes Latin-1 of a text, and a password with a "ş" failed in our own code.
    user = str(connection.get("username") or "").encode()
    return user, password.encode()  # type: ignore[return-value]


def _recent(connection: dict, now: float) -> bool:
    return now - float(connection.get("whole_at") or 0) < _WHOLE_AGAIN


def _feed(connection: dict, session: Any, now: float) -> _Read:
    headers = {"Accept": "text/calendar, */*;q=0.5", "User-Agent": f"Cagentic/{__version__}"}
    if _recent(connection, now):  # "only if it changed", where the server can tell
        for ours, name in (("etag", "If-None-Match"), ("modified", "If-Modified-Since")):
            if connection.get(ours):
                headers[name] = str(connection[ours])
    response = session.get(
        _address(connection),
        auth=_signed_in(connection),
        timeout=(10, 60),  # Google puts a large calendar together while we wait
        verify=bool(connection.get("verify_ssl", True)),
        headers=headers,
        stream=True,
    )
    with contextlib.closing(response):
        if response.status_code == 304:
            return _Read(None, {})
        if response.status_code >= 400:
            raise caldav.Refused(response.status_code)
        data = bytearray()
        for piece in response.iter_content(65536):
            data += piece
            if len(data) > _MOST:
                raise Problem(f"What is at that address is larger than {fmt_bytes(_MOST)}.")
    charset = re.search(r"charset=\"?([\w.-]+)", response.headers.get("Content-Type", ""), re.I)
    found = ical.read(ical.decoded(bytes(data), charset[1] if charset else ""), now)
    remember = {
        "etag": response.headers.get("ETag", ""),
        "modified": response.headers.get("Last-Modified", ""),
        "whole_at": now,
    }
    return _Read(found.events, remember, 0, found.name, _unknown_places(found.unknown))


def _unknown_places(places: list[str]) -> str:
    if not places:
        return ""
    named = ", ".join(f"'{place}'" for place in dict.fromkeys(places))
    return (
        f"Some of its times are for a time zone this computer doesn't know ({named}). "
        "They are shown as they stand there."
    )


# ------------------------------------------------------------- both ways ----


class _Theirs(NamedTuple):
    """The other calendar's copy of an event made here."""

    kept: caldav.Kept
    said: dict[str, Any]


def _sum(event: dict) -> str:
    """What an event says, in a few letters: the same letters, and nothing has to be sent."""
    said = [event.get(name) or "" for name in ("title", "description", "location", "status")]
    said += [round(float(event[name])) for name in ("start_at", "end_at")]
    text = json.dumps([*said, bool(event.get("all_day"))])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _caldav(connection: dict, session: Any, now: float) -> _Read:
    server = caldav.Server(
        session, _signed_in(connection), bool(connection.get("verify_ssl", True))
    )
    home, alone = str(connection.get("home") or ""), bool(connection.get("alone"))
    shelves: list[caldav.Shelf] = []
    if home:
        with contextlib.suppress(caldav.Refused, caldav.NoCalendar):
            shelves = server.shelves(home, alone)
    if not shelves:  # the first time, or the calendars have moved
        home, alone = server.home(_address(connection))
        shelves = server.shelves(home, alone)
    if not shelves:
        raise caldav.NoCalendar
    direction = connection.get("direction", "both")
    tags = {shelf.url: shelf.tag for shelf in shelves}
    unchanged = all(tags.values()) and tags == connection.get("tags") and _recent(connection, now)
    remember: dict[str, Any] = {"home": home, "alone": alone}
    kept: list[caldav.Kept] | None = None
    if direction != "push" and not unchanged:
        kept = [one for shelf in shelves for one in server.events(shelf.url)]
        remember |= {"tags": tags, "whole_at": now}

    own = {
        ical.uid_of(event): event
        for event in personal_os.list_events(include_cancelled=True)
        if event.get("source") == "cagentic"
    }
    sent: dict[str, dict] = dict(connection.get("sent") or {})
    ours = {*own, *sent}
    events: list[dict] = []
    theirs: dict[str, _Theirs] = {}
    unknown: list[str] = []
    for one in kept or []:
        try:
            found = ical.read(one.text, now)
        except ical.NotACalendar:
            continue
        unknown += found.unknown
        first = found.events[0] if found.events else None
        if first and first["uid"] in ours and not first["series"]:
            theirs[first["uid"]] = _Theirs(one, first)
            continue
        events += found.events
    for uid in {str(event["series"]) for event in events} & ours:
        # Somebody made it come every week over there. From now on it is that calendar's.
        if event := own.pop(uid, None):
            personal_os.delete_event(str(event["id"]))
        sent.pop(uid, None)
    note = _unknown_places(unknown)
    pushed = 0
    if direction != "pull":
        shelf = _shelf_for_ours(shelves, str(connection.get("push_to") or ""))
        remember["push_to"] = shelf.url if shelf else ""
        remember["push_name"] = shelf.name if shelf else ""
        if shelf is None:
            note = "This calendar can only be read, so events made in Cagentic aren't added to it."
        else:
            exchange = _Exchange(server, shelf, sent, theirs if kept is not None else None)
            try:
                exchange.run(own)
            finally:
                # Also when it breaks off: what has been sent must not be sent as new again.
                _note(str(connection["id"]), sent=sent)
            pushed, note = exchange.count, exchange.note() or note
    return _Read(None if kept is None else events, remember, pushed, "", note)


def _shelf_for_ours(shelves: list[caldav.Shelf], before: str) -> caldav.Shelf | None:
    """The calendar our own events go to: the one they went to before, or the first that takes any."""
    open_ones = [shelf for shelf in shelves if shelf.writable]
    return next((s for s in open_ones if s.url == before), open_ones[0] if open_ones else None)


class _Exchange:
    """Brings our events and their copies over there together, one by one.

    `sent` holds what both sides said the last time. What differs from it is what somebody changed
    since, and that goes to the other side. With `theirs` None nothing has changed over there.
    """

    def __init__(
        self,
        server: caldav.Server,
        shelf: caldav.Shelf,
        sent: dict[str, dict],
        theirs: dict[str, _Theirs] | None,
    ) -> None:
        self.server, self.shelf, self.sent, self.theirs = server, shelf, sent, theirs
        self.count = 0
        self.refused: list[tuple[str, int]] = []

    def run(self, own: dict[str, dict]) -> None:
        for uid in [*own, *(uid for uid in self.sent if uid not in own)]:
            event = own.get(uid)
            try:
                if event is None or event.get("status") == "cancelled":
                    self._gone_here(uid)
                else:
                    self._one(uid, event)
            except caldav.Refused as exc:
                # One it doesn't like is no reason to keep back the others, or what was read.
                self.refused.append((str((event or {}).get("title") or "an event"), exc.status))
                if exc.status in (403, 405) or len(self.refused) > 4:
                    return

    def note(self) -> str:
        if not self.refused:
            return ""
        title, status = self.refused[0]
        if status in (403, 405):
            return f"Events made in Cagentic can't be added there: it takes no changes (error {status})."
        others = f" and {len(self.refused) - 1} more" if len(self.refused) > 1 else ""
        return f"'{title}'{others} couldn't be sent there (error {status}). It is tried again by itself."

    def _gone_here(self, uid: str) -> None:
        before, other = self.sent.get(uid), (self.theirs or {}).get(uid)
        if other is not None or (self.theirs is None and before is not None):
            self.server.delete(other.kept.url if other else str((before or {})["url"]))
            self.count += 1
        self.sent.pop(uid, None)

    def _one(self, uid: str, event: dict) -> None:
        before, says = self.sent.get(uid), _sum(event)
        other = (self.theirs or {}).get(uid)
        if other is not None:
            self._settle(uid, event, says, before, other)
        elif before is None or before["said"] != says:
            url = str(before["url"]) if before else caldav.address(self.shelf.url, uid)
            self._send(uid, url, ical.write([event]), says)
        elif self.theirs is not None:
            # Deleted on the phone. It came back a quarter of an hour later.
            personal_os.update_event(str(event["id"]), status="cancelled")
            del self.sent[uid]

    def _settle(
        self, uid: str, event: dict, says: str, before: dict | None, other: _Theirs
    ) -> None:
        """One event that is on both sides."""
        there = _sum(other.said)
        if there != says:
            changed_here = before is None or before["said"] != says
            changed_there = before is None or before["said"] != there
            if changed_here and changed_there:  # the later one counts
                changed_there = ical.changed_at(other.kept.text) > float(event["updated_at"] or 0)
            if not changed_there:
                fields = [key for key in personal_os.SHARED if event.get(key) != other.said[key]]
                text = ical.rewritten(other.kept.text, event, fields)
                return self._send(uid, other.kept.url, text, says, other.kept.tag)
            personal_os.take_over(str(event["id"]), other.said)
        self.sent[uid] = {"url": other.kept.url, "said": there}

    def _send(self, uid: str, url: str, text: str, says: str, tag: str = "") -> None:
        try:
            self.server.put(url, text, tag)
        except caldav.Refused as exc:
            if exc.status == 412:
                return  # changed over there this very moment: the next update sees to it
            raise
        self.sent[uid] = {"url": url, "said": says}
        self.count += 1


# ----------------------------------------------------------------- updates ----


@contextlib.contextmanager
def alone(
    connection_id: str, busy: str = "Another update of this calendar is still running."
) -> Iterator[None]:
    """The update by itself and the one somebody asks for can meet: one after the other."""
    lock, reply = _LOCKS.setdefault(connection_id, threading.Lock()), hang_up.current()
    until = time.monotonic() + _SECONDS
    while not lock.acquire(timeout=0.2):
        if (reply is not None and reply.ended) or time.monotonic() > until:
            raise Problem(busy)
    try:
        yield
    finally:
        lock.release()


def sync_connection(connection_id: str, *, session: Any = None, insecure: bool = False) -> dict:
    """*insecure*: the person has switched off the check of certificates, for everything."""
    connection = _match(connection_id)
    if connection is None:
        raise ValueError("there is no such calendar")
    with alone(str(connection["id"])):
        # As it is now: the update we waited for has changed it.
        connection = _match(str(connection["id"])) or connection
        if insecure:
            connection = {**connection, "verify_ssl": False}
        return _sync_connection(connection, session)


def _sync_connection(connection: dict, session: Any) -> dict:
    cid, now = str(connection["id"]), time.time()
    _note(cid, last_attempt_at=now, status="syncing")
    new = changed = gone = 0
    source = source_of(connection)
    try:
        got = _read(connection, session, now)
        if got.events is not None and _match(cid) is not None:
            new, changed, gone = personal_os.import_events(source, got.events, now - ical.BACK, now)
            got.remember["events"] = len(got.events)
    except Exception as exc:  # noqa: BLE001 - one calendar must not keep the others from being read
        problem = _why(exc, connection)
        if isinstance(exc, Stopped):
            stored = _note(cid, status=connection.get("status"))
        else:
            refused = isinstance(exc, caldav.Refused) and exc.status == 401
            if refused and connection.get("last_synced_at"):
                problem += f" {CHANGED}"
            stored = _note(cid, status="error", problem=problem, refused=refused)
        return {
            "ok": False,
            "error": problem,
            "connection": _public(stored or connection),
            "imported": new,
            "updated": changed,
            "removed": gone,
            "pushed": 0,
        }
    done = {"status": "synced", "last_synced_at": time.time(), "problem": "", "refused": False}
    stored = _note(cid, **done, note=got.note, **got.remember)
    if stored is None:  # disconnected meanwhile
        personal_os.forget_events(source)
    return {
        "ok": True,
        "connection": _public(stored or connection),
        "imported": new,
        "updated": changed,
        "removed": gone,
        "pushed": got.pushed,
        "called": got.called,
        "writes_to": str((stored or {}).get("push_name") or ""),
    }


def _read(connection: dict, session: Any, now: float) -> _Read:
    read = _caldav if connection.get("kind") == "caldav" else _feed
    if not _address(connection):
        raise Problem(
            "Its address was locked to another Windows account and can't be read here. Disconnect "
            "this calendar and connect it again."
        )
    if session is not None:
        return read(connection, session, now)
    reply = hang_up.current()
    with web._within(_SECONDS, bool(connection.get("verify_ssl", True))) as (session, call):
        try:
            return read(connection, session, now)
        except requests.RequestException:
            if reply is not None and reply.ended:
                raise Stopped from None
            if call.ended:
                raise Problem(f"The answer of {host_of(connection)} took too long.") from None
            raise


def _why(exc: Exception, connection: dict) -> str:
    """What went wrong, for the person. Only the host is named: the rest of a private address is
    as good as a password, and the text of an error from `requests` holds all of it."""
    host = host_of(connection)
    if isinstance(exc, Problem):
        return str(exc)
    if isinstance(exc, ical.NotACalendar):
        help_ = _GOOGLE if host.endswith("google.com") else ""
        if host.endswith(("outlook.com", "office365.com", "office.com", "live.com")):
            help_ = _OUTLOOK
        elif host.endswith("icloud.com"):
            help_ = _ICLOUD
        return f"{_capital(str(exc))}. {help_}".strip()
    if isinstance(exc, caldav.Elsewhere):
        return (
            f"The address on {host} leads on to {exc.host}, and your password isn't sent there by "
            f"itself. Connect https://{exc.host} if that is the right one."
        )
    if isinstance(exc, caldav.NoCalendar):
        return _no_calendar(host)
    if isinstance(exc, caldav.Refused):
        return _refused(exc.status, host, connection)
    # Never its message, which names the whole address.
    expected = isinstance(exc, requests.RequestException)
    where = "" if expected else "\n" + "".join(traceback.format_tb(exc.__traceback__))
    _log.warning("calendar on %s: %s%s", host, type(exc).__name__, where)
    if isinstance(exc, requests.exceptions.SSLError) and web.speaks_no_https(exc):
        return (
            f"{host} takes no secure connection there, so nothing was read. If that is right, its "
            "address begins with http:// and not https://."
        )
    if isinstance(exc, requests.exceptions.SSLError):
        return (
            f"The certificate of {host} was not accepted, so nothing was read. The address may be "
            "wrong, or a program on this network opens secure connections with a certificate of "
            "its own. `/set insecure_ssl true` switches the check off, and makes every connection "
            "less safe."
        )
    if type(exc) in _SAID_BY_WEB:
        return _capital(web.describe_request_error(exc, _address(connection))[len("ERROR: ") :])
    if isinstance(exc, requests.RequestException):
        return f"The connection to {host} broke off ({type(exc).__name__})."
    return f"Something went wrong in Cagentic while reading it ({type(exc).__name__})."


# What `web` finds words for without quoting the address.
_SAID_BY_WEB = (
    requests.exceptions.ConnectionError,
    requests.exceptions.ConnectTimeout,
    requests.exceptions.ReadTimeout,
    requests.exceptions.ProxyError,
    requests.exceptions.TooManyRedirects,
)


def _capital(said: str) -> str:
    """With a capital letter, unless it begins with the name of a host."""
    return said if "." in said.split(" ", 1)[0] else said[:1].upper() + said[1:]


def _no_calendar(host: str) -> str:
    return (
        f"There is no calendar at that address on {host}. Its help pages name the CalDAV address."
    )


def _refused(status: int, host: str, connection: dict) -> str:
    if status == 401 and connection.get("password"):
        return (
            f"The user name or the password was not accepted by {host}. Many services, iCloud and "
            "Fastmail among them, want an app password here. It is made in the settings of your "
            "account there."
        )
    if status == 401:
        return f"A user name and a password are needed for the calendar on {host}."
    if status == 403 and connection.get("password"):
        return f"This account may not read the calendar on {host} (error 403)."
    if status in (403, 404, 410):
        if connection.get("kind") == "caldav":
            return _no_calendar(host)
        return (
            f"There is no calendar at this address on {host}. A private address stops working when "
            "it is reset: copy the new one from your calendar's settings."
        )
    if status == 429 or status >= 500:
        return f"The server {host} has trouble right now (error {status}). It is asked again later."
    return f"The calendar was not handed out by {host} (error {status})."


def due_connections(now: float | None = None) -> list[dict]:
    now = float(now or time.time())
    due: list[dict] = []
    for raw in storage.list_values(_NS):
        if not isinstance(raw, dict) or not raw.get("auto_sync", True):
            continue
        last, every = (
            float(raw.get("last_attempt_at") or 0),
            _whole_seconds(raw.get("sync_interval")),
        )
        if raw.get("refused"):
            every = max(every, LATER)
        # A clock that was wrong and is right again: "last" lies ahead, and nothing was ever due.
        if now - last >= every or last > now:
            due.append(raw)
    return due


def sync_due(*, session: Any = None, insecure: bool = False) -> list[dict]:
    results = []
    for item in due_connections():
        with contextlib.suppress(ValueError):  # disconnected, or somebody is reading it already
            results.append(sync_connection(str(item["id"]), session=session, insecure=insecure))
    return results
