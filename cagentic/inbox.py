"""The inbox: what was put aside here, and what is unread in the person's mailboxes.

Of a mail it holds who wrote, when and about what, never the text, and nothing is changed in the
mailbox. Asking the server is `imap`'s work; here is which mailboxes there are and what becomes of
their mail.

- A mailbox is read before it is kept, so a wrong password is said at once.
- A mail is new here for as long as it is unread there. One that was read on the phone stayed new for
  ever, and with it the count of what is waiting.
"""

from __future__ import annotations

import contextlib
import imaplib
import json
import logging
import queue
import re
import secrets
import socket
import ssl
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any

from . import hang_up, imap, secret_store, storage, when
from .integrations import CHANGED, LATER, Problem, Stopped, _whole_seconds, alone, clean

_log = logging.getLogger(__name__)

ITEM_NS = "os_inbox_items"
CONNECTION_NS = "os_inbox_connections"
ITEM_STATUSES = {"new", "read", "done", "archived"}
OPEN = ("new", "read")
ITEM_KINDS = {"capture", "email", "task", "message", "document"}
# What models call these. Each of them was an error, and the thing was not put down at all.
STATUSES = {
    word: status
    for status, words in {
        "new": "new unread open pending todo active",
        "read": "read seen",
        "done": "done completed complete finished closed resolved handled",
        "archived": "archived archive dismissed hidden",
    }.items()
    for word in words.split()
}
PRIORITIES = {
    word: level
    for level, words in enumerate(
        (
            "none low normal default",
            "medium moderate",
            "high important",
            "urgent critical highest top",
        )
    )
    for word in words.split()
}


def priority_of(said: Any) -> int:
    """0 to 3, from a number or from "high"."""
    word = str(said or "").strip().lower().removesuffix(" priority")
    try:
        return max(0, min(3, PRIORITIES.get(word) or int(float(word or 0))))
    except (ValueError, OverflowError):
        return 0


def _new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(4)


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
class InboxItem:
    id: str
    title: str
    summary: str = ""
    kind: str = "capture"
    source: str = "cagentic"
    external_id: str = ""
    sender: str = ""
    url: str = ""
    status: str = "new"
    priority: int = 0
    tags: list[str] = field(default_factory=list)
    received_at: float = field(default_factory=time.time)
    snoozed_until: float | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


def create_item(
    title: str,
    *,
    summary: str = "",
    kind: str = "capture",
    source: str = "cagentic",
    external_id: str = "",
    sender: str = "",
    url: str = "",
    priority: Any = 0,
    tags: list[str] | None = None,
    received_at: Any = None,
) -> dict:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("inbox item title is required")
    clean_kind = str(kind or "capture").lower()
    if clean_kind not in ITEM_KINDS:
        raise ValueError(f"invalid inbox item kind: {clean_kind}")
    clean_source = str(source or "cagentic")[:120]
    clean_external = str(external_id or "")[:500]
    if clean_external:
        existing = next(
            (
                item
                for item in storage.list_values(ITEM_NS)
                if isinstance(item, dict)
                and item.get("source") == clean_source
                and item.get("external_id") == clean_external
            ),
            None,
        )
        if existing:
            # Preserve local read/done state while refreshing provider metadata.
            return (
                update_item(
                    str(existing["id"]),
                    title=clean_title,
                    summary=summary,
                    sender=sender,
                    url=url,
                    priority=priority,
                    tags=tags or [],
                    received_at=received_at,
                )
                or existing
            )
    now = time.time()
    try:
        received = float(received_at) if received_at is not None else now
    except (TypeError, ValueError):
        received = now
    item = InboxItem(
        id=_new_id("x"),
        title=clean_title[:300],
        summary=str(summary or "").strip()[:5000],
        kind=clean_kind,
        source=clean_source,
        external_id=clean_external,
        sender=str(sender or "").strip()[:500],
        url=str(url or "").strip()[:2000],
        priority=priority_of(priority),
        tags=[str(tag)[:80] for tag in (tags or [])][:20],
        received_at=received,
        created_at=now,
        updated_at=now,
    )
    storage.put(ITEM_NS, item.id, item.to_dict(), item.updated_at)
    return item.to_dict()


def every_item() -> list[dict]:
    """All there is, also what was put off or archived, in no order."""
    return [item for item in storage.list_values(ITEM_NS) if isinstance(item, dict)]


def list_items(
    *,
    status: str | None = None,
    include_archived: bool = False,
    limit: int = 100,
    now: float | None = None,
) -> list[dict]:
    now = float(now or time.time())
    items = every_item()
    if status:
        items = [item for item in items if item.get("status") == status]
    elif not include_archived:
        items = [item for item in items if item.get("status") != "archived"]
    items = [
        item
        for item in items
        if item.get("snoozed_until") is None or float(item.get("snoozed_until") or 0) <= now
    ]
    status_order = {"new": 0, "read": 1, "done": 2, "archived": 3}
    items.sort(
        key=lambda item: (
            status_order.get(str(item.get("status")), 4),
            -int(item.get("priority") or 0),
            -float(item.get("received_at") or item.get("created_at") or 0),
        )
    )
    return items[: max(1, min(500, int(limit)))]


def update_item(item_id: str, **changes: Any) -> dict | None:
    item = _match(ITEM_NS, item_id)
    if item is None:
        return None
    for key, limit in (
        ("title", 300),
        ("summary", 5000),
        ("sender", 500),
        ("url", 2000),
    ):
        if key in changes:
            value = str(changes[key] or "").strip()[:limit]
            if key == "title" and not value:
                raise ValueError("inbox item title is required")
            item[key] = value
    if "status" in changes:
        status = str(changes["status"] or "read").lower()
        if status not in ITEM_STATUSES:
            raise ValueError(f"invalid inbox status: {status}")
        item["status"] = status
    if "priority" in changes:
        item["priority"] = priority_of(changes["priority"])
    if "tags" in changes:
        item["tags"] = [str(tag)[:80] for tag in (changes["tags"] or [])][:20]
    if "snoozed_until" in changes:
        value = changes["snoozed_until"]
        item["snoozed_until"] = float(value) if value not in (None, "") else None
    if "received_at" in changes and changes["received_at"] is not None:
        item["received_at"] = float(changes["received_at"])
    item["updated_at"] = time.time()
    storage.put(ITEM_NS, str(item["id"]), item, float(item["updated_at"]))
    return item


def delete_item(item_id: str) -> bool:
    item = _match(ITEM_NS, item_id)
    return bool(item and storage.delete(ITEM_NS, str(item["id"])))


def unread_count() -> int:
    return len([item for item in list_items(limit=500) if item.get("status") == "new"])


def put_aside() -> list[dict]:
    """What was put here for later and is still open. A mail wasn't: it came by itself."""
    return [i for i in every_item() if i.get("status") in OPEN and i.get("kind") != "email"]


# ------------------------------------------------------------- mailboxes ----

EVERY = 900  # seconds from one look to the next
_SECONDS = 60.0  # for one look, all of it
_NEWEST = 50
_REMEMBERED = 90 * 86400.0  # how long a mail that has been read stays listed


def source_of(connection: dict) -> str:
    """What the mails of a mailbox are marked with here."""
    return f"email:{connection['id']}"


def _password(typed: Any) -> str:
    """Google and Yahoo show an app password in groups of four, and copied from there it has spaces
    in it that look like others and aren't."""
    text = re.sub(r"\s", " ", clean(typed))
    return text.replace(" ", "") if re.fullmatch(r"(?:[a-z0-9]{4} ){3}[a-z0-9]{4}", text) else text


def create_email_connection(
    name: str,
    host: str,
    username: str,
    password: str,
    *,
    port: Any = 993,
    folder: str = "INBOX",
    auto_sync: bool = True,
    sync_interval: Any = EVERY,
    max_messages: Any = _NEWEST,
    address: str = "",
) -> dict:
    """Note a mailbox down. `connect` finds its server and looks whether it can be read."""
    if not clean(name) or not clean(host) or not clean(username):
        raise ValueError("connection name, IMAP host, and username are required")
    now = time.time()
    connection = {
        "id": _new_id("m"),
        "name": clean(name)[:120],
        "kind": "imap",
        "host": clean(host)[:500],
        "port": _port(port) or 993,
        "address": clean(address or username)[:500],
        "username": clean(username)[:500],
        # Sealed to the Windows account where it can be (secret_store.py).
        "password": secret_store.protect(_password(password)[:2000]),
        "folder": (clean(folder) or "INBOX")[:300],
        "auto_sync": bool(auto_sync),
        "sync_interval": _whole_seconds(sync_interval),
        "max_messages": max(1, min(200, int(max_messages or _NEWEST))),
        "status": "not_synced",
        "last_synced_at": None,
        "last_attempt_at": None,
        "problem": "",
        "unread": 0,
        "created_at": now,
        "updated_at": now,
    }
    storage.put(CONNECTION_NS, str(connection["id"]), connection, now)
    return _public_connection(connection)


def connect(
    address: str,
    password: str,
    *,
    name: str = "",
    host: str = "",
    port: Any = 0,
    folder: str = "",
    auto_sync: bool = True,
    sync_interval: Any = EVERY,
    insecure: bool = False,
) -> dict:
    """Connect a mailbox and read it. Raises `Problem`, and keeps nothing, when that doesn't work: a
    wrong password was noted down under an "OK", and the inbox stayed empty."""
    if problem := not_possible(address, password, host):
        raise Problem(problem)
    address, host, password, folder = map(clean, (address, host, password, folder or "INBOX"))
    servers = imap.servers(address, host, _port(port))
    known = next((one for one in _connections() if _is_of(one, address, folder)), None)
    seconds = _whole_seconds(sync_interval)
    try:
        found = _look(servers, address, _password(password), folder, _NEWEST, not insecure)
    except Exception as exc:  # noqa: BLE001 - whatever it is, the person hears it in words
        raise Problem(_why(exc, servers[0].host, address)) from None
    if known:  # its password has changed: the same mailbox, not a second one
        cid = str(known["id"])
        new = {
            "name": clean(name) or known["name"],
            "host": found.server.host,
            "port": found.server.port,
            "username": found.user,
            "password": secret_store.protect(_password(password)[:2000]),
        }
        storage.amend(CONNECTION_NS, cid, new)
    else:
        cid = create_email_connection(
            clean(name) or address,
            found.server.host,
            found.user,
            password,
            port=found.server.port,
            folder=folder,
            address=address,
            auto_sync=auto_sync,
            sync_interval=seconds,
        )["id"]
    return {**_kept(cid, found), "again": known is not None}


def new_password(connection_id: str, password: str, *, insecure: bool = False) -> dict:
    """Go on with a mailbox whose password has changed."""
    known = _match(CONNECTION_NS, connection_id)
    if known is None:
        raise Problem("There is no such mailbox any more.")
    if not clean(password):
        raise Problem("Type the new password first.")
    return connect(
        str(known.get("address") or known["username"]),
        password,
        host=str(known["host"]),
        port=known.get("port"),
        folder=str(known.get("folder") or ""),
        insecure=insecure,
    )


def not_possible(address: str, password: str, host: str = "") -> str:
    """Why a mailbox can't be connected, as far as that is known without asking its server."""
    address, host = clean(address), clean(host)
    provider = imap.provider_of(address, host)
    if not address:
        return "The e-mail address of the mailbox is needed."
    if not host and "." not in imap.domain_of(address):
        return f"'{address}' isn't a whole e-mail address."
    wants = f"{provider.who} {provider.wants}" if provider and provider.wants else ""
    if imap.closed(provider):
        return wants
    if not clean(password):
        return f"The password of the mailbox is needed. {wants}".strip()
    return ""


def _port(typed: Any) -> int:
    with contextlib.suppress(TypeError, ValueError):
        return max(0, min(65535, int(typed or 0)))
    return 0


def _connections() -> list[dict]:
    return [item for item in storage.list_values(CONNECTION_NS) if isinstance(item, dict)]


def _is_of(connection: dict, address: str, folder: str) -> bool:
    names = {str(connection.get(key) or "").casefold() for key in ("address", "username")}
    return address.casefold() in names and connection.get("folder") == folder


def _public_connection(connection: dict) -> dict:
    # An older version kept the raw error, which could hold a letter of the password.
    problem, read = str(connection.get("problem") or ""), connection.get("last_synced_at")
    unread, port = int(connection.get("unread") or 0), int(connection.get("port") or 993)
    detail = "It hasn't been read yet"
    if read:
        detail = f"{unread or 'nothing'} unread, checked {when.say(float(read))}"
        if problem:
            detail = f"{problem} It was last checked {when.say(float(read))}."
    elif problem:
        detail = problem
    host = str(connection.get("host") or "")
    return {
        "id": connection.get("id"),
        "name": connection.get("name"),
        "kind": "Email",
        "adapter": "imap",
        "managed": True,
        "connected": connection.get("status") == "synced",
        "status": connection.get("status", "not_synced"),
        "detail": detail,
        "endpoint": host if port == 993 else f"{host}:{port}",
        "folder": connection.get("folder") or "INBOX",
        "unread": unread,
        "auto_sync": bool(connection.get("auto_sync", True)),
        "sync_interval": int(connection.get("sync_interval") or EVERY),
        "last_synced_at": read,
        "last_error": problem,
        "refused": bool(connection.get("refused")),
        "created_at": connection.get("created_at"),
        "updated_at": connection.get("updated_at"),
    }


def list_email_connections() -> list[dict]:
    items = sorted(_connections(), key=lambda item: str(item.get("name") or "").casefold())
    return [_public_connection(item) for item in items]


def delete_email_connection(connection_id: str, *, remove_items: bool = False) -> bool:
    connection = _match(CONNECTION_NS, connection_id)
    if connection is None or not storage.delete(CONNECTION_NS, str(connection["id"])):
        return False
    if remove_items:
        _forget(source_of(connection))
    return True


def _forget(source: str) -> None:
    def change(stored: dict[str, str]) -> tuple[list[tuple[str, str, float]], list[str]]:
        items = {key: _read_item(text) for key, text in stored.items()}
        return [], [key for key, item in items.items() if item.get("source") == source]

    storage.edit_all(ITEM_NS, change)


def _read_item(text: str) -> dict:
    with contextlib.suppress(ValueError):
        item = json.loads(text)
        if isinstance(item, dict):
            return item
    return {}


def behind(now: float | None = None) -> list[str]:
    """Mailboxes that couldn't be read for a while, a line each. "Nothing new" was said about one
    whose password had changed weeks ago."""
    now = time.time() if now is None else now
    lines = []
    for item in list_email_connections():
        read = float(item["last_synced_at"] or 0)
        if item["last_error"] and now - read > 3 * 3600:
            since = f"was last checked {when.say(read, now)}" if read else "was never read"
            lines.append(
                f"The mailbox '{item['name']}' {since}, so newer mail is missing here. "
                f"{item['last_error']}"
            )
    return lines


def about_mail() -> list[str]:
    """What has to be known before saying "you have no new mail"."""
    if not _connections():
        return ["No mailbox is connected, so this says nothing about the user's e-mail."]
    return behind()


def _look(
    servers: list[imap.Server],
    user: str,
    password: str,
    folder: str,
    newest: int,
    check: bool,
    connect: Any = None,
) -> imap.Found:
    """`imap.read`, but not on after Stop, and not for ever. The waiting is done by another thread:
    Windows leaves one that is waiting for a server where it is, whatever is done to the connection."""
    reply, look = hang_up.current(), hang_up.Call()
    answer: queue.Queue[imap.Found | Exception] = queue.Queue(1)
    how: dict[str, Any] = {"folder": folder, "newest": newest, "check": check, "connect": connect}

    def work() -> None:
        try:
            with hang_up.on(look):
                answer.put(imap.read(servers, user, password, **how))
        except Exception as exc:  # noqa: BLE001 - handed to who asked
            answer.put(exc)

    threading.Thread(target=work, daemon=True, name="mail").start()
    until = time.monotonic() + _SECONDS
    try:
        while time.monotonic() < until:
            with contextlib.suppress(queue.Empty):
                found = answer.get(timeout=0.1)
                if isinstance(found, Exception):
                    raise found
                return found
            if reply is not None and reply.ended:
                raise Stopped
        raise Problem(f"The answer of {servers[0].host} took too long.")
    finally:
        look.hang_up()


def _why(exc: Exception, host: str, address: str) -> str:
    """What went wrong, for the person. Never the text of an error of Python: one named a letter of
    the password."""
    if isinstance(exc, Problem):
        return str(exc)
    if isinstance(exc, imap.Refused):
        host = exc.server.host
        provider = imap.provider_of(address, "" if exc.server.here else host)
        said = f' The server says: "{exc.said}"' if exc.said else ""
        if provider and provider.wants:
            said = "" if "specific password" in said else said  # what we say ourselves
            return f"{provider.who} didn't accept the password. It {provider.wants}{said}"
        return (
            f"The user name or the password was not accepted by {host}. Many providers want a "
            "password here that is only for mail programs, an app password. You get one on their "
            f"website.{said}"
        )
    if isinstance(exc, imap.NoFolder):
        there = ", ".join(f"'{name}'" for name in exc.there[:20])
        return f"There is no folder '{exc.name}' in this mailbox." + (
            f" It has {there}." if there else ""
        )
    if isinstance(exc, imap.NoServer):
        return (
            f"The mail server for {imap.domain_of(address)} wasn't found. Its name is needed as "
            "well: your provider's help pages have it, often as 'IMAP server' or 'incoming mail'. "
            "For an address of your own at Google it is imap.gmail.com."
        )
    if isinstance(exc, ssl.SSLCertVerificationError):
        if "mismatch" in str(exc.verify_message).lower():
            return (
                f"What answers at {host} proves to be another server, so your password wasn't sent. "
                "Your provider's help pages have the exact name of the server."
            )
        return (
            f"The certificate of {host} was not accepted, so your password wasn't sent. An antivirus "
            "program that reads along with your mail can be the reason, or a server that signed its "
            "certificate itself. `/set insecure_ssl true` switches the check off, and makes every "
            "connection less safe."
        )
    if isinstance(exc, ssl.SSLError):
        return f"{host} offers no secure connection, so your password wasn't sent."
    if isinstance(exc, socket.gaierror):
        if imap.provider_of("", host):
            return f"Can't reach {host}. Is this computer online?"
        return f"There is no server called {host}, or this computer is offline."
    if isinstance(exc, ConnectionRefusedError) and imap.Server(host, 0).here:
        provider = imap.provider_of(address)
        named = provider and provider.server.startswith(host)
        wants = f"{provider.who} {provider.wants} " if provider and named else ""
        return f"{wants}No mail program answers on this computer. Start it first, and try again."
    if isinstance(exc, ConnectionRefusedError):
        return f"{host} refused the connection. Is it the server for receiving mail (IMAP)?"
    if isinstance(exc, TimeoutError):
        return f"{host} doesn't answer. It may be down, or this network blocks it."
    # Never its message, which can hold what was sent.
    expected = isinstance(exc, (OSError, imaplib.IMAP4.error))
    where = "" if expected else "\n" + "".join(traceback.format_tb(exc.__traceback__))
    _log.warning("mail from %s: %s%s", host, type(exc).__name__, where)
    if isinstance(exc, imaplib.IMAP4.abort) and "unexpected response" in str(exc):
        return f"What answers at {host} isn't a server for receiving mail (IMAP)."
    if expected:
        return f"The connection to {host} broke off. Try again in a moment."
    return f"Something went wrong in Cagentic while reading the mail ({type(exc).__name__})."


def sync_email_connection(
    connection_id: str, *, imap_factory: Any = None, insecure: bool = False
) -> dict:
    connection = _match(CONNECTION_NS, connection_id)
    if connection is None:
        raise ValueError("there is no such mailbox")
    cid = str(connection["id"])
    with alone(cid, "Another look into this mailbox is still running."):
        connection = _match(CONNECTION_NS, cid) or connection
        host, address = str(connection["host"]), str(connection.get("address") or "")
        storage.amend(CONNECTION_NS, cid, {"last_attempt_at": time.time(), "status": "syncing"})
        password = secret_store.unprotect(connection.get("password"))
        try:
            if not password:
                raise Problem(
                    "Its password isn't here, or was locked to another Windows account. Type it "
                    "again in Settings > Tools."
                )
            found = _look(
                [imap.Server(host, int(connection.get("port") or 993))],
                str(connection["username"]),
                str(password),
                str(connection.get("folder") or "INBOX"),
                int(connection.get("max_messages") or _NEWEST),
                not insecure,
                imap_factory,
            )
        except Exception as exc:  # noqa: BLE001 - one mailbox must not keep the others from being read
            problem = _why(exc, host, address)
            new: dict[str, Any] = {"status": connection.get("status")}
            if not isinstance(exc, Stopped):
                if refused := isinstance(exc, imap.Refused):
                    problem += f" {CHANGED}"
                new = {"status": "error", "problem": problem, "refused": refused or not password}
            stored = storage.amend(CONNECTION_NS, cid, new, forget=("last_error",))
            return {
                "ok": False,
                "error": problem,
                "connection": _public_connection(stored or connection),
                "imported": 0,
                "updated": 0,
            }
        return _kept(cid, found)


def _kept(connection_id: str, found: imap.Found) -> dict:
    """Bring the inbox in step with what a look into a mailbox has shown."""
    now = time.time()
    new = {
        "status": "synced",
        "last_attempt_at": now,
        "last_synced_at": now,
        "problem": "",
        "refused": False,
        "unread": len(found.unread),
    }
    stored = storage.amend(CONNECTION_NS, connection_id, new, forget=("last_error",))
    imported, updated = _keep(source_of({"id": connection_id}), found) if stored else (0, 0)
    return {
        "ok": True,
        "error": None,
        "connection": _public_connection(stored or {"id": connection_id}),
        "imported": imported,
        "updated": updated,
    }


def _keep(source: str, found: imap.Found) -> tuple[int, int]:
    """Add what is new, and note what was read over there: (new, known). What the person made of an
    item here (its state, a priority, tags) stays: every look put it back."""
    now, unread, all_of_them = (
        time.time(),
        set(found.unread),
        len(found.newest) == len(found.unread),
    )
    new = known = 0

    def change(stored: dict[str, str]) -> tuple[list[tuple[str, str, float]], list[str]]:
        nonlocal new, known
        new = known = 0  # a repaired database is asked a second time
        left = {mail.name[:500]: mail for mail in reversed(found.newest)}
        written: dict[str, dict] = {}
        gone: list[str] = []
        for key, text in stored.items():
            before = _read_item(text)
            if before.get("source") != source:
                continue
            item, waits = dict(before), None
            mail = left.pop(str(before.get("external_id")), None)
            if mail is not None:
                item |= _of(mail, found.counted)
                waits, known = True, known + 1
            elif item.get("counted") and item["counted"] == found.counted:
                waits = item.get("uid") in unread
            elif all_of_them:
                waits = False
            if waits is False and item.get("status") == "new":
                item |= {"status": "read", "read_there": True}
            elif waits and item.pop("read_there", False) and item.get("status") == "read":
                item["status"] = "new"  # marked as unread again, to come back to it
            untouched = not item.get("priority") and item.get("tags") == ["email"]
            if (
                waits is False
                and untouched
                and now - float(item.get("received_at") or 0) > _REMEMBERED
            ):
                gone.append(key)
            elif item != before:
                written[key] = item | {"updated_at": now}
        for mail in left.values():
            new += 1
            key = _new_id("x")
            while key in stored or key in written:
                key = _new_id("x")
            fresh = InboxItem(id=key, title="", kind="email", source=source, tags=["email"])
            written[key] = (
                fresh.to_dict() | {"external_id": mail.name[:500]} | _of(mail, found.counted)
            )
        rows = [(key, json.dumps(item, ensure_ascii=False), now) for key, item in written.items()]
        return rows, gone

    storage.edit_all(ITEM_NS, change)
    return new, known


def _of(mail: imap.Mail, counted: str) -> dict[str, Any]:
    return {
        "title": mail.subject[:300],
        "summary": f"Email from {mail.sender}"[:5000],
        "sender": mail.sender[:500],
        "received_at": mail.came,
        "uid": mail.uid,
        "counted": counted,
    }


def due_email_connections(now: float | None = None) -> list[dict]:
    now = float(now or time.time())
    due = []
    for item in _connections():
        last, every = float(item.get("last_attempt_at") or 0), int(item.get("sync_interval") or 0)
        if item.get("refused"):
            every = max(every, LATER)
        # A clock that was wrong and is right again: "last" lies ahead, and nothing was ever due.
        if item.get("auto_sync", True) and (now - last >= (every or EVERY) or last > now):
            due.append(item)
    return due


def sync_due_email(*, insecure: bool = False) -> list[dict]:
    results = []
    for item in due_email_connections():
        with contextlib.suppress(ValueError):  # disconnected, or somebody is looking already
            results.append(sync_email_connection(str(item["id"]), insecure=insecure))
    return results


def system_context(limit: int = 12) -> str:
    items = [item for item in list_items(limit=500) if item.get("status") in OPEN][:limit]
    if not items:
        return ""
    lines = ["=== UNIFIED INBOX ===", f"{unread_count()} unread items:"]
    for item in items:
        lines.append(
            f"- [{item.get('kind', 'item')}/{item.get('status', 'new')}] "
            f"{item.get('title', '')}" + (f" — {item.get('sender')}" if item.get("sender") else "")
        )
    return "\n".join(lines)
