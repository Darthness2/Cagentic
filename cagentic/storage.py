"""Small transactional SQLite JSON store with non-destructive migration."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import stat
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

from .config import config_dir

_LOCK = threading.RLock()
_MIGRATED: set[tuple[str, str]] = set()


def database_path() -> Path:
    root = config_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root / "state.sqlite3"


def _connect() -> sqlite3.Connection:
    path = database_path()
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    # The database can hold calendar app passwords and other connector
    # credentials. Keep the main file and SQLite sidecars user-private.
    if hasattr(os, "chmod"):
        for candidate in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
            try:
                if candidate.exists():
                    os.chmod(candidate, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
    db.execute(
        """CREATE TABLE IF NOT EXISTS objects (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            payload TEXT NOT NULL,
            updated_at REAL NOT NULL DEFAULT 0,
            PRIMARY KEY(namespace, key)
        )"""
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS objects_by_updated ON objects(namespace, updated_at DESC)"
    )
    return db


def put(namespace: str, key: str, value: object, updated_at: float = 0) -> None:
    payload = json.dumps(value, ensure_ascii=False)
    with _LOCK, _connect() as db:
        db.execute(
            """INSERT INTO objects(namespace,key,payload,updated_at) VALUES(?,?,?,?)
               ON CONFLICT(namespace,key) DO UPDATE SET
                 payload=excluded.payload, updated_at=excluded.updated_at""",
            (namespace, key, payload, updated_at),
        )


def edit(
    namespace: str, key: str, change: Callable[[str | None], Iterable[tuple[str, str, float]]]
) -> None:
    """Read one record and write the result in a single transaction.

    *change* gets the stored text (None when there is none) and returns the rows to write, as
    (key, text, updated_at). The app and the terminal are two processes on one file: reading
    first and writing later leaves a gap in which what the other one saved is lost.
    """
    with _LOCK, _connect() as db:
        # On the disk before this returns: with NORMAL a power cut could take the last minutes.
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT payload FROM objects WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
        for name, payload, updated_at in change(row[0] if row else None):
            db.execute(
                """INSERT INTO objects(namespace,key,payload,updated_at) VALUES(?,?,?,?)
                   ON CONFLICT(namespace,key) DO UPDATE SET
                     payload=excluded.payload, updated_at=excluded.updated_at""",
                (namespace, name, payload, updated_at),
            )


def text(namespace: str, key: str) -> str | None:
    """One record exactly as it is stored."""
    with _LOCK, _connect() as db:
        row = db.execute(
            "SELECT payload FROM objects WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
    return None if row is None else str(row[0])


def texts(namespace: str) -> list[tuple[str, str]]:
    """Every record as (key, text), newest first."""
    with _LOCK, _connect() as db:
        rows = db.execute(
            "SELECT key, payload FROM objects WHERE namespace=? ORDER BY updated_at DESC, key",
            (namespace,),
        ).fetchall()
    return [(str(key), str(payload)) for key, payload in rows]


def dates(namespace: str) -> list[tuple[str, float]]:
    """Every record as (key, date), newest first. The records themselves aren't read, and those of
    fifty long chats are 250 MB."""
    with _LOCK, _connect() as db:
        rows = db.execute(
            "SELECT key, updated_at FROM objects WHERE namespace=? ORDER BY updated_at DESC, key",
            (namespace,),
        ).fetchall()
    return [(str(key), float(updated_at)) for key, updated_at in rows]


def get(namespace: str, key: str):
    payload = text(namespace, key)
    if payload is None:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def delete(namespace: str, key: str) -> bool:
    with _LOCK, _connect() as db:
        cur = db.execute("DELETE FROM objects WHERE namespace=? AND key=?", (namespace, key))
        return cur.rowcount > 0


def list_values(namespace: str) -> list[object]:
    with _LOCK, _connect() as db:
        rows = db.execute(
            "SELECT payload FROM objects WHERE namespace=? ORDER BY updated_at DESC, key",
            (namespace,),
        ).fetchall()
    out = []
    for (payload,) in rows:
        try:
            out.append(json.loads(payload))
        except (json.JSONDecodeError, TypeError):
            continue
    return out


def search_values(namespace: str, query: str, limit: int = 50) -> list[object]:
    pattern = f"%{query.casefold()}%"
    with _LOCK, _connect() as db:
        rows = db.execute(
            """SELECT payload FROM objects
               WHERE namespace=? AND lower(payload) LIKE ?
               ORDER BY updated_at DESC LIMIT ?""",
            (namespace, pattern, max(1, min(limit, 500))),
        ).fetchall()
    out = []
    for (payload,) in rows:
        try:
            out.append(json.loads(payload))
        except (json.JSONDecodeError, TypeError):
            continue
    return out


def migrate_json_files(namespace: str, paths: Iterable[Path]) -> int:
    """Import legacy JSON only when its key is absent; never remove source files."""
    marker = (str(database_path()), namespace)
    with _LOCK:
        if marker in _MIGRATED:
            return 0
    imported = 0
    with _LOCK, _connect() as db:
        for path in paths:
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            key = str(value.get("id") or path.stem) if isinstance(value, dict) else path.stem
            exists = db.execute(
                "SELECT 1 FROM objects WHERE namespace=? AND key=?", (namespace, key)
            ).fetchone()
            if exists is not None:
                continue
            try:
                updated = float(value.get("updated_at") or 0) if isinstance(value, dict) else 0.0
            except (TypeError, ValueError):
                # A date in another shape stopped the import, and every list with it.
                updated = 0.0
            db.execute(
                "INSERT INTO objects(namespace,key,payload,updated_at) VALUES(?,?,?,?)",
                (namespace, key, json.dumps(value, ensure_ascii=False), updated),
            )
            imported += 1
        _MIGRATED.add(marker)
    return imported


# ---- backups, export, erase ---------------------------------------------------
#
# One SQLite file holds memories, goals, calendar, inbox, tasks and the mirror
# of every chat, and it had exactly one copy: a corrupt file or a deleted folder
# lost all of it (Dec 2026 checklist audit, gaps 7 and 8). These keep a short
# rolling set of daily copies beside it, give the whole store back as one
# document, and erase it on request.

BACKUP_EVERY_SECONDS = 24 * 3600
# Days, not a number of copies: the page promises that a deleted chat is out of the backups after
# a week. Seven copies were kept, and for somebody who opens the app once a week the oldest of
# those was 42 days old (Dec 2026).
BACKUP_KEEP_SECONDS = 7 * 24 * 3600
_BACKUP_NAME = re.compile(r"state-(\d{8}-\d{6})\.sqlite3")


def backups_dir() -> Path:
    return config_dir() / "backups"


def list_backups() -> list[Path]:
    """The copies made here, oldest first. One that somebody made by hand under another name
    is theirs: it isn't counted, and never deleted."""
    d = backups_dir()
    if not d.is_dir():
        return []
    return sorted(copy for copy in d.glob("state-*.sqlite3") if _BACKUP_NAME.fullmatch(copy.name))


def _made_at(copy: Path) -> float:
    """When a copy was made, by its name: a sync program or a restored folder sets the file's
    own date anew, and then an old copy would count as today's."""
    made = _BACKUP_NAME.fullmatch(copy.name)
    try:
        return time.mktime(time.strptime(made.group(1), "%Y%m%d-%H%M%S")) if made else 0.0
    except (ValueError, OverflowError):
        return 0.0


def _usable(copy: Path, now: float) -> bool:
    """At most a week old. One from the future was made while the clock was wrong, and would
    otherwise count as the newest until that day comes."""
    return -BACKUP_EVERY_SECONDS <= now - _made_at(copy) <= BACKUP_KEEP_SECONDS


def backup_now(now: float | None = None) -> Path | None:
    """Copy the database with SQLite's online backup API.

    The backup API copies a consistent snapshot even while another thread is
    writing, which a plain file copy of a WAL database does not.
    """
    if not database_path().exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now or time.time()))
    d = backups_dir()
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"state-{stamp}.sqlite3"
    with _LOCK:
        src = sqlite3.connect(database_path(), timeout=10)
        try:
            dst = sqlite3.connect(target)
            try:
                src.backup(dst)
            finally:
                dst.close()
        except Exception:
            # Half a copy, from a full disk, would count as today's, and push out the good ones.
            with contextlib.suppress(OSError):
                target.unlink(missing_ok=True)
            raise
        finally:
            src.close()
    if hasattr(os, "chmod"):
        try:
            os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    return target


def delete_old_backups(now: float | None = None) -> None:
    """Delete every copy older than a week, but never the only one that is left."""
    current = now or time.time()
    copies = list_backups()
    keep = [copy for copy in copies if _usable(copy, current)] or copies[-1:]
    for copy in copies:
        if copy in keep:
            continue
        for part in (copy, Path(f"{copy}-wal"), Path(f"{copy}-shm")):
            try:
                part.unlink(missing_ok=True)
            except OSError:
                # Windows may still hold it for a moment; the next round tries again.
                pass


def maybe_backup(now: float | None = None) -> Path | None:
    """Back up when the newest copy is older than a day, then delete the ones past a week.

    Never raises.
    """
    current = now or time.time()
    try:
        newest = max((_made_at(c) for c in list_backups() if _usable(c, current)), default=0.0)
        if current - newest < BACKUP_EVERY_SECONDS:
            return None
        return backup_now(current)
    except Exception:
        logging.getLogger(__name__).warning("database backup failed", exc_info=True)
        return None
    finally:
        # Also on the rounds that make no copy, and after one that failed: a full disk is
        # when the old ones are most in the way.
        try:
            delete_old_backups(current)
        except Exception:
            logging.getLogger(__name__).warning("old backups were not deleted", exc_info=True)


def namespaces() -> list[str]:
    with _LOCK, _connect() as db:
        rows = db.execute("SELECT DISTINCT namespace FROM objects ORDER BY namespace").fetchall()
    return [str(name) for (name,) in rows]


def export_all(exclude: Iterable[str] = ()) -> dict[str, list[object]]:
    """Every namespace's values, for "Export everything"."""
    skip = set(exclude)
    return {ns: list_values(ns) for ns in namespaces() if ns not in skip}


def erase_all() -> int:
    """Delete every stored object. Returns how many rows went."""
    with _LOCK, _connect() as db:
        cur = db.execute("DELETE FROM objects")
        removed = cur.rowcount
    with _LOCK:
        _MIGRATED.clear()
    compact()
    return removed


def compact() -> None:
    """Take deleted text out of the files as well.

    SQLite only marks the space as free, so every chat stayed readable in the file, and in the
    write-ahead log beside it. Best effort: an open terminal can hold the file.
    """
    with _LOCK:
        db = _connect()
        try:
            db.execute("VACUUM")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            logging.getLogger(__name__).warning("could not compact after erasing", exc_info=True)
        finally:
            db.close()
