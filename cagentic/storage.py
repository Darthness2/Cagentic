"""Small transactional SQLite JSON store with non-destructive migration.

Everything Cagentic knows sits in this one file, so it has to come up whatever has happened to it.
A damaged one is put aside and built again from the last good backup, from what can still be read
of it, and from the chats' own files (`_rebuild`); `problem` says so to the person. On a full disk
or in a read-only folder everything can still be read.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from .config import _one_process_at_a_time, _patiently, config_dir

_log = logging.getLogger(__name__)
_LOCK = threading.RLock()
_COPYING = threading.Lock()  # held while a backup is made, which has the database open
_WAIT = 10.0  # seconds for another program to let go of the database
_MIGRATED: set[tuple[str, str]] = set()
_F = TypeVar("_F", bound=Callable[..., Any])


def database_path() -> Path:
    root = config_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root / "state.sqlite3"


def _connect() -> contextlib.AbstractContextManager[sqlite3.Connection]:
    """The database, open for one operation: committed and closed at the end of the `with`."""
    return _open(database_path())


class InUse(sqlite3.OperationalError):
    """The database is there and can't be opened. The text is for the person."""


@contextlib.contextmanager
def _open(path: Path) -> Iterator[sqlite3.Connection]:
    try:
        with _open_file(path) as db:
            yield db
    except sqlite3.OperationalError as exc:
        # "database is locked" was all that the start, the terminal and --doctor had to say.
        if "locked" in str(exc) or "unable to open" in str(exc):
            raise InUse(
                f"Another program is using Cagentic's saved data ({path}), or doesn't let Cagentic "
                "open it. Try again in a moment. If that doesn't help, restart your computer."
            ) from exc
        raise


@contextlib.contextmanager
def _open_file(path: Path) -> Iterator[sqlite3.Connection]:
    stuck = _leave_wal(path)
    if not _size(path) and list_backups():
        # SQLite would take an emptied or missing file for a new one, and every memory, goal and
        # event was gone without a word.
        raise _Damaged("the database is empty")
    if stuck == "read only":
        # SQLite wants to lock it first, and even that fails there. Nobody else can write either.
        db = sqlite3.connect(f"{path.as_uri()}?immutable=1", uri=True)
    else:
        db = sqlite3.connect(path, timeout=_WAIT)
    # Closed by hand: a connection is part of a reference cycle, so without it each one stayed
    # open until the garbage collector came by. The app held a hundred, and Windows neither
    # replaces nor deletes a file that is open.
    with contextlib.closing(db):
        # The database can hold calendar app passwords and other connector credentials.
        with contextlib.suppress(OSError):
            if os.name != "nt" and path.stat().st_mode & 0o077:
                os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        if stuck == "no room":
            db.execute("PRAGMA locking_mode=EXCLUSIVE")  # needs no second file
        # Deleted means gone, not "free space" in which a chat could still be read.
        db.execute("PRAGMA secure_delete=ON")
        _create_table(db)
        with db:
            yield db


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _create_table(db: sqlite3.Connection) -> None:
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


def _leave_wal(path: Path) -> str:
    """Keep the database in one file, without the write-ahead log of older versions.

    That log is for connections that stay open, and here each lasts one operation. Its two files
    beside the database had to be created for every read, so with a full disk not even a chat
    could be read and the app didn't open; and a copy of the database alone missed what was still
    in them. Returns what stands in the way of this change: "read only", "no room" or "".
    """
    try:
        with open(path, "rb") as f:
            if f.read(20)[18:] != b"\x02\x02":
                return ""
        if not os.access(path, os.W_OK):
            return "read only"
        with contextlib.closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("PRAGMA journal_mode=DELETE")
    except sqlite3.OperationalError as exc:
        # Open in another Cagentic: it works as it is, and the next one to come by tries again.
        return "" if "locked" in str(exc) else "no room"
    except (OSError, sqlite3.Error):
        pass
    return ""


class _Damaged(sqlite3.DatabaseError):
    """The database isn't one any more, though SQLite itself didn't notice."""


def _means_damage(exc: sqlite3.DatabaseError) -> bool:
    text = str(exc)
    return (
        isinstance(exc, _Damaged)
        or "malformed" in text
        or "not a database" in text
        # A bad sector. The name of the error is known from Python 3.11 on.
        or getattr(exc, "sqlite_errorname", "") in ("SQLITE_IOERR_READ", "SQLITE_IOERR_SHORT_READ")
    )


def _survives_damage(operation: _F) -> _F:
    """Do *operation* again on a repaired database when this one turns out to be damaged."""

    @functools.wraps(operation)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return operation(*args, **kwargs)
        except sqlite3.DatabaseError as exc:
            if not _means_damage(exc):
                raise
            _log.warning("the database is damaged", exc_info=True)
        _rebuild()
        return operation(*args, **kwargs)

    return run  # type: ignore[return-value]


def _as_text(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # Half of an emoji, from a text cut in the middle of one. SQLite refuses it.
        text = json.dumps(value)
    return text


_UPSERT = """INSERT INTO objects(namespace,key,payload,updated_at) VALUES(?,?,?,?)
   ON CONFLICT(namespace,key) DO UPDATE SET
     payload=excluded.payload, updated_at=excluded.updated_at"""


@_survives_damage
def put(namespace: str, key: str, value: object, updated_at: float = 0) -> None:
    with _LOCK, _connect() as db:
        db.execute(_UPSERT, (namespace, key, _as_text(value), updated_at))


@_survives_damage
def edit(
    namespace: str, key: str, change: Callable[[str | None], Iterable[tuple[str, str, float]]]
) -> None:
    """Read one record and write the result in a single transaction.

    *change* gets the stored text (None when there is none) and returns the rows to write, as
    (key, text, updated_at). The app and the terminal are two processes on one file: reading
    first and writing later leaves a gap in which what the other one saved is lost.
    """
    with _LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT payload FROM objects WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
        for name, payload, updated_at in change(row[0] if row else None):
            db.execute(_UPSERT, (namespace, name, payload, updated_at))


def amend(namespace: str, key: str, fields: dict, *, forget: tuple[str, ...] = ()) -> dict | None:
    """Set some fields of a record and leave the others to whoever else changes them. None when it is
    not there any more: what was still working on it wrote it back, and it had been deleted."""
    after: list[dict] = []

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        after.clear()
        if stored is None:
            return []
        now = time.time()
        item = {**json.loads(stored), **fields, "updated_at": now}
        for name in forget:
            item.pop(name, None)
        after.append(item)
        return [(key, json.dumps(item, ensure_ascii=False), now)]

    edit(namespace, key, change)
    return after[0] if after else None


@_survives_damage
def edit_all(
    namespace: str,
    change: Callable[[dict[str, str]], tuple[Iterable[tuple[str, str, float]], Iterable[str]]],
) -> None:
    """`edit` for everything in a namespace: *change* gets each stored text by its key, and returns
    the rows to write and the keys to delete."""
    with _LOCK, _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            "SELECT key, payload FROM objects WHERE namespace=?", (namespace,)
        ).fetchall()
        written, gone = change({str(key): str(payload) for key, payload in rows})
        db.executemany(_UPSERT, [(namespace, *row) for row in written])
        db.executemany(
            "DELETE FROM objects WHERE namespace=? AND key=?", [(namespace, key) for key in gone]
        )


@_survives_damage
def text(namespace: str, key: str) -> str | None:
    """One record exactly as it is stored."""
    with _LOCK, _connect() as db:
        row = db.execute(
            "SELECT payload FROM objects WHERE namespace=? AND key=?", (namespace, key)
        ).fetchone()
    return None if row is None else str(row[0])


@_survives_damage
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


# What a list says about each record. Whoever changes or deletes a record takes its summary out in the
# same step, also a version of Cagentic that knows nothing of them: so one that is there is right.
_SUMMARIES = (
    """CREATE TABLE IF NOT EXISTS summaries (
        namespace TEXT NOT NULL,
        key TEXT NOT NULL,
        shape TEXT NOT NULL,
        payload TEXT NOT NULL,
        PRIMARY KEY(namespace, key)
    )""",
    """CREATE TRIGGER IF NOT EXISTS summary_of_changed AFTER UPDATE ON objects BEGIN
        DELETE FROM summaries WHERE namespace=old.namespace AND key=old.key;
    END""",
    """CREATE TRIGGER IF NOT EXISTS summary_of_deleted AFTER DELETE ON objects BEGIN
        DELETE FROM summaries WHERE namespace=old.namespace AND key=old.key;
    END""",
)


@_survives_damage
def summaries(
    namespace: str, shape: str, summarise: Callable[[str, str], object]
) -> list[tuple[str, Any]]:
    """What *summarise* makes of the key and the text of each record, as (key, that), newest first.

    It is kept, and a record is read again only after it was changed. The list of chats read all
    of them at every start and after every reply, and with pictures in them, fifty are 250 MB.
    *shape* says what is in a summary; those of another shape are made anew.
    """
    kept: dict[str, str] = {}
    with _LOCK, _connect() as db:
        # On a full disk or in a folder that can't be written the list is there as well.
        with contextlib.suppress(sqlite3.OperationalError):
            _prepare_summaries(db)
            wanted = "SELECT key, payload FROM summaries WHERE namespace=? AND shape=?"
            kept.update(db.execute(wanted, (namespace, shape)).fetchall())
        newest_first = "SELECT key FROM objects WHERE namespace=? ORDER BY updated_at DESC, key"
        keys = [str(key) for (key,) in db.execute(newest_first, (namespace,))]
    missing = [key for key in keys if key not in kept]
    while missing:
        some, missing = missing[:25], missing[25:]  # so that nobody waits long to write
        kept.update(_summarise(namespace, shape, summarise, some))
    return [(key, json.loads(kept[key])) for key in keys if key in kept]


def _prepare_summaries(db: sqlite3.Connection) -> None:
    there = "SELECT count(*) FROM sqlite_master WHERE name LIKE 'summar%'"
    if db.execute(there).fetchone() != (len(_SUMMARIES),):
        with db:  # all or nothing: without the triggers they would soon be wrong
            db.execute("BEGIN IMMEDIATE")
            for statement in _SUMMARIES:
                db.execute(statement)


def _summarise(
    namespace: str, shape: str, summarise: Callable[[str, str], object], keys: list[str]
) -> dict[str, str]:
    made: dict[str, str] = {}
    with _LOCK, _connect() as db:
        with contextlib.suppress(sqlite3.OperationalError):
            db.execute("BEGIN IMMEDIATE")  # nobody changes a record while it is being read
        for key in keys:
            row = db.execute(
                "SELECT payload FROM objects WHERE namespace=? AND key=?", (namespace, key)
            ).fetchone()
            if row is not None:
                made[key] = json.dumps(summarise(key, str(row[0])))
        if db.in_transaction:
            with contextlib.suppress(sqlite3.OperationalError):
                db.executemany(
                    "INSERT OR REPLACE INTO summaries(namespace,key,shape,payload) VALUES(?,?,?,?)",
                    [(namespace, key, shape, payload) for key, payload in made.items()],
                )
    return made


def get(namespace: str, key: str):
    payload = text(namespace, key)
    if payload is None:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


@_survives_damage
def delete(namespace: str, key: str) -> bool:
    with _LOCK, _connect() as db:
        cur = db.execute("DELETE FROM objects WHERE namespace=? AND key=?", (namespace, key))
        return cur.rowcount > 0


@_survives_damage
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


@_survives_damage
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


def _from_file(path: Path) -> tuple[str, str, float] | None:
    """A record that is kept as a file too, as (key, text, updated_at)."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict):
        return path.stem, _as_text(value), 0.0
    try:
        updated = float(value.get("updated_at") or 0)
    except (TypeError, ValueError):
        # A date in another shape stopped the import, and every list with it.
        updated = 0.0
    return str(value.get("id") or path.stem), _as_text(value), updated


@_survives_damage
def migrate_json_files(namespace: str, paths: Iterable[Path]) -> int:
    """Import legacy JSON only when its key is absent; never remove source files."""
    marker = (str(database_path()), namespace)
    with _LOCK:
        if marker in _MIGRATED:
            return 0
    imported = 0
    with _LOCK, _connect() as db:
        rows = db.execute("SELECT key FROM objects WHERE namespace=?", (namespace,))
        known = {str(key) for (key,) in rows}
        for path in paths:
            # A file has the name of its record. To read them all for what they are called took
            # as long at every start as to read all the chats.
            record = None if path.stem in known else _from_file(path)
            if record is None or record[0] in known:
                continue
            db.execute(_UPSERT, (namespace, *record))
            known.add(record[0])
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
# What they may take together, though the two newest stay in any case. The photos of a chat are in
# every copy: with 300 MB of them the week took 2 GB that nobody knew of.
BACKUP_ROOM = 1024 * 1024 * 1024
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


def _sound(path: Path) -> bool:
    """Whether every page of a database file can be read."""
    try:
        with contextlib.closing(sqlite3.connect(path, timeout=10)) as db:
            db.execute("SELECT count(*) FROM objects").fetchone()
            return db.execute("PRAGMA integrity_check(1)").fetchone() == ("ok",)
    except sqlite3.Error as exc:
        if "locked" in str(exc):
            raise  # in use, which says nothing about its state
        return False


@_survives_damage
def backup_now(now: float | None = None) -> Path | None:
    """Copy the database with SQLite's online backup API.

    Only a copy that passes its check counts as one. A damaged database was copied like any
    other, and a full disk left the beginning of a copy behind: seven days later every good one
    had been cleared away for those.
    """
    if not database_path().exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now or time.time()))
    d = backups_dir()
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"state-{stamp}.sqlite3"
    part = target.with_suffix(".part")
    part.touch(stat.S_IRUSR | stat.S_IWUSR)
    try:
        # In small steps, between which everybody else can read and write. The first start of the
        # day waited until all of it was copied, with an empty window.
        with (
            _COPYING,
            _connect() as src,
            contextlib.closing(sqlite3.connect(part)) as dst,
        ):
            src.backup(dst, pages=1000, sleep=0.05)
        if not _sound(part):
            raise _Damaged("its copy did not pass the check")
        with contextlib.suppress(OSError):
            os.chmod(part, stat.S_IRUSR | stat.S_IWUSR)
        _patiently(lambda: os.replace(part, target))
    finally:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
    return target


def delete_old_backups(now: float | None = None) -> None:
    """Delete every copy older than a week, and the oldest ones when all of them are too large,
    but never the only one that is left."""
    current = now or time.time()
    copies = list_backups()
    keep = [copy for copy in copies if _usable(copy, current)] or copies[-1:]
    while len(keep) > 2 and sum(map(_size, keep)) > BACKUP_ROOM:
        del keep[0]
    for copy in copies:
        if copy in keep:
            continue
        for part in (copy, Path(f"{copy}-wal"), Path(f"{copy}-shm")):
            try:
                part.unlink(missing_ok=True)
            except OSError:
                # Windows may still hold it for a moment; the next round tries again.
                pass
    # One that was being made when Cagentic ended, with every chat in it.
    for part in backups_dir().glob("state-*.part"):
        with contextlib.suppress(OSError):
            if current - part.stat().st_mtime > 3600:
                part.unlink()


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
        _log.warning("database backup failed", exc_info=True)
        return None
    finally:
        # Also on the rounds that make no copy, and after one that failed: a full disk is
        # when the old ones are most in the way.
        try:
            delete_old_backups(current)
        except Exception:
            _log.warning("old backups were not deleted", exc_info=True)


# ---- a damaged database --------------------------------------------------------

DAMAGED_KEEP = 3
# These are kept as files too, one per record, in a folder of the same name.
_IN_FILES = ("sessions", "projects", "tasks")
_problem = ""


def problem() -> str:
    """What is wrong with the saved data, in words for the person, or ""."""
    return " ".join(text for text in (cannot_save(), _problem) if text)


def cannot_save(failed: BaseException | None = None) -> str:
    """Why nothing can be saved, in words for the person, or "". *failed* is what just went wrong:
    on a disk that is almost full a chat has no room any more where the little file here has."""
    root = config_dir()
    probe = root / f".probe-{os.getpid()}"
    try:
        if isinstance(failed, OSError) and failed.errno == errno.ENOSPC:
            raise failed
        if isinstance(failed, sqlite3.Error) and "disk is full" in str(failed):
            raise OSError(errno.ENOSPC, str(failed))
        probe.write_bytes(b"\0" * 65536)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            return (
                "Your disk is full, so Cagentic can't save anything new. Free some space, for "
                "example by deleting models you don't use."
            )
        return (
            f"Cagentic can't write to its own folder, so nothing new is saved. Check the folder "
            f"{root} ({exc.strerror or exc})."
        )
    finally:
        with contextlib.suppress(OSError):
            probe.unlink()
    return ""


def _rebuild() -> None:
    """Put a damaged database aside and make a new one from all that is left of the old.

    The app didn't open any more after a power cut had filled the file with zeros: every start
    ended with "file is not a database", with seven good copies lying next to it.
    """
    global _problem
    path = database_path()
    with _LOCK, _COPYING, _one_process_at_a_time():
        damaged = _size(path) > 0
        if damaged and _sound(path):
            return  # the app and the terminal both ran into it, and the other one was first
        copy = next((b for b in reversed(list_backups()) if _sound(b)), None)
        fresh = path.with_name(f"state.rebuilt-{os.getpid()}")
        try:
            if copy is not None:
                shutil.copyfile(copy, fresh)
                _leave_wal(fresh)
            with contextlib.closing(sqlite3.connect(fresh)) as db, db:
                os.chmod(fresh, stat.S_IRUSR | stat.S_IWUSR)
                _create_table(db)
                _drop_deleted(db)
                # The newest version of everything, wherever it is.
                newer = f"{_UPSERT} WHERE excluded.updated_at >= objects.updated_at"
                for rows in (_rows_left(path), _rows_in_files()):
                    for row in rows:
                        db.execute(newer, row)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            aside = path.with_name(f"state.damaged-{stamp}.sqlite3")
            # What SQLite keeps beside a database belongs to that one only.
            for end in ("", "-wal", "-shm", "-journal"):
                part = Path(f"{path}{end}")
                if damaged and part.exists():
                    _patiently(functools.partial(os.replace, part, f"{aside}{end}"))
            _patiently(lambda: os.replace(fresh, path))
        finally:
            with contextlib.suppress(OSError):
                fresh.unlink(missing_ok=True)
        _MIGRATED.clear()
        for old in sorted(path.parent.glob("state.damaged-*"))[:-DAMAGED_KEEP]:
            with contextlib.suppress(OSError):
                old.unlink()
    went_wrong = "was damaged" if damaged else "was gone"
    chats = "Your chats have files of their own, so they should all be here."
    if copy is not None:
        made = time.strptime(copy.stem, "state-%Y%m%d-%H%M%S")
        when = f"{made.tm_mday} {time.strftime('%B', made)} at {time.strftime('%H:%M', made)}"
        _problem = (
            f"Cagentic's saved data {went_wrong}, so it went back to the copy from {when}. {chats} "
            "What changed after that in memories, goals, the calendar and the rest may be missing, "
            "and what you deleted since may be back."
        )
    else:
        _problem = (
            f"Cagentic's saved data {went_wrong}, and there was no copy to go back to. {chats} "
            "Memories, goals, the calendar and the rest may be missing."
        )
    if damaged:
        _problem += f" The damaged file is kept as {aside}."
    _log.warning("%s", _problem)


def _rows_left(path: Path) -> Iterator[tuple[str, str, str, float]]:
    """The records of a damaged database that can still be read. One bad page takes a few of them
    with it, not all."""
    found: set[int] = set()
    with (
        contextlib.suppress(sqlite3.Error),
        contextlib.closing(sqlite3.connect(path, timeout=10)) as db,
    ):
        # Through the table and through each index: one can be whole where another is not.
        for way in ("NOT INDEXED", "INDEXED BY objects_by_updated", ""):
            with contextlib.suppress(sqlite3.Error):
                for (rowid,) in db.execute(f"SELECT rowid FROM objects {way}"):
                    found.add(rowid)
        for rowid in sorted(found):
            try:
                namespace, key, payload, updated_at = db.execute(
                    "SELECT namespace, key, payload, updated_at FROM objects WHERE rowid=?",
                    (rowid,),
                ).fetchone()
                json.loads(payload)
                yield str(namespace), str(key), payload, float(updated_at)
            except (sqlite3.Error, TypeError, ValueError):
                continue


def _rows_in_files() -> Iterator[tuple[str, str, str, float]]:
    for namespace in _IN_FILES:
        for file in (config_dir() / namespace).glob("*.json"):
            record = _from_file(file)
            if record is not None:
                yield namespace, *record
    reminders = config_dir() / "reminders.json"
    record = _from_file(reminders)
    if record is not None:
        yield "reminders", "all", record[1], reminders.stat().st_mtime


def _drop_deleted(db: sqlite3.Connection) -> None:
    """Take out of a backup what has been deleted since it was made, as far as that is known."""
    # A phone that was removed must not get in again. Those still wanted are paired once more.
    db.execute("DELETE FROM objects WHERE namespace='gateway_devices'")
    for namespace in _IN_FILES:
        folder = config_dir() / namespace
        if not folder.is_dir():
            continue
        kept = {file.stem for file in folder.glob("*.json")}
        keys = db.execute("SELECT key FROM objects WHERE namespace=?", (namespace,)).fetchall()
        db.executemany(
            "DELETE FROM objects WHERE namespace=? AND key=?",
            [(namespace, key) for (key,) in keys if key not in kept],
        )


@_survives_damage
def namespaces() -> list[str]:
    with _LOCK, _connect() as db:
        rows = db.execute("SELECT DISTINCT namespace FROM objects ORDER BY namespace").fetchall()
    return [str(name) for (name,) in rows]


def export_all(exclude: Iterable[str] = ()) -> dict[str, list[object]]:
    """Every namespace's values, for "Export everything"."""
    skip = set(exclude)
    return {ns: list_values(ns) for ns in namespaces() if ns not in skip}


@_survives_damage
def erase_all() -> int:
    """Delete every stored object. Returns how many rows went."""
    global _problem
    with _LOCK, _connect() as db:
        cur = db.execute("DELETE FROM objects")
        removed = cur.rowcount
    with _LOCK:
        _MIGRATED.clear()
        _problem = ""
    compact()
    return removed


def compact(worth: float = 0.0) -> None:
    """Take deleted text out of the files as well, and give back the room it took. Best effort: an
    open terminal can hold the file.

    *worth* is the share of the file that has to be empty for it. All of the file is written anew,
    1.4 seconds for 300 MB, and until then nothing else is stored: too much for each chat that is
    deleted, and what is deleted is overwritten at once (see `_connect`). Only what an older
    version deleted can still be read in there, so each file gets it once in any case.
    """
    try:
        with _LOCK, _connect() as db:
            empty, pages, cleaned = (
                db.execute(f"PRAGMA {what}").fetchone()[0]
                for what in ("freelist_count", "page_count", "user_version")
            )
            if not cleaned or empty >= pages * worth:
                db.execute("VACUUM")
                db.execute("PRAGMA user_version=1")
    except sqlite3.Error:
        _log.warning("could not compact after erasing", exc_info=True)
