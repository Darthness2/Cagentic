"""What is being downloaded, written down, so that closing Cagentic isn't the end of the story.

A download that was running when the app closed, or lost its power, was simply gone: the half
model was deleted at the next start, and nothing said that it had ever been asked for (Dec 2026:
a night's download, found missing when it was needed). So every download has a record while it
runs. One whose process is gone was cut off, and becomes a row that says so.

The app and terminals share these records, and a terminal's download that waits for the internet
looks exactly like one that was cut off: nothing moves. A number written down can't tell them
apart (the next process may get it), so each process holds a lock on a file of its own. The
system lets go of that however the process ends.

What failed is kept as well, until it is dismissed or tried again: the reason used to be gone
after a restart. Nothing here may ever stop a download, so errors are only logged.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from . import storage
from .config import config_dir

_log = logging.getLogger(__name__)

_FAILED = "failed"
_lock = threading.Lock()
_signs: dict[Path, IO[bytes]] = {}  # one per process, but tests change the folder


def _grab(file: IO[bytes]) -> None:
    """Lock *file* for this process; OSError when another one holds it."""
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _sign() -> str:
    """The name of the file that shows this process is alive."""
    folder = config_dir()
    with _lock:
        if folder not in _signs:
            folder.mkdir(parents=True, exist_ok=True)
            file = open(folder / f"downloading-{os.getpid()}-{uuid.uuid4().hex[:8]}.lock", "wb")
            _grab(file)
            _signs[folder] = file
        return Path(_signs[folder].name).name


def _lives(sign: str) -> bool:
    """Whether the process that signed so is still running. The sign of a dead one is removed."""
    path = config_dir() / sign
    with _lock:
        mine = _signs.get(path.parent)
        if mine is not None and Path(mine.name) == path:
            return True
    if not sign or path.parent != config_dir():
        return False
    try:
        with open(path, "r+b") as file:
            _grab(file)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    with contextlib.suppress(OSError):
        path.unlink()
    return False


class Records:
    """This process's downloads. *closes* is what a person closes to end them all, and what the
    next start blames. Without it nothing is recorded. *table* keeps those of two engines apart."""

    def __init__(self, closes: str = "", table: str = "downloads") -> None:
        self._closes, self._table = closes, table
        self._writing = threading.Lock()  # a record that has ended must not be written again

    @contextlib.contextmanager
    def _harmless(self, what: str) -> Iterator[None]:
        try:
            with self._writing:
                yield
        except Exception:
            _log.warning("could not %s", what, exc_info=True)

    def begin(self, key: str, model: str, label: str) -> None:
        if not self._closes:
            return
        with self._harmless(f"note the download of {model}"):
            storage.delete(self._table, f"{key} {_FAILED}")
            sign = _sign()
            name = f"{key} {sign}"
            record = {
                "id": name,
                "model": model,
                "label": label,
                "started": time.time(),
                "closes": self._closes,
                "sign": sign,
            }
            storage.put(self._table, name, record)

    def add(self, key: str, **facts: Any) -> None:
        """Something the next start should know: an update (`had`), nothing left (`removed`)."""
        if not self._closes:
            return
        with self._harmless(f"add to the record of {key}"):
            name = f"{key} {_sign()}"
            record = storage.get(self._table, name)
            if isinstance(record, dict):
                storage.put(self._table, name, {**record, **facts})

    def end(self, key: str) -> None:
        """It is ready, was cancelled, or its failure has been read."""
        if not self._closes:
            return
        with self._harmless(f"clear the record of {key}"):
            storage.delete(self._table, f"{key} {_sign()}")
            storage.delete(self._table, f"{key} {_FAILED}")

    def failed(self, key: str, row: dict) -> None:
        """Keep a row that ended badly for the next start."""
        if not self._closes:
            return
        with self._harmless(f"keep the failure of {key}"):
            name = f"{key} {_FAILED}"
            storage.put(self._table, name, {"id": name, "model": row["model"], "row": row})
            storage.delete(self._table, f"{key} {_sign()}")

    def left(self) -> list[dict]:
        """What earlier runs left: failed rows (with `row`), and downloads that were cut off."""
        found: list[dict] = []
        if not self._closes:
            return found
        with self._harmless("read the records of downloads"):
            for record in storage.list_values(self._table):
                if not isinstance(record, dict) or not record.get("model"):
                    continue
                if not record.get("row"):
                    if _lives(str(record.get("sign") or "")):
                        continue  # another window's, and still at it
                    storage.delete(self._table, str(record.get("id")))
                found.append(record)
            for path in config_dir().glob("downloading-*.lock"):
                _lives(path.name)
        return found

    def elsewhere(self, key: str, sooner: bool = False) -> bool:
        """Whether another process that is still running is downloading the model.

        With *sooner* only one that began before this one counts: of two that would be in each
        other's way, the later one waits.
        """
        if not self._closes:
            return False
        with self._harmless(f"look who downloads {key}"):
            mine = _signs.get(config_dir())
            own = Path(mine.name).name if mine is not None else ""
            began: tuple[float, str] | None = None
            others = []
            for record in storage.list_values(self._table):
                if not isinstance(record, dict) or not record.get("sign"):
                    continue
                sign = str(record["sign"])
                if record.get("id") != f"{key} {sign}":
                    continue
                since = (float(record.get("started") or 0), sign)
                if sign == own:
                    began = since
                elif _lives(sign):
                    others.append(since)
            return any(not sooner or began is None or since < began for since in others)
        return False
