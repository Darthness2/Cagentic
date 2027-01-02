"""Files that Cagentic fetches itself, each fixed by its size and its checksum.

What runs or reads them trusts them, so nothing is used before all of it is right. A download waits
out whatever passes by waiting (no internet, a busy server) and keeps what has arrived between two
tries. Everything lands in a folder beside the real one, the "waiting room", which is deleted
however the download ends: one that is stopped leaves nothing behind.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import requests

from . import hang_up
from .fmt import fmt_bytes

_log = logging.getLogger(__name__)

_TIMEOUT = (15.0, 60.0)
_CHUNK = 1024 * 1024
# Seconds between two tries while the internet is away. The last one goes on for as long as it takes.
_PAUSES = (1, 2, 5, 10, 20, 30)
# Left free on the disk beside what is downloaded.
SPARE = 500_000_000


class Piece(NamedTuple):
    name: str
    size: int
    sha256: str
    url: str


class FetchError(Exception):
    """Why it can't be had, for the person."""


class Stopped(Exception):
    """Somebody pressed Cancel, or the app is closing."""


class _Busy(Exception):
    """The server can't answer now."""


_CHANGED = (
    "What arrived isn\u2019t the file it should be, so it was deleted. Something in your network may "
    "have changed it. Try again, or from another network."
)


class Download:
    """One download at a time, on a thread of its own, so that it goes on when the page is closed."""

    def __init__(self, room: Callable[[], Path]) -> None:
        self._room = room  # asked each time: tests and the config folder can move
        self._lock = threading.Lock()
        self._call: hang_up.Call | None = None  # the one that is running
        self._thread: threading.Thread | None = None
        self.what = ""  # which one it is, or was the last
        self.total = self.done = 0
        self.waiting = False
        self.error = ""

    def running(self) -> bool:
        return self._call is not None

    def start(self, what: str, total: int, work: Callable[[Path], None]) -> bool:
        """Run *work* with the waiting room, unless another download runs."""
        with self._lock:
            if self._call is not None:
                return False
            self._call = hang_up.Call()
            self.what, self.total, self.done = what, total, 0
            self.waiting, self.error = False, ""
            self._thread = threading.Thread(
                target=self._run, args=(work,), name="cagentic-fetch", daemon=True
            )
            self._thread.start()
        return True

    def cancel(self, patience: float = 0) -> None:
        """Stop it. With *patience*, wait up to that many seconds until nothing is left of it."""
        with self._lock:
            call, thread = self._call, self._thread
        if call is None:
            return
        call.hang_up()
        if patience and thread is not None:
            thread.join(patience)

    def clean_up(self) -> None:
        """What a download left that the end of the app or of the computer cut off."""
        if self._call is None:
            shutil.rmtree(self._room(), ignore_errors=True)

    def check(self) -> None:
        """Raises Stopped once somebody has cancelled."""
        if self._call is None or self._call.ended:
            raise Stopped

    def _run(self, work: Callable[[Path], None]) -> None:
        room, error = self._room(), ""
        try:
            shutil.rmtree(room, ignore_errors=True)
            room.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(room).free
            if free < self.total + SPARE:
                raise FetchError(
                    "There isn\u2019t enough space on the disk: it needs "
                    f"{fmt_bytes(self.total + SPARE)}, and {fmt_bytes(free)} are free."
                )
            work(room)
        except Stopped:
            pass
        except FetchError as exc:
            error = str(exc)
        except OSError as exc:
            _log.warning("could not store a download", exc_info=True)
            error = f"The files couldn\u2019t be saved: {exc.strerror or exc}."
        except Exception:
            _log.exception("a download failed")
            error = "The download didn\u2019t work. Try again."
        finally:
            shutil.rmtree(room, ignore_errors=True)
            with self._lock:
                self._call, self.error = None, error

    def fetch(self, piece: Piece, target: Path) -> None:
        """One file, for as long as it takes. For *work*, on its thread."""
        call = self._call
        assert call is not None
        digest, have, tries = hashlib.sha256(), 0, 0
        with open(target, "wb") as out:
            while have < piece.size:
                before = have
                try:
                    headers = {"Accept-Encoding": "identity", "User-Agent": "cagentic"}
                    if have:
                        headers["Range"] = f"bytes={have}-"
                    with requests.Session() as session, hang_up.on(call):
                        hang_up.listen(session)
                        with session.get(
                            piece.url, headers=headers, stream=True, timeout=_TIMEOUT
                        ) as r:
                            _check(r, have)
                            for block in r.iter_content(_CHUNK):
                                self.check()
                                have += len(block)
                                if have > piece.size:
                                    raise FetchError(_CHANGED)
                                digest.update(block)
                                out.write(block)
                                self.done += len(block)
                                self.waiting = False
                except (requests.RequestException, _Busy) as exc:
                    self.check()
                    _log.info("a download waits: %s", exc)
                self.check()
                if have < piece.size:
                    tries = 0 if have > before else tries + 1
                    self.waiting = True
                    if call.wait(_PAUSES[min(tries, len(_PAUSES) - 1)]):
                        raise Stopped
        if digest.hexdigest() != piece.sha256:
            raise FetchError(_CHANGED)


def _check(r: requests.Response, have: int) -> None:
    if r.status_code in (408, 425, 429) or r.status_code >= 500:
        raise _Busy(f"HTTP {r.status_code}")
    if r.status_code == (206 if have else 200):
        return
    if have and r.status_code == 200:
        # It begins at the start again. Skip what is here already.
        left = have
        while left and (block := r.raw.read(min(left, _CHUNK))):
            left -= len(block)
        if not left:
            return
        raise _Busy("cut off")
    raise FetchError(f"The download was refused (HTTP {r.status_code}). Try again later.")
