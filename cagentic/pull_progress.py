"""How fast a download is, how long it will still take, and whether anything comes in at all.

Both engines only say how many bytes are here. Dividing that by the time since the start gave
"12 MB/s" on a 1 MB/s line for a download that continued a half file, and something far too low
after every wait. And a download whose line had gone silent said "Downloading…" for hours,
because nothing in it knew that nothing had come (Dec 2026).

So the bytes are noted as they come, and the figures are worked out whenever somebody looks: a
download that gets nothing has to grow older by itself.

  * **The speed is that of the last seconds**, which is what a person compares with their line.
  * **The time left uses the average of the last minute**, and of up to five for a download of
    hours. It follows a real change more slowly, and doesn't jump from ten minutes to an hour
    because of one slow moment, or from 50 minutes to 80 because of a slow half minute.
  * **Unknown is None**: in the first seconds, after a wait, and when the end isn't known.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

_LATELY = 8.0  # seconds the speed is taken over
_MINUTE = 60.0  # and the time left, when that is short
_LONG = 300.0  # and at most: a tenth of the time left in between
_SOON = 1.0  # the shortest stretch that says something about the speed
_SURE = 3.0  # and about the time left, which a slow first second would make hours
_STEP = 0.5  # between two marks
_BREATH = 3.0  # silence that is normal while data flows
_BREAK = 5.0  # and one after which the speed before it says nothing about the one after it


class Meter:
    """`count()` the bytes that are here as they come, `figures()` for a row that is read."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._here: int | None = None  # as told last; None: the next number is a starting point
        self._arrived = 0  # over the line, so it never goes back
        self._marks: deque[tuple[float, int]] = deque()
        self._last = clock()  # when something came, or the waiting for it began

    def count(self, completed: int) -> None:
        """So many bytes are here now. The first number is what was here before: no speed."""
        with self._lock:
            now, before = self._clock(), self._here
            self._here = completed
            if before is None:
                self._last = now  # the files are known, so from here on it is the line that is slow
            if before is None or completed <= before:
                return
            if now - self._last > _BREAK:
                self._marks.clear()
            self._arrived += completed - before
            self._last = now
            if not self._marks or now - self._marks[-1][0] >= _STEP:
                self._marks.append((now, self._arrived))
            while now - self._marks[0][0] > _LONG:
                self._marks.popleft()

    def begin(self) -> None:
        """From here on the line is needed. What was done before that is no silence of it."""
        with self._lock:
            self._last = self._clock()

    def fresh(self) -> None:
        """After a wait or a new connection: its first number is a new starting point."""
        with self._lock:
            self._here = None
            self._marks.clear()

    def figures(self, completed: int, total: int) -> dict[str, int | None]:
        """`rate` in bytes a second, `eta` in seconds, `stalled`: seconds without new data."""
        with self._lock:
            now = self._clock()
            silent = now - self._last
            rate = self._speed(now, _LATELY, _SOON)
            average = self._speed(now, _MINUTE, _SURE)
            if average and (total - completed) / average > 10 * _MINUTE:
                span = min(_LONG, (total - completed) / average / 10)
                average = self._speed(now, span, _SURE)
        eta = None
        if average and total > completed and silent < _LATELY:
            eta = max(1, round((total - completed) / average))
        return {
            "rate": None if rate is None else round(rate),
            "eta": eta,
            "stalled": int(silent) if silent >= _BREATH else 0,
        }

    def _speed(self, now: float, span: float, least: float) -> float | None:
        """Bytes a second over the last *span* seconds, or what there is of them from *least* on."""
        start = None
        for mark in self._marks:
            if start is None or now - mark[0] >= span:
                start = mark
        if start is None or now - start[0] < least:
            return None
        if now - self._last >= span:
            return 0.0
        return (self._arrived - start[1]) / (now - start[0])
