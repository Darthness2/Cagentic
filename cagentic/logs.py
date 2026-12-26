"""Logging setup — keep diagnostics out of the user's transcript.

The package logs failures with ``logger.warning(..., exc_info=True)`` in ~70
places. That is the right thing for the *developer*; the problem was that
nothing ever configured a handler, so Python's ``lastResort`` handler took over
and wrote every one of those records — full traceback included — straight to
stderr, interleaved with the assistant's reply. A user asking about pricing got
sixty lines of urllib3 stack trace in the middle of their answer.

So: attach a rotating file handler and stop propagation to the root handler.
Warnings and tracebacks go to ``~/.config/cagentic/logs/cagentic.log``, where
they can be read after the fact; the terminal shows only what the UI decides to
show. ``--debug`` puts them back on stderr for development.

This module is imported for its side effect at CLI/gateway start-up, so it must
stay dependency-free (it sits below everything except config).
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import os
import sys
from pathlib import Path

_CONFIGURED = False

# One file, rotated, so a long-running gateway can't fill a disk.
MAX_BYTES = 1_000_000
BACKUPS = 3


def log_path() -> Path:
    """Where diagnostics land. Mirrors config_dir() without importing it, so
    this module stays at the very bottom of the import graph."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "cagentic" / "logs" / "cagentic.log"


class _SharedLog(logging.handlers.RotatingFileHandler):
    """The app and every terminal write into this one file, so none of them keeps it open.

    Windows renames no file that another program has open. Once the log was full, with the app
    beside the clock, every further line was lost, stood as a traceback in the middle of the chat
    instead, and pushed one of the older files out.
    """

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if self.stream:
            self.stream.close()
            self.stream = None  # opened again for the next line

    def doRollover(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        # The full one goes first. Should that fail, the next line tries again, and the older ones
        # are still there.
        with contextlib.suppress(OSError):
            os.replace(self.baseFilename, f"{self.baseFilename}.0")
            for n in reversed(range(self.backupCount)):
                if os.path.exists(f"{self.baseFilename}.{n}"):
                    os.replace(f"{self.baseFilename}.{n}", f"{self.baseFilename}.{n + 1}")

    def handleError(self, record: logging.LogRecord) -> None:
        """A full disk is no reason to write into the chat."""


def setup(debug: bool = False) -> None:
    """Install the package's log handlers. Safe to call more than once.

    `debug=True` also mirrors records to stderr with tracebacks — the
    behaviour `--debug` promises.
    """
    global _CONFIGURED
    logger = logging.getLogger("cagentic")
    if _CONFIGURED:
        logger.setLevel(logging.DEBUG if debug else logging.WARNING)
        return

    logger.setLevel(logging.DEBUG if debug else logging.WARNING)
    # The whole point: don't hand records to the root logger, whose absent
    # configuration is what triggers lastResort → stderr.
    logger.propagate = False

    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = _SharedLog(
            path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8", delay=True
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    except OSError:
        # A read-only or missing home shouldn't stop the assistant from
        # running; losing the log file is survivable, spewing to the
        # transcript is not.
        logger.addHandler(logging.NullHandler())

    if debug:
        stderr = logging.StreamHandler(sys.stderr)
        stderr.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(stderr)

    _CONFIGURED = True
