"""A model on this computer reads the chat while the next message is still being written.

Before its first word a model reads all that it is sent: its instructions, the tools and the chat so
far. That is 7,500 tokens before anything was said, some seconds for a graphics card and most of a
minute for a processor (55 s with Qwen3 0.6B, Dec 2026), and it only began with Send. Both engines
keep what a model has read. So the next request is sent early, with a stand-in for the message, and
then the message is all that is left to read.

Nobody asked for this, so it is never in anybody's way. It loads no model and leaves alone how long
one stays in memory, it says nothing on any screen, and whatever needs the model or the memory hangs
up on it with `stop`. Nothing is lost by that: they go on from where they were (tried with Ollama
0.40.25 and Magnitude 0.3.51, also with models that can't take back what they have read, like
Qwen3.5 and LFM2.5).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from . import hang_up

_log = logging.getLogger(__name__)


class ReadAhead:
    """One chat at a time, the one that was asked for last."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call: hang_up.Call | None = None
        self._what: Any = None

    def begin(self, what: Any, read: Callable[[], None]) -> None:
        """Have *read* done on a thread of its own, and end what was being read before that. *what*
        names it: the same is not begun a second time while it goes on."""
        call = hang_up.Call()
        with self._lock:
            if self._call is not None:
                if self._what == what:
                    return
                self._call.hang_up()
            # There before anything is looked at: a message from here on hangs up on it.
            self._call, self._what = call, what

        def run() -> None:
            try:
                with hang_up.on(call):
                    read()
            except Exception as exc:
                # The message meets the same trouble, and there it is somebody's.
                if not call.ended:
                    _log.debug("could not read ahead: %s", exc)
            finally:
                with self._lock:
                    if self._call is call:
                        self._call = self._what = None

        threading.Thread(target=run, name="cagentic-read-ahead", daemon=True).start()

    def stop(self) -> None:
        """The model, or the memory it is in, is needed. Never waits."""
        with self._lock:
            call, self._call = self._call, None
        if call is not None:
            call.hang_up()
