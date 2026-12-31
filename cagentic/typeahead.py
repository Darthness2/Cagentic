"""Type-ahead: let the user type while the model is generating.

The REPL is otherwise single-threaded and serial — while ``Agent.turn`` iterates
the streaming generator, the main thread is blocked and nothing reads stdin, so
the user cannot compose the next message until generation finishes. This module
adds a background key reader, active only while a turn runs, that mirrors what
the user types onto a pinned row above the status bar.

Semantics (the "Both / key choice" the user picked):

  * Plain ``Enter``  → queue the typed message for the NEXT turn. The in-progress
                      reply is preserved and completes normally; the queued
                      message runs immediately after, without re-prompting.
                      Several of them are sent one after the other, as in the app.
  * ``Ctrl-C``       → interrupt the CURRENT turn (the in-progress reply is
                      discarded) and send the typed text as a fresh turn.
  * ``↑``            → on an empty line: take the last queued message back, to
                      change it or to drop it.

Live echo (full): the typed text is shown on its own row (the row just above the
status bar) with Backspace and a ``✉`` marker once a message is queued, so the
user can see and edit what they're composing mid-generation.

What is pasted is text, its line breaks included. A terminal marks a paste if it is
asked to (POSIX); on Windows a line break that comes together with more text is taken
for a part of one, which is also how prompt_toolkit tells them apart there.

Threading / terminal model
---------------------------
The reader is a daemon thread that polls a key backend with a short timeout so
``stop()`` (which sets the ``_stop`` event) rejoins quickly — the same pattern
Spinner/StatusBar use, and required on Windows where an unbounded wait would
block SIGINT (see ``cli.py`` park-loop comment).

  * Windows: ``msvcrt.kbhit()`` (non-blocking) + ``msvcrt.getwch()`` (all that is
    there, no echo, **no console-mode change**). Ctrl-C does NOT arrive here — Windows
    delivers it as a ``KeyboardInterrupt`` on the main thread, which ``Agent.turn``
    already catches. So on Windows the interrupt+send message is captured from
    THIS object's buffer inside that existing handler (see ``capture_interrupt``),
    and the per-message ``interrupt_check`` hook is effectively unused.
  * POSIX: a guarded ``termios`` backend sets the input fd to char-at-a-time,
    no-echo, no-SIG (so Ctrl-C arrives as ``\\x03`` to the reader). We deliberately
    leave output processing (``OPOST``) intact so streaming output's ``\\n`` still
    maps to CRLF. If ``termios``/``select`` is unavailable, the backend is "none"
    and every method is a no-op — the REPL behaves exactly as before.

The echo row lives at ``rows-1`` and the status bar at ``rows``; both are pinned
outside the scroll region, which the ``StatusBar`` reserves via DECSTBM. This
module NEVER touches the scroll region — ``StatusBar.start`` owns it (with
``extra_reserved_rows=1`` when type-ahead is active), and ``start_after_bar`` is
called only after the bar has reserved both rows. All cursor writes go through
``ui.sync_write`` (the shared ``_PAINT_LOCK``) bracketed in DECSC/DECRC, so a
StatusBar repaint can't slip between the write and its cursor restore.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import re
import shutil
import sys
import threading
import time
from typing import Iterator

from . import ui

# A reverse-video space, i.e. exactly what a block cursor looks like. The
# hardware cursor can't be parked on the echo row (see `_paint`), so without a
# drawn stand-in there is no visible insertion point while you type mid-turn.
_CURSOR = "\033[7m \033[0m"

# One key, or one mark of a paste. The arrow keys used to leave "[A" in the message.
_KEY = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1bO.|\x1b[^\[O\x1b]|\x1b|[^\x1b]", re.DOTALL)
_KEY_BEGUN = re.compile(r"\x1b(?:\[[0-?]*[ -/]*|O)?$")
_PASTE, _PASTE_END = "\x1b[200~", "\x1b[201~"
_UP = ("\x1b[A", "\x1bOA")
# How long the rest of a key, or of a paste that comes in parts, may take.
_TOGETHER = 0.1

# What follows 0xE0 for a key without a letter: the arrows, Home, End, Page, Ins, Del, F11, F12
# and the same with Ctrl or Alt. Alone 0xE0 is "à", which has a key of its own on many keyboards.
_WINDOWS_KEYS = frozenset("HPKMGOIQRSwuv\x84\x8d\x91\x92\x93stx\x85\x86\x87\x88\x89\x8a\x8b\x8c")


def _lines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _visible_tail(text: str, width: int) -> str:
    """Keep the END of a too-long line, marked with a leading ellipsis.

    ``ui.truncate`` keeps the head, which is right for a label and wrong for an
    input line — you type at the end, so the end is the part you need to see.
    """
    if width <= 0:
        return ""
    if ui._vlen(text) <= width:
        return text
    # Wide chars mean columns != characters, so trim by measurement. Slice to a
    # generous bound first so a pasted paragraph doesn't make this quadratic.
    cut = text[-(width + 8) :]
    while cut and ui._vlen(cut) > width - 1:
        cut = cut[1:]
    return "…" + cut


# The reader of the turn that is running, if any. There is one keyboard, and a
# prompt in the middle of the turn has to be able to take it over.
_running: TypeAhead | None = None


def keyboard_for_prompt() -> contextlib.AbstractContextManager[None]:
    """Leave the keyboard to a prompt for as long as the `with` block lasts."""
    reader = _running
    return reader.paused() if reader is not None else contextlib.nullcontext()


def _keyboard() -> int | None:
    """The terminal that keys come from, where there is one whose settings are ours to change."""
    if os.name == "nt":
        return None
    try:
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return None
    except (AttributeError, OSError, ValueError):
        return None
    try:
        # Started with "&", a program that changes its terminal's settings is stopped for it.
        return fd if os.tcgetpgrp(fd) == os.getpgrp() else None
    except OSError:
        return fd  # not the terminal we were started from, so nobody minds


@contextlib.contextmanager
def unseen() -> Iterator[None]:
    """Keep what is typed off the screen for as long as a line there is drawn over itself.

    The terminal wrote each key behind that line, and every Enter left a copy of the line standing.
    Nothing typed is lost: it is there for the next prompt. Windows shows a key only when a prompt
    reads it, and while a turn runs `TypeAhead` shows it.
    """
    fd = _keyboard()
    if fd is None or _running is not None:
        yield
        return
    import termios

    try:
        before = termios.tcgetattr(fd)
        without = termios.tcgetattr(fd)
        without[3] &= ~(termios.ECHO | termios.ECHONL)
        termios.tcsetattr(fd, termios.TCSANOW, without)
    except termios.error:
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(termios.error):
            termios.tcsetattr(fd, termios.TCSANOW, before)


def forget_typed() -> None:
    """Drop what was typed before a question could be read: it can't be meant as the answer."""
    if os.name == "nt":
        import msvcrt

        if sys.stdin is not None and sys.stdin.isatty():
            while msvcrt.kbhit():  # type: ignore[attr-defined]
                msvcrt.getwch()  # type: ignore[attr-defined]
        return
    fd = _keyboard()
    if fd is not None:
        import termios

        with contextlib.suppress(termios.error):
            termios.tcflush(fd, termios.TCIFLUSH)


class TypeAhead:
    """Background type-ahead line reader + live echo, active only during a turn.

    Constructed once by the REPL and reused across turns. ``Agent.turn`` calls
    ``start_after_bar(bar)`` after the StatusBar has reserved its rows, and
    ``stop()`` in its ``finally``. Between turns every method is a no-op.
    """

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._bar = None  # the StatusBar whose rows we echo above
        self._active = False

        # Per-turn state (reset in start_after_bar).
        self._buf = ""  # text typed this turn, not yet Enter'd
        self._cut = ""  # the beginning of a key of which the rest is still to come
        self._cut_at = 0.0
        self._pasting = False
        self._last_paste = 0.0
        # Messages queued by Enter. What isn't sent after this turn waits for the next one.
        self._queue: list[str] = []
        self._interrupted = False  # Ctrl-C requested (POSIX reader path)
        self._interrupt_msg: str | None = None  # message to send fresh on Ctrl-C
        self._consumed = False  # consume_interrupt once-guard

        # Pick a key backend. "none" → disabled, every method no-ops.
        self._backend = "none"
        if os.name == "nt" or sys.platform == "win32":
            try:
                import msvcrt  # noqa: F401

                self._backend = "msvcrt"
            except Exception:
                pass
        else:
            try:
                import select  # noqa: F401
                import termios  # noqa: F401
                import tty  # noqa: F401

                self._backend = "posix"
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Capability / gating
    # ------------------------------------------------------------------

    @property
    def can_run(self) -> bool:
        """True iff a live key backend exists AND stdin/stdout are ttys AND the
        status bar isn't disabled (the bar owns the pinned-row scroll region we
        echo into). When False, all public methods are no-ops."""
        return (
            self._backend != "none"
            and sys.stdin.isatty()
            and sys.stdout.isatty()
            # Same precedence StatusBar.start() uses — checking only the
            # legacy name meant CAGENTIC_STATUS_BAR=off disabled the bar
            # while type-ahead still believed it could paint above it.
            and os.environ.get("CAGENTIC_STATUS_BAR", os.environ.get("COLLAMA_STATUS_BAR", "on"))
            .strip()
            .lower()
            not in {"off", "0", "false", "no"}
        )

    def make_interrupt_check(self):
        """Return a cheap callable() -> bool polled once per streamed message
        inside ``Agent.turn``'s loop. True means "Ctrl-C was received, break
        the loop now." Only ever fires on the POSIX backend (Windows Ctrl-C
        arrives as KeyboardInterrupt instead, which breaks the loop directly).
        Returns None when type-ahead is disabled."""
        if not self.can_run:
            return None

        def _check() -> bool:
            with self._lock:
                return self._interrupted

        return _check

    # ------------------------------------------------------------------
    # Lifecycle (called from Agent.turn)
    # ------------------------------------------------------------------

    def start_after_bar(self, bar) -> None:
        """Begin accepting type-ahead. ``bar`` is the already-started StatusBar
        that has reserved the bottom rows via DECSTBM; we only start the reader
        thread — we never touch the scroll region (the bar owns it). If the bar
        isn't actually active (e.g. non-tty / disabled), do nothing."""
        if not self.can_run:
            return
        if bar is None or not getattr(bar, "_active", False):
            return
        with self._lock:
            self._buf = self._cut = ""
            self._pasting = False
            self._interrupted = False
            self._interrupt_msg = None
            self._consumed = False
        self._bar = bar
        self._active = True
        global _running
        _running = self
        self._start_reader()
        # Show the input affordance immediately so the user knows they can type
        # while the model works.
        self._paint()

    def _start_reader(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="cagentic-typeahead")
        self._thread.start()

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Stop reading keys, and start again afterwards.

        An approval or a question reads the same terminal. With both reading, each
        key went to whichever got there first: a "y" could end up queued as the
        next message while the prompt went on waiting.
        """
        reader = self._thread
        if not self._active or reader is None:
            yield
            return
        self._stop.set()
        reader.join(timeout=2.0)
        self._clear_row()
        try:
            yield
        finally:
            if self._active:
                self._start_reader()
                self._paint()

    def stop(self) -> None:
        """Stop the reader and clear the echo row. Called in ``Agent.turn``'s
        finally BEFORE ``bar.stop()`` so our row is cleared while the scroll
        region is still reserved, then the bar resets the region."""
        if not self._active:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._active = False
        global _running
        _running = None
        self._bar = None
        self._clear_row()

    # ------------------------------------------------------------------
    # Results consumed by the REPL after a turn
    # ------------------------------------------------------------------

    def take_pending(self) -> str | None:
        """Return the first message queued by Enter and take it off the queue.
        Called by the REPL after a turn that completed normally."""
        if not self.can_run:
            return None
        with self._lock:
            return self._queue.pop(0) if self._queue else None

    def waiting(self) -> int:
        """How many messages are queued."""
        return len(self._queue)

    def consume_interrupt(self) -> str | None:
        """Return the Ctrl-C interrupt message once, then None. Called by the
        REPL after a turn to decide whether to run a fresh turn with the typed
        text (in-progress reply already discarded by ``gen.close``)."""
        if not self.can_run:
            return None
        with self._lock:
            if self._interrupt_msg is not None and not self._consumed:
                self._consumed = True
                msg = self._interrupt_msg
                return msg if msg else None
            return None

    def capture_interrupt(self) -> bool:
        """Signal that an interrupt is happening and snapshot the message to
        send fresh. Called from the POSIX reader on ``\\x03`` AND from
        ``Agent.turn``'s ``except KeyboardInterrupt`` (the Windows path).
        Idempotent — only the first call captures. Returns True if there's a
        non-empty message to send (typed buffer, or an already-queued message)."""
        if not self.can_run:
            return False
        with self._lock:
            if self._interrupt_msg is None:
                # What was queued before it still comes after it.
                queued = self._queue.pop(0) if self._queue and not self._buf.strip() else ""
                self._interrupt_msg = queued or _lines(self._buf)
                self._buf = ""
            self._interrupted = True
            return bool(self._interrupt_msg)

    def partial_buffer(self) -> str:
        """Return text the user was mid-typing when the turn ended (no Enter,
        no Ctrl-C) so the next prompt can pre-fill it and not lose their typing.
        Does not clear — ``reset_partial`` does, once the prompt consumes it."""
        if not self.can_run:
            return ""
        with self._lock:
            return _lines(self._buf)

    def reset_partial(self) -> None:
        """Clear the partial buffer once the idle prompt has consumed it."""
        with self._lock:
            self._buf = ""

    # ------------------------------------------------------------------
    # Reader thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            if self._backend == "msvcrt":
                self._run_msvcrt()
            elif self._backend == "posix":
                self._run_posix()
        except Exception:
            # Never let the reader thread kill the process — a broken reader
            # just means type-ahead silently stops; the turn still runs.
            pass

    def _run_msvcrt(self) -> None:
        import msvcrt

        there, key = getattr(msvcrt, "kbhit"), getattr(msvcrt, "getwch")
        while not self._stop.is_set():
            if not there():
                if self._stop.wait(0.02):
                    return
                continue
            text = ""
            while there() and len(text) < 4096 and not self._stop.is_set():
                char = key()
                if char in "\x00\xe0" and there():
                    code = key()
                    if char == "\x00" or code in _WINDOWS_KEYS:
                        char, code = _UP[0] if code == "H" else "", ""
                    char += code
                text += char if char != "\x00" else ""
            self._keys(text)

    def _run_posix(self) -> None:
        import select
        import termios

        fd = sys.stdin.fileno()
        try:
            old = termios.tcgetattr(fd)
        except Exception:
            return
        try:
            new = termios.tcgetattr(fd)
            # c_lflag (index 3): disable canonical mode, echo, and signal
            # generation so Ctrl-C is delivered as a byte, not a SIGINT.
            new[3] &= ~termios.ECHO
            new[3] &= ~termios.ICANON
            new[3] &= ~termios.ISIG
            # c_cc (index 6): block until at least one byte is available.
            new[6][termios.VMIN] = 1
            new[6][termios.VTIME] = 0
            # Leave c_oflag (index 1) intact — OPOST must stay on so the
            # streaming output's "\n" still maps to CRLF.
            termios.tcsetattr(fd, termios.TCSANOW, new)
            ui.sync_write("\x1b[?2004h")  # mark what is pasted
            letters = codecs.getincrementaldecoder("utf-8")("replace")
            while not self._stop.is_set():
                r, _, _ = select.select([fd], [], [], 0.05)
                if not r:
                    continue
                try:
                    data = os.read(fd, 256)
                except OSError:
                    return
                if not data:
                    return
                self._keys(letters.decode(data))
        finally:
            ui.sync_write("\x1b[?2004l")
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Key handling (shared by both backends)
    # ------------------------------------------------------------------

    def _keys(self, text: str) -> None:
        """What was typed, or pasted, since the last time."""
        now = time.monotonic()
        if self._cut:
            # The rest of a key comes at once. After a while it was the Esc key by itself.
            text = self._cut + text if now - self._cut_at < _TOGETHER else text
            self._cut = ""
        if begun := _KEY_BEGUN.search(text):
            text, self._cut, self._cut_at = text[: begun.start()], begun.group(), now
        keys = _KEY.findall(text)
        # Without marks: a line break with more behind it was not typed by hand.
        breaks = [i for i, key in enumerate(keys) if key in "\r\n"]
        unmarked = _PASTE not in keys and not self._pasting
        together = unmarked and (
            (bool(breaks) and breaks[0] < len(keys) - 1 and "\x03" not in keys)
            or now - self._last_paste < _TOGETHER
        )
        if together:
            self._last_paste = now
        for key in keys:
            if key in (_PASTE, _PASTE_END):
                self._pasting = key == _PASTE
            elif self._pasting or together:
                self._insert(key)
            else:
                self._handle_char(key)
        self._paint()

    def _insert(self, key: str) -> None:
        """A character of a pasted text."""
        with self._lock:
            if key == "\n" and self._buf.endswith("\r"):
                return
            if key in "\r\n\t" or (len(key) == 1 and ord(key) >= 0x20 and key != "\x7f"):
                self._add(key)

    def _add(self, char: str) -> None:
        """Windows hands an emoji over in two halves, which nothing can write out."""
        self._buf += char
        if len(self._buf) > 1 and "\ud800" <= self._buf[-2] <= "\udbff":
            pair = self._buf[-2:].encode("utf-16", "surrogatepass")
            self._buf = self._buf[:-2] + pair.decode("utf-16", "replace")

    def _handle_char(self, ch: str) -> None:
        if ch in _UP:
            self._take_back()
        elif len(ch) > 1:
            return  # another key without a letter
        elif ch in ("\r", "\n"):
            self._submit()
        elif ch in ("\x08", "\x7f"):
            with self._lock:
                self._buf = self._buf[:-1]
        elif ch == "\x03":
            # Ctrl-C. On POSIX (raw, no ISIG) it arrives here; on Windows it
            # normally raises KeyboardInterrupt instead — but handle either way.
            self.capture_interrupt()
        elif ch == "\x15":
            # Ctrl-U: clear the line buffer (common readline convention).
            with self._lock:
                self._buf = ""
        elif ch == "\x17":
            with self._lock:  # Ctrl-W: the last word
                self._buf = re.sub(r"\S+\s*$", "", self._buf)
        elif ord(ch) >= 0x20:
            with self._lock:
                self._add(ch)
        # other control chars (Tab, etc.): ignore

    def _submit(self) -> None:
        """Enter: queue the typed text for the turns that follow. A second one took the place
        of the first, without a word. Empty input is ignored."""
        with self._lock:
            if message := _lines(self._buf).strip():
                self._queue.append(message)
                self._buf = ""

    def _take_back(self) -> None:
        with self._lock:
            if self._queue and not self._buf:
                self._buf = self._queue.pop()

    # ------------------------------------------------------------------
    # Echo row painting
    # ------------------------------------------------------------------

    def _echo_row(self) -> int:
        return shutil.get_terminal_size((80, 24)).lines - 1

    def _paint(self) -> None:
        if not self._active or not sys.stdout.isatty():
            return
        prefix = ui.prompt_prefix()  # "› " — the same prefix the real prompt uses
        avail = ui.width() - ui._vlen(prefix)
        if avail < 1:
            return
        with self._lock:
            buf = " ⏎ ".join(_lines(self._buf).expandtabs(1).split("\n"))
            queue = list(self._queue)
        # The block cursor costs a column, so reserve it before laying out text.
        avail -= 1
        if avail < 1:
            return
        if buf:
            tag = ui.color(f" ✉ {len(queue)}", ui.GOLD) if queue else ""
            content = prefix + _visible_tail(buf, avail - ui._vlen(tag)) + _CURSOR + tag
        elif queue:
            what = ui.single_line(queue[-1]) if len(queue) == 1 else f"{len(queue)} messages"
            note = "  sent when this reply is done · ↑ to change"
            room = avail - 2 - ui._vlen(note)
            if room < 12:
                note, room = "", avail - 2
            body = ui.color("✉ ", ui.GOLD) + ui.truncate(what, room) + ui.color(note, ui.SOFT)
            content = prefix + _CURSOR + body
        else:
            hint = ui.color("type your next message · Ctrl-C to stop", ui.SOFT)
            content = prefix + _CURSOR + ui.truncate(hint, avail)
        row = self._echo_row()
        # Move to the echo row, clear it, write the content, restore the cursor
        # — all under the shared paint lock so a StatusBar frame can't interleave.
        #
        # The real cursor is deliberately restored rather than parked here: it
        # has to stay in the scroll region, because streamed output is written
        # at wherever it happens to be. `_CURSOR` is a drawn stand-in, which is
        # why it can sit on a row the hardware cursor must never rest on.
        ui.sync_write(f"\0337\033[{row};1H\033[2K{content}\0338")

    def _clear_row(self) -> None:
        if not sys.stdout.isatty():
            return
        row = self._echo_row()
        ui.sync_write(f"\0337\033[{row};1H\033[2K\0338")
