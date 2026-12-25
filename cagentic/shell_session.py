"""A persistent shell per workspace, so `cd` and exported vars survive.

`run_bash` runs each command in a fresh `subprocess`, which means this does not
work:

    run_bash("cd backend")
    run_bash("npm test")        # still in the workspace root

The model has to remember to prefix every command with the directory, and it
routinely doesn't — it "cd"s once and then acts surprised. A long-lived shell
fixes that: state accumulates the way it does in a real terminal.

Mechanics. The shell is started once (inside the sandbox — see `sandbox.wrap`),
and commands are written to its stdin followed by a sentinel that echoes the
exit status. Output is read until the sentinel appears, which is what delimits
one command's output from the next.

Two things this has to get right or it is worse than no session at all:

  * **Deadlock.** A pipe fills and the shell blocks writing while we block
    reading something else. Stderr is merged into stdout (one stream, one
    reader) and a dedicated thread drains it, so the shell is never blocked
    on us.
  * **Poisoning.** If a command times out, its output is still arriving and
    would be attributed to the *next* command. A timed-out session is killed
    rather than reused. The command is not run again: it used to be, one-shot,
    so everything slow, and everything that ended in `exit 1`, happened twice.

POSIX only. Windows shells differ enough (cmd.exe quoting, the WSL launcher
problem documented in `tools._shell_run_invocation`) that a half-working
session would be worse than the honest one-shot fallback.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import processes

_log = logging.getLogger(__name__)

# Marks the end of one command's output. Randomised per session so output that
# happens to contain the literal text can't fake a command boundary.
_SENTINEL_PREFIX = "__cagentic_done_"

# Why a session ended, as ShellSession.run reports it.
NOT_RUNNING = "shell session is not running"
EXITED = "the shell exited"
STOPPED = "stopped by the user"

# A session that has gone unused this long is closed; an idle shell holding a
# sandbox and a pipe pair forever is just a leak.
IDLE_TIMEOUT = 900.0
# Hard cap on live shells. Each is a real process; a long session that keeps
# switching workspace (the gateway can) would otherwise accumulate them
# without bound. Least-recently-used is evicted.
MAX_SESSIONS = 4


class ShellSession:
    """One long-lived shell. Not thread-safe; callers hold `lock`."""

    def __init__(self, workspace: Path, argv: list[str]) -> None:
        self.workspace = Path(workspace)
        self.argv = list(argv)
        self.nonce = f"{_SENTINEL_PREFIX}{secrets.token_hex(8)}"
        self.lock = threading.Lock()
        self.last_used = time.time()
        self._proc: subprocess.Popen | None = None
        # What the reader thread does with output: keeps it while a command runs,
        # and otherwise throws it away (a server left in the background talks on).
        self._news = threading.Condition()
        self._capture: processes.Capture | None = None
        self._end = b""
        self._exit_code: int | None = None
        self._closed = False

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> bool:
        if self.alive:
            return True
        try:
            self._proc = subprocess.Popen(
                self.argv,
                cwd=str(self.workspace),
                env=processes.child_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                # One stream: two pipes with one reader is how these deadlock.
                stderr=subprocess.STDOUT,
                # Own process group, so a timeout can kill the whole job tree
                # rather than just the shell that spawned it.
                **processes.own_group(),
            )
        except OSError:
            _log.warning("could not start a shell session", exc_info=True)
            self._proc = None
            return False
        self._closed = False
        threading.Thread(target=self._drain, args=(self._proc,), daemon=True).start()
        return True

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        processes.kill_tree(proc)
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass

    # -- running ------------------------------------------------------------

    def _drain(self, proc: subprocess.Popen) -> None:
        """Pump the shell's output so it can never block on us."""
        assert proc.stdout is not None
        try:
            while block := os.read(proc.stdout.fileno(), 65536):
                with self._news:
                    if self._capture is None:
                        continue
                    self._capture.add(block)
                    # The marker can arrive in two halves.
                    self._end = (self._end + block)[-(len(self.nonce) + 32) :]
                    found = re.search(self.nonce.encode() + rb"(\d+)\n", self._end)
                    if found:
                        self._exit_code = int(found.group(1))
                        self._news.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._news:
                self._closed = True
                self._news.notify_all()
            proc.stdout.close()

    def run(
        self, command: str, timeout: float, stop: Callable[[], bool] | None = None
    ) -> tuple[int, str, str]:
        """Run `command`. Returns (exit_code, output, error).

        `error` is non-empty when the *session* ended (it exited, or was ended
        because the command took too long or was stopped), as opposed to the
        command merely exiting non-zero, which is normal and reported through
        exit_code. The command has run by then: running it again is not the
        caller's to decide.
        """
        proc = self._proc
        if not self.alive or proc is None or proc.stdin is None:
            return -1, "", NOT_RUNNING

        self.last_used = time.time()
        capture = processes.Capture()
        with self._news:
            self._capture, self._end, self._exit_code = capture, b"", None
        # eval, so that the command is one argument: typed in as it came, a program
        # that reads its input swallowed the lines below, and so did an open quote.
        # `$?` is captured immediately, before printf can overwrite it. The marker
        # starts a line of its own: `printf hello` has no line end, the marker then
        # stood behind the hello, and the command took until its time-out to "end".
        script = (
            f"eval {shlex.quote(command)} </dev/null\n__cag_rc=$?\n"
            f"printf '\\n%s%s\\n' '{self.nonce}' \"$__cag_rc\"\n"
        )
        error = ""
        try:
            proc.stdin.write(script.encode("utf-8", errors="surrogateescape"))
            proc.stdin.flush()
            deadline = time.monotonic() + timeout
            with self._news:
                while self._exit_code is None and not error:
                    if self._closed:
                        error = EXITED
                    elif stop is not None and stop():
                        error = STOPPED
                    elif time.monotonic() >= deadline:
                        error = processes.timed_out(timeout)
                    else:
                        self._news.wait(0.1)
        except (OSError, ValueError):
            error = EXITED
        except BaseException:  # Ctrl-C at the terminal
            self.close()
            raise
        code = self._exit_code if self._exit_code is not None else -1
        if error == EXITED:
            try:
                code = proc.wait(2)
            except subprocess.TimeoutExpired:
                pass
        if error:
            # Its output is still arriving and would land in the next command's.
            self.close()
        with self._news:
            self._capture = None
        output = capture.text()
        cut = output.rfind("\n" + self.nonce)
        return code, output[:cut] if cut >= 0 else output, error


class SessionPool:
    """One shell per (workspace, sandbox settings). Created on demand."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, ShellSession] = {}

    @staticmethod
    def supported() -> bool:
        # See the module docstring: Windows shells differ enough that a
        # half-working session is worse than the one-shot fallback.
        return os.name != "nt" and sys.platform != "win32"

    def get(self, key: str, workspace: Path, argv: list[str]) -> ShellSession | None:
        if not self.supported():
            return None
        with self._lock:
            self._reap_locked()
            session = self._sessions.get(key)
            if session is not None and session.alive:
                return session
            session = ShellSession(workspace, argv)
            if not session.start():
                return None
            self._sessions[key] = session
            self._evict_locked()
            return session

    def _evict_locked(self) -> None:
        while len(self._sessions) > MAX_SESSIONS:
            oldest = min(self._sessions.items(), key=lambda kv: kv[1].last_used)[0]
            self._sessions.pop(oldest).close()

    def _reap_locked(self) -> None:
        now = time.time()
        for key, session in list(self._sessions.items()):
            if not session.alive or (now - session.last_used) > IDLE_TIMEOUT:
                session.close()
                self._sessions.pop(key, None)

    def close_all(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()


# One pool per process. The gateway and the REPL each get their own because
# they are separate processes; within one process a workspace has one shell.
POOL = SessionPool()


# Shells are real child processes; leaving them behind on exit would strand a
# sandbox-exec per workspace the session ever touched.
import atexit  # noqa: E402

atexit.register(POOL.close_all)
