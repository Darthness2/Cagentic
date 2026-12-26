"""Running a command for the model: what it printed, and nothing left behind.

`subprocess.run(..., timeout=)` did this, and people ran into every one of its gaps:

* A time-out reached the shell and not what the shell had started. On Windows `run` then
  waits for those children to close the pipe, so a dev server held the chat for good.
  Stop didn't reach the command at all. Here both end the whole tree, and what was
  printed until then is kept.
* The command shared our input, so one that asks "Proceed? (y/n)" waited for ever, or ate
  what was typed at the terminal. It gets an empty input and fails at once instead.
* Windows programs write in different code pages, and ş, ğ and emoji came out as `�`.
* The app has no console, so Windows opened a black window for every command it ran.

The trade: a program left running on purpose (`server &`) keeps running, and the call
comes back a moment later without waiting for it.
"""

from __future__ import annotations

import contextlib
import glob
import locale
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any, Callable

_log = logging.getLogger(__name__)

# Kept from each end of a stream: far more than a model is shown, far less than `yes`
# prints in a minute.
KEEP_BYTES = 1_000_000

# How long to wait for output that is still arriving once the command itself is done.
_GRACE = 2.0

NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Colours, cursor moves, window titles. Meant for a terminal; noise to a model or a page.
_ESCAPES = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[()][0-9A-Za-z]|[@-Z\\-_=>])"
)


def timed_out(seconds: float) -> str:
    return f"timed out after {seconds:g} second{'' if seconds == 1 else 's'}"


class Stopped(Exception):
    """The person pressed Stop while the command was running."""

    def __init__(self, stdout: str = "", stderr: str = "") -> None:
        super().__init__("stopped by the user")
        self.stdout = stdout
        self.stderr = stderr


class Capture:
    """The start and the end of a stream, without the middle of a very long one."""

    def __init__(self) -> None:
        self._head = bytearray()
        self._tail = bytearray()
        self._dropped = 0
        self._lock = threading.Lock()

    def add(self, block: bytes) -> None:
        with self._lock:
            room = KEEP_BYTES - len(self._head)
            if room > 0:
                self._head += block[:room]
                block = block[room:]
            self._tail += block
            # Trimmed a megabyte at a time, or every block would move one.
            if len(self._tail) > 2 * KEEP_BYTES:
                extra = len(self._tail) - KEEP_BYTES
                del self._tail[:extra]
                self._dropped += extra

    def text(self) -> str:
        with self._lock:
            head, tail, dropped = bytes(self._head), bytes(self._tail), self._dropped
        if not dropped:
            return readable(head + tail)
        # Cut at line ends, so no character is torn in half.
        head, tail = head[: head.rfind(b"\n") + 1], tail[tail.find(b"\n") + 1 :]
        return f"{readable(head)}…[{dropped:,} bytes left out]\n{readable(tail)}"


def _encodings() -> tuple[str, ...]:
    if os.name == "nt":
        # The console's own page. What cmd and most older tools write, and not the
        # system one that Python would pick (857 and 1254 on a Turkish PC).
        return ("utf-8", "oem")
    return ("utf-8", locale.getpreferredencoding(False))


def _decode_line(line: bytes) -> str:
    for encoding in _encodings():
        try:
            return line.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return line.decode("utf-8", errors="replace")


def _last_drawn(line: str) -> str:
    return next((part for part in reversed(line.split("\r")) if part.strip()), "")


def readable(raw: bytes) -> str:
    """A command's output as text, the way it would look on a screen."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Line by line: one command can run programs that don't agree.
        text = "\n".join(_decode_line(line) for line in raw.split(b"\n"))
    text = _ESCAPES.sub("", text).replace("\r\n", "\n").replace("\0", "")
    if "\r" in text:
        # A progress bar redraws one line hundreds of times. On a screen the last one
        # stands; here they all did, and pushed the rest of the output out.
        text = "\n".join(_last_drawn(line) for line in text.split("\n"))
    return text


def _places_of_a_new_terminal() -> list[str]:
    if sys.platform == "win32":
        import winreg

        found: list[str] = []
        for root, key in (
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        ):
            with contextlib.suppress(OSError), winreg.OpenKey(root, key) as settings:
                path = str(winreg.QueryValueEx(settings, "Path")[0])
                found += os.path.expandvars(path).split(os.pathsep)
        return found
    home = os.path.expanduser("~")
    own = ("local/bin", "cargo/bin", "volta/bin", "bun/bin", "deno/bin", "asdf/shims")
    places = ["/opt/homebrew/bin", "/usr/local/bin", *(f"{home}/.{place}" for place in own)]
    places.append(f"{home}/.local/share/mise/shims")
    # These keep a folder for each version of Node, and only their shell function knows which one
    # is in use. The newest does.
    for versions in (
        f"{home}/.nvm/versions/node/*/bin",
        f"{home}/.local/share/fnm/node-versions/*/installation/bin",
        f"{home}/Library/Application Support/fnm/node-versions/*/installation/bin",
    ):
        places += sorted(glob.glob(versions), key=_by_number, reverse=True)
    return [place for place in places if os.path.isdir(place)]


def _by_number(path: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", path)]


# What a Mac gives an app that is opened from the Dock.
_LAUNCHD_PATH = {"/usr/bin", "/bin", "/usr/sbin", "/sbin"}


def path_of_a_new_terminal(path: str | None = None) -> str:
    """PATH (ours, or *path*) with the folders in which a terminal opened now would look as well.

    The app keeps the PATH of the moment it was started, so Node.js installed five minutes ago was
    "command not found", and an app opened from the Dock never saw anything from Homebrew.
    """
    ours = (os.environ.get("PATH", "") if path is None else path).split(os.pathsep)
    more = _places_of_a_new_terminal()
    # There Homebrew's python3 comes before Apple's, which only offers to install itself.
    from_the_dock = sys.platform == "darwin" and set(ours) <= _LAUNCHD_PATH
    places = [*more, *ours] if from_the_dock else [*ours, *more]
    return os.pathsep.join(dict.fromkeys(place for place in places if place))


def program(name: str) -> str | None:
    """Where *name* is on the PATH of a new terminal, for a program that is run unasked.

    Never in the folder we stand in. Windows looks there first, and for the terminal app that is
    the project: a git.exe inside a cloned repository would have run on the first git_status.
    """
    for place in path_of_a_new_terminal().split(os.pathsep):
        found = os.path.join(place, f"{name}.exe" if os.name == "nt" else name)
        if os.path.isabs(place) and os.path.isfile(found) and os.access(found, os.X_OK):
            return found
    return None


def child_environment() -> dict[str, str]:
    env = {**os.environ, "PATH": path_of_a_new_terminal()}
    # Without these, git asks for a password in a console nobody can see, and a script
    # that is stopped halfway has printed nothing yet.
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if os.name == "nt":
        env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def own_group() -> dict[str, Any]:
    """Popen arguments that make a command's whole tree killable, and invisible."""
    if os.name == "nt":
        return {"creationflags": NO_WINDOW}
    return {"start_new_session": True}


def kill_tree(proc: subprocess.Popen) -> None:
    """End a command started with own_group(), and everything it started."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            _log.warning("could not end the process tree of %s", proc.pid, exc_info=True)
    else:
        try:
            # Politely first: a dev server that is killed outright leaves its lock behind.
            os.killpg(proc.pid, signal.SIGTERM)
            until = time.monotonic() + 1.0
            while time.monotonic() < until:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.02)
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # all gone
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(5)
    except (OSError, subprocess.SubprocessError):
        _log.warning("process %s did not end", proc.pid, exc_info=True)


class Command:
    """One running command."""

    def __init__(
        self,
        args: "str | list[str]",
        *,
        cwd: "Path | str",
        shell: bool = False,
        input: "str | None" = None,
        env: "dict[str, str] | None" = None,
    ) -> None:
        self.args = args
        self.proc = subprocess.Popen(
            args,
            shell=shell,
            cwd=str(cwd),
            env={**child_environment(), **(env or {})},
            stdin=subprocess.DEVNULL if input is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **own_group(),
        )
        self._out, self._err = Capture(), Capture()
        self._readers = [
            self._thread(self._read, self.proc.stdout, self._out),
            self._thread(self._read, self.proc.stderr, self._err),
        ]
        if input is not None:
            self._thread(self._write, self.proc.stdin, input.encode("utf-8"))

    @staticmethod
    def _thread(target: Callable[..., None], *args: Any) -> threading.Thread:
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    @staticmethod
    def _read(stream: IO[bytes], into: Capture) -> None:
        try:
            while block := os.read(stream.fileno(), 65536):
                into.add(block)
        except (OSError, ValueError):
            pass
        finally:
            stream.close()

    @staticmethod
    def _write(stream: IO[bytes], data: bytes) -> None:
        try:
            stream.write(data)
            stream.close()
        except (OSError, ValueError):
            pass  # it ended without reading everything

    def output(self) -> tuple[str, str]:
        """(stdout, stderr) so far."""
        return self._out.text(), self._err.text()

    def kill(self) -> None:
        kill_tree(self.proc)

    def wait(
        self, timeout: float, stop: "Callable[[], bool] | None" = None
    ) -> subprocess.CompletedProcess:
        """Until it ends. Raises TimeoutExpired or Stopped, with what it printed, once it
        and everything it started have been ended."""
        deadline = time.monotonic() + timeout
        ended = ""
        try:
            while self.proc.poll() is None and not ended:
                left = deadline - time.monotonic()
                if stop is not None and stop():
                    ended = "stopped"
                elif left <= 0:
                    ended = "timed out"
                else:
                    try:
                        self.proc.wait(min(left, 0.1))
                    except subprocess.TimeoutExpired:
                        pass
        except BaseException:  # Ctrl-C at the terminal
            self.kill()
            raise
        if ended:
            self.kill()
        settled = time.monotonic() + _GRACE
        for reader in self._readers:
            # Still open means something it started is keeping it open; let that be.
            reader.join(max(0.0, settled - time.monotonic()))
        out, err = self.output()
        if ended == "stopped":
            raise Stopped(out, err)
        if ended:
            raise subprocess.TimeoutExpired(self.args, timeout, output=out, stderr=err)
        return subprocess.CompletedProcess(self.args, self.proc.returncode, out, err)


def hide_consoles() -> None:
    """Open no console window for anything the app starts, whoever starts it.

    Windows gives a console program a window of its own when the app that runs it has
    none, so a black one blinked for every git, ripgrep, hook and MCP server. Set once
    here, because each of those places would have to remember, and most didn't.
    """
    if os.name != "nt":
        return
    import ctypes

    if ctypes.windll.kernel32.GetConsoleWindow():  # type: ignore[attr-defined]
        return  # run from a terminal: they share that one
    start = subprocess.Popen.__init__

    def quiet(self: subprocess.Popen, *args: Any, **kwargs: Any) -> None:
        # Windows ignores it for programs with windows of their own, and next to
        # DETACHED_PROCESS or CREATE_NEW_CONSOLE.
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | NO_WINDOW
        start(self, *args, **kwargs)

    subprocess.Popen.__init__ = quiet  # type: ignore[method-assign]
