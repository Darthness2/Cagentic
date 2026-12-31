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
import math
import os
import re
import signal
import string
import subprocess
import sys
import threading
import time
from pathlib import Path, PureWindowsPath
from typing import IO, Any, Callable

_log = logging.getLogger(__name__)

# Kept from each end of a stream: far more than a model is shown, far less than `yes`
# prints in a minute.
KEEP_BYTES = 1_000_000

# How long to wait for output that is still arriving once the command itself is done.
_GRACE = 2.0
# Seconds between two looks at whether a command only waits for a window to be closed.
LOOK_FOR_A_WINDOW = 5.0
# Who waits looks at the clock ten times a second. More than this between two looks: it slept.
SLEPT = 30.0

NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Colours, cursor moves, window titles. Meant for a terminal; noise to a model or a page.
_ESCAPES = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[()][0-9A-Za-z]|[@-Z\\-_=>])"
)


def timed_out(seconds: float) -> str:
    return f"timed out after {seconds:g} second{'' if seconds == 1 else 's'}"


class Patience:
    """What is left of *seconds*, each time it is asked, without the time the computer slept.

    On Windows the clock goes on then. A build that was running when the lid was closed was ended
    in the middle as soon as it was opened: "timed out after 600 seconds".
    """

    def __init__(self, seconds: float) -> None:
        self._left, self._looked = seconds, time.monotonic()

    def left(self) -> float:
        before, self._looked = self._looked, time.monotonic()
        if self._looked - before < SLEPT:
            self._left -= self._looked - before
        return self._left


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
    if os.name == "nt" and "." not in name:
        name += ".exe"
    for place in path_of_a_new_terminal().split(os.pathsep):
        found = os.path.join(place, name)
        if os.path.isabs(place) and os.path.isfile(found) and os.access(found, os.X_OK):
            return found
    return None


def _on_the_network(letter: str) -> str:
    """The shared folder a drive letter of Windows stands for, or ""."""
    import ctypes

    name, size = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
    try:
        network = ctypes.WinDLL("mpr")  # type: ignore[attr-defined]
        failed = network.WNetGetConnectionW(f"{letter}:", name, ctypes.byref(size))
    except (AttributeError, OSError):
        return ""
    return "" if failed else name.value


def by_its_letter(folder: str) -> str:
    r"""A folder on the network by its drive letter, if it has one.

    ``Path.resolve()`` makes ``\\nas\papers\Taxes`` of ``Z:\Taxes``, and cmd.exe can't work in a folder
    with a name like that: it says so and runs the command in C:\Windows.
    """
    if folder.startswith("\\\\"):
        for letter in string.ascii_uppercase:
            shared = _on_the_network(letter)
            if shared and PureWindowsPath(folder).is_relative_to(shared):
                inside = PureWindowsPath(folder).relative_to(shared)
                return str(PureWindowsPath(f"{letter}:\\", inside))
    return folder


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


def born(pid: int) -> str:
    """When the program with this number was started, in the system's own words, or "" when there is
    none. Numbers are given out again; with this, one means the same program for good."""
    try:
        if sys.platform == "win32":
            return _born_on_windows(pid)
        asked = subprocess.run(
            ["ps", "-o", "stat=", "-o", "lstart=", "-p", str(pid)],
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    state, *started = asked.stdout.split() or ["Z"]
    return "" if state.startswith("Z") else " ".join(started)  # Z: over, and not yet cleared away


def _born_on_windows(pid: int) -> str:
    import ctypes
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    times, code = [wintypes.FILETIME() for _ in range(4)], wintypes.DWORD()
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    process = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return ""
    try:
        known = kernel32.GetProcessTimes(process, *map(ctypes.byref, times))
        known = known and kernel32.GetExitCodeProcess(process, ctypes.byref(code))
    finally:
        kernel32.CloseHandle(process)
    if not known or code.value != 259:  # STILL_ACTIVE. One that is over can be asked for a while.
        return ""
    return f"{times[0].dwHighDateTime}.{times[0].dwLowDateTime}"


# Programs that do little but wait for the one they started.
_ONLY_WAIT = frozenset("cmd.exe bash.exe sh.exe conhost.exe openconsole.exe py.exe".split())
_POWERSHELL = frozenset({"powershell.exe", "pwsh.exe"})


def _with_a_window() -> dict[int, bool]:
    """The programs that show a window on this Windows computer, and whether it is more than a
    question: a message box, or "which file?"."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    found: dict[int, bool] = {}
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]

    def look(window: int, _: int) -> bool:
        if user32.IsWindowVisible(window):
            pid, kind = wintypes.DWORD(), ctypes.create_unicode_buffer(64)
            user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            user32.GetClassNameW(window, kind, 64)
            found[pid.value] = found.get(pid.value, False) or kind.value != "#32770"
        return True

    called = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)  # type: ignore[attr-defined]
    user32.EnumWindows(called(look), 0)
    return found


class _Family:
    """Every program that came out of a command on Windows, also those without a parent.

    `taskkill /T` goes from parent to child. In Git Bash a program takes the place of the shell that
    started it, and that shell is gone: nothing leads from the command to its dev server. A job
    object holds them all, whoever started them, and lets them run on when it is closed.

    It has a second one inside it, for build tools that start a helper outside of every job: they
    are told "access denied" where a job doesn't allow that. One job alone that allows it is no
    good. Git Bash asks, and then starts everything outside, so Stop left a server running again.
    From the inner one they get out, and the outer one still has them.
    """

    def __init__(self, proc: subprocess.Popen) -> None:
        self._lock = threading.Lock()
        self._job: Any = None
        self._kernel32: Any = None
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        self._kernel32 = kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
        ]  # fmt: skip
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]  # fmt: skip
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]  # fmt: skip
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._job = kernel32.CreateJobObjectW(None, None)

        class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [
                ("times", ctypes.c_int64 * 2),
                ("flags", wintypes.DWORD),
                ("working_set", ctypes.c_size_t * 2),
                ("processes", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("classes", wintypes.DWORD * 2),
                ("io", ctypes.c_uint64 * 6),
                ("memory", ctypes.c_size_t * 4),
            ]

        inner = kernel32.CreateJobObjectW(None, None)
        limits = Limits(flags=0x800)  # JOB_OBJECT_LIMIT_BREAKAWAY_OK
        kernel32.SetInformationJobObject(inner, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        for job in (self._job, inner):
            if not kernel32.AssignProcessToJobObject(job, int(getattr(proc, "_handle"))):
                _log.info("no job for a command (Windows error %s)", ctypes.get_last_error())
                if job == self._job:
                    self.close()
                break
        kernel32.CloseHandle(inner)  # it is there for as long as something runs in it

    def running(self) -> list[int]:
        """The command-line programs among them that haven't ended. The others have a window, like
        the person's browser, which a server opened for its sign-in."""
        return [pid for pid in self._pids() if self._program(pid)[1]]

    def window(self) -> str:
        """The program with a window that the command goes on for, if there is nothing else it does.

        cmd.exe and Git Bash wait until the window is closed. "Open it in Notepad" held the chat for
        two minutes, and then the time-out ended Notepad, with whatever had been typed into it. So
        did a game written in Python that somebody was playing. An installer that works silently has
        no window, a server that opened the browser is a program of its own, and a script that asks
        something in a message box is there for the answer: these are waited for.
        """
        shown: dict[int, bool] | None = None
        by_kind: dict[bool, set[str]] = {True: set(), False: set()}
        others = set()
        for pid in self._pids():
            path, in_the_console = self._program(pid)
            shown = _with_a_window() if shown is None else shown
            name = PureWindowsPath(path).name.lower()
            if name and pid in shown and (shown[pid] or not in_the_console):
                by_kind[in_the_console].add(name)
            elif in_the_console and (name not in _ONLY_WAIT or pid in shown):
                others.add(name)
        if others & _POWERSHELL and not by_kind[True]:
            return ""  # It never waits for the other kind, so it is busy itself.
        found = by_kind[True] | by_kind[False]
        # In a virtual environment, python.exe only starts the python.exe that has the window.
        return min(found) if found and others - _POWERSHELL <= found else ""

    def _pids(self) -> list[int]:
        import ctypes
        from ctypes import wintypes

        class Ids(ctypes.Structure):
            _fields_ = [
                ("assigned", wintypes.DWORD),
                ("listed", wintypes.DWORD),
                ("ids", ctypes.c_size_t * 1024),
            ]

        found = Ids()
        with self._lock:
            if self._job is None:
                return []
            # Fails when there are more than fit, with those that do.
            self._kernel32.QueryInformationJobObject(
                self._job, 3, ctypes.byref(found), ctypes.sizeof(found), None
            )
            return list(found.ids[: found.listed])

    def _program(self, pid: int) -> tuple[str, bool]:
        """Its file, and whether that is a command-line program."""
        import ctypes
        from ctypes import wintypes

        process = self._kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not process:
            return "", False
        path, length = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
        try:
            self._kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(length))
        finally:
            self._kernel32.CloseHandle(process)
        try:
            with open(path.value, "rb") as program:
                program.seek(0x3C)  # where an .exe says which kind it is
                program.seek(int.from_bytes(program.read(4), "little") + 0x5C)
                return path.value, program.read(2) == b"\x03\x00"
        except (OSError, ValueError):
            return path.value, False

    def close(self) -> None:
        with self._lock:
            job, self._job = self._job, None
            if job:
                self._kernel32.CloseHandle(job)


def end_left_behind(pid: int, started: str) -> None:
    """End a command, and everything it started, that ran on when Cagentic was killed. *started* is
    what `born` said of it."""
    if started and born(pid) == started:
        _end_tree(pid, lambda: None)


def kill_tree(proc: subprocess.Popen) -> None:
    """End a command started with own_group(), and everything it started.

    On Windows that takes the command itself: what it left behind when it ended stays. It can be the
    person's browser, which a server opened for its sign-in.
    """
    _end_tree(proc.pid, proc.poll)
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(5)
    except (OSError, subprocess.SubprocessError):
        _log.warning("process %s did not end", proc.pid, exc_info=True)


def _end_tree(pid: int, look: Callable[[], Any]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                [program("taskkill") or "taskkill", "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            _log.warning("could not end the process tree of %s", pid, exc_info=True)
    else:
        try:
            # Politely first: a dev server that is killed outright leaves its lock behind.
            os.killpg(pid, signal.SIGTERM)
            until = time.monotonic() + 1.0
            while time.monotonic() < until:
                look()
                os.killpg(pid, 0)
                time.sleep(0.02)
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # all gone


class Ended(subprocess.CompletedProcess):
    # The program with a window that the command goes on for, and that nobody waits for any more.
    window = ""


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
        folder = by_its_letter(str(cwd)) if os.name == "nt" else str(cwd)
        if folder.startswith("\\\\") and (shell or str(args).startswith("cmd ")):
            raise OSError(
                f"cmd.exe can't work in {folder}, a folder on the network without a drive letter. "
                "Use the powershell tool, or ask the user to connect the folder as a drive"
            )
        self.proc = subprocess.Popen(
            args,
            shell=shell,
            cwd=folder,
            env=child_environment() if env is None else env,
            stdin=subprocess.DEVNULL if input is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **own_group(),
        )
        self._family = _Family(self.proc)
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
        for pid in self._family.running():
            _end_tree(pid, lambda: None)

    def wait(
        self,
        timeout: float,
        stop: "Callable[[], bool] | None" = None,
        *,
        leave_windows: bool = False,
    ) -> "Ended":
        """Until it ends. Raises TimeoutExpired or Stopped, with what it printed, once it
        and everything it started have been ended.

        With `leave_windows`, one that only waits for a window to be closed (on Windows) counts as
        done, and goes on.
        """
        patience = Patience(timeout)
        ended = window = ""
        look = math.inf
        if leave_windows and sys.platform == "win32":
            look = time.monotonic() + LOOK_FOR_A_WINDOW
        try:
            while self.proc.poll() is None and not (ended or window):
                left = patience.left()
                if stop is not None and stop():
                    ended = "stopped"
                elif left <= 0:
                    ended = "timed out"
                elif look <= time.monotonic():
                    window = self._family.window()
                    look = time.monotonic() + LOOK_FOR_A_WINDOW
                else:
                    try:
                        self.proc.wait(min(left, 0.1))
                    except subprocess.TimeoutExpired:
                        pass
            if ended:
                self.kill()
        except BaseException:  # Ctrl-C at the terminal
            self.kill()
            raise
        finally:
            self._family.close()
        settled = time.monotonic() + _GRACE
        for reader in self._readers:
            # Still open means something it started is keeping it open; let that be.
            reader.join(max(0.0, settled - time.monotonic()))
        out, err = self.output()
        if ended == "stopped":
            raise Stopped(out, err)
        if ended:
            raise subprocess.TimeoutExpired(self.args, timeout, output=out, stderr=err)
        done = Ended(self.args, 0 if window else self.proc.returncode, out, err)
        done.window = window
        return done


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
