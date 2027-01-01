"""Cagentic as a desktop app — and the gateway everything else connects to.

The window is the operating system's webview (WebView2 on Windows, WKWebView on macOS, GTK or Qt
on Linux) through pywebview, pointed at the gateway this process starts for itself
(`gateway.py`). That is the whole trade: no second UI codebase to keep in step — Electron and
Tauri were both ruled out for exactly that. There is no standalone gateway any more (no
`--serve`, no login service, no container): this process is it. While the app runs, window open
or in the tray, the same gateway serves the Chrome extension's side panel and, with LAN mode on,
phones paired through `/token`. The desktop app and the terminal are the two ways to run
Cagentic. pywebview is an optional extra (`pip install cagentic[desktop]`), so the core install
keeps its four dependencies; the Windows and Mac builds bundle it.

What the shell adds on top of the gateway:

- a branded first screen the instant the window opens, while the runtime boots behind it;
- the start itself: Ollama is started if it is installed but not running, behind the page. The app
  always opens, with the chosen model, an installed one or none (the first one is chosen and
  downloaded in the app). Only a missing Ollama has something to say before that, and it can be
  skipped;
- one instance: launching it again brings the existing window forward instead of starting a
  second gateway;
- native chrome that follows the app's theme (the Windows title bar goes dark with it), the
  window's size and place remembered between launches, and a log file in place of the console a
  windowed build doesn't have.

Closing the window hides it to the tray (the menu bar on a Mac; `desktop_background.py`), so the
gateway, routines and the extension keep running; quitting stops the gateway with it.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import functools
import io
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode, urlparse

from . import (
    __version__,
    config,
    desktop_background,
    desktop_windows,
    ollama_env,
    processes,
    updater,
)
from .browser import extension_origin

_log = logging.getLogger("cagentic.desktop")

APP_ID = "Cagentic.Desktop"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
WEBVIEW2_DOWNLOAD_URL = (
    "https://developer.microsoft.com/microsoft-edge/webview2#download-the-webview2-runtime"
)

PROMPT_LOOK = 1.0  # seconds between looks for a question or a reply that nobody has seen
AWAKE_LOOK = 10.0  # and between those whether the computer may fall asleep
LOG_BYTES = 2 * 1024 * 1024

# The page's two backgrounds, so neither the native window nor the title bar flashes a colour the
# app never uses while the first paint is on its way. Same values as app.css --bg.
BACKGROUND = {"dark": "#000000", "light": "#ffffff"}


# What the start screen says about an error nobody foresaw. Its own words go to the log: "Port out
# of range 0-65535" helps nobody who only opened an app.
UNEXPECTED = "Something went wrong that Cagentic didn't expect. The log has the details."
OPEN_AGAIN = "Quit Cagentic with a right click on its icon next to the clock, then open it again."


# --------------------------------------------------------------------------- the first model --


def pick_installed_model(
    models: list[dict], problem: Callable[[dict], str] = lambda model: ""
) -> str | None:
    """A sensible default from Ollama's own list, or None if nothing on this computer can chat.

    Never one of Ollama's cloud models: that would send messages away because of a choice nobody
    made. *problem* says why this Ollama can't run a model. It may have to ask Ollama, so it is
    asked in the order of preference and only until one is fine.
    """
    from . import hardware, model_hub
    from .ollama_client import can_chat

    here = [m for m in models if can_chat(m) and not m.get("remote_host")]
    # The library's own order: what drives the agent loop best comes first.
    families = [entry["name"] for entry in model_hub.OLLAMA_LIBRARY]
    computer = hardware.detect() if len(here) > 1 else hardware.Hardware()

    def rank(model: dict) -> tuple[bool, bool, int]:
        name = str(model["name"]).lower().rsplit("/", 1)[-1]
        known = [f for f in families if name.startswith(f)]
        able = model.get("capabilities") or []
        kind = str((model.get("details") or {}).get("family") or "")
        size = int(model.get("size") or 0)
        return (
            hardware.fit(computer, size, name=str(model["name"]), architecture=kind) == "no",
            bool(able) and "tools" not in able,
            families.index(max(known, key=len)) if known else len(families),
        )

    return next((str(m["name"]) for m in sorted(here, key=rank) if not problem(m)), None)


def first_model(client: Any) -> str:
    """What the app uses while nobody has chosen a model: the best installed one, or ""."""
    models = client.list_models_detailed()
    return pick_installed_model(models, lambda model: _cant_run(client, model)) or ""


def _cant_run(client: Any, model: dict) -> str:
    """Why this Ollama can't run one of its own models, or ""."""
    from . import ollama_support

    return ollama_support.listed_problem(client, model)


# ------------------------------------------------------------------------------ ollama ------


# Seconds between two looks for an Ollama that wasn't there.
OLLAMA_POLL = 3.0
# How long the start waits to hear whether Ollama is there, and which models it has.
OLLAMA_GLANCE = 1.5
# The same while it is being started.
OLLAMA_LOOK = 0.25
# How long Ollama may take to come up. A Windows computer that was just switched on needs 20 s and
# more for it. Nobody waits in front of this: the app is open meanwhile.
OLLAMA_PATIENCE = 90.0
# A Linux service comes up by itself, with the computer or a moment after it crashed.
OLLAMA_SERVICE_PATIENCE = 5.0


def _is_local_host(host: str) -> bool:
    from .loopback import is_this_computer

    return is_this_computer(urlparse(host if "://" in host else f"http://{host}").hostname or "")


def _can_start(host: str) -> bool:
    """Whether an Ollama started by Cagentic would answer at *host*.

    Not one behind https or a path, even on this computer: Ollama serves neither itself, so that
    is a proxy's address, and one started here would answer somewhere else.
    """
    at = urlparse(host)
    ours = _is_local_host(host) and at.scheme == "http" and at.path in ("", "/")
    return ours and not _is_a_service(host) and ollama_launch_command() is not None


_SERVICE_FOLDERS = ("/etc/systemd/system", "/usr/lib/systemd/system", "/lib/systemd/system")


def _is_a_service(host: str) -> bool:
    """Whether the Ollama at *host* is the service its installer sets up on Linux.

    That one runs as a user of its own and keeps the models in that user's folder. Started from
    here instead, Ollama answered with an empty list, as if every model had been deleted.
    """
    usual = _is_local_host(host) and urlparse(host).port == 11434
    return usual and any(Path(folder, "ollama.service").exists() for folder in _SERVICE_FOLDERS)


# What Ollama's Mac app makes at its first start, with the password of whoever sits there. It starts
# no server before that is answered.
_MAC_LINK = "/usr/local/bin/ollama"
_MAC_APP = Path("/Applications/Ollama.app")
# Where Homebrew puts it. An app that was opened from the Dock has neither on its PATH.
_MAC_FOLDERS = "/opt/homebrew/bin:/usr/local/bin"


def ollama_launch_command() -> list[str] | None:
    """How to start an installed-but-idle Ollama, or None if it isn't installed.

    The desktop app is preferred over a bare `ollama serve` where there is one: it is what the
    person installed, it puts Ollama in the tray where they expect it, and it keeps running
    after Cagentic closes the way it would have if they had started it themselves. It is told to
    stay hidden and to skip its own updates, as Ollama's own command line does when it starts it:
    otherwise it opens a chat window of its own, on top of ours or out of nowhere at sign-in.
    """
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        app = Path(local) / "Programs" / "Ollama" / "ollama app.exe"
        if local and app.is_file():
            return [str(app), "hidden", "--fast-startup"]
    elif sys.platform == "darwin":
        if _MAC_APP.is_dir():
            # By its path: "Unable to find application named 'Ollama'" was the answer to its name
            # on a Mac that had only just got it.
            return ["open", "-g", "-j", "-a", str(_MAC_APP), "--args", "--fast-startup"]
    binary = shutil.which("ollama")
    if binary and not os.path.isabs(binary):
        binary = None  # one that lies in the project, where Windows looks first
    if binary is None and sys.platform == "darwin":
        binary = shutil.which("ollama", path=_MAC_FOLDERS)
    return [binary, "serve"] if binary else None


def ollama_is_missing(host: str) -> bool:
    """Whether this computer has no Ollama for *host*, as far as Cagentic can tell.

    One from Docker or the zip is not where an installer puts it, so what it listed in this run
    counts too: the moment it stopped, it "wasn't installed" for people it had just answered.
    """
    from .ollama_client import has_answered

    here = _is_local_host(host) and not _is_a_service(host)
    return here and ollama_launch_command() is None and not has_answered(host)


def start_ollama(command: list[str], host: str = "") -> Any:
    """Start Ollama detached from this process, so closing Cagentic leaves it running.

    Returns its process, or None when there was nothing to start. *host* is where Cagentic looks
    for it: on another port than its usual one it has to be told, or the wait would be in vain.
    """
    env = dict(os.environ)
    at = urlparse(host)
    if at.port not in (None, 11434) and not env.get("OLLAMA_HOST"):
        env["OLLAMA_HOST"] = at.netloc
    ollama_env.hand_on(env)  # ours can be from before somebody changed it
    if sys.platform == "win32":
        # Its app looks for `ollama.exe` on the PATH and says nothing when it isn't there. A
        # Cagentic that was open when Ollama was installed hands on the PATH from before, so the
        # app came up in the tray without a server. Ollama's installer starts it like this, too.
        folder = str(Path(command[0]).parent)
        env["PATH"] = os.pathsep.join(filter(None, (folder, env.get("PATH"))))
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if command[0] == "open":  # a Mac's, which ends at once and says why when it couldn't
        kwargs["stderr"] = subprocess.PIPE
    if sys.platform == "win32":
        flags = 0
        for name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW"):
            flags |= getattr(subprocess, name, 0)
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(command, **kwargs)  # noqa: S603 - a fixed, located binary
    except OSError:
        _log.warning("could not start Ollama with %s", command, exc_info=True)
        return None


class _Start:
    """One start of an Ollama, for everybody who waits for it."""

    def __init__(self) -> None:
        self.over = threading.Event()
        self.problem = ""


_starts: dict[str, _Start] = {}  # the newest of each address
_starts_lock = threading.Lock()


def ollama_is_starting(host: str) -> bool:
    """Whether Cagentic is starting the Ollama at *host* at this moment."""
    with _starts_lock:
        start = _starts.get(host)
    return start is not None and not start.over.is_set()


def wake_ollama(client: Any, patience: float | None = None) -> str:
    """Start an installed Ollama that isn't running, and wait until it answers.

    Returns "" once it does, otherwise why it doesn't, as a sentence for a person. The start of
    the app, a message, a download and a button on the page can all find it missing in the same
    second. Each used to start one of its own; now the first does and the others wait with it.
    """
    with _starts_lock:
        start = _starts.get(client.host)
        if start is None or start.over.is_set():
            start = _starts[client.host] = _Start()
            threading.Thread(
                target=_wake, args=(client, start), name="cagentic-ollama-start", daemon=True
            ).start()
    # A little longer than the start itself, which says better what is wrong.
    if not start.over.wait(OLLAMA_PATIENCE + 10 if patience is None else patience):
        return "Ollama is taking long to start."
    return start.problem


def _wake(client: Any, start: _Start) -> None:
    try:
        start.problem = _bring_up(client)
    except Exception:
        _log.exception("starting Ollama failed")
        start.problem = "Ollama couldn't be started. Open it yourself, then try again."
    finally:
        start.over.set()


def _bring_up(client: Any) -> str:
    from .model_memory import _not_running

    state = ollama_state(client)
    if state == "running":
        return ""
    if state == "stopped" and ollama_is_missing(client.host):
        return "Ollama isn't installed on this computer."
    command, service = ollama_launch_command(), _is_a_service(client.host)
    process, patience = None, OLLAMA_PATIENCE
    if state == "stopped" and service:
        patience = OLLAMA_SERVICE_PATIENCE
    elif state == "stopped":
        if command is None or not _can_start(client.host):
            return _not_running(client.host)
        process = start_ollama(command, client.host)
        if process is None:
            return "Ollama couldn't be started. Open it yourself, then try again."
        _log.info("starting Ollama")
    deadline = time.monotonic() + patience
    while time.monotonic() < deadline:
        time.sleep(OLLAMA_LOOK)
        # Asked before the look: one that lost its port to another Ollama has ended, too.
        ended = getattr(process, "poll", lambda: None)()
        state = ollama_state(client)
        if state == "running":
            return ""
        if ended and state == "stopped":
            said = getattr(process, "stderr", None)
            _log.warning("starting Ollama ended with %s: %s", ended, said.read() if said else "")
            return "Ollama was started but stopped again. Open it yourself to see what it says."
    if service and state == "stopped":
        return _not_running(client.host)
    if process and sys.platform == "darwin" and not os.path.lexists(_MAC_LINK):
        return (
            "Ollama was started, but it doesn't answer. It may be waiting for your Mac's password, "
            "which it asks for once. Enter it there, then try again."
        )
    did = "was started, but it" if process else "is running, but it"
    return f"Ollama {did} doesn't answer. Restart it, then try again."


def ollama_state(client: Any, timeout: float | tuple[float, float] = 2.0) -> str:
    """ "running", "slow" when it is there but doesn't answer in time, or "stopped".

    *timeout* as `requests` takes it: one for both, or one to connect and one for the answer.
    """
    import requests

    from .ollama_client import OllamaError, OllamaUnreachableError

    try:
        client.loaded_models(strict=True, timeout=timeout)
        return "running"
    except OllamaUnreachableError:
        return "stopped"
    except OllamaError as exc:
        # Windows takes over two seconds to say that nobody listens at a port of this computer. A
        # program that does listen is connected to at once, however busy it is.
        return "stopped" if isinstance(exc.__cause__, requests.ConnectTimeout) else "slow"


# ------------------------------------------------------------------- preferences & theme ----


def _desktop_dir() -> Path:
    path = config.config_dir() / "desktop"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_prefs() -> dict:
    try:
        data = json.loads((_desktop_dir() / "window.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


_saving_prefs = threading.Lock()  # the page, the updates and the window each have their threads


def save_prefs(prefs: dict) -> None:
    try:
        with _saving_prefs:
            path = _desktop_dir() / "window.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(prefs.copy(), indent=2), encoding="utf-8")
            config._patiently(lambda: os.replace(tmp, path))
    except OSError:
        _log.debug("could not save window preferences", exc_info=True)


# The smallest window the page is laid out for.
MIN_SIZE = (760, 520)


# How far a window's frame may reach over the edge of the screen. A window that Windows itself put
# beside another one does so by the invisible part of its frame, and it would open a bit further
# in every time.
FRAME = 10


def window_box(prefs: dict) -> dict[str, int | None]:
    """Where the window opens: where it was last, as far as the file still makes sense.

    On Windows it is asked which screens there are. Without that, the window was out of reach once
    the monitor it had been on was unplugged, a place on a monitor to the left of the main one was
    forgotten at every start, and on a laptop at 150 % the first window was taller than the
    screen, with the message box below its edge. Elsewhere the system sees to it. And nothing that
    got into the file may keep the app from opening.
    """

    def number(name: str, above: int, below: int) -> int | None:
        value: Any = prefs.get(name)
        return int(value) if type(value) in (int, float) and above < value < below else None

    # A monitor to the left of the main one, or above it, has negative places.
    lowest = -20_000 if sys.platform == "win32" else -50
    x, y = number("x", lowest, 20_000), number("y", lowest, 20_000)
    if x is None or y is None:
        x = y = None
    width = max(number("width", 0, 20_000) or 1280, MIN_SIZE[0])
    height = max(number("height", 0, 20_000) or 840, MIN_SIZE[1])
    if area := desktop_windows.work_area(x, y, width):
        return _in_full_view(area, width, height, x, y)
    return {"width": width, "height": height, "x": x, "y": y}


def _in_full_view(
    area: tuple[int, int, int, int], width: int, height: int, x: int | None, y: int | None
) -> dict[str, int | None]:
    """A window as it fits *area*, the screen it was on or, when that is gone, the main one."""
    left, top, right, bottom = area
    width = max(min(width, right - left), MIN_SIZE[0])
    height = max(min(height, bottom - top), MIN_SIZE[1])
    if x is None or y is None or not (left - width < x < right and top - FRAME <= y < bottom):
        return {"width": width, "height": height, "x": None, "y": None}  # in the middle
    return {
        "width": width,
        "height": height,
        "x": max(min(x, right + FRAME - width), left - FRAME),
        "y": max(min(y, bottom + FRAME - height), top),
    }


def os_prefers_dark() -> bool:
    """The operating system's light/dark setting. Dark when it can't be read: it is the brand's."""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(  # type: ignore[attr-defined]
                winreg.HKEY_CURRENT_USER,  # type: ignore[attr-defined]
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            )
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")  # type: ignore[attr-defined]
            return int(value) == 0
        if sys.platform == "darwin":
            out = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            return "dark" in out.stdout.lower()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return True


def resolve_theme(prefs: dict) -> str:
    """The theme the window opens in: the one last seen in the app, else the OS's."""
    seen = prefs.get("theme")
    if seen in ("dark", "light"):
        return seen
    return "dark" if os_prefers_dark() else "light"


def apply_windows_chrome(hwnd: int, dark: bool) -> None:
    """Match the Windows title bar to the page: dark mode, and on Windows 11 the exact colour.

    Both attributes are best-effort — Windows 10 knows only the first, older builds neither —
    and a failure leaves the stock title bar, which is still correct, just not seamless.
    """
    if sys.platform != "win32" or not hwnd:
        return
    try:
        import ctypes

        dwm = ctypes.windll.dwmapi
        use_dark = ctypes.c_int(1 if dark else 0)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
        hex_colour = BACKGROUND["dark" if dark else "light"].lstrip("#")
        r, g, b = (int(hex_colour[i : i + 2], 16) for i in (0, 2, 4))
        caption = ctypes.c_int(r | (g << 8) | (b << 16))  # COLORREF is 0x00BBGGRR
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        text = ctypes.c_int(0x00F6F2EE if dark else 0x00181108)
        dwm.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))
    except (AttributeError, OSError, ValueError):
        _log.debug("could not theme the title bar", exc_info=True)


# ---------------------------------------------------------------------- single instance -----


# Seconds between two looks at a download while "Quit anyway?" is open, for its numbers.
ASK_AGAIN = 2.0


def windows_is_ending() -> bool:
    """Whether Windows is shutting down, restarting or signing the person out right now."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        return bool(ctypes.windll.user32.GetSystemMetrics(0x2000))  # SM_SHUTTINGDOWN
    except Exception:
        return False


RUNNING_MUTEX = "CagenticDesktopRunning"
# Has the Cagentic that is running quit, without a question: uninstalling was the answer to it.
QUIT_FLAG = "--quit"
# Seconds a quit waits for the runtime's clean-up before the process ends regardless. The clean-up
# has a limit of its own (`cli.SHUTDOWN_PATIENCE`), so this is for one that never came to it.
SHUTDOWN_GRACE = 12.0
_running_mutex: object = None


def _hold_running_mutex() -> None:
    """Hold a named mutex for as long as this process lives, so the installer can see us.

    An in-app update launches the installer just before quitting; installer.iss waits for this
    mutex to disappear before replacing files. Windows releases it when the process exits,
    however it exits. The name must match installer.iss.
    """
    global _running_mutex
    if sys.platform == "win32":
        try:
            import ctypes

            _running_mutex = ctypes.windll.kernel32.CreateMutexW(None, False, RUNNING_MUTEX)  # type: ignore[attr-defined]
        except Exception:
            _log.debug("couldn't create the running mutex", exc_info=True)


class SingleInstance:
    """One Cagentic per person. A second launch asks the first to come forward, then ends.

    The running one listens on an ephemeral loopback port and writes that port, with a random key,
    to a file only this user can read. A fixed port would collide with whatever else picked the
    same number; the key means nothing else on the machine can poke the window.

    It also holds a lock, which the system takes back when the process ends, however it ends. Of
    two launches in the same moment only one gets it, where both used to find nobody and stay.
    And a launch that comes while the last Cagentic is still quitting waits for it: that one stops
    its downloads, frees its models, ends its Magnitude and writes the chat down, and a new one
    beside it had its model taken away and its usual port in use.
    """

    def __init__(
        self,
        on_show: Callable[[], None] = lambda: None,
        ending: Callable[[], str] = lambda: "",
        on_quit: Callable[[], None] = lambda: None,
    ) -> None:
        self._on_show = on_show
        self._on_quit = on_quit
        self._ending = ending  # why this one doesn't come forward any more, or ""
        self._path = _desktop_dir() / "instance.json"
        self._server: socket.socket | None = None
        self._key = secrets.token_hex(16)
        self._lock_file: Any = None
        self.older = ""  # the version of the running one, if this launch is a newer one

    def stays(self, quietly: bool = False) -> bool:
        """Whether this launch is the one that goes on; else the running one has been told.

        *quietly* is for a launch at sign-in, which nobody asked to see a window of.
        """
        deadline = time.monotonic() + 5
        if not quietly:
            desktop_windows.hand_over_focus()
        while True:
            answer = self._ask("ping" if quietly else "show")
            if answer == "ok":
                self.older = self._version_running()
            if answer in ("ok", "updating"):  # an update opens the new version by itself
                return False
            if answer == "quitting" or self._lock() or time.monotonic() > deadline:
                self._claim()
                return True
            # Somebody has the lock and doesn't answer: it was launched in the same moment.
            time.sleep(0.05)

    def _version_running(self) -> str:
        """What the running one is, if it is older than this one. Before 0.7.2 it didn't say."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        version = str(data.get("version") or "")
        older = updater.is_newer(__version__, version or "0.7.1")
        return (version or "0.7.1 or earlier") if older else ""

    def alone(self) -> bool:
        """Whether no other Cagentic is left, not even one that is quitting."""
        return self._lock()

    def end_the_other(self, patience: float) -> bool:
        """Have the running Cagentic quit, and wait until it has. The uninstaller asks for this.

        On Windows that is when its mutex is gone: its files are in use until the very end.
        """
        deadline = time.monotonic() + patience
        self._ask("quit")
        while not self.alone() or updater._mutex_exists(RUNNING_MUTEX):
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
        self.release()
        return True

    def _ask(self, verb: str) -> str:
        """What a running Cagentic says: "ok", "quitting", "updating"; "" when there is none."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            port, key = int(data["port"]), str(data["key"])
        except (OSError, ValueError, KeyError, TypeError):
            return ""
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0) as conn:
                conn.sendall(f"{key} {verb}\n".encode())
                conn.settimeout(2.0)
                return conn.recv(16).decode("ascii", "replace").strip()
        except (OSError, OverflowError):
            return ""  # stale file from a crash: this launch takes over

    def _lock(self) -> bool:
        """Get the lock, or see that it is ours already. True as well where nothing can be locked."""
        if self._lock_file is not None:
            return True
        try:
            file = open(self._path.with_suffix(".lock"), "a+b")  # noqa: SIM115 - held until the end
        except OSError:
            return True
        try:
            if sys.platform == "win32":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
                file.close()
                return False
            _log.debug("no lock for the running instance", exc_info=True)
        self._lock_file = file
        return True

    def _claim(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(4)
        self._server = server
        port = server.getsockname()[1]
        try:
            mine = {"port": port, "key": self._key, "version": __version__}
            self._path.write_text(json.dumps(mine), encoding="utf-8")
            if os.name != "nt":
                os.chmod(self._path, 0o600)
        except OSError:
            _log.warning("could not record the running instance", exc_info=True)
        threading.Thread(target=self._serve, name="cagentic-instance", daemon=True).start()

    def _serve(self) -> None:
        server = self._server
        while server is not None:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(2.0)
                    line = conn.recv(128).decode("utf-8", "replace").strip()
                    key, _, verb = line.partition(" ")
                    if key != self._key or verb not in ("ping", "show", "quit"):
                        continue
                    ending = self._ending()
                    conn.sendall(f"{ending or 'ok'}\n".encode())
                    if verb != "ping" and not ending:
                        # On a thread of its own: a window that is only just coming up holds it for
                        # seconds, and the next launch would take that silence for nobody.
                        then = self._on_show if verb == "show" else self._on_quit
                        threading.Thread(target=then, daemon=True).start()
                except OSError:
                    pass

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if data.get("key") == self._key:
                self._path.unlink()
        except (OSError, ValueError, AttributeError):
            pass
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None


# ------------------------------------------------------------------------------ logging -----


class LogFile(io.TextIOBase):
    """desktop.log, for the logging module and for every `print` in the app.

    Nothing that goes wrong with it reaches whoever writes. With a full disk the first `print` of
    the start ended the start: "Cagentic couldn't start. The log has the details", over a log that
    said nothing, and no way into the app to delete a model. It also starts over by itself when it
    has grown long, and keeps the one before: in the tray the app runs for weeks.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        # One that lets the same thread in again: Python cleans up in the middle of anything, and
        # what that has to say lands here too. It would have waited for itself, for ever.
        self._lock = threading.RLock()
        self._file: io.FileIO | None = None
        self._open()

    def _open(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = io.FileIO(self._path, "a")
        except OSError:
            self._file = None

    def write(self, text: str) -> int:
        with self._lock:
            try:
                if self._file is not None:
                    self._file.write(text.replace("\n", os.linesep).encode("utf-8", "replace"))
                    if self._file.tell() > LOG_BYTES:
                        full, self._file = self._file, None
                        try:
                            full.close()  # or Windows doesn't let it be renamed
                            os.replace(self._path, self._path.with_suffix(".log.1"))
                        finally:
                            self._open()
            except OSError:
                pass
        return len(text)


def setup_logging() -> Path:
    """Send everything to a log file; a windowed build has no console to print to.

    stdout and stderr are pointed at it too when they are missing (pythonw, a frozen windowed
    exe) — the runtime's terminal messages would otherwise raise on the first write.
    """
    path = config.config_dir() / "logs" / "desktop.log"
    stream: Any = LogFile(path)
    if sys.stdout is None or not getattr(sys.stdout, "isatty", lambda: False)():
        sys.stdout = stream
    if sys.stderr is None or not getattr(sys.stderr, "isatty", lambda: False)():
        sys.stderr = stream
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    _log.info("Cagentic desktop %s starting (python %s)", __version__, sys.version.split()[0])
    return path


def _cant_write() -> str:
    """Why Cagentic can't write to its own folder, or "". A full disk is no reason not to open:
    this is where models can be deleted."""
    try:
        with tempfile.TemporaryFile(dir=_desktop_dir()):
            return ""
    except OSError as exc:
        return "" if exc.errno == errno.ENOSPC else str(exc)


def _asset_path(name: str) -> Path:
    """A file under desktop_assets, on disk — the splash is loaded by file URL."""
    from importlib.resources import files

    return Path(str(files("cagentic") / "desktop_assets" / name))


def splash_page_url(theme: str, version: str = __version__) -> str:
    """The splash's file URL, with its theme and version in the fragment, never a query.

    pywebview hands the URL to WebView2 through .NET's System.Uri, and pythonnet's CLR runs
    with .NET 4.0 compatibility quirks, under which a file: URI can't have a query: the "?"
    is escaped into the file name. WebView2 then looked for "splash.html%3Ftheme=..." and
    showed Chromium's "may have been moved, edited, or deleted" page at every Windows launch
    until the gateway replaced it a second or two later (Dec 2026). The fragment survives:
    MayHaveFragment holds for file: URIs in every quirks mode.
    """
    return _asset_path("splash.html").as_uri() + "#" + urlencode({"theme": theme, "v": version})


def window_icon_name() -> str:
    """The icon file the window should be given on this platform."""
    return "cagentic.ico" if sys.platform == "win32" else "cagentic.png"


def open_folder(path: Path) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        _log.warning("could not open %s", path, exc_info=True)


# ---------------------------------------------------------------------------- the app -------


class DesktopApi:
    """What the window's pages may ask of the shell (exposed as `window.pywebview.api`).

    Deliberately small, and every attribute private: pywebview publishes each public attribute
    of this object to JavaScript, recursively, so a public reference to the app would hand the
    page all of it.
    """

    def __init__(self, app: DesktopApp) -> None:
        self._app = app

    def retry(self) -> None:
        self._app.retry()

    def get_ollama(self) -> None:
        webbrowser.open(OLLAMA_DOWNLOAD_URL)

    def skip_setup(self) -> None:
        self._app.skip_setup()

    def open_logs(self) -> None:
        open_folder(self._app.log_path.parent)

    def check_for_updates(self) -> None:
        threading.Thread(target=self._app.updates.check_now, daemon=True).start()

    def install_update(self) -> None:
        self._app.updates.install()

    def restart_now(self) -> None:
        # On a thread of its own, as the page waits for this call to return.
        threading.Thread(target=self._app.restart_now, daemon=True).start()

    def dismiss_update(self) -> None:
        self._app.updates.dismiss()

    def cancel_update(self) -> None:
        self._app.updates.cancel()

    def answer_quit(self, yes: bool) -> None:
        self._app.answer_quit(yes is True)

    def dismiss_notice(self) -> None:
        self._app.dismiss_notice()

    def open_release_notes(self) -> None:
        page = self._app.updates.state.get("release_page")
        if isinstance(page, str) and page.startswith(f"https://github.com/{updater.REPO}/"):
            webbrowser.open(page)

    def autostart(self) -> dict:
        """Settings > General: whether "Start when I sign in" can be offered, and its state."""
        from . import desktop_background

        return {
            "supported": desktop_background.autostart_supported(),
            "enabled": desktop_background.autostart_enabled(),
        }

    def set_autostart(self, enabled: bool) -> dict:
        from . import desktop_background

        if desktop_background.autostart_supported():
            desktop_background.set_autostart(bool(enabled))
            if self._app.tray is not None:
                self._app.tray.refresh()  # it has the same switch
        return self.autostart()

    def open_data_folder(self) -> None:
        """Settings > Data: the folder holding the config, chats and notes."""
        from . import config

        open_folder(config.config_dir())

    def open_workspace(self) -> None:
        """Settings > General: the folder Cagentic works in."""
        open_folder(self._app.gateway.workspace_folder())

    def choose_workspace(self) -> dict:
        """Settings > General > Change…: pick another one. Answers when the window is closed."""
        return self._app.choose_workspace()

    def zoom(self, step: int) -> int | None:
        """Ctrl with + (1), - (-1) or 0: the size in percent, where the window can do it."""
        return self._app.zoom(step) if step in (-1, 0, 1) else None

    def drag_window(self) -> None:
        """A Mac's window is moved by the page's top row (mac_bar.js)."""
        if sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.drag_window()

    def title_bar_double_click(self) -> None:
        if sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.title_bar_double_click()

    def theme_changed(self, theme: str) -> None:
        """The app reports its resolved theme so the title bar (and next launch) can follow."""
        if theme in ("dark", "light"):
            self._app.set_theme(theme)


class DesktopApp:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.prefs = load_prefs()
        self.theme = resolve_theme(self.prefs)
        self.window: Any = None
        self.gateway: Any = None
        self._stop = threading.Event()
        self._retry = threading.Event()
        # Between a watcher finding Ollama and a new try that ends that watcher.
        self._try_lock = threading.Lock()
        self._watch_over = threading.Event()
        self._loaded = threading.Event()
        self._screen = ""  # what the start screen shows, or will once it is loaded
        self._skipped = False  # open without Ollama: the person said so
        self._for_a_key = False  # "Use ChatGPT or Claude instead" is what that button said
        self._runtime: threading.Thread | None = None
        self._runtime_code: int | None = None
        self._geometry: dict[str, int] = {}
        self.tray: desktop_background.Tray | None = None
        self.instance: SingleInstance | None = None
        self._quitting = False
        self._updating = False  # quitting so that an update can replace the app
        self._asking = threading.Lock()  # held while "Quit anyway?" is open
        self._answered = threading.Event()
        self._agreed = False
        self._window_hidden = False
        self.no_webview2 = False
        self._page_has_bar = False  # a Mac's window buttons sit in the page's top row
        self._telling_room = threading.Lock()  # held while the page hears how much they take
        self._blank = ""  # why the window shows nothing, once it does
        self._saying = threading.Lock()  # held while that is on the screen
        self.updates = updater.UpdateManager(
            on_change=self._push_update_state,
            on_restart=self._restart_for_update,
            at_work=self._restart_cuts_off,
            later=self.prefs.get("update_later"),
            on_later=lambda later: self._keep(update_later=later),
        )

    def _keep(self, **prefs: Any) -> None:
        self.prefs.update(prefs)
        save_prefs(self.prefs)

    # -- the page ----------------------------------------------------------

    def _wait(self, event: threading.Event, seconds: float) -> None:
        """Wait for *event*, but not past the app's quit."""
        deadline = time.monotonic() + seconds
        while not self._stop.is_set() and time.monotonic() < deadline:
            if event.wait(0.05):
                return

    def _run_js(self, script: str, *, wait: float = 5.0, failed: str = "") -> Any:
        """Run a script in the page, and give back what it comes to, or None without an answer.
        *failed* is what the log says when that didn't work.

        On a thread of its own, because pywebview waits for the page's answer without a limit, and
        a page being replaced or a window being closed never gives one. The start of the app runs
        on a thread the process waits for, so quitting during it left an invisible process behind.
        """
        done = threading.Event()
        answer: list[Any] = [None]

        def run() -> None:
            try:
                answer[0] = self.window.evaluate_js(script)
            except Exception:
                level = logging.WARNING if failed else logging.DEBUG
                _log.log(level, failed or "the page didn't take a script", exc_info=True)
            finally:
                done.set()

        threading.Thread(target=run, name="cagentic-page", daemon=True).start()
        self._wait(done, wait)
        return answer[0]

    def splash(self, view: str, **fields: Any) -> None:
        """What the start screen shows from now on.

        The start doesn't wait for the window, which on Windows takes a second or two to come up
        cold: it draws the newest of these when it is there (`on_loaded`).
        """
        if self.window is None or self.gateway is not None:
            return
        self._screen = json.dumps({"view": view, **fields})
        if self._loaded.is_set():
            self._draw()

    def _draw(self, wait: float = 5.0) -> None:
        if self._screen:
            script = f"window.cagenticSplash && cagenticSplash.show({self._screen})"
            self._run_js(script, wait=wait)

    def status(self, text: str) -> None:
        self.splash("starting", status=text)

    # -- events from the page ----------------------------------------------

    def retry(self) -> None:
        self._retry.set()

    def skip_setup(self) -> None:
        """Open the app as it is. Ollama can be installed or started later, from in there."""
        self._skipped = True
        # The other screen, which has a title of its own, says "Open Cagentic anyway".
        self._for_a_key = "title" not in json.loads(self._screen or "{}")
        self._retry.set()

    def set_theme(self, theme: str) -> None:
        if theme == self.theme and self.prefs.get("theme") == theme:
            return
        self.theme = theme
        self._keep(theme=theme)
        self._apply_chrome()

    def choose_workspace(self) -> dict:
        """Ask for a folder in the system's own window and have Cagentic work in it.

        Gives back nothing when that window was closed without a choice.
        """
        import webview

        # pywebview 6 has a name of its own for this. The one before it is on its way out.
        kinds = getattr(webview, "FileDialog", None)
        picked = self.window.create_file_dialog(
            webview.FOLDER_DIALOG if kinds is None else kinds.FOLDER,
            directory=str(self.gateway.workspace_folder()),
        )
        folder = picked if isinstance(picked, str) else next(iter(picked or ()), "")
        return self.gateway.choose_workspace(str(folder)) if folder else {}

    # -- window chrome -----------------------------------------------------

    def _hwnd(self) -> int:
        native = getattr(self.window, "native", None)
        handle = getattr(native, "Handle", None)
        try:
            return int(handle.ToInt64()) if handle is not None else 0
        except Exception:
            return 0

    def _apply_chrome(self) -> None:
        if self.window is not None:
            apply_windows_chrome(self._hwnd(), self.theme == "dark")

    def on_shown(self) -> None:
        self._apply_chrome()
        if sys.platform == "win32":
            self._let_windows_end()
            # pywebview gives the title bar Windows' own theme again whenever something is changed
            # in Windows' settings, a new wallpaper for one.
            if (native := getattr(self.window, "native", None)) is not None:
                native.update_title_bar_theme = self._apply_chrome

    def _set_up_page(self) -> None:
        """Before the app's page is opened."""
        native = getattr(self.window, "native", None)
        if sys.platform == "win32" and native is not None:
            desktop_windows.set_up_page(native, self._zoom(), self._page_lost)
        elif sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.set_up_page(self._zoom())

    def on_engine(self, renderer: str) -> bool:
        """Whether to open the window with what pywebview found to show it with.

        Without WebView2 it takes the engine of Internet Explorer, whatever it was asked for, and
        that shows nothing of the app: a white window, and not a word about why.
        """
        self.no_webview2 = sys.platform == "win32" and renderer != "edgechromium"
        if self.no_webview2:
            _log.error("WebView2 is missing; all there is to show the window with is %s", renderer)
        return not self.no_webview2

    def on_before_show(self) -> None:
        if sys.platform == "win32":
            desktop_windows.watch_browser(self.window.native, self._no_browser)
        elif sys.platform == "darwin":
            from . import desktop_macos

            self._page_has_bar = desktop_macos.install_title_bar(
                self.window.native, self._title_bar_changed
            )

    def _title_bar_changed(self) -> None:
        """Tell the page how much room the window's buttons take: none in full screen."""
        if not self._page_has_bar:
            return
        from . import desktop_macos

        def tell() -> None:
            script = _asset_path("mac_bar.js").read_text(encoding="utf-8")
            # One after the other, each with what is so now: of two quick changes the older one
            # could reach the page last.
            with self._telling_room:
                room = desktop_macos.title_bar_room()
                self._run_js(f"{script}\ncagenticBar.room({json.dumps(room)});")

        # Off the main thread, which is the one that gets the page's answer.
        threading.Thread(target=tell, name="cagentic-bar", daemon=True).start()

    def _no_browser(self, reason: str) -> None:
        self._page_lost(f"Cagentic's window couldn't start. {OPEN_AGAIN}\n\n({reason})")

    def _page_lost(self, said: str = "") -> None:
        """Nothing shows in the window any more, and only another start changes that.

        It is said when somebody looks at the window. A box out of nowhere would be the first
        thing they see of a Cagentic that sits in the tray.
        """
        if self._stop.is_set():
            return
        self._blank = said or f"Cagentic's window has stopped working. {OPEN_AGAIN}"
        _log.error("%s", self._blank)
        if not self._window_hidden:
            self._say_blank()

    def _say_blank(self) -> None:
        def say() -> None:
            if self._saying.acquire(blocking=False):
                try:
                    _show_fatal(self._blank)
                finally:
                    self._saying.release()

        threading.Thread(target=say, name="cagentic-blank", daemon=True).start()

    def _zoom(self) -> float:
        zoom = self.prefs.get("zoom")
        return zoom if zoom in desktop_windows.ZOOMS else 1.0

    def zoom(self, step: int) -> int | None:
        zoom = desktop_windows.next_zoom(self._zoom(), step)
        if sys.platform == "win32":
            done = desktop_windows.set_zoom(self.window.native, zoom)
        elif sys.platform == "darwin":
            from . import desktop_macos

            done = desktop_macos.set_zoom(zoom)
        else:
            done = False
        if not done:
            return None
        self._keep(zoom=zoom)
        self._title_bar_changed()
        return round(zoom * 100)

    def _let_windows_end(self) -> None:
        """Don't hold up a shutdown, a restart or a sign-out of Windows, or a setup program.

        Windows asks every window whether it may end, and pywebview passes that on as one more
        click on the close button. "No, hidden instead" stopped the shutdown, with "This app is
        preventing you from shutting down" on the screen. This runs after pywebview's own handler.
        The tray icon's window is asked as well (`desktop_windows.teach_tray_icon`). It is only a
        question: when another program says no, Cagentic goes on, and closing it still hides it.
        """

        def on_form_closing(sender: Any, args: Any) -> None:
            if str(args.CloseReason) == "WindowsShutDown":
                args.Cancel = False

        try:
            self.window.native.FormClosing += on_form_closing
        except Exception:
            _log.warning("Cagentic may hold up a shutdown of Windows", exc_info=True)

    def on_loaded(self) -> None:
        self._loaded.set()
        self._title_bar_changed()
        if self.gateway is None:
            self._draw(wait=0)
        else:
            # Off the event thread: evaluate_js waits on the page, and the page is still settling.
            threading.Thread(target=self._inject_cards, daemon=True).start()

    # -- updates -----------------------------------------------------------

    def _inject_cards(self) -> None:
        native = getattr(self.window, "native", None)
        if sys.platform == "win32" and native is not None:
            desktop_windows.forget_the_start(native)
        try:
            script = _asset_path("update.js").read_text(encoding="utf-8")
        except OSError:
            _log.warning("the update card is missing", exc_info=True)
            return
        self._run_js(script, failed="could not add the update card")
        self._push_update_state(self.updates.state)
        if problem := self.gateway.start_problem:
            self._run_js(
                f"window.cagenticUpdate && cagenticUpdate.notice({json.dumps(problem)})",
                failed="could not show what is wrong with the settings",
            )

    def dismiss_notice(self) -> None:
        self.gateway.start_problem = ""

    def _push_update_state(self, state: dict) -> None:
        if self.window is None or self.gateway is None:
            return
        self._run_js(
            f"window.cagenticUpdate && cagenticUpdate.render({json.dumps(state)})",
            failed="could not update the update card",
        )
        version = state.get("version")
        if state.get("step") != "available" or state.get("later"):
            return
        # Once: it came with every check, so four times a day, until it was installed.
        if self._window_hidden and self.tray and self.prefs.get("update_told") != version:
            self._keep(update_told=version)
            self.tray.notify(f"Cagentic {version} is available. Open it to update.")

    def check_updates_from_tray(self) -> None:
        self.bring_forward()
        threading.Thread(target=self.updates.check_now, daemon=True).start()

    def install_terminal_command(self) -> None:
        """The menu bar's "Install terminal command" (macOS): link `cagentic` into the app."""
        from . import desktop_macos

        ok, message = desktop_macos.install_cli()
        _log.info("terminal command: %s", message)
        if self.tray is not None:
            self.tray.notify(message)

    def _restart_for_update(self) -> None:
        """The installer is running: quit for real so it can replace the files, then it reopens us."""
        self._updating = True
        self._quit_now()

    def _restart_cuts_off(self) -> str:
        """What an update waits for, in `UpdateManager`'s words."""
        if self.gateway is None:
            return ""
        if self._warning("quit_warning"):
            return "download"
        # A dev server has no end. "As soon as Cagentic has finished its reply", said the card about
        # one, with no reply in sight, and the update never came.
        if self._warning("background_warning") and not self._warning("replies_warning"):
            return "background"
        return "reply" if self.gateway.is_busy() else ""

    def restart_now(self) -> None:
        """The update card's "Restart now", while something that a restart ends holds it off."""
        if self._agrees("Restart Cagentic?", "Restart anyway"):
            self.updates.do_not_wait()

    # -- its place on the screen -------------------------------------------

    def _shape(self) -> str:
        """Whether the window is "normal", "maximized" or "minimized"; "" where nobody can say."""
        if sys.platform == "win32":
            return desktop_windows.shape(self._hwnd())
        native: Any = getattr(self.window, "native", None)
        if sys.platform == "darwin" or not hasattr(native, "isMinimized"):
            return ""  # only Qt's window has these two
        if native.isMinimized():
            return "minimized"
        return "maximized" if native.isMaximized() else "normal"

    # Windows reports a minimised window as well: 160 by 28 pixels, 32000 to the left of the screen.
    # Quit from the tray in that state, and the next start had forgotten the window's size. A
    # maximised one is reported as large as the screen, and came back as a normal window that big.
    def on_resized(self, width: int, height: int) -> None:
        if width >= MIN_SIZE[0] and height >= MIN_SIZE[1] and self._shape() in ("normal", ""):
            self._geometry.update(width=int(width), height=int(height))

    def on_moved(self, x: int, y: int) -> None:
        if x > -10_000 and y > -10_000 and self._shape() in ("normal", ""):
            self._geometry.update(x=int(x), y=int(y))

    def on_closing(self) -> bool:
        """Closing the window hides it while the tray can bring it back; Quit is in the tray.

        Returning False cancels the close. The hide itself runs on another thread because
        this handler runs inside WinForms' own closing event.
        """
        self._remember_geometry()
        if self._quitting or windows_is_ending():
            return True
        if self.tray is None or not self.tray.running:
            if not self._lost_by_quitting():
                return True
            # Asked on another thread too, for as long as the person takes to answer.
            threading.Thread(target=self.quit, name="cagentic-quit", daemon=True).start()
            return False
        threading.Thread(
            target=self._hide, args=(self._asking.locked(),), name="cagentic-hide", daemon=True
        ).start()
        if not self.prefs.get("tray_hint_shown"):
            # Once, the first time: a window that vanishes without a word reads as a crash.
            self.prefs["tray_hint_shown"] = True
            save_prefs(self.prefs)
            where = "in the menu bar" if sys.platform == "darwin" else "next to the clock"
            # Windows 11 puts a new icon behind the arrow, where nobody looks for it.
            hidden = ". If you don't see it, click the ^ there" if sys.platform == "win32" else ""
            self.tray.notify(
                "Reminders, routines and the browser extension keep working. Open or quit it with "
                f"its icon {where}{hidden}.",
                "Cagentic is still running",
            )
        return False

    def _hide(self, asked: bool = False) -> None:
        self._window_hidden = True
        try:
            self.window.hide()
        except Exception:
            _log.debug("could not hide the window", exc_info=True)
        if asked:
            # Closed on "Quit Cagentic?", which is no yes to it. Left open behind the hidden window
            # it would have ended the app out of nowhere, when the download was through.
            self.answer_quit(False)
            self._ask_page(None)
        if sys.platform == "darwin":
            # Out of the Dock while hidden, as a tray app leaves the Windows taskbar.
            from . import desktop_macos

            desktop_macos.set_dock_visible(False)
        if self.gateway is not None:
            self.gateway.voice.stop()  # nobody expects a closed window to listen

    # -- quitting ----------------------------------------------------------

    def quit(self) -> None:
        """Quit for real, once the person knows what that throws away: from the tray, with Cmd+Q,
        or with the close button where there is no tray.

        It comes back when that is decided, so call it from a thread that nothing else needs.
        """
        if self._agrees("Quit Cagentic?", "Quit anyway"):
            self._quit_now()

    def _lost_by_quitting(self) -> str:
        """The gateway's sentences about what a quit would throw away or end, or "" for nothing."""
        return " ".join(filter(None, self._what_quitting_ends()))

    def _what_quitting_ends(self) -> list[str]:
        """Downloads first, then the replies being written, then the work in the background."""
        which = ("quit_warning", "replies_warning", "background_warning")
        return [self._warning(name) for name in which]

    def _warning(self, which: str) -> str:
        warning = getattr(self.gateway, which, None)
        try:
            return str(warning() or "") if callable(warning) else ""
        except Exception:
            _log.warning("could not tell what a quit would throw away", exc_info=True)
            return ""

    def _agrees(self, title: str, yes: str) -> bool:
        """Whether nothing is lost, or the person says that this is all right.

        A download that ends while they think it over ends the question as well: they had asked for
        the quit, and there is nothing left to say against it.
        """
        if not self._asking.acquire(blocking=False):
            self.bring_forward()  # asked already, perhaps behind another window
            return False
        asked = False
        self._answered.clear()
        try:
            while any(ends := self._what_quitting_ends()) and not self._stop.is_set():
                if not asked:
                    self.bring_forward()
                    asked = True
                lost = " ".join(filter(None, ends))
                no = "Keep downloading" if ends[0] else "Not now"
                question = {"title": title, "message": lost, "yes": yes, "no": no}
                if not self._ask_page(question):
                    return self._ask_in_a_box(title, f"{lost}\n\n{yes}?")
                if self._answered.wait(ASK_AGAIN):
                    return self._agreed
            return True
        finally:
            if asked and not self._answered.is_set():
                self._ask_page(None)
            self._asking.release()

    def _ask_page(self, question: dict | None) -> bool:
        ask = f"window.cagenticUpdate ? cagenticUpdate.ask({json.dumps(question)}) : false"
        return self._run_js(ask, wait=3.0) is True

    def _ask_in_a_box(self, title: str, question: str) -> bool:
        """The system's own message box, for a page that doesn't answer. With neither of them there
        is nobody to ask, and the person did say "quit"."""
        try:
            return self.window.create_confirmation_dialog(title, question) is not False
        except Exception:
            _log.warning("could not ask before quitting", exc_info=True)
            return True

    def answer_quit(self, yes: bool) -> None:
        self._agreed = yes
        self._answered.set()

    def _quit_now(self) -> None:
        self._quitting = True
        self._remember_geometry()
        # Before the window goes, which can take a while when it is only just opening.
        self._end()
        self.updates.stop()
        if self.tray is not None:
            self.tray.stop()
        try:
            self.window.destroy()
        except Exception:
            _log.debug("window already gone", exc_info=True)
            self.on_closed()

    def end_with_the_session(self) -> None:
        """The computer shuts down, or the person signs out: the system ends the process as soon as
        this returns. Nobody can be asked any more, so what a download had is removed at the next
        start, which says that it didn't finish."""
        self._quitting = True
        self._remember_geometry()
        self._end()
        if self._runtime is not None:
            self._runtime.join(4)  # saving the replies and the rest; Windows waits for 5 s

    def _remember_geometry(self) -> None:
        """While there still is a window: once it is gone, nobody knows whether it filled the
        screen."""
        self.prefs.update(self._geometry)
        if (shape := self._shape()) in ("normal", "maximized"):
            self.prefs["maximized"] = shape == "maximized"
        save_prefs(self.prefs)

    def on_closed(self) -> None:
        if self.tray is not None:
            self.tray.stop()
        self._end()

    def ending(self) -> str:
        """What another launch is told: "" while this Cagentic is here to come forward."""
        if self._updating:
            return "updating"
        return "quitting" if self._stop.is_set() else ""

    def _end(self) -> None:
        """Tell everything that is running or waiting to come to an end."""
        self._stop.set()
        self._watch_over.set()
        self._retry.set()

    def bring_forward(self) -> None:
        window = self.window
        if window is None:
            return
        self._window_hidden = False
        if self._blank:
            self._say_blank()
            return
        if sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.set_dock_visible(True)
        try:
            if sys.platform == "win32":
                desktop_windows.bring_into_view(self._hwnd())
            window.show()
            # Only from the taskbar: "restore" also gives a window that fills the screen its small
            # size back, and that is what each click on the tray icon did.
            if (shape := self._shape()) == "minimized" and sys.platform == "win32":
                desktop_windows.unminimise(self._hwnd())
            elif shape in ("minimized", ""):
                window.restore()
            # Toggling on-top is the portable way to take focus from the window that has it.
            if sys.platform == "win32":
                desktop_windows.take_the_front(window.native)
            else:
                window.on_top = True
                window.on_top = False
        except Exception:
            _log.debug("could not bring the window forward", exc_info=True)

    # -- boot --------------------------------------------------------------

    def boot(self) -> None:
        """Runs on pywebview's worker once the window exists: prepare, then start the runtime."""
        if self._window_hidden and self.tray is None:
            # A sign-in launch opens hidden because the tray can bring the window back. If the
            # tray then failed to start there was no way to reach the app at all short of
            # launching it a second time, so it shows itself instead.
            self.bring_forward()
        self._let_the_last_one_finish()
        while not self._stop.is_set():
            try:
                model = self._prepare()
                if model is not None and not self._stop.is_set():
                    self._run(model)
            except Exception:  # never leave a frozen splash behind
                _log.exception("desktop boot failed")
                self.splash("error", detail=UNEXPECTED)
            if self.gateway is not None or self._stop.is_set():
                return  # it ran, and has come to its end; or the app is quitting
            self._retry.wait()
            self._retry.clear()

    def _let_the_last_one_finish(self) -> None:
        if self.instance is None or self.instance.alone():
            return
        self.status("Waiting for Cagentic to finish closing…")
        deadline = time.monotonic() + SHUTDOWN_GRACE + 3
        while not (self.instance.alone() or self._stop.is_set() or time.monotonic() > deadline):
            self._stop.wait(0.1)

    def _prepare(self) -> str | None:
        """The model to open with: the chosen one, else one that is installed, else "".

        None means that the start screen has something to say first, which is only that Ollama
        isn't on this computer (or not at its address). Whatever takes time is left for when the
        page is there (`_catch_up`): the app doesn't need Ollama to open, only to answer.
        """
        from .providers import build_client, parse_model

        with self._try_lock:
            self._watch_over.set()
            self._retry.clear()
        cfg = config.load()
        configured = os.environ.get("CAGENTIC_MODEL") or cfg.get("model")
        configured = configured.strip() if isinstance(configured, str) else ""
        if configured and parse_model(configured)[0] != "ollama":
            return configured  # Ollama has no part in it
        if self._skipped:
            return configured
        client = build_client(cfg, "ollama")
        # At sign-in nobody is there to be asked. Ollama may not be up yet, or be on a computer
        # that is still asleep: the window used to come up by itself to say so.
        can_ask = not self._window_hidden and not _can_start(client.host)
        if configured and not can_ask:
            return configured

        self.status("Looking for Ollama…")
        chosen, state = self._glance(client, configured)
        # Nothing known yet: Windows takes seconds to say that nobody listens. With no Ollama
        # installed here either that is as good as certain, and the watcher finds one that is.
        if can_ask and (state == "stopped" or (not state and _is_local_host(client.host))):
            self._show_ollama_missing(client.host)
            self._watch_for_ollama(client)
            return None
        if not chosen or configured:
            return configured  # not known yet, or none: `_catch_up` goes on from here
        cfg["model"] = chosen
        try:
            config.save(cfg)
        except (OSError, TypeError, ValueError):
            _log.warning("could not save the chosen model", exc_info=True)
        _log.info("no model configured; using installed %s", chosen)
        return chosen

    def _glance(self, client: Any, configured: str) -> tuple[str, str]:
        """The model to open with and `ollama_state`, as far as a moment tells; "" for what it
        doesn't. Whether an Ollama is there shows at once, however long it then takes to answer."""
        answered = threading.Event()
        said = [configured, ""]

        def run() -> None:
            try:
                said[1] = ollama_state(client, timeout=(5.0, 0.3 if configured else 1.0))
                if said[1] == "running" and not configured:
                    said[0] = first_model(client)
            except Exception:
                _log.exception("couldn't look for a model")
            finally:
                answered.set()

        threading.Thread(target=run, name="cagentic-ollama-glance", daemon=True).start()
        self._wait(answered, OLLAMA_GLANCE)
        return said[0], said[1]

    def _show_ollama_missing(self, host: str) -> None:
        if _is_local_host(host):
            self.splash("ollama")
        else:
            self.splash(
                "ollama",
                title="Can't reach Ollama",
                detail=f"Cagentic is set to use Ollama at {host}, which isn't answering.",
            )

    def _watch_for_ollama(self, client: Any) -> None:
        """Poll while the setup screen is up, so installing Ollama is all it takes to move on.

        Each watcher belongs to one screen and ends with it (`_prepare`). They used to run on: after
        three presses of "Try again" four of them found Ollama, and each moved the start on.
        """
        from .ollama_client import OllamaError

        over = self._watch_over = threading.Event()

        def watch() -> None:
            while not over.wait(OLLAMA_POLL):
                try:
                    client.list_models_detailed()
                except OllamaError:
                    continue
                with self._try_lock:
                    if not over.is_set():
                        self._retry.set()
                return

        threading.Thread(target=watch, name="cagentic-ollama-watch", daemon=True).start()

    def _run(self, model: str) -> None:
        from . import cli

        self.status("Opening Cagentic…")
        self._runtime = threading.current_thread()
        options = cli.RuntimeOptions(
            mode="desktop",
            model=model,
            # The home folder, as a launched app should: the working directory of a Start-menu
            # shortcut is the install folder, which would make the app's own files the workspace.
            cwd=Path.home(),
            before_gateway=self._before_gateway,
            on_gateway=self._on_gateway,
            stop_event=self._stop,
            result={},
        )
        try:
            self._runtime_code = cli._run_runtime(options)
        except SystemExit as exc:
            self._runtime_code = exc.code if isinstance(exc.code, int) else 1
        except Exception:
            _log.exception("runtime crashed")
            self._runtime_code = 1
        if self.gateway is None and not self._stop.is_set():
            self.splash("error", detail=(options.result or {}).get("error") or UNEXPECTED)

    def _before_gateway(self, gateway: Any) -> None:
        gateway.proactive_monitor.in_front = self.in_front
        gateway.proactive_monitor.announce = self.announce
        threading.Thread(
            target=self._watch_replies, args=(gateway,), name="cagentic-replies", daemon=True
        ).start()
        if sys.platform in ("win32", "darwin"):
            threading.Thread(
                target=self._keep_awake, args=(gateway,), name="cagentic-awake", daemon=True
            ).start()

    def _on_gateway(self, gateway: Any) -> None:
        # 127.0.0.1 rather than the gateway's own localhost URL: on Windows "localhost" can try
        # ::1 first, and the gateway binds IPv4 — a second of nothing on every launch.
        url = f"http://127.0.0.1:{gateway.port}/?shell=desktop"
        if self._page_has_bar:
            url += "&bar=mac"  # from its first moment on, or its top row would jump
        if self._for_a_key:
            url += "&open=keys"
        # The webview may still be coming up. An address given to it before it has its first page
        # would race with that one.
        self._wait(self._loaded, 15.0)
        self._run_js("window.cagenticSplash && cagenticSplash.leave()", wait=1.0)
        time.sleep(0.28)  # the splash's fade-out
        # WKWebView, WebKitGTK and Qt hold the scripts pywebview runs to the page's
        # Content-Security-Policy, and pywebview needs eval: evaluate_js wraps every script in
        # eval(), and window.pywebview.api is built with new Function. Under the gateway's plain
        # "script-src 'self'" the Mac app never got its update card or Settings > Updates row
        # (0.5.0 never offered 0.6.0), and every Settings button that calls back into the app was
        # dead; on Linux the same, and quitting asked nothing. WebView2 lets the embedder's eval
        # through, so Windows keeps the strict policy.
        if sys.platform != "win32":
            gateway.desktop_shell_eval = True
        self.gateway = gateway
        _log.info("gateway ready on port %s", gateway.port)
        if not self._blank:
            self._set_up_page()
            self.window.load_url(url)
        self.updates.start()
        threading.Thread(
            target=self._catch_up, args=(gateway,), name="cagentic-catch-up", daemon=True
        ).start()

    def _catch_up(self, gateway: Any) -> None:
        """What the page didn't wait for: Ollama itself, and a first model from what it has.

        While no model is chosen this goes on until Ollama answers, so that one installed or
        started later is found like one that was there from the beginning.
        """
        from .ollama_client import OllamaError
        from .providers import build_client, parse_model

        if gateway.model and parse_model(gateway.model)[0] != "ollama":
            return
        problem = wake_ollama(build_client(gateway.config, "ollama"))
        if problem:
            _log.info("%s", problem)
        else:
            self._have_page_look()
        # A cloud model that only lacks its key is still the one that was chosen.
        while not (gateway.model or gateway.config.get("model") or self._stop.is_set()):
            try:
                chosen = first_model(build_client(gateway.config, "ollama"))
            except OllamaError:
                self._stop.wait(OLLAMA_POLL)
                continue
            if chosen and gateway.choose_first_model(chosen):
                _log.info("no model chosen; using installed %s", chosen)
                self._have_page_look()
            return

    # -- what the person should hear about ---------------------------------

    def in_front(self) -> bool:
        """Whether the person is looking at the window. Then the page itself says what comes up."""
        return not self._window_hidden and self._run_js("document.hasFocus()", wait=1.0) is True

    def announce(self, created: list[dict], clicked: Callable[[], None] | None = None) -> None:
        """Show it in the corner of the screen. A click opens the bell, which has it as well.

        At the tray icon on Windows: the way without one (`proactive._desktop_notify`) is a message
        from "Windows PowerShell", and a click on that did nothing. On a Mac that way is one from
        "Script Editor".
        """
        from . import proactive

        item = created[0] if len(created) == 1 else proactive.together(created)
        title, body = proactive.on_screen(item)
        if not body:  # then Windows shows nothing at all
            title, body = "Cagentic", title
        does = clicked or self.open_notices
        if sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.notify(title, body, does, lambda: proactive.announce(created))
        elif sys.platform == "win32" and self.tray is not None and self.tray.running:
            self.tray.notify(body, title=title, clicked=does)
        else:
            proactive.announce(created)

    def open_notices(self) -> None:
        self.bring_forward()
        self._run_js("lookAtNotices().then(openNotices)")

    def open_chat(self, chat_id: str) -> None:
        self.bring_forward()
        self._run_js(f"loadChat({json.dumps(chat_id)})")

    def _watch_replies(self, gateway: Any) -> None:
        """Say it when an approval or a question waits in a window that nobody is looking at, or
        a long reply is done there.

        A task stood still at its first command for as long as the person did something else
        meanwhile, trusting that Cagentic was working. And whoever left a slow model to work on
        an answer had to come back again and again to see whether it was there.
        """
        said: set[str] = set()
        before: set[str] = set()
        while not self._stop.wait(PROMPT_LOOK):
            news = gateway.unnoticed()
            # At the second look: a page in a browser first has to say that somebody sees it there.
            new = [key for key in news if key in before and key not in said]
            before = set(news)
            said.update(new)
            if new and gateway.proactive_monitor.desktop_notifications and not self.in_front():
                # The window can show another chat than the one it is about.
                item = news[new[0]]
                self.announce([item], clicked=functools.partial(self.open_chat, item["chat"]))

    def _keep_awake(self, gateway: Any) -> None:
        """Keep the computer from going to sleep while Cagentic works.

        Windows and macOS send it there when nobody has touched it for a while, whatever is going
        on: a model of 30 GB, left to download overnight, stood at a tenth in the morning.
        """
        stay_awake = desktop_windows.stay_awake
        if sys.platform == "darwin":
            from . import desktop_macos

            stay_awake = desktop_macos.stay_awake
        awake = False
        while not self._stop.wait(AWAKE_LOOK):
            if gateway.works_alone() != awake:
                awake = not awake
                stay_awake(awake)

    def _have_page_look(self) -> None:
        """Have the page ask again which models there are, and whether Ollama is on.

        It does so by itself only now and then: for up to 20 seconds after Ollama had come up the
        window went on saying "Ollama is off".
        """
        for ask in ("memPoll", "loadModelCatalog"):
            self._run_js(f"typeof {ask} === 'function' && void {ask}()", wait=1.0)


def _show_fatal(message: str, question: bool = False) -> bool:
    """A last-resort message when there is no window to show it in; True for a "yes"."""
    _log.error(message)
    if sys.platform == "win32":
        try:
            import ctypes

            # An error with OK, or a warning with Yes and No; in front of the other windows.
            look = (0x34 if question else 0x10) | 0x10000
            box = ctypes.windll.user32.MessageBoxW  # type: ignore[attr-defined]
            return box(None, message, "Cagentic", look) == 6
        except Exception:
            pass
    print(message, file=sys.__stderr__ or sys.stderr)
    return False


def _get_webview2() -> None:
    """Windows 11 comes with it. Some tools that slim Windows down remove it together with Edge."""
    if _show_fatal(
        "Cagentic needs WebView2 to show its window, and this PC doesn't have it. It is free and "
        'comes from Microsoft.\n\nOpen the download page? Get the "Evergreen Bootstrapper" '
        "there, run it, then open Cagentic again.",
        question=True,
    ):
        webbrowser.open(WEBVIEW2_DOWNLOAD_URL)


def _left_out() -> list[str]:
    """What a packager can lose without anybody missing it before it is wanted: a module that only
    a chat asks for, the certificates of every https address, the typefaces, the updates' key."""
    import importlib
    import pkgutil

    import certifi  # which requests brings along

    from . import __path__ as package
    from . import gateway

    lost = []
    ours = [m.name for m in pkgutil.walk_packages(package, "cagentic.")]
    for name in [*ours, "click", "prompt_toolkit", "pypdf", "ssl", "sqlite3"]:
        if name == "cagentic.__main__":
            continue  # starts the terminal
        try:
            importlib.import_module(name)
        except Exception as exc:
            lost.append(f"{name} can't be loaded: {exc}")
    needed = {
        "the certificates for https": Path(certifi.where()).is_file(),
        "the key that updates are signed with": updater.public_key() is not None,
        "the typefaces": bool(gateway._FONTS),
    }
    with contextlib.suppress(ImportError):  # which self_test() says itself
        import webview

        window = Path(webview.__file__).parent
        needed["pywebview's part in the page"] = any(window.rglob("api.js"))
        if sys.platform == "win32":
            needed["what finds WebView2"] = any(window.rglob("WebView2Loader.dll"))
    return lost + [f"{what}: not in the build" for what, there in needed.items() if not there]


def _whose_messages() -> str:
    """Whether macOS takes a message in Cagentic's own name. Only a real one can tell."""
    from Foundation import NSDate, NSRunLoop

    from . import desktop_macos

    refused = threading.Event()
    desktop_macos.notify("Cagentic", "A test of this build.", lambda: None, refused.set)
    deadline = time.monotonic() + desktop_macos.TAKEN_WITHIN + 1
    while not desktop_macos._taken and not refused.is_set() and time.monotonic() < deadline:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.2))
    return "Cagentic" if desktop_macos._taken else "Script Editor"


def _cannot_talk(empty: Path) -> list[str]:
    """Voice chat is the app once more, started in another way. In a folder without its files the
    process can only answer that they are missing, which shows that it starts and is understood."""
    from . import processes, voice, voice_worker

    command = voice._command("ears")
    command[command.index("ears") + 1] = str(empty)
    try:
        done = subprocess.run(
            command,
            input=b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            env=processes.child_environment(),
            **processes.own_group(),
        )
        said, _ = voice_worker.receive(io.BytesIO(done.stdout))
    except (OSError, EOFError, ValueError, subprocess.TimeoutExpired) as exc:
        return [f"voice chat doesn't start: {type(exc).__name__}: {exc}"]
    return [] if "error" in said else [f"voice chat answered {said}"]


def self_test() -> int:
    """Check a build without opening a window: assets are present and a gateway serves them.

    What the Windows build job runs against the frozen exe — the failures a packager introduces
    (a data file left out, a module not collected) all show up here, and none need a display.
    """
    import urllib.request

    failures = []
    for name in (
        "splash.html",
        "update.js",
        "mac_bar.js",
        "cagentic.png",
        "cagentic.ico",
        "menubar.png",
    ):
        if not _asset_path(name).is_file():
            failures.append(f"missing desktop asset {name}")
    if not extension_origin():
        failures.append("the Chrome extension is not in the build")
    try:
        import webview  # noqa: F401
    except Exception as exc:
        failures.append(f"pywebview unavailable: {exc}")
    if sys.platform in ("win32", "darwin") and not desktop_background.tray_supported():
        # Without it, closing the window quits instead of going to the tray / menu bar.
        failures.append("pystray (the tray icon) is not in the build")
    if getattr(sys, "frozen", False):
        # The security check skips CVE-2026-137940 because the builds leave this out (ci.yml).
        try:
            from PIL import _imagingmath  # noqa: F401
        except ImportError:
            pass
        else:
            failures.append("Pillow's ImageMath is in the build")
        from .browser import _shipped_version

        if not _shipped_version():
            failures.append("the Chrome extension is not in the build")

    if sys.platform == "darwin":
        # The Cocoa side a packager can lose: pywebview's backend, pystray's macOS backend
        # (picked by name at import), and the app-delegate hooks that make Cmd+Q quit.
        try:
            from webview.platforms import cocoa  # noqa: F401

            from . import desktop_macos

            if not desktop_macos.install_app_hooks(on_quit=lambda: None, on_reopen=lambda: None):
                failures.append("the macOS app hooks (Cmd+Q, Dock reopen) did not install")
            if not desktop_macos.install_menus():
                failures.append("the Mac's menus (Undo, Window, a right click) did not install")
        except Exception as exc:
            failures.append(f"pywebview's Cocoa backend unavailable: {exc}")
        try:
            import pystray._darwin  # noqa: F401
        except Exception as exc:
            failures.append(f"pystray's macOS backend unavailable: {exc}")
        if getattr(sys, "frozen", False):
            from . import desktop_macos

            if desktop_macos.cli_executable() is None:
                failures.append("cagentic-cli is missing from Contents/MacOS")
            # No failure: a Mac where nobody has allowed them needn't take any.
            try:
                _log.info("self-test: messages come from %s", _whose_messages())
            except Exception:
                _log.warning("self-test: can't tell who messages come from", exc_info=True)

    if sys.platform == "win32":
        # Load the window icon the way pywebview's WinForms window does. A PNG-compressed .ico
        # passed every other check and then crashed the first real launch on Windows here.
        try:
            import clr  # pythonnet, which pywebview's Windows backend runs on

            clr.AddReference("System.Drawing")
            from System.Drawing import Icon

            Icon(str(_asset_path(window_icon_name()))).Dispose()
        except Exception as exc:
            failures.append(f"window icon unusable by System.Drawing: {exc}")
        try:
            from webview.platforms import edgechromium, winforms  # noqa: F401
        except Exception as exc:
            failures.append(f"pywebview's Windows backend unavailable: {exc}")
        if getattr(sys, "frozen", False):
            if not Path(f"{sys.executable}.config").is_file():
                failures.append("Cagentic.exe.config is missing, which the portable zip needs")
            if handed_on := desktop_windows.library_folder():
                failures.append(f"what the app starts looks for libraries in {handed_on}")

    tmp = Path(tempfile.mkdtemp(prefix="cagentic-selftest-"))
    os.environ["XDG_CONFIG_HOME"] = str(tmp / "config")
    (tmp / "work").mkdir()
    os.environ["CAGENTIC_WORKSPACE_ROOTS"] = str(tmp / "work")
    failures += _left_out()
    failures += _cannot_talk(tmp)
    from .agent import Agent
    from .gateway import Gateway
    from .ollama_client import OllamaClient

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    agent = Agent(OllamaClient("http://127.0.0.1:9"), "self-test", tmp / "work")
    gateway = Gateway(agent, {"gateway": {"auto_port": True}}, port=port)
    if not gateway.start():
        failures.append(f"gateway did not start: {gateway.error}")
    else:
        try:
            for path in ("/", "/app.css", "/app.js", "/pictures.js", "/voice.js", "/favicon.svg"):
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{gateway.port}{path}", timeout=10
                ) as r:
                    if r.status != 200 or not r.read():
                        failures.append(f"{path} answered {r.status}")
        except OSError as exc:
            failures.append(f"gateway request failed: {exc}")
        finally:
            gateway.stop()
    for line in failures:
        _log.error("self-test: %s", line)
    _log.info("self-test %s", "failed" if failures else "passed")
    summary = "self-test " + ("failed:\n  " + "\n  ".join(failures) if failures else "passed")
    # The real stdout too, where there is one: setup_logging() redirected sys.stdout to the log.
    for stream in {sys.stdout, sys.__stdout__}:
        if stream is not None:
            print(summary, file=stream, flush=True)
    return 1 if failures else 0


def _leave(app: DesktopApp) -> None:
    """Let the app's own clean-up finish, then end the process even if pywebview won't.

    pywebview hands every page its bridge, and answers every call from it, on threads that wait for
    the page without a limit. A window closed at that moment leaves them waiting for ever, and
    Python doesn't exit before them: an invisible Cagentic kept its memory and, on Windows, the
    mutex an update waits for.
    """
    if app._runtime is not None and app._runtime is not threading.current_thread():
        # Freeing the used models, saving the replies, stopping downloads, Magnitude and MCP servers.
        app._runtime.join(SHUTDOWN_GRACE)
    others = [t for t in threading.enumerate() if not t.daemon and t is not threading.main_thread()]
    deadline = time.monotonic() + 2
    for thread in others:
        thread.join(max(0.0, deadline - time.monotonic()))
    stuck = [thread.name for thread in others if thread.is_alive()]
    if app.instance is not None:
        app.instance.release()  # not before: a launch that comes meanwhile waits for all of this
    if stuck:
        _log.info("ending the process; still waiting: %s", ", ".join(stuck))
        atexit._run_exitfuncs()
        logging.shutdown()
        os._exit(0)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    log_path = setup_logging()
    if getattr(sys, "frozen", False):
        # What the app starts runs where the app runs, if nobody says otherwise: hooks, MCP
        # servers, Ollama. Windows starts it in its own folder from the Start menu, and in
        # Windows' folder at sign-in.
        with contextlib.suppress(OSError):
            os.chdir(Path.home())
        if sys.platform == "darwin":
            # For what is looked for by name here: git, ripgrep, Magnitude.
            os.environ["PATH"] = processes.path_of_a_new_terminal()
    processes.hide_consoles()
    desktop_windows.be_dpi_aware()
    if "--self-test" in args:
        return self_test()
    if QUIT_FLAG in args:
        return 0 if SingleInstance().end_the_other(SHUTDOWN_GRACE + 3) else 1
    debug = "--debug" in args
    background = desktop_background.BACKGROUND_FLAG in args

    try:
        import webview
    except ImportError:
        _show_fatal(
            "The desktop app needs pywebview, which isn't installed.\n\n"
            'Install it with:  pip install "cagentic[desktop]"'
        )
        return 1

    if sys.platform == "win32":
        try:
            import ctypes

            # Without its own AppUserModelID the window groups under python.exe on the taskbar
            # when run from source, with Python's icon and name.
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)  # type: ignore[attr-defined]
        except Exception:
            pass

    if reason := _cant_write():
        if not background:  # else nobody asked for a window
            _show_fatal(
                "Cagentic can't write to its own folder, and it can't open without that:\n\n"
                f"{config.config_dir()}\n\n({reason})\n\nCheck whether the folder or its drive is "
                "write-protected, then open Cagentic again."
            )
        return 1

    app = DesktopApp(log_path)
    app._window_hidden = background and desktop_background.tray_supported()
    app.instance = instance = SingleInstance(app.bring_forward, app.ending, app._quit_now)
    if not instance.stays(quietly=background):
        _log.info("Cagentic is already running; this launch ends")
        if instance.older and not background:
            # Installed by hand over one that stays in the tray, which came forward: the new
            # version was there, and what opened was the old one, for days.
            _show_fatal(
                f"Cagentic {__version__} is installed, but an older one ({instance.older}) is still "
                f"running, and that is the window you see.\n\n{OPEN_AGAIN}"
            )
        return 0
    _hold_running_mutex()
    # After the single-instance check, so only the copy that actually runs rewrites it.
    desktop_background.repair_autostart()

    splash_url = splash_page_url(app.theme)
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        "Cagentic",
        url=splash_url,
        js_api=DesktopApi(app),
        **window_box(app.prefs),
        min_size=MIN_SIZE,
        maximized=app.prefs.get("maximized") is True,
        background_color=BACKGROUND[app.theme],
        text_select=True,
        # A sign-in launch starts the gateway with no window; the tray or a second launch
        # shows it. Without a tray to reopen it from, hidden would mean unreachable.
        hidden=background and desktop_background.tray_supported(),
    )
    if window is None:
        _show_fatal("Cagentic couldn't create its window.")
        return 1
    app.window = window
    window.events.initialized += app.on_engine
    window.events.before_show += app.on_before_show
    window.events.shown += app.on_shown
    window.events.loaded += app.on_loaded
    window.events.resized += app.on_resized
    window.events.moved += app.on_moved
    window.events.closed += app.on_closed
    window.events.closing += app.on_closing

    mac_app = sys.platform == "darwin"
    if desktop_background.tray_supported():
        tray = desktop_background.Tray(
            _asset_path("menubar.png" if mac_app else "cagentic.png"),
            on_open=app.bring_forward,
            on_quit=app.quit,
            on_check_updates=app.check_updates_from_tray,
            # Windows' installer puts the CLI on PATH; a Mac drag-install has no such step.
            on_install_cli=app.install_terminal_command
            if mac_app and getattr(sys, "frozen", False)
            else None,
            on_session_end=app.end_with_the_session,
        )
        if tray.start():
            app.tray = tray
    if mac_app:
        from . import desktop_macos

        # Cmd+Q quits (rather than hiding like the close button) and a Dock click reopens.
        desktop_macos.install_app_hooks(
            on_quit=app.quit, on_reopen=app.bring_forward, on_session_end=app.end_with_the_session
        )
        desktop_macos.install_menus()
        if app._window_hidden:
            desktop_macos.set_dock_visible(False)

    storage = _desktop_dir() / "webview"
    gui: Any = "edgechromium" if sys.platform == "win32" else None
    problem = ""
    try:
        webview.start(
            app.boot,
            gui=gui,
            debug=debug,
            # Not private: the page keeps the theme, sidebar and voice choices in localStorage,
            # and a private profile would forget them at every launch.
            private_mode=False,
            storage_path=str(storage),
            # WinForms loads this through System.Drawing.Icon, which takes only an .ico — the
            # PNG crashed the window on its first Windows launch. GTK and Qt want the PNG.
            icon=str(_asset_path(window_icon_name())),
        )
    except Exception as exc:
        _log.exception("the window could not open")
        problem = str(exc) or type(exc).__name__
    finally:
        app.on_closed()
        if app.no_webview2 and not background:
            _get_webview2()
        elif problem:
            _show_fatal(
                "Cagentic couldn't open its window. Restart the computer and try again. If that "
                f"doesn't help, install Cagentic again.\n\n({problem})\n\nMore is in {log_path}"
            )
        _leave(app)
    return 1 if problem or app.no_webview2 else 0


if __name__ == "__main__":
    sys.exit(main())
