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
- first-run setup in that screen: start Ollama if it is installed but not running, point at the
  download if it isn't, and fetch a starter model when there are none — so someone who has never
  seen a terminal gets from double-click to a chat;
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
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

from . import __version__, config, desktop_background, updater

_log = logging.getLogger("cagentic.desktop")

APP_ID = "Cagentic.Desktop"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
WEBVIEW2_DOWNLOAD_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"

# The page's two backgrounds, so neither the native window nor the title bar flashes a colour the
# app never uses while the first paint is on its way. Same values as app.css --bg.
BACKGROUND = {"dark": "#000000", "light": "#ffffff"}


# --------------------------------------------------------------------------- starter models --


@dataclass(frozen=True)
class StarterModel:
    id: str
    name: str
    blurb: str
    size: str
    min_ram_gb: int


# Two, because the choice that matters on first run is size against capability and more options
# would only hide that. Both call tools natively, which the agent loop leans on; a model that
# can't would fall back to the text protocol and feel worse than it is. Anything else is a
# download away from the model menu once the app is open.
STARTER_MODELS = (
    StarterModel(
        "qwen3:8b",
        "Qwen 3 · 8B",
        "Sharper reasoning and tool use. Best with 16 GB of memory.",
        "5.2 GB",
        16,
    ),
    StarterModel(
        "llama3.2",
        "Llama 3.2 · 3B",
        "Quick and light. Runs well on almost any recent computer.",
        "2.0 GB",
        0,
    ),
)


def total_memory_gb() -> float | None:
    """Physical memory, to order the starter models. None when it can't be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return status.ullTotalPhys / 1024**3
            return None
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024**3
    except (AttributeError, OSError, ValueError):
        return None


def starter_models(memory_gb: float | None) -> list[StarterModel]:
    """The starter models, the one this machine can run comfortably first."""
    models = list(STARTER_MODELS)
    if memory_gb is None or memory_gb < STARTER_MODELS[0].min_ram_gb:
        models.sort(key=lambda m: m.min_ram_gb)
    return models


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
        return (
            hardware.fit(computer, int(model.get("size") or 0)) == "no",
            bool(able) and "tools" not in able,
            families.index(max(known, key=len)) if known else len(families),
        )

    return next((str(m["name"]) for m in sorted(here, key=rank) if not problem(m)), None)


def _cant_run(client: Any, model: dict) -> str:
    """Why this Ollama can't run one of its own models, or ""."""
    from . import ollama_support

    name = str(model["name"])
    details = model.get("details")
    # Ollama's own library only has what Ollama runs, so for those only a failure seen before counts.
    from_hub = name.startswith(("hf.co/", "huggingface.co/"))
    family = str(details.get("family") or "") if from_hub and isinstance(details, dict) else ""
    return ollama_support.installed_problem(client, name, family)


# ------------------------------------------------------------------------------ ollama ------


# Seconds between two looks for an Ollama that wasn't there.
OLLAMA_POLL = 3.0
# The same while it is being started.
OLLAMA_LOOK = 0.25
# How long Ollama may take to come up. A Windows computer that was just switched on needs 20 s and
# more for it. Nobody waits in front of this: the app is open meanwhile.
OLLAMA_PATIENCE = 90.0


def _is_local_host(host: str) -> bool:
    from urllib.parse import urlparse

    hostname = (urlparse(host if "://" in host else f"http://{host}").hostname or "").lower()
    return hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "")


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
        if Path("/Applications/Ollama.app").is_dir():
            return ["open", "-g", "-j", "-a", "Ollama", "--args", "--fast-startup"]
    binary = shutil.which("ollama")
    return [binary, "serve"] if binary else None


def start_ollama(command: list[str], host: str = "") -> Any:
    """Start Ollama detached from this process, so closing Cagentic leaves it running.

    Returns its process, or None when there was nothing to start. *host* is where Cagentic looks
    for it: on another port than its usual one it has to be told, or the wait would be in vain.
    """
    from urllib.parse import urlparse

    env = dict(os.environ)
    at = urlparse(host)
    if at.port not in (None, 11434) and not env.get("OLLAMA_HOST"):
        env["OLLAMA_HOST"] = at.netloc
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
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
    if not _is_local_host(client.host):
        return _not_running(client.host)
    process = None
    if state == "stopped":
        command = ollama_launch_command()
        if command is None:
            return "Ollama isn't installed on this computer."
        process = start_ollama(command, client.host)
        if process is None:
            return "Ollama couldn't be started. Open it yourself, then try again."
        _log.info("starting Ollama")
    deadline = time.monotonic() + OLLAMA_PATIENCE
    while time.monotonic() < deadline:
        time.sleep(OLLAMA_LOOK)
        # Asked before the look: one that lost its port to another Ollama has ended, too.
        ended = getattr(process, "poll", lambda: None)()
        state = ollama_state(client)
        if state == "running":
            return ""
        if ended and state == "stopped":
            return "Ollama was started but stopped again. Open it yourself to see what it says."
    did = "was started, but it" if process else "is running, but it"
    return f"Ollama {did} doesn't answer. Restart it, then try again."


def ollama_state(client: Any, timeout: float = 2.0) -> str:
    """ "running", "slow" when it is there but doesn't answer in time, or "stopped"."""
    from .ollama_client import OllamaError, OllamaUnreachableError

    try:
        client.loaded_models(strict=True, timeout=timeout)
        return "running"
    except OllamaUnreachableError:
        return "stopped"
    except OllamaError:
        return "slow"


class PullCancelled(Exception):
    pass


PULL_RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0, 15.0, 30.0)


def pull_model(
    host: str,
    model: str,
    on_progress: Callable[[dict], None],
    cancelled: threading.Event,
) -> None:
    """Download a model through Ollama's /api/pull, reporting combined progress.

    Ollama streams one line per layer update; the totals here add the layers up, so the bar
    describes the whole download rather than restarting at every layer. A first-run download
    is the first thing a new person sees, so it retries what passes on its own (a dropped
    connection, a damaged piece) the way the model browser does, and fails with
    `model_hub.explain_pull_error`'s sentence rather than a requests traceback.
    """
    from . import pull_cleanup
    from .ollama_client import OllamaClient

    client = OllamaClient(host)
    unfinished = pull_cleanup.Unfinished(client, model)
    try:
        _pull_with_retries(client, host, model, on_progress, cancelled, unfinished.saw)
    except Exception:
        # Whatever can't be deleted yet is cleared by the gateway once the app is up.
        unfinished.discard()
        raise
    unfinished.finished()


def _pull_with_retries(
    client: Any,
    host: str,
    model: str,
    on_progress: Callable[[dict], None],
    cancelled: threading.Event,
    saw: Callable[[str], None],
) -> None:
    from . import pull_repair
    from .model_hub import explain_pull_error

    layers: dict[str, tuple[int, int]] = {}
    started = time.monotonic()
    failures = 0
    repaired = False
    while True:
        before = sum(done for done, _ in layers.values())
        try:
            _pull_once(client, model, layers, started, on_progress, cancelled, saw)
            return
        except PullCancelled:
            raise
        except Exception as exc:
            if cancelled.is_set():
                raise PullCancelled() from exc
            raw = str(exc) or exc.__class__.__name__
            friendly, retryable = explain_pull_error(raw, model)
            _log.warning("pull of %s failed: %s", model, raw)
            if not repaired and pull_repair.is_damaged_leftover(raw):
                repaired = True
                if pull_repair.clear_damaged_leftovers(host):
                    continue
            if sum(done for done, _ in layers.values()) > before:
                failures = 0
            failures += 1
            if not retryable or failures > len(PULL_RETRY_DELAYS):
                raise RuntimeError(friendly) from exc
            delay = PULL_RETRY_DELAYS[failures - 1]
            on_progress(
                {
                    "status": f"{friendly} Trying again in {delay:g}s…",
                    "completed": sum(done for done, _ in layers.values()),
                    "total": sum(size for _, size in layers.values()),
                    "rate": 0,
                    "retrying": True,
                }
            )
            if cancelled.wait(delay):
                raise PullCancelled() from exc


def _pull_once(
    client: Any,
    model: str,
    layers: dict[str, tuple[int, int]],
    started: float,
    on_progress: Callable[[dict], None],
    cancelled: threading.Event,
    saw: Callable[[str], None],
) -> None:
    stream = client.pull_stream(model)
    try:
        for event in stream:
            if cancelled.is_set():
                raise PullCancelled()
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            digest = event.get("digest")
            if digest and event.get("total"):
                saw(str(digest))
                layers[digest] = (int(event.get("completed") or 0), int(event["total"]))
            completed = sum(done for done, _ in layers.values())
            total = sum(size for _, size in layers.values())
            elapsed = max(time.monotonic() - started, 0.001)
            on_progress(
                {
                    "status": str(event.get("status") or ""),
                    "completed": completed,
                    "total": total,
                    "rate": completed / elapsed if completed else 0,
                }
            )
            if event.get("status") == "success":
                return
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()  # closing the connection is how Ollama is told to stop
    raise RuntimeError("Ollama closed the download before it finished")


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


def save_prefs(prefs: dict) -> None:
    try:
        path = _desktop_dir() / "window.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        _log.debug("could not save window preferences", exc_info=True)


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


RUNNING_MUTEX = "CagenticDesktopRunning"
# Seconds a quit waits for the runtime's clean-up before the process ends regardless.
SHUTDOWN_GRACE = 60.0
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
    """One window per user. A second launch asks the first to come forward, then exits.

    The running instance listens on an ephemeral loopback port and writes that port, with a
    random key, to a file only this user can read. A fixed port would collide with whatever
    else picked the same number; the key means nothing else on the machine can poke the window.
    """

    def __init__(self, on_show: Callable[[], None]) -> None:
        self._on_show = on_show
        self._path = _desktop_dir() / "instance.json"
        self._server: socket.socket | None = None
        self._key = secrets.token_hex(16)

    def signal_existing_quietly(self) -> bool:
        """True if another instance is running, without asking it to show its window."""
        return self._send("ping")

    def signal_existing(self) -> bool:
        """True if another instance answered and was asked to show itself."""
        return self._send("show")

    def _send(self, verb: str) -> bool:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            port, key = int(data["port"]), str(data["key"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0) as conn:
                conn.sendall(f"{key} {verb}\n".encode())
                conn.settimeout(2.0)
                return conn.recv(16).strip() == b"ok"
        except OSError:
            return False  # stale file from a crash: this launch takes over

    def claim(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(4)
        self._server = server
        port = server.getsockname()[1]
        try:
            self._path.write_text(json.dumps({"port": port, "key": self._key}), encoding="utf-8")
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
                    if line == f"{self._key} ping":
                        conn.sendall(b"ok\n")
                    elif line == f"{self._key} show":
                        conn.sendall(b"ok\n")
                        self._on_show()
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
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------------------ logging -----


def setup_logging() -> Path:
    """Send everything to a log file; a windowed build has no console to print to.

    stdout and stderr are pointed at it too when they are missing (pythonw, a frozen windowed
    exe) — the runtime's terminal messages would otherwise raise on the first write.
    """
    log_dir = config.config_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "desktop.log"
    try:
        if path.exists() and path.stat().st_size > 2 * 1024 * 1024:
            os.replace(path, path.with_suffix(".log.1"))
    except OSError:
        pass
    stream = open(path, "a", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115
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

    def pull_model(self, model: str) -> None:
        self._app.start_pull(str(model))

    def cancel_pull(self) -> None:
        self._app.cancel_pull()

    def open_logs(self) -> None:
        open_folder(self._app.log_path.parent)

    def check_for_updates(self) -> None:
        threading.Thread(target=self._app.updates.check_now, daemon=True).start()

    def install_update(self) -> None:
        self._app.updates.install()

    def dismiss_update(self) -> None:
        self._app.updates.dismiss()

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
        return self.autostart()

    def open_data_folder(self) -> None:
        """Settings > Data: the folder holding the config, chats and notes."""
        from . import config

        open_folder(config.config_dir())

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
        self._pull_cancel = threading.Event()
        self._pulling = False
        self._runtime: threading.Thread | None = None
        self._runtime_code: int | None = None
        self._ollama_host = "http://localhost:11434"
        self._geometry: dict[str, int] = {}
        self.tray: desktop_background.Tray | None = None
        self.background = False  # launched at sign-in: no window until something needs one
        self._quitting = False
        self._window_hidden = False
        self.updates = updater.UpdateManager(
            on_change=self._push_update_state, on_restart=self._restart_for_update
        )

    # -- the page ----------------------------------------------------------

    def _wait(self, event: threading.Event, seconds: float) -> None:
        """Wait for *event*, but not past the app's quit."""
        deadline = time.monotonic() + seconds
        while not self._stop.is_set() and time.monotonic() < deadline:
            if event.wait(0.05):
                return

    def _run_js(self, script: str, *, wait: float = 5.0, failed: str = "") -> None:
        """Run a script in the page. *failed* is what the log says when that didn't work.

        On a thread of its own, because pywebview waits for the page's answer without a limit, and
        a page being replaced or a window being closed never gives one. The start of the app runs
        on a thread the process waits for, so quitting during it left an invisible process behind.
        """
        done = threading.Event()

        def run() -> None:
            try:
                self.window.evaluate_js(script)
            except Exception:
                level = logging.WARNING if failed else logging.DEBUG
                _log.log(level, failed or "the page didn't take a script", exc_info=True)
            finally:
                done.set()

        threading.Thread(target=run, name="cagentic-page", daemon=True).start()
        self._wait(done, wait)

    def splash(self, view: str, **fields: Any) -> None:
        if self.window is None or self.gateway is not None:
            return
        self._wait(self._loaded, 10)
        payload = json.dumps({"view": view, **fields})
        self._run_js(f"window.cagenticSplash && cagenticSplash.show({payload})")

    def status(self, text: str) -> None:
        self.splash("starting", status=text)

    # -- events from the page ----------------------------------------------

    def retry(self) -> None:
        self._retry.set()

    def set_theme(self, theme: str) -> None:
        if theme == self.theme and self.prefs.get("theme") == theme:
            return
        self.theme = theme
        self.prefs["theme"] = theme
        save_prefs(self.prefs)
        self._apply_chrome()

    def start_pull(self, model: str) -> None:
        if self._pulling:
            return
        allowed = {m.id: m for m in STARTER_MODELS}
        if model not in allowed:
            return
        self._pulling = True
        self._pull_cancel.clear()
        threading.Thread(target=self._pull, args=(allowed[model],), daemon=True).start()

    def cancel_pull(self) -> None:
        self._pull_cancel.set()

    def _pull(self, model: StarterModel) -> None:
        last = [0.0]

        def progress(p: dict) -> None:
            now = time.monotonic()
            # The page needs ~7 updates a second, not hundreds. A retry notice always goes
            # through: it follows the last progress line within milliseconds, so the throttle
            # dropped it, and the screen sat frozen through the whole wait with no reason given.
            if p.get("retrying") or now - last[0] >= 0.15:
                last[0] = now
                self.splash("pulling", name=model.name, **p)

        self.splash("pulling", name=model.name, completed=0, total=0, status="Connecting…")
        try:
            pull_model(self._ollama_host, model.id, progress, self._pull_cancel)
        except PullCancelled:
            _log.info("pull of %s cancelled", model.id)
        except Exception as exc:
            _log.warning("pull of %s failed", model.id, exc_info=True)
            self.splash("error", title="The download didn't finish", detail=str(exc))
            self._pulling = False
            return
        self._pulling = False
        self._retry.set()  # back through preparation, which now finds the model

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

    def on_loaded(self) -> None:
        self._loaded.set()
        if self.gateway is not None:
            # Off the event thread: evaluate_js waits on the page, and the page is still settling.
            threading.Thread(target=self._inject_update_card, daemon=True).start()

    # -- updates -----------------------------------------------------------

    def _inject_update_card(self) -> None:
        try:
            script = _asset_path("update.js").read_text(encoding="utf-8")
        except OSError:
            _log.warning("the update card is missing", exc_info=True)
            return
        self._run_js(script, failed="could not add the update card")
        self._push_update_state(self.updates.state)

    def _push_update_state(self, state: dict) -> None:
        if self.window is None or self.gateway is None:
            return
        self._run_js(
            f"window.cagenticUpdate && cagenticUpdate.render({json.dumps(state)})",
            failed="could not update the update card",
        )
        if state.get("step") == "available" and self._window_hidden and self.tray is not None:
            self.tray.notify(f"Cagentic {state.get('version')} is available. Open it to update.")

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
        self.quit()

    def on_resized(self, width: int, height: int) -> None:
        self._geometry.update(width=int(width), height=int(height))

    def on_moved(self, x: int, y: int) -> None:
        self._geometry.update(x=int(x), y=int(y))

    def on_closing(self) -> bool:
        """Closing the window hides it while the tray can bring it back; Quit is in the tray.

        Returning False cancels the close. The hide itself runs on another thread because
        this handler runs inside WinForms' own closing event.
        """
        if self._quitting or self.tray is None or not self.tray.running:
            return True
        self._remember_geometry()
        threading.Thread(target=self._hide, name="cagentic-hide", daemon=True).start()
        if not self.prefs.get("tray_hint_shown"):
            # Once, the first time: a window that vanishes without a word reads as a crash.
            self.prefs["tray_hint_shown"] = True
            save_prefs(self.prefs)
            where = "menu bar" if sys.platform == "darwin" else "tray"
            self.tray.notify(
                "Cagentic is still running, so routines and the browser extension keep "
                f"working. Open or quit it from the {where} icon."
            )
        return False

    def _hide(self) -> None:
        self._window_hidden = True
        try:
            self.window.hide()
        except Exception:
            _log.debug("could not hide the window", exc_info=True)
        if sys.platform == "darwin":
            # Out of the Dock while hidden, as a tray app leaves the Windows taskbar.
            from . import desktop_macos

            desktop_macos.set_dock_visible(False)

    def quit(self) -> None:
        """Quit for real: from the tray menu, which is the only Quit while the tray runs."""
        self._quitting = True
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

    def _remember_geometry(self) -> None:
        if self._geometry:
            self.prefs.update(self._geometry)
        save_prefs(self.prefs)

    def on_closed(self) -> None:
        self._remember_geometry()
        if self.tray is not None:
            self.tray.stop()
        self._end()

    def _end(self) -> None:
        """Tell everything that is running or waiting to come to an end."""
        self._pull_cancel.set()
        self._stop.set()
        self._watch_over.set()
        self._retry.set()

    def bring_forward(self) -> None:
        window = self.window
        if window is None:
            return
        self._window_hidden = False
        if sys.platform == "darwin":
            from . import desktop_macos

            desktop_macos.set_dock_visible(True)
        try:
            window.show()
            window.restore()
            # Toggling on-top is the portable way to take focus from the window that has it.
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
        try:
            while not self._stop.is_set():
                model = self._prepare()
                if self._stop.is_set():
                    return
                if model is None and self.background:
                    # A setup screen is up (Ollama missing, no model); in a sign-in launch
                    # nobody would see it, so this is the moment the window has to appear.
                    self.background = False
                    self.bring_forward()
                if model is not None:
                    self._run(model)
                    if self.gateway is not None or self._stop.is_set():
                        return
                self._retry.wait()
                self._retry.clear()
        except Exception as exc:  # never leave a frozen splash behind
            _log.exception("desktop boot failed")
            self.splash("error", detail=str(exc))

    def _prepare(self) -> str | None:
        """The model to start with, or None after putting a setup screen up."""
        from .ollama_client import OllamaClient, OllamaError
        from .providers import parse_model

        with self._try_lock:
            self._watch_over.set()
            self._retry.clear()
        cfg = config.load()
        configured = os.environ.get("CAGENTIC_MODEL") or cfg.get("model")
        configured = configured.strip() if isinstance(configured, str) else ""
        if configured and parse_model(configured)[0] != "ollama":
            return configured  # a cloud model: nothing local to check

        host = os.environ.get("OLLAMA_HOST") or cfg.get("host") or self._ollama_host
        client = OllamaClient(str(host))
        self._ollama_host = client.host
        self.status("Looking for Ollama…")
        models: list[dict] | None
        try:
            models = client.list_models_detailed()
        except OllamaError:
            models = None
            command = ollama_launch_command() if _is_local_host(client.host) else None
            if command and start_ollama(command):
                self.status("Starting Ollama…")
                deadline = time.monotonic() + 25
                while models is None and time.monotonic() < deadline and not self._stop.is_set():
                    time.sleep(1.0)
                    try:
                        models = client.list_models_detailed()
                    except OllamaError:
                        models = None
            if models is None:
                self._show_ollama_missing(client.host, installed=command is not None)
                self._watch_for_ollama(client)
                return None

        if configured:
            return configured
        chosen = pick_installed_model(models, lambda model: _cant_run(client, model))
        if chosen is None:
            starters = starter_models(total_memory_gb())
            self.splash("models", models=[m.__dict__ for m in starters])
            return None
        cfg["model"] = chosen
        try:
            config.save(cfg)
        except (OSError, TypeError, ValueError):
            _log.warning("could not save the chosen model", exc_info=True)
        _log.info("no model configured; using installed %s", chosen)
        return chosen

    def _show_ollama_missing(self, host: str, *, installed: bool) -> None:
        if not _is_local_host(host):
            self.splash(
                "ollama",
                title="Can't reach Ollama",
                detail=f"Cagentic is set to use Ollama at {host}, which isn't answering.",
            )
        elif installed:
            self.splash(
                "ollama",
                title="Ollama didn't start",
                detail="Ollama is installed but isn't responding. Open it from the Start menu, "
                "or reinstall it, and Cagentic will continue on its own.",
            )
        else:
            self.splash("ollama")

    def _watch_for_ollama(self, client: Any) -> None:
        """Poll while the setup screen is up, so installing Ollama is all it takes to move on.

        Each watcher belongs to one screen and ends with it (`_prepare`). They used to run on: after
        three presses of "Try again" four of them found Ollama, each moved the start on, and the
        last ones did it over the list of models or a running download.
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
            on_gateway=self._on_gateway,
            stop_event=self._stop,
        )
        try:
            self._runtime_code = cli._run_runtime(options)
        except SystemExit as exc:
            self._runtime_code = exc.code if isinstance(exc.code, int) else 1
        except Exception as exc:
            _log.exception("runtime crashed")
            self._runtime_code = 1
            if self.gateway is None:
                self.splash("error", detail=str(exc))
            return
        if self.gateway is None and not self._stop.is_set():
            self.splash(
                "error",
                detail="The assistant stopped before it was ready. The log has the details.",
            )

    def _on_gateway(self, gateway: Any) -> None:
        # 127.0.0.1 rather than the gateway's own localhost URL: on Windows "localhost" can try
        # ::1 first, and the gateway binds IPv4 — a second of nothing on every launch.
        url = f"http://127.0.0.1:{gateway.port}/?shell=desktop"
        self._run_js("window.cagenticSplash && cagenticSplash.leave()", wait=1.0)
        time.sleep(0.28)  # the splash's fade-out
        # WKWebView holds the scripts pywebview runs to the page's Content-Security-Policy, and
        # pywebview needs eval: evaluate_js wraps every script in eval(), and window.pywebview.api
        # is built with new Function. Under the gateway's plain "script-src 'self'" the Mac app
        # never got its update card or Settings > Updates row (0.5.0 never offered 0.6.0), and
        # every Settings button that calls back into the app was dead. WebView2 lets the
        # embedder's eval through, so Windows keeps the strict policy.
        if sys.platform == "darwin":
            gateway.desktop_shell_eval = True
        self.gateway = gateway
        _log.info("gateway ready on port %s", gateway.port)
        self.window.load_url(url)
        self.updates.start()


def _show_fatal(message: str) -> None:
    """A last-resort message when there is no window to show it in."""
    _log.error(message)
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "Cagentic", 0x10)  # type: ignore[attr-defined]
            return
        except Exception:
            pass
    print(message, file=sys.__stderr__ or sys.stderr)


def self_test() -> int:
    """Check a build without opening a window: assets are present and a gateway serves them.

    What the Windows build job runs against the frozen exe — the failures a packager introduces
    (a data file left out, a module not collected) all show up here, and none need a display.
    """
    import tempfile
    import urllib.request

    failures = []
    for name in ("splash.html", "cagentic.png", "cagentic.ico", "menubar.png"):
        if not _asset_path(name).is_file():
            failures.append(f"missing desktop asset {name}")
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

    if sys.platform == "darwin":
        # The Cocoa side a packager can lose: pywebview's backend, pystray's macOS backend
        # (picked by name at import), and the app-delegate hooks that make Cmd+Q quit.
        try:
            from webview.platforms import cocoa  # noqa: F401

            from . import desktop_macos

            if not desktop_macos.install_app_hooks(on_quit=lambda: None, on_reopen=lambda: None):
                failures.append("the macOS app hooks (Cmd+Q, Dock reopen) did not install")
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

    tmp = Path(tempfile.mkdtemp(prefix="cagentic-selftest-"))
    os.environ["XDG_CONFIG_HOME"] = str(tmp / "config")
    (tmp / "work").mkdir()
    os.environ["CAGENTIC_WORKSPACE_ROOTS"] = str(tmp / "work")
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
            for path in ("/", "/app.css", "/app.js", "/favicon.svg"):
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
        # Unloading the model, stopping Magnitude, MCP servers and the browser bridge. Each has
        # a time limit of its own.
        app._runtime.join(SHUTDOWN_GRACE)
    others = [t for t in threading.enumerate() if not t.daemon and t is not threading.main_thread()]
    deadline = time.monotonic() + 2
    for thread in others:
        thread.join(max(0.0, deadline - time.monotonic()))
    stuck = [thread.name for thread in others if thread.is_alive()]
    if stuck:
        _log.info("ending the process; still waiting: %s", ", ".join(stuck))
        atexit._run_exitfuncs()
        logging.shutdown()
        os._exit(0)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    log_path = setup_logging()
    if "--self-test" in args:
        return self_test()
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

    app = DesktopApp(log_path)
    app.background = background
    app._window_hidden = background and desktop_background.tray_supported()
    instance = SingleInstance(on_show=app.bring_forward)
    if background and instance.signal_existing_quietly():
        return 0  # a sign-in launch while Cagentic is already running: nothing to do
    if instance.signal_existing():
        _log.info("another window is already open; brought it forward")
        return 0
    instance.claim()
    _hold_running_mutex()
    # After the single-instance check, so only the copy that actually runs rewrites it.
    desktop_background.repair_autostart()

    prefs = app.prefs
    width = max(int(prefs.get("width") or 1280), 760)
    height = max(int(prefs.get("height") or 840), 520)
    # A saved position is only reused when it still names somewhere on a screen; a monitor
    # that was unplugged would otherwise open the window out of reach.
    x, y = prefs.get("x"), prefs.get("y")
    if not (isinstance(x, int) and isinstance(y, int) and -50 < x < 10000 and -50 < y < 10000):
        x = y = None

    splash_url = splash_page_url(app.theme)
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        "Cagentic",
        url=splash_url,
        js_api=DesktopApi(app),
        width=width,
        height=height,
        x=x,
        y=y,
        min_size=(760, 520),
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
        )
        if tray.start():
            app.tray = tray
    if mac_app:
        from . import desktop_macos

        # Cmd+Q quits (rather than hiding like the close button) and a Dock click reopens.
        desktop_macos.install_app_hooks(on_quit=app.quit, on_reopen=app.bring_forward)
        if app._window_hidden:
            desktop_macos.set_dock_visible(False)

    storage = _desktop_dir() / "webview"
    # Named outright on Windows so a machine without WebView2 fails loudly below rather than
    # quietly rendering the app in a legacy engine it was never built for.
    gui: Any = "edgechromium" if sys.platform == "win32" else None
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
        if sys.platform == "win32":
            _show_fatal(
                "Cagentic couldn't open its window. It needs the Microsoft Edge WebView2 "
                "Runtime, which comes with Windows 11 and most Windows 10 updates.\n\n"
                f"Install it from {WEBVIEW2_DOWNLOAD_URL} and try again.\n\n({exc})"
            )
        else:
            _show_fatal(f"Cagentic couldn't open its window: {exc}")
        return 1
    finally:
        app.on_closed()
        instance.release()

    _leave(app)
    return 0


if __name__ == "__main__":
    sys.exit(main())
