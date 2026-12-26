"""Keeping the desktop app alive without its window: the tray icon and starting at sign-in.

Closing the window hides it; Cagentic keeps running behind a tray icon, so the gateway stays up
for the Chrome extension and paired phones, routines fire, and the next open is instant. Quit is
in the tray menu. This is what makes the app a resident application rather than a launcher
around a web server, and it is Cagentic's only always-on mode: there is no standalone gateway
or login service.

The tray is pystray (part of the `desktop` extra, never the core install). On a Mac it is the
menu-bar icon, and it can't run its own loop there: pywebview's Cocoa loop owns the main thread.
So on macOS the icon is made on the main thread before pywebview starts and shares that loop
(pystray's detached mode; `desktop_macos.py` has the rest of the Mac behaviour). Where no tray
can run at all — a Linux desktop without one — the app falls back to quitting on close, which is
the honest behaviour when there is nowhere to reopen it from.

Starting at sign-in is a per-user registry Run entry on Windows, a LaunchAgent on macOS and an
XDG autostart file on Linux: all three are what the OS's own startup settings list and let the
person switch off (macOS shows the LaunchAgent under Login Items), unlike a scheduled task or a
service hidden from them. The LaunchAgent rather than Apple's SMAppService because SMAppService
wants a Developer ID-signed app and the Mac build ships unsigned for now. It launches with
`--background`, which starts the gateway without showing the window.
"""

from __future__ import annotations

import functools
import logging
import os
import plistlib
import shlex
import sys
import threading
from pathlib import Path
from typing import Any, Callable

_log = logging.getLogger("cagentic.desktop")

AUTOSTART_NAME = "Cagentic"
BACKGROUND_FLAG = "--background"
_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
# Task Manager and Windows' Settings leave a Run entry where it is and note here that it is off.
_APPROVED_KEY = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"
LAUNCH_AGENT_LABEL = "app.cagentic.desktop"


# ------------------------------------------------------------------------------ autostart ---


def launch_command() -> list[str]:
    """How to start this app again, hidden — the frozen exe, or this interpreter from source."""
    if getattr(sys, "frozen", False):
        return [sys.executable, BACKGROUND_FLAG]
    python = Path(sys.executable)
    if sys.platform == "win32":
        # pythonw: python.exe would open a console window at every sign-in.
        windowless = python.with_name("pythonw.exe")
        if windowless.is_file():
            python = windowless
    return [str(python), "-m", "cagentic.desktop", BACKGROUND_FLAG]


def _windows_command_line(args: list[str]) -> str:
    return " ".join(f'"{a}"' if " " in a or not a else a for a in args)


def _xdg_autostart_file() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "autostart" / "cagentic.desktop"


def _launch_agent_file() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"


def launch_agent(args: list[str]) -> bytes:
    """The LaunchAgent that starts Cagentic at login. Runs once (no KeepAlive): quitting from the
    menu bar means quit, not "launchd, bring it back"."""
    return plistlib.dumps(
        {
            "Label": LAUNCH_AGENT_LABEL,
            "ProgramArguments": args,
            "RunAtLoad": True,
            "ProcessType": "Interactive",
            # Ollama, started by the app, lives on after the app quits; without this launchd
            # would clean it up along with the job.
            "AbandonProcessGroup": True,
        }
    )


def _translocated() -> bool:
    # A Mac app run straight from Downloads lives at a random path that changes per launch.
    return "/AppTranslocation/" in sys.executable


def autostart_supported() -> bool:
    if sys.platform == "darwin":
        return not _translocated()
    return sys.platform == "win32" or sys.platform.startswith("linux")


def _windows_value(key_name: str) -> Any:
    """What Windows' registry has under Cagentic's name in one of the two keys; None for nothing."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_name) as key:  # type: ignore[attr-defined]
            return winreg.QueryValueEx(key, AUTOSTART_NAME)[0]  # type: ignore[attr-defined]
    except OSError:
        return None


def _delete_windows_value(key_name: str) -> None:
    import winreg

    try:
        with winreg.OpenKey(  # type: ignore[attr-defined]
            winreg.HKEY_CURRENT_USER,  # type: ignore[attr-defined]
            key_name,
            0,
            winreg.KEY_SET_VALUE,  # type: ignore[attr-defined]
        ) as key:
            winreg.DeleteValue(key, AUTOSTART_NAME)  # type: ignore[attr-defined]
    except FileNotFoundError:
        pass


def _write_run_value() -> None:
    import winreg

    # Created if need be: an account in which nothing has ever started with Windows has no such key.
    with winreg.CreateKeyEx(  # type: ignore[attr-defined]
        winreg.HKEY_CURRENT_USER,  # type: ignore[attr-defined]
        _RUN_KEY,
        0,
        winreg.KEY_SET_VALUE,  # type: ignore[attr-defined]
    ) as key:
        command = _windows_command_line(launch_command())
        winreg.SetValueEx(key, AUTOSTART_NAME, 0, winreg.REG_SZ, command)  # type: ignore[attr-defined]


def autostart_enabled() -> bool:
    if sys.platform == "win32":
        if _windows_value(_RUN_KEY) is None:
            return False
        # Switched off in Task Manager, it used to be shown as on, and turning it off and on again
        # changed nothing. An odd first byte is off.
        approved = _windows_value(_APPROVED_KEY)
        return not (isinstance(approved, bytes) and approved and approved[0] & 1)
    if sys.platform.startswith("linux"):
        return _xdg_autostart_file().is_file()
    if sys.platform == "darwin":
        return _launch_agent_file().is_file()
    return False


def set_autostart(enabled: bool) -> bool:
    """Turn starting at sign-in on or off. True if the change took."""
    try:
        if sys.platform == "win32":
            if enabled:
                _write_run_value()
            else:
                _delete_windows_value(_RUN_KEY)
            # Either way it is the person's newest word on it, and without a note it is on.
            _delete_windows_value(_APPROVED_KEY)
            return True
        if sys.platform.startswith("linux"):
            path = _xdg_autostart_file()
            if enabled:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Name=Cagentic\n"
                    "Comment=Your local AI assistant, ready in the tray\n"
                    f"Exec={shlex.join(launch_command())}\n"
                    "X-GNOME-Autostart-enabled=true\n",
                    encoding="utf-8",
                )
            else:
                path.unlink(missing_ok=True)
            return True
        if sys.platform == "darwin":
            path = _launch_agent_file()
            if enabled:
                if _translocated():
                    return False  # the path would be gone by the next login
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(launch_agent(launch_command()))
            else:
                path.unlink(missing_ok=True)
            return True
    except OSError:
        _log.warning("could not change start-at-sign-in", exc_info=True)
    return False


def _stored_command() -> str | None:
    """What the sign-in entry launches now, in the form set_autostart writes it; None if off."""
    try:
        if sys.platform == "win32":
            value = _windows_value(_RUN_KEY)
            return None if value is None else str(value)
        if sys.platform.startswith("linux"):
            path = _xdg_autostart_file()
            if not path.is_file():
                return None
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("Exec="):
                    return line[len("Exec=") :]
            return ""
        if sys.platform == "darwin":
            path = _launch_agent_file()
            if not path.is_file():
                return None
            args = plistlib.loads(path.read_bytes()).get("ProgramArguments") or []
            return shlex.join(str(a) for a in args)
    except (OSError, ValueError):
        pass
    return None


def _expected_command() -> str:
    args = launch_command()
    return _windows_command_line(args) if sys.platform == "win32" else shlex.join(args)


def repair_autostart() -> bool:
    """Point an existing sign-in entry back at this app if it names another copy. True if fixed.

    The entry holds a full path, and nothing rewrote it when that path stopped being this app:
    a run from source writes the venv's pythonw, a Mac app dragged somewhere else leaves the
    LaunchAgent on the old bundle, an uninstall-then-reinstall elsewhere leaves the old exe.
    Sign-in then starts the wrong copy or a file that is gone (a "might have been moved or
    deleted" report on Windows, Dec 2026, is what sent us looking), while the toggle still shows
    on because it only asks whether an entry exists. Only the packaged app repairs: a source checkout opened once must
    not take sign-in away from the installed app. Off stays off, in Task Manager as well; this
    never turns it on.
    """
    if not getattr(sys, "frozen", False) or not autostart_supported():
        return False
    stored = _stored_command()
    if stored is None:
        return False
    expected = _expected_command()
    same = (
        stored.casefold() == expected.casefold() if sys.platform == "win32" else stored == expected
    )
    if same:
        return False
    _log.info("start-at-sign-in pointed at %r; pointing it at this app", stored)
    if sys.platform != "win32":
        return set_autostart(True)
    try:
        _write_run_value()
        return True
    except OSError:
        _log.warning("could not repair start-at-sign-in", exc_info=True)
        return False


# ------------------------------------------------------------------------------ the tray ----


def tray_supported() -> bool:
    """Whether a tray icon can run alongside the window on this platform."""
    try:
        import pystray  # noqa: F401
    except Exception:  # ImportError, or an X11/appindicator failure on import
        return False
    return True


class Tray:
    """The tray icon and its menu. Every callback runs off the GUI thread."""

    def __init__(
        self,
        icon_path: Path,
        on_open: Callable[[], None],
        on_quit: Callable[[], None],
        on_check_updates: Callable[[], None] | None = None,
        on_install_cli: Callable[[], None] | None = None,
        on_session_end: Callable[[], None] = lambda: None,
    ) -> None:
        self._icon_path = icon_path
        self._on_open = on_open
        self._on_quit = on_quit
        self._on_check_updates = on_check_updates
        self._on_install_cli = on_install_cli
        self._on_session_end = on_session_end
        self._clicked = on_open  # what a click on the last message does (Windows)
        self._stopped = threading.Event()
        # Messages for when Windows has taken the icon; it shows none before. None: it has.
        self._held: list[tuple] | None = [] if sys.platform == "win32" else None
        self._holding = threading.Lock()
        self._icon: Any = None
        self._detached = sys.platform == "darwin"

    def start(self) -> bool:
        try:
            import pystray
            from PIL import Image

            image = Image.open(self._icon_path)
            menu = pystray.Menu(
                # default=True: what a double-click on the icon does, and the bold entry.
                pystray.MenuItem("Open Cagentic", self._open, default=True),
                pystray.MenuItem(
                    # Each OS's own words for it.
                    "Open at Login" if sys.platform == "darwin" else "Start when I sign in",
                    self._toggle_autostart,
                    checked=lambda item: autostart_enabled(),
                    visible=autostart_supported(),
                ),
                pystray.MenuItem(
                    "Check for updates",
                    self._check_updates,
                    visible=self._on_check_updates is not None,
                ),
                pystray.MenuItem(
                    "Install terminal command",
                    self._install_cli,
                    visible=self._on_install_cli is not None,
                ),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit Cagentic", self._quit),
            )
            if self._detached:
                # macOS: on the main thread, before webview.start(), sharing pywebview's
                # NSApplication — see the module docstring.
                from . import desktop_macos

                self._icon = pystray.Icon(
                    "cagentic",
                    image,
                    "Cagentic",
                    menu,
                    darwin_nsapplication=desktop_macos.shared_application(),
                )
                # A setup that does nothing: the default one shows the icon from another
                # thread, and AppKit wants the status item touched on the main thread only.
                self._icon.run_detached(setup=lambda icon: None)
                self._icon.visible = True
                try:
                    # A template image: macOS draws it black or white to suit the menu bar,
                    # as it does every other menu-bar icon. menubar.png is the glyph alone.
                    self._icon._icon_image.setTemplate_(True)
                except Exception:
                    _log.debug("menu-bar icon left as a plain image", exc_info=True)
                return True
            self._icon = icon = pystray.Icon("cagentic", image, "Cagentic", menu)
            setup: Callable[[Any], None] | None = None
            if sys.platform == "win32":
                from . import desktop_windows

                desktop_windows.teach_tray_icon(icon, self._on_session_end, self._message_clicked)
                icon._icon_handle = desktop_windows.small_icon(self._icon_path.with_suffix(".ico"))
                gone = self._stopped = threading.Event()

                def setup(icon: Any) -> None:
                    if desktop_windows.show_tray_icon(icon, gone):
                        self._came_up()

            threading.Thread(
                target=icon.run, args=(setup,), name="cagentic-tray", daemon=True
            ).start()
            return True
        except Exception:
            _log.warning("tray icon unavailable; closing the window will quit", exc_info=True)
            self._icon = None
            return False

    @property
    def running(self) -> bool:
        return self._icon is not None

    def notify(
        self, message: str, title: str = "Cagentic", clicked: Callable[[], None] | None = None
    ) -> None:
        """Show a message of the system. A click on it opens the app, or does *clicked*; not on
        Linux, where pystray doesn't hear of it."""
        with self._holding:
            if self._held is not None:
                self._held.append((message, title, clicked))
                return
        self._clicked = clicked or self._on_open
        try:
            if self._icon is not None:
                if sys.platform == "win32":
                    from .desktop_windows import message_fits

                    message, title = message_fits(message, 255), message_fits(title, 63)
                show = functools.partial(self._icon.notify, message, title)
                if sys.platform == "darwin":
                    from . import desktop_macos

                    desktop_macos.notify(title, message, self._clicked, show)
                else:
                    show()
        except Exception:
            _log.warning("could not show a message at the tray icon", exc_info=True)

    def _came_up(self) -> None:
        """Right after sign-in that takes a while, and the first reminders of the day were lost."""
        with self._holding:
            held, self._held = self._held, None
        for message in held or ():
            self.notify(*message)

    def _message_clicked(self) -> None:
        # Not here: the icon's window answers nobody until this returns.
        threading.Thread(target=self._clicked, name="cagentic-tray-action", daemon=True).start()

    def refresh(self) -> None:
        """Draw the menu again after something it shows was changed elsewhere."""
        icon = self._icon
        if icon is None:
            return
        try:
            if self._detached:
                from . import desktop_macos

                desktop_macos.on_main_thread(icon.update_menu)
            else:
                icon.update_menu()
        except Exception:
            _log.debug("could not refresh the tray menu", exc_info=True)

    def stop(self) -> None:
        self._stopped.set()
        icon, self._icon = self._icon, None
        if icon is None:
            return
        try:
            if self._detached:
                # Never icon.stop() here: in detached mode it stops the shared NSApplication,
                # which is pywebview's loop. Taking the icon out of the menu bar is enough.
                from . import desktop_macos

                desktop_macos.on_main_thread(setattr, icon, "visible", False)
            else:
                icon.stop()
        except Exception:
            _log.debug("tray stop failed", exc_info=True)

    def _dispatch(self, func: Callable[[], None]) -> None:
        """Menu callbacks run on the main thread on macOS; keep that thread free for Cocoa."""
        if self._detached:
            threading.Thread(target=func, name="cagentic-tray-action", daemon=True).start()
        else:
            func()

    def _open(self, icon: Any = None, item: Any = None) -> None:
        self._dispatch(self._on_open)

    def _toggle_autostart(self, icon: Any = None, item: Any = None) -> None:
        set_autostart(not autostart_enabled())
        if self._detached and self._icon is not None:
            # The checkmark is drawn when the macOS menu is built, so rebuild it.
            self._icon.update_menu()

    def _check_updates(self, icon: Any = None, item: Any = None) -> None:
        if self._on_check_updates is not None:
            self._dispatch(self._on_check_updates)

    def _install_cli(self, icon: Any = None, item: Any = None) -> None:
        if self._on_install_cli is not None:
            self._dispatch(self._on_install_cli)

    def _quit(self, icon: Any = None, item: Any = None) -> None:
        # On every system: it may ask first, and the icon would be dead until that is answered.
        threading.Thread(target=self._on_quit, name="cagentic-quit", daemon=True).start()
