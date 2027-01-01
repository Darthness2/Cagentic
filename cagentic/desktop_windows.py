"""The parts of the desktop app that only make sense on Windows: what pywebview and pystray leave
to the program there.

pywebview draws the window with WinForms and the page in it with WebView2, pystray the tray icon
with a window of its own, and neither knows of the other or of what Windows asks of an app that
lives in the tray:

- sharp text on a display set to 125 % or more, which has to be asked for before the first window
  of the process, and pystray's comes before pywebview's;
- a window that comes back the way it was: at a place that is on a screen today, in full view, and
  filling the screen if it did;
- a computer that doesn't fall asleep in the middle of a download;
- a page that can be right-clicked and made larger, and that comes back when its process ends;
- a tray icon that is really there after sign-in, that lets Windows end, and whose messages do
  something when they are clicked.

The trade: this talks to Windows directly, through ctypes (and to WebView2 through the .NET that
pywebview has loaded) and without the two libraries' help, so each function is small and best
effort. What Windows refuses is logged and left; nothing in here may keep the app from opening,
working or quitting. Everywhere else the functions do nothing.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

_log = logging.getLogger("cagentic.desktop")


def _dll(name: str) -> Any:
    """A Windows library, with function objects of our own: `ctypes.windll` is shared with pystray
    and pywebview, which give its functions the argument types they need."""
    return ctypes.WinDLL(name, use_last_error=True)  # type: ignore[attr-defined]


def library_folder() -> str:
    """The folder that programs started from here would look for their libraries in, or ""."""
    folder = ctypes.create_unicode_buffer(1024)
    _dll("kernel32").GetDllDirectoryW(len(folder), folder)
    return folder.value


def stay_awake(on: bool) -> None:
    """Whether Windows leaves out sending the computer to sleep because nobody touches it.

    That goes for the thread that asks, until it asks again or ends. The screen turns off as
    always, and whoever chooses "Sleep" gets it.
    """
    if sys.platform == "win32":
        try:
            state = 0x80000001 if on else 0x80000000  # ES_CONTINUOUS, with ES_SYSTEM_REQUIRED
            _dll("kernel32").SetThreadExecutionState(wintypes.DWORD(state))
        except (AttributeError, OSError):
            _log.debug("could not tell Windows about sleep", exc_info=True)


# ---------------------------------------------------------------------------- the window ----


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class _Placement(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.UINT),
        ("flags", wintypes.UINT),
        ("showCmd", wintypes.UINT),
        ("ptMinPosition", wintypes.POINT),
        ("ptMaxPosition", wintypes.POINT),
        ("rcNormalPosition", wintypes.RECT),
    ]


def be_dpi_aware() -> None:
    """Have Windows leave the app's pixels alone, instead of enlarging a small picture of it.

    pywebview asks for the same, but by then the tray icon has made its windows, and once a
    process has a window it is too late.
    """
    if sys.platform == "win32":
        try:
            _dll("user32").SetProcessDPIAware()
        except (AttributeError, OSError):
            _log.debug("no DPI awareness", exc_info=True)


def work_area(x: int | None, y: int | None, width: int) -> tuple[int, int, int, int] | None:
    """Left, top, right and bottom of the screen that has a window's title bar on it, without the
    taskbar; of the main screen, when none has. None where that can't be told.

    In pywebview's pixels, as the place and size of the window are: Windows' divided by the scale.
    """
    if sys.platform != "win32":
        return None
    try:
        user32 = _dll("user32")
        user32.MonitorFromRect.restype = user32.MonitorFromPoint.restype = ctypes.c_void_p
        scale = (user32.GetDpiForSystem() or 96) / 96
        monitor = None
        if x is not None and y is not None:
            bar = wintypes.RECT(*(int(v * scale) for v in (x, y, x + width, y + 30)))
            monitor = user32.MonitorFromRect(ctypes.byref(bar), 0)  # MONITOR_DEFAULTTONULL
        if not monitor:
            monitor = user32.MonitorFromPoint(wintypes.POINT(0, 0), 1)  # MONITOR_DEFAULTTOPRIMARY
        info = _MonitorInfo(cbSize=ctypes.sizeof(_MonitorInfo))
        if not user32.GetMonitorInfoW(ctypes.c_void_p(monitor), ctypes.byref(info)):
            return None
        work = info.rcWork
        left, top = int(work.left / scale), int(work.top / scale)
        return left, top, int(work.right / scale), int(work.bottom / scale)
    except (AttributeError, OSError):
        _log.debug("can't tell where the screens are", exc_info=True)
        return None


def shape(hwnd: int) -> str:
    """Whether a window is "normal", "maximized" or "minimized", hidden or not; "" if unknown."""
    if sys.platform != "win32" or not hwnd:
        return ""
    user32 = _dll("user32")
    if user32.IsIconic(ctypes.c_void_p(hwnd)):
        return "minimized"
    return "maximized" if user32.IsZoomed(ctypes.c_void_p(hwnd)) else "normal"


def unminimise(hwnd: int) -> None:
    """Back from the taskbar to what it was before, which may be filling the screen."""
    if sys.platform == "win32" and hwnd:
        _dll("user32").ShowWindow(ctypes.c_void_p(hwnd), 9)  # SW_RESTORE


def bring_into_view(hwnd: int) -> None:
    """Put a window back on a screen when the one it was on is gone.

    Windows does that by itself, but not for a hidden window. Cagentic in the tray and the second
    screen unplugged: "Open Cagentic" opened it where nobody could see it.
    """
    window, place = ctypes.c_void_p(hwnd), _Placement(length=ctypes.sizeof(_Placement))
    try:
        user32 = _dll("user32")
        user32.MonitorFromWindow.restype = ctypes.c_void_p
        if hwnd and not user32.MonitorFromWindow(window, 0):  # MONITOR_DEFAULTTONULL
            if user32.GetWindowPlacement(window, ctypes.byref(place)):
                user32.SetWindowPlacement(window, ctypes.byref(place))  # moves what no screen shows
    except (AttributeError, OSError):
        _log.debug("could not see to it that the window is on a screen", exc_info=True)


def hand_over_focus() -> None:
    """Let the Cagentic that is running take the keyboard with its window.

    Windows gives that right to the program the person has just started, which is this launch and
    not the one whose window comes up: it came up behind the keyboard, and what was typed went on
    into the window used before.
    """
    if sys.platform == "win32":
        try:
            _dll("user32").AllowSetForegroundWindow(wintypes.DWORD(0xFFFFFFFF))  # ASFW_ANY
        except (AttributeError, OSError):
            _log.debug("could not hand over the focus", exc_info=True)


# ------------------------------------------------------------------------------ the page ----

# What a right click offers, by the names WebView2 gives its entries: Edge's English labels.
# pywebview turns the whole menu off, as the rest of it is a browser's (Back, Refresh, Save as,
# Print), and with it went pasting with the mouse and the suggestions for a misspelt word.
MENU = frozenset(
    "undo redo cut copy paste pasteAsPlainText pasteAndMatchStyle selectAll emoji spellCheck "
    "addToDictionary copyLink copyLinkAddress copyLinkLocation copyImage saveImageAs".split()
)
ZOOMS = (0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)  # a browser's steps


def menu_leaves_out(
    entries: list[tuple[str, str]], stays: Callable[[str], bool] = MENU.__contains__
) -> list[int]:
    """Which of the menu's (name, kind) go, and with them the lines that then divide nothing."""
    out: list[int] = []
    line: int | None = None  # a line that has nothing below it so far
    begun = False
    for i, (name, kind) in enumerate(entries):
        if kind != "Separator" and stays(name):
            begun, line = True, None
        elif kind == "Separator" and begun and line is None:
            line = i
        else:
            out.append(i)
    return sorted(out if line is None else [*out, line])


def _on_menu(sender: Any, args: Any) -> None:
    try:
        menu = args.MenuItems
        entries = [(str(menu[i].Name), str(menu[i].Kind)) for i in range(menu.Count)]
        out = menu_leaves_out(entries)
        for i in reversed(out):
            menu.RemoveAt(i)
        args.Handled = len(out) == len(entries)  # else an empty box appears
    except Exception:
        _log.warning("no menu for a right click", exc_info=True)
        args.Handled = True


def _in_window(form: Any, do: Callable[[], None]) -> None:
    """Run it where WinForms and WebView2 want to be talked to: on the window's own thread."""
    from System import Func, Type  # .NET's, which pywebview has loaded

    form.Invoke(Func[Type](do))


def take_the_front(form: Any) -> None:
    """Above every other window and at once down again, which leaves it in front of them.

    On the window's own thread. pywebview does it on the thread that asks, and pythonnet doesn't
    let go of Python's lock while a property is set: Windows then waits for the window's thread,
    and that one, just told that its window is the active one now, waits for the lock. The whole
    app stands still for good, with everything the gateway was doing.
    """

    def up_and_down() -> None:
        form.TopMost = True
        form.TopMost = False

    _in_window(form, up_and_down)


def watch_browser(form: Any, on_failed: Callable[[str], None]) -> None:
    """WebView2 comes up by itself once the window is made; *on_failed* hears why it didn't.
    pywebview only writes that down, and the window stays empty."""

    def on_completed(sender: Any, args: Any) -> None:
        if not args.IsSuccess:
            on_failed(str(args.InitializationException.Message).strip())

    try:
        form.browser.webview.CoreWebView2InitializationCompleted += on_completed
    except Exception:
        _log.warning("could not watch the window's browser", exc_info=True)


def set_up_page(form: Any, zoom: float, on_lost: Callable[[], None]) -> None:
    """What pywebview leaves out of the browser in its window. WebView2 looks at it when a page is
    opened, so this comes before the app's. *on_lost* is called when nothing will show any more."""
    view = form.browser.webview

    def on_failed(sender: Any, args: Any) -> None:
        kind = str(args.ProcessFailedKind)
        _log.warning("a process of the window's browser ended: %s", kind)
        if kind == "RenderProcessExited":
            sender.Reload()  # or an error page stays, in a window without a button to reload it
        elif kind == "BrowserProcessExited":
            on_lost()

    def on_permission(sender: Any, args: Any) -> None:
        # Voice chat. The page asks for the microphone when its button is pressed, and WebView2 then
        # asked as well whether "127.0.0.1:8700" may have it. Windows' own switch still counts.
        try:
            own = urlparse(str(args.Uri)).hostname in ("127.0.0.1", "localhost")
            if own and str(args.PermissionKind) == "Microphone":
                args.State = type(args.State).Allow
        except Exception:
            _log.warning("could not answer the question about the microphone", exc_info=True)

    def set_up() -> None:
        core = view.CoreWebView2
        core.PermissionRequested += on_permission
        core.ProcessFailed += on_failed
        core.ContextMenuRequested += _on_menu
        core.Settings.AreDefaultContextMenusEnabled = True
        view.ZoomFactor = zoom

    try:
        _in_window(form, set_up)
    except Exception:
        _log.warning("could not set up the window's browser", exc_info=True)


def forget_the_start(form: Any) -> None:
    """Leave no way back from the app's page to the start screen, which would then say
    "Starting…" for ever: not by a swipe on the touchpad, a key or the mouse."""

    def forget() -> None:
        core = form.browser.webview.CoreWebView2
        core.CallDevToolsProtocolMethodAsync("Page.resetNavigationHistory", "{}")

    try:
        _in_window(form, forget)
    except Exception:
        _log.warning("the start screen stays in the page's history", exc_info=True)


def next_zoom(zoom: float, step: int) -> float:
    """One of a browser's steps further in (1) or out (-1), or back to normal (0)."""
    if step == 0:
        return 1.0
    further = [z for z in ZOOMS if (z - zoom) * step > 0.01]
    return min(further, key=lambda z: abs(z - zoom), default=zoom)


def set_zoom(form: Any, zoom: float) -> bool:
    view = form.browser.webview
    try:
        _in_window(form, lambda: setattr(view, "ZoomFactor", zoom))
        return True
    except Exception:
        _log.warning("could not change the size of the page", exc_info=True)
        return False


# -------------------------------------------------------------------------- the tray icon ---


# What Windows sends to the window behind the icon.
QUERY_END_SESSION, END_SESSION = 0x0011, 0x0016
RIGHT_CLICK, MESSAGE_CLICKED = 0x0205, 0x0405  # WM_RBUTTONUP, NIN_BALLOONUSERCLICK
# Seconds between two looks whether the icon is there. After that the taskbar is not just busy.
LOOK_AGAIN = (1, 2, 4, 8, 15, 30, 30, 60, 60, 120)


def teach_tray_icon(
    icon: Any, on_session_end: Callable[[], None], on_message_clicked: Callable[[], None]
) -> None:
    """Give the hidden window of pystray's icon the answers that pystray leaves out.

    It says 0 to all it doesn't know. Asked whether Windows may end, that is a "no": it could hold
    up a shutdown, and without a window on the screen the app is ended there and then, before it
    has saved anything. A click on one of the icon's messages did nothing. And the menu was as old
    as the last click on it, so "Start when I sign in" kept its tick after it had been turned off
    in Settings.
    """
    from pystray._util import win32

    own = icon._message_handlers[win32.WM_NOTIFY]

    def on_icon(wparam: int, lparam: int) -> Any:
        if lparam == MESSAGE_CLICKED:
            return on_message_clicked()
        if lparam == RIGHT_CLICK:
            icon.update_menu()
        return own(wparam, lparam)

    def on_end(ends: int, lparam: int) -> int:
        if ends:  # else somebody else said no
            on_session_end()  # Windows waits for this
        return 0

    icon._message_handlers.update(
        {
            win32.WM_NOTIFY: on_icon,
            QUERY_END_SESSION: lambda wparam, lparam: 1,
            END_SESSION: on_end,
        }
    )


def small_icon(path: Path) -> int | None:
    """The picture in an .ico that was drawn for the size the taskbar shows.

    pystray loads the one for a window and leaves shrinking it to the taskbar, which made a dull
    ring of it.
    """
    user32 = _dll("user32")
    user32.LoadImageW.restype = ctypes.c_void_p
    width, height = user32.GetSystemMetrics(49), user32.GetSystemMetrics(50)  # SM_CXSMICON
    return user32.LoadImageW(None, str(path), 1, width, height, 0x10)  # an icon, from a file


def show_tray_icon(icon: Any, gone: threading.Event) -> bool:
    """Show the icon, and say whether it is there. For a thread of its own, until *gone*.

    Windows takes an icon only when the taskbar answers in time, which right after sign-in it often
    doesn't. pystray asks once and doesn't look at the answer: Cagentic ran on without an icon,
    and there was no way to it but starting it again.
    """
    from pystray._util import win32

    icon.visible = True
    for pause in LOOK_AGAIN:
        look = win32.NOTIFYICONDATAW(
            cbSize=ctypes.sizeof(win32.NOTIFYICONDATAW), hWnd=icon._hwnd, uFlags=0
        )
        if win32.Shell_NotifyIcon(win32.NIM_MODIFY, look):
            return True
        if gone.wait(pause):
            return False
        _log.info("the tray icon isn't there yet; trying again")
        icon._show()
    return False


def message_fits(text: str, room: int) -> str:
    """*text* as far as Windows has room for it, counted as Windows does: an emoji is two.

    pystray fails on a longer one, and the message never showed.
    """
    raw = text.encode("utf-16-le", "replace")
    if len(raw) <= room * 2:
        return text
    return raw[: (room - 1) * 2].decode("utf-16-le", "ignore").rstrip() + "…"
