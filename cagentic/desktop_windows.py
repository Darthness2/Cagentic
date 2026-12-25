"""The parts of the desktop app that only make sense on Windows: what pywebview and pystray leave
to the program there.

pywebview draws the window with WinForms, pystray the tray icon with a window of its own, and
neither knows of the other or of what Windows asks of an app that lives in the tray:

- sharp text on a display set to 125 % or more, which has to be asked for before the first window
  of the process, and pystray's comes before pywebview's;
- a window that comes back the way it was: at a place that is on a screen today, in full view, and
  filling the screen if it did.

The trade: this talks to Windows directly, through ctypes and without the two libraries' help, so
each function is small and best effort. What Windows refuses is logged and left; nothing in here
may keep the app from opening, working or quitting. Everywhere else the functions do nothing.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Any

_log = logging.getLogger("cagentic.desktop")


def _dll(name: str) -> Any:
    """A Windows library, with function objects of our own: `ctypes.windll` is shared with pystray
    and pywebview, which give its functions the argument types they need."""
    return ctypes.WinDLL(name, use_last_error=True)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------- the window ----


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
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
        return tuple(int(v / scale) for v in (work.left, work.top, work.right, work.bottom))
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
