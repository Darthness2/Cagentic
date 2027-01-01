"""The desktop app in a real window on a real Windows: pywebview, WinForms and WebView2 together.

The other tests of the shell stand on imitations of these three, and where an imitation is wrong
the first to notice is a person with the app open. Here the whole app starts in a process of its
own, with its page, its tray icon and its gateway. A thread inside looks at it, uses it and notes
what it saw; each test reads one part of those notes.

It opens a window, so it runs only when asked to. The Desktop workflow does that:

    $env:CAGENTIC_REAL_WINDOW = 1
    python -m pytest tests/test_desktop_real_window.py
"""

from __future__ import annotations

import ctypes
import faulthandler
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not os.environ.get("CAGENTIC_REAL_WINDOW"),
    reason="opens a window, on Windows only; set CAGENTIC_REAL_WINDOW=1",
)

# ------------------------------------------------------------ inside the app's process -----


def until(true: Callable[[], Any], seconds: float = 10.0) -> Any:
    deadline = time.monotonic() + seconds
    while not (value := true()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return value


class Notes(dict):
    """What was seen, on the disk at once: an app that stands still halfway says how far it got."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def __setitem__(self, what: str, value: Any) -> None:
        super().__setitem__(what, value)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({what: value}) + "\n")


def read(notes: Path) -> dict:
    lines = notes.read_text(encoding="utf-8").splitlines() if notes.exists() else []
    found: dict = {}
    for line in lines:
        found.update(json.loads(line))
    return found


class Page:
    def __init__(self, app: Any) -> None:
        self.app = app

    def js(self, script: str) -> Any:
        return self.app._run_js(script, wait=3.0)

    def devtools(self, method: str, **params: Any) -> None:
        """What DevTools can do to a page: input like a person's, and a crash."""
        from cagentic import desktop_windows

        form = self.app.window.native

        def call() -> None:
            core = form.browser.webview.CoreWebView2
            core.CallDevToolsProtocolMethodAsync(method, json.dumps(params))

        desktop_windows._in_window(form, call)

    def click(self, selector: str, button: str, held: int) -> None:
        x, y = self.js(
            f"(() => {{ const r = document.querySelector({json.dumps(selector)})"
            ".getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()"
        )
        for kind, buttons in (("mousePressed", held), ("mouseReleased", 0)):
            self.devtools(
                "Input.dispatchMouseEvent",
                type=kind,
                x=x,
                y=y,
                button=button,
                buttons=buttons,
                clickCount=1,
            )

    def scale_after(self, step: int) -> float:
        before = self.js("devicePixelRatio")
        self.app.zoom(step)
        until(lambda: self.js("devicePixelRatio") != before, 3)
        return self.js("devicePixelRatio")


def look_at_the_page(page: Page, seen: dict) -> None:
    from cagentic import desktop_windows

    ready = "!!document.querySelector('#input') && !!window.cagenticUpdate"
    seen["the page came"] = until(lambda: page.js(ready), 60)
    seen["it can listen"] = page.js(
        "!!(window.isSecureContext && navigator.mediaDevices && window.AudioWorkletNode)"
    )
    seen["scales"] = [page.js("devicePixelRatio"), page.scale_after(0), page.scale_after(1)]
    page.scale_after(0)

    # The menus for a right click, which are noted and then not opened: one would wait for a click.
    menus: dict = {}
    where = ""
    leaves_out = desktop_windows.menu_leaves_out

    def note(entries: list[tuple[str, str]]) -> list[int]:
        out = leaves_out(entries)
        menus[where] = {
            "all": [name for name, _ in entries],
            "offered": [name for i, (name, _) in enumerate(entries) if i not in out],
        }
        return list(range(len(entries)))

    desktop_windows.menu_leaves_out = note
    look = "style='position:fixed;left:40%;top:30%;width:90px;height:40px;z-index:9999'"
    page.js(
        "document.querySelector('#input').value = 'Thsi is a tset';"
        "document.body.insertAdjacentHTML('beforeend',"
        f" \"<div id='cgNothing' {look}></div>\" +"
        f" \"<a id='cgLink' href='https://example.com/' {look.replace('30%', '50%')}>link</a>\")"
    )
    for where, selector in (("text", "#input"), ("nothing", "#cgNothing"), ("link", "#cgLink")):
        page.click(selector, "right", 2)
        until(lambda: where in menus, 5)
    desktop_windows.menu_leaves_out = leaves_out
    seen["menus"] = menus

    seen["pages in the history"] = page.js("history.length")
    page.click("#input", "back", 8)
    time.sleep(1.5)
    seen["address after the mouse's back button"] = page.js("location.href")

    page.js("window.before = true")
    page.devtools("Page.crash")
    seen["the page came back"] = until(lambda: page.js(f"!window.before && {ready}"), 30)
    # Not what Windows has on these machines, so the title bar shows whose it is.
    page.js("applyTheme('dark')")
    seen["the app is dark"] = until(lambda: page.app.theme == "dark", 5)


def look_at_the_window(app: Any, seen: dict, painted: list[bool]) -> None:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    send = user32.SendMessageTimeoutW
    send.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        ctypes.c_size_t,
        ctypes.c_void_p,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
    ]
    hwnd = app._hwnd()

    # What Windows sends to every window for a new wallpaper, colour or theme.
    painted.clear()
    send(
        0xFFFF,
        0x1A,
        0,
        ctypes.cast(ctypes.c_wchar_p("ImmersiveColorSet"), ctypes.c_void_p),
        2,
        1000,
        None,
    )
    until(lambda: painted, 5)
    seen["dark title bar after a change in Windows"] = painted.copy()

    def shape() -> list:
        return [bool(user32.IsWindowVisible(wintypes.HWND(hwnd))), app._shape()]

    shapes: dict = {}
    user32.ShowWindow(wintypes.HWND(hwnd), 3)
    until(lambda: app._shape() == "maximized", 5)
    app._hide()
    until(lambda: not shape()[0], 5)
    seen["shapes"] = shapes = {**shapes, "closed": shape()}
    app.bring_forward()
    until(lambda: shape()[0], 5)
    seen["shapes"] = shapes = {**shapes, "opened from the tray": shape()}
    user32.ShowWindow(wintypes.HWND(hwnd), 6)
    until(lambda: app._shape() == "minimized", 5)
    app.bring_forward()
    until(lambda: app._shape() != "minimized", 5)
    seen["shapes"] = {**shapes, "opened from the taskbar": shape()}

    # "May Windows end?" goes to every window: the big one, and the hidden one of the tray icon.
    answers: dict = {}
    windows = {"window": hwnd, "tray": app.tray._icon._hwnd if app.tray else 0}
    for name, window in windows.items():
        answer = ctypes.c_size_t()
        if window and send(window, 0x11, 0, None, 2, 5000, ctypes.byref(answer)):
            answers[name] = answer.value
    seen["Windows may end"] = answers
    time.sleep(1)
    seen["goes on when Windows doesn't end"] = not app._stop.is_set()


def inside(notes: Path) -> None:
    from cagentic import desktop

    seen = Notes(notes)
    painted: list[bool] = []
    # Every thread and where it stands, should the app stand still. This needs nothing from Python,
    # whose lock may be what they are waiting for.
    faulthandler.dump_traceback_later(90, file=notes.with_suffix(".stacks").open("w"))
    boot, paint = desktop.DesktopApp.boot, desktop.apply_windows_chrome

    def look(app: Any) -> None:
        try:
            look_at_the_page(Page(app), seen)
            look_at_the_window(app, seen, painted)
        except Exception:
            seen["error"] = traceback.format_exc()
        seen["looked at everything"] = True
        app._quit_now()

    def boot_and_look(app: Any) -> None:
        threading.Thread(target=look, args=(app,), daemon=True).start()
        boot(app)

    def paint_and_note(hwnd: int, dark: bool) -> None:
        painted.append(dark)
        paint(hwnd, dark)

    desktop.DesktopApp.boot = boot_and_look
    desktop.apply_windows_chrome = paint_and_note
    desktop.updater.UpdateManager.start = lambda self: None  # it would ask GitHub
    sys.exit(desktop.main([]))


# ----------------------------------------------------------------------------- the tests ----


@pytest.fixture(scope="module")
def seen(tmp_path_factory) -> dict:
    """What there was to see in one start of the app, and how its process ended."""
    pytest.importorskip("webview")
    folder = tmp_path_factory.mktemp("window")
    (folder / "work").mkdir()
    settings = folder / "config" / "cagentic"
    (settings / "desktop").mkdir(parents=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = {"model": "openai:none", "gateway": {"port": port}, "browser": {"enabled": False}}
    (settings / "config.json").write_text(json.dumps(config))
    (settings / "desktop" / "window.json").write_text('{"theme": "dark", "zoom": 1.25}')
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(folder / "config"),
        "CAGENTIC_WORKSPACE_ROOTS": str(folder / "work"),
        "OLLAMA_HOST": "http://127.0.0.1:9",
        "PYTHONPATH": str(ROOT),
    }
    notes = folder / "notes.txt"
    process = subprocess.Popen([sys.executable, __file__, str(notes)], env=env, cwd=folder)
    until(lambda: "looked at everything" in read(notes) or process.poll() is not None, 120)
    found = read(notes)
    try:
        found["exit code"] = process.wait(30)
    except subprocess.TimeoutExpired:
        process.kill()
        found["exit code"] = "it stayed"
    print(json.dumps(found, indent=1))
    stacks = notes.with_suffix(".stacks")
    print(stacks.read_text(errors="replace")[-20_000:] if stacks.exists() else "")
    log = settings / "logs" / "desktop.log"
    print(log.read_text(encoding="utf-8", errors="replace")[-6000:] if log.exists() else "no log")
    return found


def test_the_app_opens_its_page_and_ends_when_asked_to(seen):
    assert seen.get("error") is None
    assert seen["the page came"] is True
    assert seen["it can listen"] is True  # voice chat: a microphone for this address
    assert seen.get("looked at everything"), "the app stands still: where is in what it printed"
    assert seen["exit code"] == 0


def test_the_page_opens_at_the_size_it_had(seen):
    saved, normal, larger = seen["scales"]
    assert saved / normal == pytest.approx(1.25, abs=0.02)
    assert larger / normal == pytest.approx(1.1, abs=0.02)


def test_a_right_click_offers_what_webview2_really_calls_by_these_names(seen):
    menus = seen["menus"]
    assert {"cut", "copy", "paste", "selectAll"} <= set(menus["text"]["offered"])
    assert {"copyLink", "copyLinkLocation", "copyLinkAddress"} & set(menus["link"]["offered"])
    assert menus["nothing"]["all"] and not menus["nothing"]["offered"]


def test_there_is_no_way_back_to_the_start_screen(seen):
    assert seen["pages in the history"] == 1
    assert seen["address after the mouse's back button"].startswith("http://127.0.0.1:")


def test_a_crashed_page_comes_back(seen):
    assert seen["the page came back"] is True


def test_the_title_bar_stays_the_apps_when_something_changes_in_windows(seen):
    assert seen["the app is dark"] is True
    painted = seen["dark title bar after a change in Windows"]
    assert painted and all(painted)


def test_a_window_that_filled_the_screen_still_does(seen):
    assert seen["shapes"] == {
        "closed": [False, "maximized"],
        "opened from the tray": [True, "maximized"],
        "opened from the taskbar": [True, "maximized"],
    }


def test_windows_may_shut_down(seen):
    assert seen["Windows may end"] == {"window": 1, "tray": 1}
    assert seen["goes on when Windows doesn't end"] is True


if __name__ == "__main__":
    inside(Path(sys.argv[1]))
