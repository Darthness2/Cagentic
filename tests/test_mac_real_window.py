"""The Mac app in a real window: pywebview, AppKit and WKWebView together.

What sits in the window's top row can't be shown by an imitation: who gets a click there, macOS or
the page, whether the mouse takes the window along, and where macOS puts its three buttons after
the window changed. Here the whole app starts in a process of its own, a thread inside uses it with
a real mouse and notes what it saw; each test reads one part of those notes.

It opens a window and moves the mouse, so it runs only when asked to. The Desktop workflow does:

    CAGENTIC_REAL_WINDOW=1 python -m pytest tests/test_mac_real_window.py

With CAGENTIC_PICTURES set to a folder, it leaves pictures of the window there.
"""

from __future__ import annotations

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
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_desktop_real_window import Notes, read, until  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or not os.environ.get("CAGENTIC_REAL_WINDOW"),
    reason="opens a window, on a Mac only; set CAGENTIC_REAL_WINDOW=1",
)

# ------------------------------------------------------------ inside the app's process -----


def on_main(do: Any) -> Any:
    """What a call on the main thread gives back."""
    from PyObjCTools import AppHelper

    done, answer = threading.Event(), []

    def run() -> None:
        try:
            answer.append(do())
        finally:
            done.set()

    AppHelper.callAfter(run)
    assert done.wait(10), "the main thread doesn't answer"
    return answer[0]


class Window:
    def __init__(self, app: Any) -> None:
        self.app, self.native = app, app.window.native

    def to_the_front(self) -> None:
        import AppKit

        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.native.makeKeyAndOrderFront_(None)

    def js(self, script: str) -> Any:
        return self.app._run_js(script, wait=3.0)

    def frame(self) -> list[float]:
        """Left, top, width and height, counted from the top left of the screen."""

        def look() -> list[float]:
            import AppKit

            f = self.native.frame()
            screen = AppKit.NSScreen.screens()[0].frame().size.height
            top = screen - f.origin.y - f.size.height
            return [f.origin.x, top, f.size.width, f.size.height]

        return on_main(look)

    def lights(self) -> list[list[float]]:
        """The middle of each of the three buttons, from the top left of the window."""

        def look() -> list[list[float]]:
            height = self.native.frame().size.height
            found = []
            for kind in (0, 1, 2):
                button = self.native.standardWindowButton_(kind)
                r = button.convertRect_toView_(button.bounds(), None)
                found.append(
                    [r.origin.x + r.size.width / 2, height - r.origin.y - r.size.height / 2]
                )
            return found

        return on_main(look)

    def middle(self, selector: str) -> list[float]:
        """Of something in the page, from the top left of the window."""
        x, y = self.js(
            f"(() => {{ const r = document.querySelector({json.dumps(selector)})"
            ".getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()"
        )
        return [x * self.app._zoom(), y * self.app._zoom()]

    def mouse(self, *does: tuple[int, float, float], clicks: int = 1) -> None:
        import Quartz

        left, top, *_ = self.frame()
        for kind, x, y in does:
            event = Quartz.CGEventCreateMouseEvent(None, kind, (left + x, top + y), 0)
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, clicks)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
            time.sleep(0.08)

    def toggle(self) -> list[float]:
        """The middle of the button for the sidebar, which has one there and one in the header."""
        places = [self.middle(button) for button in ("#closeSessionsBtn", "#logsBtn")]
        return max(places)  # the other is off the screen, or nowhere

    def places(self) -> dict[str, list]:
        """The three buttons of the window and the one beside them, once they stand still. The sidebar
        slides, and on a slow Mac it was still under way after 0.8 s: the button was measured there."""
        last: dict[str, list] = {}
        for _ in range(20):
            now = {"lights": self.lights(), "toggle": self.toggle()}
            if now == last:
                break
            last = now
            time.sleep(0.3)
        return last

    def click(self, x: float, y: float) -> None:
        self.mouse((5, x, y), (1, x, y), (2, x, y))

    def drag(self, x: float, y: float, by: tuple[int, int]) -> None:
        # The way as seen from where the window was.
        steps = [(6, x + by[0] * i / 12, y + by[1] * i / 12) for i in range(1, 13)]
        self.mouse((5, x, y), (1, x, y), *steps, (2, x + by[0], y + by[1]))
        time.sleep(0.5)

    def picture(self, name: str) -> None:
        if folder := os.environ.get("CAGENTIC_PICTURES"):
            Path(folder).mkdir(parents=True, exist_ok=True)
            number = str(on_main(self.native.windowNumber))
            path = str(Path(folder) / f"{name}.png")
            subprocess.run(["screencapture", "-x", "-o", "-l", number, path], timeout=20)


def look_at(app: Any, seen: dict) -> None:
    until(lambda: app.window.native, 20)
    window = Window(app)
    seen["it is on the screen"] = until(lambda: on_main(window.native.isVisible), 20)
    seen["the page has the bar"] = app._page_has_bar
    on_main(window.to_the_front)
    window.picture("1-start")
    ready = "!!document.querySelector('#input') && !!window.cagenticUpdate && !!window.cagenticBar"
    seen["the page came"] = until(lambda: window.js(ready), 60)
    seen["it can listen"] = window.js(
        "!!(window.isSecureContext && navigator.mediaDevices && window.AudioWorkletNode)"
    )
    time.sleep(1)
    window.picture("2-open")
    seen["the page begins at"] = window.js("innerHeight") * app._zoom() - window.frame()[3]
    seen["open"] = window.places()

    closed = "document.body.classList.contains('sidebar-collapsed')"
    window.click(*window.middle("#closeSessionsBtn"))
    seen["a click closed the sidebar"] = until(lambda: window.js(closed), 3)
    time.sleep(0.6)
    window.picture("3-closed")
    seen["closed"] = window.places()
    window.click(*window.middle("#logsBtn"))
    seen["a click opened it"] = until(lambda: not window.js(closed), 3)
    time.sleep(0.6)

    app.window.resize(860, 600)  # with room on every side: at the screen's edge it would stop
    app.window.move(40, 60)
    time.sleep(0.6)
    empty = (window.frame()[2] - 200, 14)
    before = window.frame()
    window.drag(*empty, (60, 40))
    after = window.frame()
    seen["moved by"] = [after[0] - before[0], after[1] - before[1]]
    seen["size after moving"] = [before[2:], after[2:]]
    before = after
    window.drag(*window.middle("#modelSwitch"), (40, 30))
    seen["moved by a button"] = [a - b for a, b in zip(window.frame(), before)][:2]
    window.js(
        "document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))"
    )

    app.window.resize(800, 560)
    time.sleep(0.5)
    seen["smaller"] = window.places()
    app.zoom(1), app.zoom(1)
    time.sleep(0.8)
    window.picture("4-zoomed")
    seen["zoomed"] = window.places()
    app.zoom(0)
    time.sleep(0.5)

    before = window.frame()
    x, y = window.frame()[2] - 200, 14
    window.mouse((5, x, y), (1, x, y), (2, x, y))
    window.mouse((1, x, y), (2, x, y), clicks=2)
    time.sleep(1)
    seen["a double click made it"] = [before[2:], window.frame()[2:]]

    room = "getComputedStyle(document.documentElement).getPropertyValue('--lights').trim()"
    app.window.toggle_fullscreen()
    seen["room in full screen"] = until(lambda: (r := window.js(room)) == "0px" and r, 10)
    time.sleep(2)
    window.picture("5-full-screen")
    app.window.toggle_fullscreen()
    until(lambda: window.js(room) != "0px", 10)
    time.sleep(1.5)
    window.picture("6-after-full-screen")
    seen["after full screen"] = window.places()


def inside(notes: Path) -> None:
    from cagentic import desktop

    seen = Notes(notes)
    faulthandler.dump_traceback_later(120, file=notes.with_suffix(".stacks").open("w"))
    boot = desktop.DesktopApp.boot

    def look(app: Any) -> None:
        try:
            look_at(app, seen)
        except Exception:
            seen["error"] = traceback.format_exc()
        seen["looked at everything"] = True
        app._quit_now()

    def boot_and_look(app: Any) -> None:
        threading.Thread(target=look, args=(app,), daemon=True).start()
        boot(app)

    desktop.DesktopApp.boot = boot_and_look
    desktop.updater.UpdateManager.start = lambda self: None  # it would ask GitHub
    sys.exit(desktop.main([]))


# ----------------------------------------------------------------------------- the tests ----


@pytest.fixture(scope="module")
def seen(tmp_path_factory) -> dict:
    """What there was to see in one start of the app, and how its process ended."""
    pytest.importorskip("webview")
    folder = tmp_path_factory.mktemp("app")
    (folder / "work").mkdir()
    settings = folder / "config" / "cagentic"
    (settings / "desktop").mkdir(parents=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = {"model": "openai:none", "gateway": {"port": port}, "browser": {"enabled": False}}
    (settings / "config.json").write_text(json.dumps(config))
    (settings / "desktop" / "window.json").write_text('{"theme": "dark"}')
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(folder / "config"),
        "CAGENTIC_WORKSPACE_ROOTS": str(folder / "work"),
        "OLLAMA_HOST": "http://127.0.0.1:9",
        "PYTHONPATH": str(ROOT),
    }
    notes = folder / "notes.txt"
    process = subprocess.Popen([sys.executable, __file__, str(notes)], env=env, cwd=folder)
    until(lambda: "looked at everything" in read(notes) or process.poll() is not None, 150)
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


def test_the_page_fills_the_window(seen):
    assert seen["the page has the bar"] is True
    assert seen["the page begins at"] == pytest.approx(0, abs=2)


@pytest.mark.parametrize("when", ["open", "closed", "smaller", "zoomed", "after full screen"])
def test_the_buttons_are_in_line_with_the_pages_top_row(seen, when):
    """macOS puts them back into its own bar after every change of the window."""
    lights, (x, y) = seen[when]["lights"], seen[when]["toggle"]
    assert [light[1] for light in lights] == pytest.approx([y] * 3, abs=1.5)
    assert lights[0][0] < lights[1][0] < lights[2][0] < x - 20


def test_the_pages_buttons_there_take_a_click(seen):
    assert seen["a click closed the sidebar"] and seen["a click opened it"]


def test_the_top_row_moves_the_window_and_its_buttons_do_not(seen):
    assert seen["moved by"] == pytest.approx([60, 40], abs=8)
    before, after = seen["size after moving"]
    assert before == after
    assert seen["moved by a button"] == [0, 0]


def test_a_double_click_there_makes_the_window_larger(seen):
    before, after = seen["a double click made it"]
    assert after[0] * after[1] > before[0] * before[1]


def test_nothing_makes_room_for_buttons_that_full_screen_hides(seen):
    assert seen["room in full screen"] == "0px"


if __name__ == "__main__":
    inside(Path(sys.argv[1]))
