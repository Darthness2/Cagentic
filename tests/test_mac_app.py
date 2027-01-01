"""The Mac app (0.6): bundle, menu-bar icon, Open at Login, and the `cagentic` terminal command.

CI runs this on Linux and Windows too, so nothing here touches Cocoa: the Mac decisions are pure
functions or take their OS calls as fakes. What only a real Mac can show — the window, the menu
bar, Gatekeeper — is the Desktop workflow's macOS self-test and a person trying the .dmg.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import plistlib
import queue
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import desktop, desktop_macos
from cagentic import desktop_background as bg

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_bundle(tmp_path: Path) -> Path:
    macos = tmp_path / "Applications" / "Cagentic.app" / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    (macos / "Cagentic").write_text("")
    (macos / "cagentic-cli").write_text("")
    return macos


# ----------------------------------------------------------------------- Open at Login ----


def test_open_at_login_round_trips_as_a_launch_agent(monkeypatch, tmp_path):
    monkeypatch.setattr(bg.sys, "platform", "darwin")
    monkeypatch.setattr(bg.sys, "frozen", True, raising=False)
    exe = str(fake_bundle(tmp_path) / "Cagentic")
    monkeypatch.setattr(bg.sys, "executable", exe)
    monkeypatch.setattr(bg.Path, "home", classmethod(lambda cls: tmp_path / "home"))

    assert bg.autostart_supported() and not bg.autostart_enabled()
    assert bg.set_autostart(True) and bg.autostart_enabled()
    agent = plistlib.loads(bg._launch_agent_file().read_bytes())
    assert agent["Label"] == bg.LAUNCH_AGENT_LABEL
    assert agent["ProgramArguments"] == [exe, "--background"]
    assert agent["RunAtLoad"] is True
    # Quit means quit: launchd must not bring the app back.
    assert "KeepAlive" not in agent
    assert agent["AbandonProcessGroup"] is True, "Ollama, started by the app, outlives it"
    assert bg.set_autostart(False) and not bg.autostart_enabled()


def test_open_at_login_refuses_a_translocated_app(monkeypatch, tmp_path):
    monkeypatch.setattr(bg.sys, "platform", "darwin")
    monkeypatch.setattr(bg.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        bg.sys,
        "executable",
        "/private/var/folders/x/AppTranslocation/1234/d/Cagentic.app/Contents/MacOS/Cagentic",
    )
    monkeypatch.setattr(bg.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert not bg.autostart_supported()
    assert not bg.set_autostart(True)
    assert not bg._launch_agent_file().exists()


# ------------------------------------------------------------------------ the menu bar ----


class RecordingIcon:
    def __init__(self) -> None:
        self.stopped = False
        self.visible = True
        self.menus = 0

    def stop(self) -> None:
        self.stopped = True

    def update_menu(self) -> None:
        self.menus += 1


def test_the_menu_bar_icon_never_stops_the_shared_cocoa_loop(monkeypatch):
    calls = []
    monkeypatch.setattr(desktop_macos, "on_main_thread", lambda f, *a: calls.append((f, a)))
    tray = bg.Tray(Path("x.png"), on_open=lambda: None, on_quit=lambda: None)
    tray._detached = True
    icon = RecordingIcon()
    tray._icon = icon
    tray.stop()
    assert not icon.stopped, "in detached mode stop() would stop pywebview's NSApplication"
    assert calls == [(setattr, (icon, "visible", False))]


def test_menu_bar_actions_leave_the_main_thread(monkeypatch):
    import threading

    ran = threading.Event()
    seen = []

    def on_open() -> None:
        seen.append(threading.current_thread() is threading.main_thread())
        ran.set()

    tray = bg.Tray(Path("x.png"), on_open=on_open, on_quit=lambda: None)
    tray._detached = True
    tray._open()
    assert ran.wait(2)
    assert seen == [False]


def test_closing_on_a_mac_hides_the_window_and_the_dock_icon(monkeypatch, tmp_path):
    from test_desktop_app import HideableWindow, TrayStub

    docked = []
    monkeypatch.setattr(desktop.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_macos, "set_dock_visible", docked.append)
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = HideableWindow()
    app.tray = TrayStub()
    assert app.on_closing() is False
    assert app.window.hidden.wait(2)
    assert docked == [False]
    assert "menu bar" in app.tray.notes[0]
    app.bring_forward()
    assert docked == [False, True]


# ----------------------------------------------------------------- the terminal command ----


def test_the_cli_is_found_inside_the_bundle(tmp_path):
    macos = fake_bundle(tmp_path)
    exe = str(macos / "Cagentic")
    assert desktop_macos.bundle_path(exe) == macos.parent.parent.resolve()
    assert desktop_macos.cli_executable(exe) == (macos / "cagentic-cli").resolve()
    assert desktop_macos.cli_executable(str(tmp_path / "python3")) is None


def test_the_link_script_quotes_paths_with_spaces():
    script = desktop_macos.link_script(
        Path("/Applications/My Apps/Cagentic.app/Contents/MacOS/cagentic-cli"),
        Path("/usr/local/bin/cagentic"),
    )
    assert script.startswith("mkdir -p /usr/local/bin && ln -sfn ")
    assert "'/Applications/My Apps/Cagentic.app/Contents/MacOS/cagentic-cli'" in script


def test_the_admin_prompt_escapes_the_script_for_applescript():
    text = desktop_macos.applescript_for('echo "hi" \\ there')
    assert 'do shell script "echo \\"hi\\" \\\\ there"' in text
    assert text.endswith("with administrator privileges")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_install_cli_links_without_a_prompt_when_it_can(monkeypatch, tmp_path):
    macos = fake_bundle(tmp_path)
    exe = str(macos / "Cagentic")
    link = tmp_path / "bin" / "cagentic"
    ran = []
    real_run = subprocess.run

    def run(cmd, **kw):
        ran.append(cmd[0])
        return real_run(cmd, **kw)

    monkeypatch.setattr(desktop_macos.subprocess, "run", run)
    ok, message = desktop_macos.install_cli(link=link, executable=exe)
    assert ok, message
    assert ran == ["/bin/sh"], "no osascript prompt when the folder is writable"
    assert desktop_macos.cli_installed(link=link, executable=exe)
    ok, message = desktop_macos.install_cli(link=link, executable=exe)
    assert ok and "already" in message


def test_install_cli_reports_a_cancelled_password_prompt(monkeypatch, tmp_path):
    exe = str(fake_bundle(tmp_path) / "Cagentic")

    def run(cmd, **kw):
        if cmd[0] == "osascript":
            return subprocess.CompletedProcess(cmd, 1, "", "User canceled. (-128)")
        return subprocess.CompletedProcess(cmd, 1, b"", b"Permission denied")

    monkeypatch.setattr(desktop_macos.subprocess, "run", run)
    ok, message = desktop_macos.install_cli(link=tmp_path / "nope" / "cagentic", executable=exe)
    assert not ok and message.startswith("Cancelled")


def test_install_cli_wants_the_app_in_applications_first(tmp_path):
    exe = "/private/var/folders/x/AppTranslocation/1/d/Cagentic.app/Contents/MacOS/Cagentic"
    ok, message = desktop_macos.install_cli(link=tmp_path / "cagentic", executable=exe)
    assert not ok  # no bundle on disk at that path, or translocated: either way, not linked
    assert not (tmp_path / "cagentic").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_the_cli_link_starts_the_cli_not_the_window(tmp_path):
    entry = _load(ROOT / "packaging" / "windows" / "entry.py", "cagentic_entry")
    cli = fake_bundle(tmp_path) / "cagentic-cli"
    link = tmp_path / "cagentic"
    link.symlink_to(cli)
    assert entry.is_cli(str(link)), "by its own name the link would open the desktop app"
    assert not entry.is_cli(str(cli.parent / "Cagentic"))
    assert entry.is_cli(r"C:\Program Files\Cagentic\cagentic.com")


def test_a_new_mac_has_no_python(monkeypatch):
    """Its python3 opens a window that offers Apple's developer tools, for every script tried."""
    from cagentic import processes, tools

    apples, folders = "/usr/bin/python3", set()
    monkeypatch.setattr(sys, "platform", "darwin")
    isdir = SimpleNamespace(isdir=lambda path: path in folders)
    monkeypatch.setattr(tools, "os", SimpleNamespace(name="posix", path=isdir))
    monkeypatch.setattr(processes, "program", lambda name: apples)
    assert tools.python_here() == ""
    assert "no Python on this Mac" in tools.shell_description()
    folders.add("/Library/Developer/CommandLineTools")
    assert tools.python_here() == "python3"
    assert "Python" not in tools.shell_description()
    folders.clear()
    monkeypatch.setattr(processes, "program", lambda name: "/opt/homebrew/bin/python3")
    assert tools.python_here() == "python3"


def test_what_macos_keeps_back_is_said_with_where_to_allow_it(tmp_path, monkeypatch):
    """After one "Don't Allow" macOS never asks again, and the app spoke of a file open in Word."""
    from cagentic import tools

    monkeypatch.setattr(sys, "platform", "darwin")
    refused = PermissionError(1, "Operation not permitted", str(tmp_path))
    assert "Privacy & Security > Files and Folders" in tools._blocked("~/Documents", refused)
    theirs = PermissionError(13, "Permission denied", str(tmp_path))
    assert "another user" in tools._blocked("~/Documents", theirs)
    said = "execution error: Not authorised to send Apple events to Reminders. (-1743)"
    assert "> Automation" in tools.command_result(1, [("stderr", said)])
    said = "System Events hat einen Fehler erhalten: … (-25211)"
    assert "> Accessibility" in tools.command_result(1, [("stderr", said)])
    monkeypatch.setattr(sys, "platform", "win32")
    assert "NOTE" not in tools.command_result(1, [("stderr", "(-1743)")])


# ------------------------------------------------------------------------ the bundle -------


def test_the_bundle_keeps_its_dock_icon_and_asks_before_listening():
    build = _load(ROOT / "packaging" / "macos" / "build.py", "cagentic_mac_build")
    plist = build.info_plist("0.6.0")
    # PyInstaller marks a bundle with any console executable as background-only: no Dock, no
    # menus. cagentic-cli is a console executable.
    assert plist["LSBackgroundOnly"] is False
    assert plist["CFBundleShortVersionString"] == "0.6.0"
    assert plist["NSMicrophoneUsageDescription"]
    assert plist["NSSpeechRecognitionUsageDescription"]
    assert "reminders" in plist["NSAppleEventsUsageDescription"], "else macOS refuses, unasked"
    assert build.artifact_name("0.6.0", "dmg", "arm64") == "Cagentic-0.6.0-mac-apple-silicon.dmg"
    assert build.artifact_name("0.6.0", "zip", "x86_64") == "Cagentic-0.6.0-mac-intel.zip"


def test_the_window_is_the_bundles_main_executable():
    spec = (ROOT / "packaging" / "macos" / "cagentic.spec").read_text(encoding="utf-8")
    collect = spec[spec.index("COLLECT(") :]
    # BUNDLE names the first executable in the collection CFBundleExecutable.
    assert collect.index("exe,") < collect.index("cli_exe")
    assert 'name="cagentic-cli"' in spec, "entry.py and desktop_macos look for this name"
    assert desktop_macos.CLI_NAME == "cagentic-cli"


def test_ci_builds_and_self_tests_both_kinds_of_mac():
    workflow = (ROOT / ".github" / "workflows" / "desktop.yml").read_text(encoding="utf-8")
    assert "packaging/macos/build.py" in workflow
    assert "macos-15-intel" in workflow and "runner: macos-15\n" in workflow
    assert "Contents/MacOS/Cagentic --self-test" in workflow


def test_a_busy_disk_image_is_made_again(tmp_path, monkeypatch):
    # "hdiutil: create failed - Resource busy" ended the Intel build and, with it, a release.
    build = _load(ROOT / "packaging" / "macos" / "build.py", "cagentic_mac_build")
    results, ran, slept = [1, 1, 0], [], []
    monkeypatch.setattr(build.subprocess, "check_call", lambda cmd: ran.append(cmd[0]))
    monkeypatch.setattr(build.subprocess, "call", lambda cmd: ran.append(cmd[0]) or results.pop(0))
    monkeypatch.setattr(build.time, "sleep", slept.append)
    monkeypatch.setattr(build.Path, "symlink_to", lambda *_a, **_k: None)  # Windows asks for more
    build.make_dmg(tmp_path / "Cagentic.app", tmp_path / "Cagentic.dmg")
    assert ran == ["ditto", "hdiutil", "hdiutil", "hdiutil"] and len(slept) == 2


def test_the_menu_bar_glyph_ships():
    assert desktop._asset_path("menubar.png").is_file()


def test_nothing_outside_the_mac_module_imports_pyobjc():
    for path in (ROOT / "cagentic").rglob("*.py"):
        if path.name == "desktop_macos.py":
            continue
        text = path.read_text(encoding="utf-8")
        for name in ("import AppKit", "import objc", "from PyObjCTools", "import Foundation"):
            assert name not in text, f"{path.name} imports PyObjC; keep it in desktop_macos.py"


def test_a_logout_is_not_held_up_and_cmd_q_still_quits_in_order(monkeypatch):
    """Both arrive as the same question. The answer to Cmd+Q, "not now, I quit by myself", made
    macOS give up the whole logout: "Cagentic interrupted restart"."""
    import threading

    done: list[str] = []
    quit_ = threading.Event()
    monkeypatch.setattr(
        desktop_macos,
        "_hooks",
        {"quit": quit_.set, "session end": lambda: done.append("cleaned up")},
    )

    class Event:
        def __init__(self, reason: str | None) -> None:
            self.reason = reason

        def attributeDescriptorForKeyword_(self, keyword: int) -> str | None:
            assert keyword.to_bytes(4, "big") == b"why?"
            return self.reason

    class Manager:
        current: Event | None = None

        @classmethod
        def sharedAppleEventManager(cls):
            return cls

        @classmethod
        def currentAppleEvent(cls):
            return cls.current

    fake = type(sys)("Foundation")
    fake.NSAppleEventManager = Manager
    monkeypatch.setitem(sys.modules, "Foundation", fake)

    for event in (None, Event(None)):  # Cmd+Q, and "Quit" in the Dock's menu
        Manager.current = event
        quit_.clear()
        assert desktop_macos._terminate() == 0
        assert quit_.wait(2) and not done
    quit_.clear()
    Manager.current = Event("rlgo")
    assert desktop_macos._terminate() == 1
    assert done == ["cleaned up"], "before it returns: the process ends right after"
    assert not quit_.wait(0.1)


@pytest.mark.skipif(sys.platform != "darwin", reason="Cocoa only on a Mac")
def test_the_app_hooks_install_on_a_real_mac():
    pytest.importorskip("webview")
    assert desktop_macos.install_app_hooks(on_quit=lambda: None, on_reopen=lambda: None)
    assert desktop_macos.install_menus()


class _Item:
    def __init__(self, title="", action=None, key="", name=None, line=False) -> None:
        self.title, self.does, self.key, self.name, self.line = title, action, key, name, line
        self.below: _Menu | None = None

    separatorItem = classmethod(lambda cls: cls(line=True))
    keyEquivalent = lambda self: self.key  # noqa: E731
    identifier = lambda self: self.name  # noqa: E731
    isSeparatorItem = lambda self: self.line  # noqa: E731
    submenu = lambda self: self.below  # noqa: E731

    def setSubmenu_(self, menu: _Menu) -> None:
        self.below = menu


class _Menu:
    """The part of AppKit's NSMenu that the app uses."""

    def __init__(self, title: str = "", *items: _Item) -> None:
        self.title, self.items = title, list(items)

    alloc = classmethod(lambda cls: cls())
    numberOfItems = lambda self: len(self.items)  # noqa: E731
    itemAtIndex_ = lambda self, i: self.items[i]  # noqa: E731
    removeAllItems = lambda self: self.items.clear()  # noqa: E731

    def initWithTitle_(self, title: str) -> _Menu:
        self.title = title
        return self

    def insertItem_atIndex_(self, item: _Item, at: int) -> None:
        self.items.insert(at, item)

    def insertItemWithTitle_action_keyEquivalent_atIndex_(self, title, action, key, at) -> _Item:
        self.items.insert(at, item := _Item(title, action, key))
        return item

    def addItemWithTitle_action_keyEquivalent_(self, title, action, key) -> _Item:
        return self.insertItemWithTitle_action_keyEquivalent_atIndex_(
            title, action, key, len(self.items)
        )

    def removeItemAtIndex_(self, at: int) -> None:
        del self.items[at]

    def says(self) -> list[tuple[str, str]]:
        return [("-", "") if i.line else (i.title, i.key) for i in self.items]


@pytest.fixture
def cocoa(monkeypatch):
    """pywebview's Mac side, as far as its menus go."""

    class WebKitHost:
        def willOpenMenu_withEvent_(self, menu, event) -> None:
            menu.removeAllItems()

    class BrowserView:
        app = SimpleNamespace(setWindowsMenu_=lambda menu: None)
        instances: dict = {}

        def _recreate_menus(self, user_menu):
            main = _Menu()
            for title, *entries in (
                ("", ("Quit", "terminate:", "q")),
                ("Edit", ("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v")),
                ("View", ("Enter Fullscreen", "toggleFullScreen:", "f")),
            ):
                item = main.addItemWithTitle_action_keyEquivalent_(title, None, "")
                item.setSubmenu_(_Menu(title, *(_Item(*entry) for entry in entries)))
            return main

    BrowserView.WebKitHost = WebKitHost
    fake = SimpleNamespace(BrowserView=BrowserView, _state={"debug": False})
    objc = type(sys)("objc")
    objc.typedSelector = lambda signature: lambda method: method
    objc.classAddMethods = lambda cls, methods: [setattr(cls, m.__name__, m) for m in methods]
    appkit = type(sys)("AppKit")
    appkit.NSMenu, appkit.NSMenuItem = _Menu, _Item
    platforms = type(sys)("webview.platforms")
    platforms.cocoa = fake
    for name, module in (
        ("objc", objc),
        ("AppKit", appkit),
        ("webview", type(sys)("webview")),
        ("webview.platforms", platforms),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(desktop_macos, "_menus", False)
    monkeypatch.setattr(desktop_macos, "on_main_thread", lambda do, *args: do(*args))
    return fake


def test_the_menus_have_what_every_mac_app_has(cocoa):
    """No Undo and no Redo in Edit, and no Window menu: Cmd+M did nothing."""
    windows: list[_Menu] = []
    cocoa.BrowserView.app.setWindowsMenu_ = windows.append
    assert (
        desktop_macos.install_menus() and desktop_macos.install_menus()
    )  # the second does nothing
    main = cocoa.BrowserView()._recreate_menus([])
    _, edit, view, window = (item.submenu() for item in main.items)
    assert edit.says() == [
        ("Undo", "z"),
        ("Redo", "Z"),
        ("-", ""),
        ("Cut", "x"),
        ("Copy", "c"),
        ("Paste", "v"),
    ]
    assert view.says() == [("Enter Fullscreen", "f")]
    assert window.says() == [("Minimize", "m"), ("Zoom", ""), ("Close Window", "w")]
    assert windows == [window]


def test_menus_that_cannot_be_changed_stay_as_they_are(cocoa, monkeypatch):
    monkeypatch.setattr(_Menu, "initWithTitle_", None)
    assert desktop_macos.install_menus()
    main = cocoa.BrowserView()._recreate_menus([])
    assert [item.title for item in main.items] == ["", "Edit", "View"]
    monkeypatch.setattr(desktop_macos, "_menus", False)
    del cocoa.BrowserView.WebKitHost  # another pywebview
    assert not desktop_macos.install_menus()


def test_a_right_click_offers_what_fits_the_window(cocoa):
    """It opened nothing at all: no Copy, no Paste, no word spelled better."""

    def menu(*names: str) -> _Menu:
        return _Menu(
            "",
            *(
                _Item(line=True)
                if name == "-"
                else _Item(name, name=None if name[0].islower() else f"WKMenuItemIdentifier{name}")
                for name in names
            ),
        )

    assert desktop_macos.install_menus()
    page = cocoa.BrowserView.WebKitHost()
    for offered, stays in (
        (["Reload"], []),
        (["GoBack", "Reload", "-", "InspectElement"], []),
        (["LookUp", "-", "SearchWeb", "-", "Copy", "-", "ShareMenu"], None),
        (["better", "-", "cut", "Copy", "Paste", "-", "SpeechMenu"], None),
        (["OpenLink", "OpenLinkInNewWindow", "DownloadLinkedFile", "-", "CopyLink"], ["CopyLink"]),
        (["OpenImageInNewWindow", "DownloadImage", "CopyImage", "-", "Reload"], ["CopyImage"]),
    ):
        shown = menu(*offered)
        page.willOpenMenu_withEvent_(shown, None)
        assert [i.title or "-" for i in shown.items] == (offered if stays is None else stays)
    shown = menu("Copy")
    shown.itemAtIndex_ = None
    page.willOpenMenu_withEvent_(shown, None)
    assert not shown.items, "rather none than one that leads away from the app"
    cocoa._state["debug"] = True
    shown = menu("Reload", "InspectElement")
    page.willOpenMenu_withEvent_(shown, None)
    assert len(shown.items) == 2


def test_the_size_of_the_page_changes_on_a_mac_too(cocoa, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    sizes: list[float] = []
    everywhere: list[bool] = []  # where Tab goes: only to what can be written in, or everywhere
    preferences = SimpleNamespace(setTabFocusesLinks_=everywhere.append)
    app = desktop.DesktopApp(Path("app.log"))
    app._set_up_page()
    assert app.zoom(1) is None, "there is no window yet"
    page = SimpleNamespace(
        setPageZoom_=sizes.append,
        configuration=lambda: SimpleNamespace(preferences=lambda: preferences),
    )
    cocoa.BrowserView.instances["master"] = SimpleNamespace(webview=page)
    app._set_up_page()
    assert (sizes, everywhere) == ([], [True]), "as large as it is"
    assert [app.zoom(1), app.zoom(1), app.zoom(-1)] == [110, 125, 110]
    page.configuration = None
    app._set_up_page()  # the next start, with a web view that has no such setting
    assert sizes == [1.1, 1.25, 1.1, 1.1]


# ----------------------------------------------------------- the window without a bar -----


class _Button:
    """One of the window's three, where macOS puts it: in a bar 28 high."""

    def __init__(self, x: float, bar) -> None:
        self.at = SimpleNamespace(
            origin=SimpleNamespace(x=x, y=7.0), size=SimpleNamespace(width=14.0, height=14.0)
        )
        self.superview = lambda: SimpleNamespace(superview=lambda: bar)

    def frame(self):
        return copy.deepcopy(self.at)

    def setFrameOrigin_(self, origin) -> None:
        self.at.origin = origin


def _mac_window():
    bar = SimpleNamespace(
        at=SimpleNamespace(origin=SimpleNamespace(y=672.0), size=SimpleNamespace(height=28.0))
    )
    bar.frame = lambda: copy.deepcopy(bar.at)
    bar.setFrame_ = lambda frame: setattr(bar, "at", frame)
    buttons = [_Button(x, bar) for x in (7.0, 27.0, 47.0)]
    return SimpleNamespace(
        bar=bar,
        buttons=buttons,
        standardWindowButton_=lambda kind: buttons[kind],
        frame=lambda: SimpleNamespace(size=SimpleNamespace(height=700.0)),
    )


def test_the_windows_buttons_sit_in_the_middle_of_the_pages_top_row(monkeypatch):
    """A grey bar with the app's name lay above the black page."""
    window = _mac_window()
    bar = desktop_macos._TitleBar(window)
    monkeypatch.setattr(desktop_macos, "_bar", bar)
    for zoom, middle, room in ((1.0, 28, 78), (2.0, 56, 39), (0.5, 14, 156)):
        bar.zoom = zoom
        desktop_macos._lay_out_title_bar()
        desktop_macos._lay_out_title_bar()  # each change of the window's size does this again
        assert [b.at.origin.x for b in window.buttons] == [20, 40, 60]
        assert {window.bar.at.size.height - b.at.origin.y - 7 for b in window.buttons} == {middle}
        assert window.bar.at.origin.y + window.bar.at.size.height == 700, "it hangs from the top"
        assert desktop_macos.title_bar_room() == room
    bar.full_screen = True
    window.bar.at.size.height = 28.0
    desktop_macos._lay_out_title_bar()
    assert window.bar.at.size.height == 28.0, "in full screen they are macOS' own business"
    assert desktop_macos.title_bar_room() == 0


def test_the_page_never_hears_of_half_the_windows_buttons(monkeypatch):
    # Another thread tells the page how much room they take. While they were being placed it read the
    # end of the first one, and the button for the sidebar lay under the green one (0.7.1.1).
    window = _mac_window()
    bar = desktop_macos._TitleBar(window)
    monkeypatch.setattr(desktop_macos, "_bar", bar)
    read = []
    for button in window.buttons:
        place = button.setFrameOrigin_
        button.setFrameOrigin_ = lambda origin, place=place: (
            place(origin),
            read.append(desktop_macos.title_bar_room()),
        )
    bar.lay_out()
    bar.lay_out()
    assert set(read[3:]) == {78}


def test_the_page_makes_room_only_when_the_window_has_no_bar(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    for works in (True, False):
        monkeypatch.setattr(desktop_macos, "install_title_bar", lambda window, tell: works)
        app = desktop.DesktopApp(Path("app.log"))
        app.window = SimpleNamespace(native=object())
        app.on_before_show()
        assert app._page_has_bar is works


# ------------------------------------------------- the page's script policy on the Mac -----


class _GatewayStub:
    port = 8700
    model = "openai:gpt-5.2"
    start_problem = ""
    desktop_shell_eval = False


class _WindowStub:
    def __init__(self) -> None:
        self.url: str | None = None

    def evaluate_js(self, script: str) -> None:
        pass

    def load_url(self, url: str) -> None:
        self.url = url


@pytest.mark.parametrize(
    ("platform", "allowed"), [("darwin", True), ("linux", True), ("win32", False)]
)
def test_pywebview_may_eval_where_the_window_needs_it(
    tmp_path, monkeypatch, platform, allowed
) -> None:
    # A 0.5.0 Mac app never offered 0.6.0: WKWebView held pywebview's eval() to the page's
    # "script-src 'self'", so the update card and Settings > Updates were never added. The Linux
    # window had the same: no update card, no question before quitting, and dead buttons.
    app = desktop.DesktopApp(tmp_path / "desktop.log")
    monkeypatch.setattr(desktop.sys, "platform", platform)
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    app.window = _WindowStub()
    app._loaded.set()  # the splash is there; it is waited for
    monkeypatch.setattr(app.updates, "start", lambda *a, **k: None)
    gateway = _GatewayStub()
    app._on_gateway(gateway)
    assert gateway.desktop_shell_eval is allowed
    assert app.window.url.endswith("/?shell=desktop")


def test_the_gateway_relaxes_its_policy_only_for_the_desktop_window(tmp_path, monkeypatch) -> None:
    import urllib.request

    from cagentic.agent import Agent
    from cagentic.gateway import Gateway
    from cagentic.ollama_client import OllamaClient

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(root))
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", root)
    gateway = Gateway(agent, {"gateway": {"port": 19417}}, port=19417)

    def policy(path: str) -> str:
        with urllib.request.urlopen(f"http://127.0.0.1:{gateway.port}{path}") as response:
            return response.headers["Content-Security-Policy"]

    assert gateway.start()
    try:
        assert "unsafe-eval" not in policy("/?shell=desktop")  # off until the Mac app asks
        gateway.desktop_shell_eval = True
        assert "script-src 'self' 'unsafe-eval';" in policy("/?shell=desktop")
        # A browser tab on the same gateway, and every other response, keep the strict policy.
        assert "unsafe-eval" not in policy("/")
        assert "unsafe-eval" not in policy("/app.js")
        assert "object-src 'none'" in policy("/?shell=desktop")
    finally:
        gateway.stop()


def test_the_mac_hears_that_it_should_stay_awake(monkeypatch):
    """Told once, however often it is asked, and what was told is what is taken back."""
    told: list[tuple] = []
    process = SimpleNamespace(
        beginActivityWithOptions_reason_=lambda kind, why: told.append((kind, why)) or "token",
        endActivity_=lambda token: told.append((token,)),
    )
    foundation = SimpleNamespace(
        NSActivityUserInitiated=0xFFFFFF,
        NSProcessInfo=SimpleNamespace(processInfo=lambda: process),
    )
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    monkeypatch.setattr(desktop_macos, "_work", None)
    desktop_macos.stay_awake(False)
    assert told == []
    for _ in range(2):
        desktop_macos.stay_awake(True)
        desktop_macos.stay_awake(True)
        assert told.pop() == (0xFFFFFF, "Cagentic is working") and not told
        desktop_macos.stay_awake(False)
        desktop_macos.stay_awake(False)
        assert told.pop() == ("token",) and not told


# ---------------------------------------------------------------------- its messages ----


class MessageCentre:
    """macOS' side of a message, as far as the app talks to it."""

    def __init__(self, takes: bool) -> None:
        self.takes, self.shown, self.listener = takes, [], None

    def setDelegate_(self, listener) -> None:
        self.listener = listener

    def deliverNotification_(self, message) -> None:
        assert self.listener.userNotificationCenter_shouldPresentNotification_(self, message)
        if self.takes:
            self.shown.append(message)
            self.listener.userNotificationCenter_didDeliverNotification_(self, message)

    def click(self) -> None:
        message = self.shown.pop()
        self.listener.userNotificationCenter_didActivateNotification_(self, message)


@pytest.fixture
def message_centre(monkeypatch):
    class Thing:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    class Message(Thing):
        def __getattr__(self, name: str):
            if name.startswith("set"):
                return lambda value: self.__dict__.__setitem__(name[3:-1], value)
            raise AttributeError(name)

        def identifier(self) -> str:
            return self.__dict__["Identifier"]

    centre = MessageCentre(takes=True)
    foundation = SimpleNamespace(
        NSObject=Thing,
        NSUserNotification=Message,
        NSUserNotificationCenter=SimpleNamespace(defaultUserNotificationCenter=lambda: centre),
    )
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    monkeypatch.setitem(
        sys.modules, "objc", SimpleNamespace(typedSelector=lambda signature: lambda method: method)
    )
    monkeypatch.setattr(desktop_macos, "on_main_thread", lambda do: do())
    monkeypatch.setattr(desktop_macos, "TAKEN_WITHIN", 0.05)
    monkeypatch.setattr(desktop_macos, "_listener", None)
    monkeypatch.setattr(desktop_macos, "_clicks", {})
    monkeypatch.setattr(desktop_macos, "_taken", set())
    monkeypatch.setattr(desktop_macos, "_hooks", {})
    return centre


def test_a_message_comes_from_cagentic_and_a_click_does_what_it_is_about(message_centre):
    """It came from "Script Editor", and a click on it opened that."""
    done: queue.Queue[str] = queue.Queue()
    ways = (lambda: done.put("clicked"), lambda: done.put("the other way"))
    desktop_macos.notify("Call mum", "Reminder for 17:00.", *ways)
    assert vars(message_centre.shown[0])["Title"] == "Call mum"
    with pytest.raises(queue.Empty):
        done.get(timeout=0.3)
    message_centre.click()
    assert done.get(timeout=5) == "clicked"
    # One that stayed there from before the last start.
    desktop_macos._hooks["reopen"] = lambda: done.put("opened")
    desktop_macos.notify("Call mum", "Reminder for 17:00.", *ways)
    desktop_macos._clicks.clear()
    message_centre.click()
    assert done.get(timeout=5) == "opened"


@pytest.mark.parametrize("trouble", ["not taken", "no centre", "no such thing"])
def test_a_message_that_macos_does_not_take_goes_the_other_way(
    message_centre, monkeypatch, trouble
):
    """A lost reminder is worse than one with a strange name on it."""
    message_centre.takes = False
    if trouble == "no centre":  # started from a source checkout
        sys.modules["Foundation"].NSUserNotificationCenter = SimpleNamespace(
            defaultUserNotificationCenter=lambda: None
        )
    elif trouble == "no such thing":  # in a macOS to come
        del sys.modules["Foundation"].NSUserNotificationCenter
    done: queue.Queue[str] = queue.Queue()
    ways = (lambda: done.put("clicked"), lambda: done.put("the other way"))
    desktop_macos.notify("Call mum", "Reminder for 17:00.", *ways)
    assert done.get(timeout=5) == "the other way"
    with pytest.raises(queue.Empty):
        done.get(timeout=0.2)


def test_what_the_app_says_on_a_mac_goes_through_its_own_messages(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(desktop.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_macos, "notify", lambda *said: sent.append(said))
    app = desktop.DesktopApp(tmp_path / "log")
    app.announce([{"title": "Call mum", "body": "Reminder for 17:00.", "kind": "reminder"}])
    title, body, clicked, _ = sent.pop()
    assert (title, body, clicked) == ("Call mum", "Reminder for 17:00.", app.open_notices)
    tray = bg.Tray(tmp_path / "icon.png", on_open=lambda: None, on_quit=lambda: None)
    tray._icon, tray._held = SimpleNamespace(notify=lambda *said: None), None
    tray.notify("Open it to update.", "Cagentic 1.2 is available")
    assert sent.pop()[:2] == ("Cagentic 1.2 is available", "Open it to update.")
