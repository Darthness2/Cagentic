"""The parts of the desktop app that only make sense on a Mac, kept apart so nothing else imports
PyObjC.

pywebview drives the window through Cocoa and owns the main thread's run loop, and on a Mac the
menu-bar icon must live on that same loop — which is why closing the window used to quit there:
a second loop for the icon (pystray's normal mode) would fight pywebview for the main thread.
pystray has a mode for sharing an existing loop instead (`run_detached`), so the icon here is
created on the main thread before pywebview starts, and both run inside the one NSApplication.

What a Mac person expects from a resident app, and where each lives:

- the red close button hides the window and the app keeps running in the menu bar, while Cmd+Q
  and the menu bar's Quit really quit. pywebview routes Cmd+Q through the same "should this
  window close?" question as the close button, so the app delegate is given its own
  applicationShouldTerminate_ that quits properly instead of being cancelled by the hide;
- clicking the Dock icon, or opening the app again from Finder, brings the window back
  (applicationShouldHandleReopen_hasVisibleWindows_);
- while the window is hidden the app leaves the Dock, the way a Windows tray app leaves the
  taskbar, and comes back when the window opens (the activation policy);
- a message in the corner of the screen comes from Cagentic, and a click on it opens Cagentic
  (`notify`);
- the Mac doesn't fall asleep in the middle of a download (`stay_awake`);
- Undo and Redo in Edit, a Window menu (Cmd+M), and a right click that offers Copy, Paste and
  better spellings, all of which pywebview leaves out (`install_menus`);
- no bar of its own above the page: the red, yellow and green buttons sit in the page's top row,
  as they do in Safari or Notes (`install_title_bar`);
- the `cagentic` terminal command, which a drag-to-Applications install has no installer step
  to set up: a link in /usr/local/bin into the app, made once on request after macOS's own
  administrator prompt. Being a link, every app update moves the command with it.

The trade: the delegate change adds methods to pywebview's own AppDelegate class (what a PyObjC
category does), which reaches into pywebview's internals. `install_app_hooks` checks for what it relies on and reports
False rather than half-installing, the self-test runs it in CI on a Mac, and the cost of it
failing is only that Cmd+Q hides instead of quitting — the menu bar's Quit still works.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

_log = logging.getLogger("cagentic.desktop")

CLI_LINK = Path("/usr/local/bin/cagentic")
CLI_NAME = "cagentic-cli"  # beside the app's own executable in Contents/MacOS (cagentic.spec)

_hooks: dict[str, Callable[[], None]] = {}
_category: Any = None
_menus = False


# ---------------------------------------------------------------------------- the bundle ----


def bundle_path(executable: str | None = None) -> Path | None:
    """The Cagentic.app this process runs from, or None from a source checkout."""
    exe = Path(executable or sys.executable).resolve()
    for parent in exe.parents:
        if parent.suffix == ".app":
            return parent
    return None


def is_translocated(executable: str | None = None) -> bool:
    """Whether macOS is running the app from a randomized read-only copy.

    An app opened straight from Downloads (or from the disk image) runs from a path like
    /private/var/folders/.../AppTranslocation/<id>/d/Cagentic.app that changes every launch, so
    anything that stores the app's path — start at login, the terminal command — would point
    at nothing tomorrow. Moving the app to Applications ends it.
    """
    return "/AppTranslocation/" in str(Path(executable or sys.executable))


def cli_executable(executable: str | None = None) -> Path | None:
    """The bundled terminal CLI, when this is the installed app."""
    bundle = bundle_path(executable)
    if bundle is None:
        return None
    path = bundle / "Contents" / "MacOS" / CLI_NAME
    return path if path.is_file() else None


# ------------------------------------------------------------------ the terminal command ----


def cli_link_target(link: Path = CLI_LINK) -> Path | None:
    """Where the `cagentic` command currently points, or None when there isn't one."""
    try:
        return Path(os.readlink(link)) if link.is_symlink() else None
    except OSError:
        return None


def cli_installed(link: Path = CLI_LINK, executable: str | None = None) -> bool:
    target = cli_executable(executable)
    return target is not None and cli_link_target(link) == target


def link_script(target: Path, link: Path = CLI_LINK) -> str:
    """The shell command that makes the link. /usr/local/bin doesn't exist on a new Mac."""
    # as_posix: it is a Mac shell command even when the tests build it on Windows.
    return (
        f"mkdir -p {shlex.quote(link.parent.as_posix())} && "
        f"ln -sfn {shlex.quote(target.as_posix())} {shlex.quote(link.as_posix())}"
    )


def applescript_for(script: str) -> str:
    """`do shell script` with macOS's own administrator prompt; the password never reaches us."""
    escaped = script.replace("\\", "\\\\").replace('"', '\\"')
    prompt = "Cagentic wants to add the cagentic command to your terminal."
    return f'do shell script "{escaped}" with prompt "{prompt}" with administrator privileges'


def install_cli(link: Path = CLI_LINK, executable: str | None = None) -> tuple[bool, str]:
    """Make the `cagentic` terminal command. Returns (ok, a sentence to show the person)."""
    target = cli_executable(executable)
    if target is None:
        return False, "The terminal command comes with the installed app, not a source checkout."
    if is_translocated(executable):
        return False, "Move Cagentic to your Applications folder first, then try again."
    if cli_link_target(link) == target:
        return True, "The cagentic command is already set up."
    script = link_script(target, link)
    try:
        # Without a password first: a Mac whose /usr/local/bin the person owns (Homebrew on
        # Intel set that up) needs no prompt at all.
        if subprocess.run(["/bin/sh", "-c", script], capture_output=True, timeout=10).returncode:
            done = subprocess.run(
                ["osascript", "-e", applescript_for(script)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if done.returncode:
                if "-128" in done.stderr:  # the person pressed Cancel
                    return False, "Cancelled. The terminal command wasn't added."
                _log.warning("terminal command install failed: %s", done.stderr.strip())
                return False, f"Couldn't add the terminal command. In Terminal, run: sudo {script}"
    except (OSError, subprocess.SubprocessError):
        _log.warning("terminal command install failed", exc_info=True)
        return False, f"Couldn't add the terminal command. In Terminal, run: sudo {script}"
    return True, "Done. Open a new terminal window and type cagentic."


# ---------------------------------------------------------------------------- Cocoa ---------


def on_main_thread(func: Callable[..., Any], *args: Any) -> None:
    """Run a Cocoa call on the main thread, where AppKit insists it runs."""
    try:
        from PyObjCTools import AppHelper

        AppHelper.callAfter(func, *args)
    except Exception:
        _log.debug("could not reach the main thread", exc_info=True)


def set_dock_visible(visible: bool) -> None:
    """Show or hide the Dock icon: regular app while the window is up, accessory while hidden."""

    def apply() -> None:
        import AppKit

        app = AppKit.NSApplication.sharedApplication()
        policy = (
            AppKit.NSApplicationActivationPolicyRegular
            if visible
            else AppKit.NSApplicationActivationPolicyAccessory
        )
        app.setActivationPolicy_(policy)
        if visible:
            app.activateIgnoringOtherApps_(True)

    on_main_thread(apply)


_work: Any = None  # what macOS has been told about


def stay_awake(on: bool) -> None:
    """Whether macOS leaves out sending the Mac to sleep because nobody touches it.

    Nor does it slow the app down for having no window open ("App Nap") while this is on. The
    screen turns off as always, and closing the lid or choosing "Sleep" still does what it says.
    """
    global _work
    try:
        from Foundation import NSActivityUserInitiated, NSProcessInfo

        process = NSProcessInfo.processInfo()
        if on and _work is None:
            _work = process.beginActivityWithOptions_reason_(
                NSActivityUserInitiated, "Cagentic is working"
            )
        elif not on and _work is not None:
            process.endActivity_(_work)
            _work = None
    except Exception:
        _log.debug("could not tell macOS about sleep", exc_info=True)


# ------------------------------------------------------------------------- notifications ----

# Seconds in which macOS says that it has taken a message. After that it goes the other way.
TAKEN_WITHIN = 4.0
_clicks: dict[str, Callable[[], None]] = {}  # what a click on each message does
_taken: set[str] = set()
_listener: Any = None  # macOS itself keeps no hold of it


def notify(
    title: str, body: str, clicked: Callable[[], None], otherwise: Callable[[], None]
) -> None:
    """A message in the corner of the screen in Cagentic's own name. A click on it does *clicked*.

    `osascript` sends one in the name of "Script Editor", which is also what a click on it opens,
    and shows none at all before that program is allowed to. But macOS needn't take ours either: a
    source checkout has no name, and nobody known has signed the app. *otherwise* is for then.
    """
    key = uuid.uuid4().hex
    _clicks[key] = clicked
    for old in list(_clicks)[:-50]:
        del _clicks[old]

    def send() -> None:
        try:
            from Foundation import NSUserNotification, NSUserNotificationCenter

            center = NSUserNotificationCenter.defaultUserNotificationCenter()
            if center is not None:
                center.setDelegate_(_hears_of_messages())
                message = NSUserNotification.alloc().init()
                message.setIdentifier_(key)
                message.setTitle_(title)
                message.setInformativeText_(body)
                center.deliverNotification_(message)
        except Exception:
            _log.debug("no message in Cagentic's own name", exc_info=True)

    def look() -> None:
        if key in _taken:
            _taken.discard(key)
        else:
            _clicks.pop(key, None)
            otherwise()

    on_main_thread(send)
    later = threading.Timer(TAKEN_WITHIN, look)
    later.daemon = True
    later.start()


def _hears_of_messages() -> Any:
    global _listener
    if _listener is None:
        import objc
        from Foundation import NSObject

        class CagenticMessages(NSObject):
            @objc.typedSelector(b"Z@:@@")
            def userNotificationCenter_shouldPresentNotification_(
                self, center: Any, message: Any
            ) -> bool:
                return True  # or nothing shows while a window of ours is in front

            @objc.typedSelector(b"v@:@@")
            def userNotificationCenter_didDeliverNotification_(
                self, center: Any, message: Any
            ) -> None:
                _taken.add(str(message.identifier()))

            @objc.typedSelector(b"v@:@@")
            def userNotificationCenter_didActivateNotification_(
                self, center: Any, message: Any
            ) -> None:
                # One from before the last start opens the window.
                does = _clicks.pop(str(message.identifier()), None) or _hooks.get("reopen")
                if does is not None:
                    threading.Thread(target=does, name="cagentic-message", daemon=True).start()

        _listener = CagenticMessages.alloc().init()
    return _listener


def _session_ends() -> bool:
    """Whether macOS wants the app to quit because the person logs out, restarts or shuts down.

    Its request carries a reason then; an ordinary quit has none, or isn't an Apple event at all.
    """
    try:
        from Foundation import NSAppleEventManager

        event = NSAppleEventManager.sharedAppleEventManager().currentAppleEvent()
        reason = int.from_bytes(b"why?", "big")  # kEventParamReason
        return event is not None and event.attributeDescriptorForKeyword_(reason) is not None
    except Exception:
        _log.debug("could not tell why the app has to quit", exc_info=True)
        return False


def _terminate() -> int:
    """What the app says when macOS asks whether it may end, and what it does about it."""
    if _session_ends():
        # Told "not now", macOS gives up the whole logout or restart: "Cagentic interrupted it".
        try:
            _hooks.get("session end", lambda: None)()
        except Exception:
            _log.warning("the clean-up before a logout failed", exc_info=True)
        return 1  # NSTerminateNow
    # Quit the way the menu bar's Quit does — close the window so pywebview's loop ends and the
    # runtime shuts down in order — and cancel this terminate, which would otherwise exit()
    # underneath it.
    _call("quit")
    return 0  # NSTerminateCancel


def install_app_hooks(
    on_quit: Callable[[], None],
    on_reopen: Callable[[], None],
    on_session_end: Callable[[], None] | None = None,
) -> bool:
    """Give pywebview's app delegate a real Cmd+Q and Dock-click reopen. Main thread, before
    webview.start(). False when pywebview's internals aren't what this expects.

    *on_session_end* has to be done when it returns: the process ends right after it.
    """
    global _category
    _hooks["quit"] = on_quit
    _hooks["reopen"] = on_reopen
    if on_session_end is not None:
        _hooks["session end"] = on_session_end
    if _category is not None:
        return True
    try:
        import objc
        from webview.platforms import cocoa

        delegate = cocoa.BrowserView.AppDelegate
        if not hasattr(delegate, "applicationShouldTerminate_"):
            _log.warning("pywebview's app delegate changed; Cmd+Q will hide the window")
            return False

        # The same encoding pywebview's own method was registered with (PyObjC refuses a
        # replacement whose signature differs, even NSUInteger "Q" for its "I").
        @objc.typedSelector(b"I@:@")
        def applicationShouldTerminate_(self: Any, app: Any) -> int:
            return _terminate()

        @objc.typedSelector(b"Z@:@Z")
        def applicationShouldHandleReopen_hasVisibleWindows_(
            self: Any, app: Any, has_visible: bool
        ) -> bool:
            _call("reopen")
            return True

        # What a PyObjC category does underneath, without its rule that the category class be
        # named like the class it extends: replace and add methods on pywebview's delegate.
        objc.classAddMethods(
            delegate,
            [applicationShouldTerminate_, applicationShouldHandleReopen_hasVisibleWindows_],
        )
        _category = delegate
        return True
    except Exception:
        _log.warning("could not install the macOS app hooks", exc_info=True)
        return False


# What WebKit's menu for a right click offers and this window has no use for. Most of it leads away
# from the app's one page, and nothing but another start leads back. Its other entries stay, the
# ones without a name too: those are for text, like cutting or a word spelled better.
NOT_IN_THE_MENU = frozenset(
    f"WKMenuItemIdentifier{name}"
    for name in (
        "GoBack GoForward Reload InspectElement OpenLink OpenLinkInNewWindow OpenFrameInNewWindow "
        "OpenImageInNewWindow OpenMediaInNewWindow DownloadLinkedFile DownloadImage DownloadMedia"
    ).split()
)


def install_menus() -> bool:
    """What a Mac app's menus have and pywebview's don't, before webview.start().

    Its Edit menu knows no Undo and no Redo, there is no Window menu, so Cmd+M did nothing, and a
    right click opened nothing at all: no Copy, no Paste, no spelling. False when pywebview isn't
    what this expects.
    """
    global _menus
    if _menus:
        return True
    try:
        import objc
        from webview.platforms import cocoa

        view, page = cocoa.BrowserView, cocoa.BrowserView.WebKitHost
        build = view._recreate_menus

        def _recreate_menus(self: Any, *args: Any) -> Any:
            menu = build(self, *args)
            try:
                _complete_menus(menu, view.app)
            except Exception:
                _log.warning("the menus stay as pywebview makes them", exc_info=True)
            return menu

        @objc.typedSelector(b"v@:@@")
        def willOpenMenu_withEvent_(self: Any, menu: Any, event: Any) -> None:
            if not cocoa._state["debug"]:
                _right_click(menu)

        objc.classAddMethods(page, [willOpenMenu_withEvent_])
        view._recreate_menus = _recreate_menus
        _menus = True
        return True
    except Exception:
        _log.warning("could not install the macOS menus", exc_info=True)
        return False


def _items(menu: Any) -> list[Any]:
    return [menu.itemAtIndex_(i) for i in range(menu.numberOfItems())]


def _complete_menus(main: Any, app: Any) -> None:
    from AppKit import NSMenu, NSMenuItem

    for item in _items(main):
        edit = item.submenu()
        keys = {str(entry.keyEquivalent()) for entry in _items(edit)} if edit is not None else set()
        if "v" in keys and "z" not in keys:
            for at, (title, action, key) in enumerate(
                (("Undo", "undo:", "z"), ("Redo", "redo:", "Z"))
            ):
                edit.insertItemWithTitle_action_keyEquivalent_atIndex_(title, action, key, at)
            edit.insertItem_atIndex_(NSMenuItem.separatorItem(), 2)
    window = NSMenu.alloc().initWithTitle_("Window")
    for title, action, key in (
        ("Minimize", "performMiniaturize:", "m"),
        ("Zoom", "performZoom:", ""),
        ("Close Window", "performClose:", "w"),
    ):
        window.addItemWithTitle_action_keyEquivalent_(title, action, key)
    main.addItemWithTitle_action_keyEquivalent_("Window", None, "").setSubmenu_(window)
    app.setWindowsMenu_(window)  # macOS adds its own there, like the places on the screen


def _right_click(menu: Any) -> None:
    """Take out what doesn't fit, in the place where pywebview takes out everything."""
    from .desktop_windows import menu_leaves_out

    try:
        entries = [
            (str(item.identifier() or ""), "Separator" if item.isSeparatorItem() else "")
            for item in _items(menu)
        ]
        for i in reversed(menu_leaves_out(entries, lambda name: name not in NOT_IN_THE_MENU)):
            menu.removeItemAtIndex_(i)
    except Exception:
        _log.warning("no menu for a right click", exc_info=True)
        menu.removeAllItems()


def set_up_page(zoom: float) -> None:
    """Before the app's page is opened. Tab goes to its buttons and links too, as it does on Windows.

    A Mac's web view stops only at what can be written in, so without a mouse nobody got to a chat,
    a setting or a menu, unless "Keyboard navigation" is on in System Settings.
    """
    _with_the_page(lambda page: page.configuration().preferences().setTabFocusesLinks_(True))
    if zoom != 1.0:
        set_zoom(zoom)


def set_zoom(zoom: float) -> bool:
    """How large the page is, as Cmd and + change it in a browser."""
    if _bar is not None:
        _bar.zoom = zoom
        on_main_thread(_lay_out_title_bar)
    return _with_the_page(lambda page: page.setPageZoom_(zoom))


def _with_the_page(change: Callable[[Any], Any]) -> bool:
    try:
        from webview.platforms import cocoa

        pages = [view.webview for view in list(cocoa.BrowserView.instances.values())]
    except Exception:
        _log.warning("could not get at the page", exc_info=True)
        return False

    def apply() -> None:
        try:
            for page in pages:
                change(page)
        except Exception:
            _log.warning("could not change the page", exc_info=True)

    on_main_thread(apply)
    return bool(pages)


# ------------------------------------------------------------------------- the title bar ----

LIGHTS_LEFT = 20  # where the red button begins; the page's rows begin about there, too
LIGHTS_GAP = 4  # between the green button and the page's own first one, beside that one's padding
ROW_CENTRE = 28  # the middle of the page's top row (.hud-header in app.css), at a zoom of 1

_bar: _TitleBar | None = None
_bar_listener: Any = None


class _TitleBar:
    """The window's three buttons, moved into the top row of the page.

    macOS puts them where its own, lower bar would have them, and does so again after every change
    of the window's size, so they are put back each time. An empty toolbar would make the bar
    higher without that, but in full screen it is a strip of its own above the page.
    """

    def __init__(self, window: Any) -> None:
        self.window = window
        self.zoom = 1.0
        self.full_screen = False
        self.ends = LIGHTS_LEFT + 52  # where the green button does
        self.pressed: Any = None  # the last time the mouse went down in the window

    def buttons(self) -> list[Any]:
        return [self.window.standardWindowButton_(kind) for kind in (0, 1, 2)]

    def lay_out(self) -> None:
        if self.full_screen:
            return  # macOS has them in the bar that comes down with the menu bar
        buttons = self.buttons()
        height = 2 * ROW_CENTRE * self.zoom
        bar = buttons[0].superview().superview()
        frame = bar.frame()
        frame.size.height = height
        frame.origin.y = self.window.frame().size.height - height
        bar.setFrame_(frame)
        apart = buttons[1].frame().origin.x - buttons[0].frame().origin.x
        for at, button in enumerate(buttons):
            place = button.frame()
            place.origin.x = LIGHTS_LEFT + at * apart
            place.origin.y = (height - place.size.height) / 2
            button.setFrameOrigin_(place.origin)
        # Once, at the end: another thread reads it to tell the page (`title_bar_room`). Half-way
        # through the three it got the end of the first, and the page's button lay under the others.
        self.ends = place.origin.x + place.size.width


def install_title_bar(window: Any, on_change: Callable[[], None]) -> bool:
    """Let the page fill the whole window, before it is shown. Main thread.

    *on_change* is called when the window goes into full screen or out of it. False when the
    window isn't what this expects; then it keeps the bar that pywebview gives it.
    """
    global _bar, _bar_listener
    before = None
    try:
        from AppKit import NSColor, NSEvent
        from Foundation import NSNotificationCenter, NSObject

        bar = _TitleBar(window)
        if not all(bar.buttons()):
            return False

        class CagenticTitleBar(NSObject):
            def changed_(self, note: Any) -> None:
                _lay_out_title_bar()

            def fills_(self, note: Any) -> None:
                bar.full_screen = True
                on_change()

            def filled_(self, note: Any) -> None:
                bar.full_screen = False
                _lay_out_title_bar()
                on_change()

        def goes_down(event: Any) -> Any:
            if event.window() == window:
                bar.pressed = event
            return event

        before = window.styleMask()
        # pywebview paints the bar grey; the page is to show through it.
        window.contentView().superview().subviews().lastObject().setBackgroundColor_(
            NSColor.clearColor()
        )
        window.setTitlebarAppearsTransparent_(True)
        window.setTitleVisibility_(1)  # NSWindowTitleHidden: still in the Window menu
        window.setStyleMask_(before | 1 << 15)  # NSWindowStyleMaskFullSizeContentView
        bar.lay_out()
        listener = CagenticTitleBar.alloc().init()
        center = NSNotificationCenter.defaultCenter()
        for name, does in (
            ("DidResize", "changed:"),
            ("DidBecomeKey", "changed:"),
            ("DidResignKey", "changed:"),
            ("DidChangeBackingProperties", "changed:"),
            ("WillEnterFullScreen", "fills:"),
            ("DidExitFullScreen", "filled:"),
        ):
            center.addObserver_selector_name_object_(
                listener, does, f"NSWindow{name}Notification", window
            )
        # NSEventMaskLeftMouseDown. The window is dragged from there (`drag_window`).
        watch = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(1 << 1, goes_down)
        _bar, _bar_listener = bar, (listener, watch)
        return True
    except Exception:
        _log.warning("the window keeps the title bar macOS gives it", exc_info=True)
        if before is not None:
            window.setStyleMask_(before)
            window.setTitlebarAppearsTransparent_(False)
            window.setTitleVisibility_(0)
        return False


def _lay_out_title_bar() -> None:
    if _bar is not None:
        try:
            _bar.lay_out()
        except Exception:
            _log.warning("could not place the window's buttons", exc_info=True)


def title_bar_room() -> float | None:
    """How much of its top row the page leaves to the window's buttons, in the page's own pixels.

    They stay as large as they are when the page is zoomed. None without `install_title_bar`.
    """
    if _bar is None:
        return None
    return 0 if _bar.full_screen else round((_bar.ends + LIGHTS_GAP) / _bar.zoom, 1)


def drag_window() -> None:
    """The mouse, held down on an empty part of the page's top row, takes the window along."""

    def drag() -> None:
        from AppKit import NSEvent

        if _bar is None or _bar.pressed is None or not NSEvent.pressedMouseButtons() & 1:
            return  # let go of in the meantime
        # With the event of the movement, which is the current one, the window stays where it is.
        _bar.window.performWindowDragWithEvent_(_bar.pressed)

    on_main_thread(drag)


def title_bar_double_click() -> None:
    """What System Settings says a double click on a window's title bar does."""

    def act() -> None:
        from Foundation import NSUserDefaults

        if _bar is None:
            return
        does = NSUserDefaults.standardUserDefaults().stringForKey_("AppleActionOnDoubleClick")
        if does == "Minimize":
            _bar.window.performMiniaturize_(None)
        elif does != "None":
            _bar.window.performZoom_(None)

    on_main_thread(act)


def _call(name: str) -> None:
    hook = _hooks.get(name)
    if hook is not None:
        # Off the main thread: both hooks end in pywebview calls that queue work back onto it.
        threading.Thread(target=hook, name=f"cagentic-{name}", daemon=True).start()


def shared_application() -> Any:
    """pywebview's NSApplication, for pystray to share. Importing cocoa creates it."""
    from webview.platforms import cocoa

    return cocoa.BrowserView.app
