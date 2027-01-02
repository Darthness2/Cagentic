"""The connection between Cagentic and its Chrome extension, with a stand-in for the extension.

Everything here goes over the real local server, the way the extension speaks to it. What the
extension itself does in a real browser is in tests/e2e/test_extension.py.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from cagentic import gateway, hang_up
from cagentic.browser import (
    ELSEWHERE,
    NOT_CONNECTED,
    OLD_KEY,
    OUTDATED,
    BrowserBridge,
    extension_folder,
)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    bridge = BrowserBridge(port=_free_port())
    assert bridge.start(), bridge.error
    # As it is a minute after the start: nobody is waited for.
    bridge._started = float("-inf")
    yield bridge
    bridge.stop()


def _soon(so, seconds: float = 5.0) -> bool:
    until = time.monotonic() + seconds
    while not so() and time.monotonic() < until:
        time.sleep(0.02)
    return so()


class _Chrome:
    """An extension that asks for commands and answers each with what `answer` returns."""

    def __init__(self, bridge: BrowserBridge, name: str = "one", answer=None) -> None:
        self.bridge, self.name = bridge, name
        self.answer = answer or (lambda command: (True, f"{name} did {command['action']}"))
        self.ids: list[int] = []
        self.closed = False
        self.poll: socket.socket | None = None
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        _soon(lambda: bridge._polls.get(name))

    def ports(self) -> list[int]:
        return [self.bridge.port]

    def ask(self, method: str, path: str, body: object = None, port: int | None = None) -> dict:
        port = port or self.bridge.port
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        headers = {"X-Cagentic-Token": self.bridge.token, "X-Cagentic-Browser": self.name}
        try:
            connection.connect()
            if path == "/next":
                self.poll = connection.sock
            connection.request(method, path, json.dumps(body) if body else None, headers)
            return json.loads(connection.getresponse().read())
        finally:
            connection.close()

    def _run(self) -> None:
        while not self.closed:
            for port in self.ports():
                try:
                    command = self.ask("GET", "/next", port=port)["command"]
                except (OSError, ValueError, http.client.HTTPException):
                    continue
                if command:
                    self.ids.append(command["id"])
                    threading.Thread(target=self._do, args=(command, port), daemon=True).start()
                break

    def _do(self, command: dict, port: int) -> None:
        ok, result = self.answer(command)
        if not self.closed:
            self.ask("POST", "/result", {"id": command["id"], "ok": ok, "result": result}, port)

    def close(self) -> None:
        self.closed = True
        while self.worker.is_alive():
            with contextlib.suppress(OSError):  # between two polls
                self.poll.shutdown(socket.SHUT_RDWR)
            self.worker.join(0.05)


def test_a_long_page_and_a_screenshot_arrive(bridge):
    """Anything over 64 KB was refused, and the tool waited half a minute for it."""
    page = "The harbour of Lindau was built in 1856. " * 50_000
    chrome = _Chrome(bridge, answer=lambda command: (True, {"text": page}))
    begun = time.monotonic()
    assert bridge.send("read", timeout=20) == {"ok": True, "result": {"text": page}}
    assert time.monotonic() - begun < 10
    chrome.close()


def test_nothing_that_listens_here_asks_the_network_for_a_name_first(bridge, monkeypatch):
    """Python's HTTP server looks up what 127.0.0.1 is called before it listens. On a Mac whose name
    server didn't answer, the terminal stood empty for more than twenty seconds."""
    bridge.stop()
    monkeypatch.setattr(socket, "getfqdn", lambda *_: pytest.fail("looked a name up"))
    assert bridge.start(), bridge.error
    gateway._GatewayHTTPServer(("127.0.0.1", 0), gateway._Handler).server_close()


def test_without_a_browser_the_answer_comes_at_once(bridge):
    begun = time.monotonic()
    assert bridge.send("tabs") == {"ok": False, "error": NOT_CONNECTED}
    assert time.monotonic() - begun < 1


def test_right_after_the_start_the_extension_gets_a_moment(bridge):
    bridge._started = time.monotonic()
    threading.Timer(0.5, lambda: _Chrome(bridge)).start()
    assert bridge.send("tabs") == {"ok": True, "result": "one did tabs"}


def test_looking_at_the_popup_does_not_make_it_connected(bridge):
    connection = http.client.HTTPConnection("127.0.0.1", bridge.port, timeout=5)
    connection.request("GET", "/ping")
    connection.getresponse().read()
    connection.request("GET", "/status", headers={"X-Cagentic-Token": bridge.token})
    assert json.loads(connection.getresponse().read())["connected"] is False
    connection.close()
    assert not bridge.is_connected()


def test_a_command_is_not_lost_on_a_poll_that_hung_up(bridge):
    """Chrome had ended the worker, and the bridge handed the command to its dead connection."""
    gone = _Chrome(bridge, "one")
    gone.close()
    time.sleep(0.1)  # a Mac tells the other end a moment later, and nobody can know before that
    box: dict = {}
    waiting = threading.Thread(target=lambda: box.update(bridge.send("read")), daemon=True)
    waiting.start()
    time.sleep(0.2)
    chrome = _Chrome(bridge, "one")  # the worker, started again
    waiting.join(10)
    where = (bridge._queue, bridge._handed, bridge._polls, bridge._seen, time.monotonic())
    assert box == {"ok": True, "result": "one did read"}, (chrome.ids, *where)
    chrome.close()


def test_closing_the_browser_ends_the_wait_for_it(bridge):
    chrome = _Chrome(bridge, answer=lambda command: threading.Event().wait())
    threading.Timer(0.3, chrome.close).start()
    begun = time.monotonic()
    answer = bridge.send("read", timeout=60)
    assert answer == {"ok": False, "error": "the browser was closed before it was done"}
    assert time.monotonic() - begun < 4


def test_stop_ends_the_wait_for_the_browser(bridge):
    chrome = _Chrome(bridge, answer=lambda command: threading.Event().wait())
    call = hang_up.Call()
    threading.Timer(0.3, call.hang_up).start()
    begun = time.monotonic()
    with hang_up.on(call):
        assert bridge.send("read")["ok"] is False
    assert time.monotonic() - begun < 2
    chrome.close()


@pytest.mark.parametrize(
    "ok, result, error",
    [
        (False, "Cannot access a chrome:// URL", "Cannot access a chrome:// URL"),
        (True, {"ok": False, "error": "no matching element"}, "no matching element"),
        (True, {"ok": False}, "the browser couldn't do that"),
    ],
)
def test_a_failure_says_why_and_counts_as_one(bridge, ok, result, error):
    """The first shape came out as "ERROR: None", the second was ticked off as done."""
    chrome = _Chrome(bridge, answer=lambda command: (ok, result))
    assert bridge.send("click") == {"ok": False, "error": error}
    assert [action["ok"] for action in bridge.status()["recent"]] == [False]
    chrome.close()


def test_after_a_restart_no_command_has_an_id_the_extension_has_seen(bridge):
    """They began at 1 again, and the extension leaves out what it thinks it did already."""
    chrome = _Chrome(bridge)
    for _ in range(3):
        bridge.send("tabs")
    chrome.close()
    time.sleep(0.01)
    assert BrowserBridge()._next_id > max(chrome.ids)


def test_two_browsers_do_not_share_the_work(bridge):
    """A page was opened in Chrome and then read in Edge."""
    chrome, edge = _Chrome(bridge, "chrome"), _Chrome(bridge, "edge")
    assert {bridge.send("tabs")["result"] for _ in range(6)} == {"chrome did tabs"}
    assert chrome.ask("GET", "/status")["in_use"] is True
    assert edge.ask("GET", "/status")["in_use"] is False

    edge.ask("POST", "/use")
    assert {bridge.send("tabs")["result"] for _ in range(3)} == {"edge did tabs"}

    edge.close()
    time.sleep(0.1)  # a Mac tells the other end a moment later, and nobody can know before that
    assert bridge.send("tabs").get("result") == "chrome did tabs"
    chrome.close()


def test_a_stopped_bridge_lets_go_of_the_extension(tmp_path, monkeypatch):
    """The extension's next poll went over the old connection, to a bridge that was no more."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    first = BrowserBridge(port=_free_port())
    assert first.start()
    chrome = _Chrome(first)
    begun = time.monotonic()
    first.stop()
    second = BrowserBridge(port=first.port)
    second.token = first.token
    assert second.start(), second.error
    try:
        assert second.send("tabs") == {"ok": True, "result": "one did tabs"}
        assert time.monotonic() - begun < 5
    finally:
        chrome.close()
        second.stop()


class _FromTheFolder(_Chrome):
    """One that was loaded from the folder Cagentic made, and reads there where to go."""

    def ports(self) -> list[int]:
        told = json.loads((extension_folder() / "connection.json").read_text("utf-8"))
        return list(dict.fromkeys([told["port"], told["usual"]]))


def test_the_app_and_a_terminal_both_have_the_browser(bridge):
    """The app stays in the tray and had the port, so a terminal opened with a warning, and the
    browser was out of its reach until the app was closed."""
    bridge.place_extension()
    chrome = _FromTheFolder(bridge)
    terminal = BrowserBridge(port=bridge.port)
    assert terminal.start() and terminal.error is None
    try:
        assert terminal.port != bridge.port
        # Opening one takes nothing away from the other.
        assert bridge.is_connected() and not terminal.is_connected()
        assert terminal.how_to_connect() == {"connected": True, "note": ELSEWHERE, "folder": ""}
        for cagentic in (terminal, bridge, terminal):
            begun = time.monotonic()
            assert cagentic.send("tabs") == {"ok": True, "result": "one did tabs"}
            assert time.monotonic() - begun < 2
        assert terminal.connect() and not bridge.is_connected()
    finally:
        terminal.stop()
    # Nobody has to ask for it: the popup, for one, would say that Cagentic isn't running.
    assert _soon(bridge.is_connected)
    chrome.close()


def test_a_site_blocked_in_the_popup_is_blocked_for_every_cagentic(bridge):
    """The one that had Chrome at that moment knew the rule, and the others opened the site."""
    bridge.place_extension()
    sent: list[dict] = []
    chrome = _FromTheFolder(bridge, answer=lambda command: (True, sent.append(command["sites"])))
    terminal = BrowserBridge(port=bridge.port)
    assert terminal.start()
    try:
        assert terminal.send("tabs")["ok"]
        rules = {"allow": [], "deny": ["bank.example"]}
        chrome.ask("POST", "/sites", rules, port=terminal.port)
        assert bridge.send("tabs")["ok"]
        assert sent == [{"allow": [], "deny": []}, rules]
        assert "blocked" in bridge.send("open", {"url": "https://bank.example"})["error"]
        assert bridge.status()["sites"] == rules
    finally:
        terminal.stop()
        chrome.close()


def test_a_poll_that_was_on_its_way_goes_to_the_one_who_called(bridge):
    """It had read where to go just before that changed, and stayed for the 25 seconds of a poll."""
    bridge.place_extension()
    terminal = BrowserBridge(port=bridge.port)
    assert terminal.start()
    try:
        terminal.call_chrome()
        begun = time.monotonic()
        assert bridge._take_command("one") is None
        assert time.monotonic() - begun < 1
    finally:
        terminal.stop()


def test_what_the_browser_is_doing_is_finished_when_another_cagentic_calls(bridge):
    bridge.place_extension()

    def slow(command):
        time.sleep(1.0 if command["action"] == "open" else 0)
        return True, command["action"]

    chrome = _FromTheFolder(bridge, answer=slow)
    terminal = BrowserBridge(port=bridge.port)
    assert terminal.start()
    try:
        answers: list[dict] = []
        page = {"url": "https://example.com"}
        opening = threading.Thread(target=lambda: answers.append(bridge.send("open", page)))
        opening.start()
        assert _soon(lambda: bridge._handed)
        assert terminal.send("tabs") == {"ok": True, "result": "tabs"}
        assert not answers
        opening.join(5)
        assert answers == [{"ok": True, "result": "open"}]
    finally:
        terminal.stop()
        chrome.close()


def test_another_program_on_the_port_does_not_shut_the_browser_out(tmp_path, monkeypatch):
    """Anki's add-on that other programs connect to listens on 8765 as well."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with socket.socket() as anki:
        anki.bind(("127.0.0.1", 0))
        anki.listen()
        bridge = BrowserBridge(port=anki.getsockname()[1])
        assert bridge.start(), bridge.error
        try:
            bridge.place_extension()
            chrome = _FromTheFolder(bridge)
            assert bridge.send("tabs") == {"ok": True, "result": "one did tabs"}
            chrome.close()
        finally:
            bridge.stop()


def test_somebody_who_asks_is_told_what_to_do(bridge):
    """The steps were shown to people whose extension only had an old key, or was an old one."""
    folder = str(extension_folder())
    assert bridge.how_to_connect() == {"connected": False, "note": "", "folder": folder}
    assert (extension_folder() / "manifest.json").is_file()
    bridge.note_auth_failure()
    assert bridge.how_to_connect() == {"connected": False, "note": OLD_KEY, "folder": folder}
    chrome = _Chrome(bridge)
    assert bridge.how_to_connect() == {"connected": True, "note": "", "folder": ""}
    chrome.close()
    old = _Chrome(bridge, "")
    assert bridge.how_to_connect() == {"connected": False, "note": OUTDATED, "folder": folder}
    old.close()


def test_an_extension_from_before_an_update_is_told_apart(bridge):
    """It takes the commands and answers them in the old way, and pages came out empty."""
    chrome = _Chrome(bridge, "")
    assert bridge.send("read") == {"ok": False, "error": OUTDATED}
    assert chrome.ids == []
    chrome.close()


def test_a_key_with_letters_that_ours_never_has_is_only_a_wrong_key(bridge):
    assert not bridge.verify_token("schl\xfcssel")
    assert bridge.verify_token(bridge.token)


def test_the_extension_is_put_in_place_with_its_key(bridge):
    """The key had to be found in a hidden file and pasted into the popup."""
    folder = bridge.place_extension()
    assert folder == extension_folder()
    assert json.loads((folder / "connection.json").read_text()) == {
        "port": bridge.port,
        "usual": bridge.port,
        "token": bridge.token,
    }
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    for name in ("background.js", "connection.js", "page.js", manifest["action"]["default_popup"]):
        assert (folder / name).is_file()

    # After an update: another port, a changed file, and one that is no longer part of it.
    (folder / "page.js").write_text("old")
    (folder / "gone.js").write_text("old")
    bridge.stop()
    later = BrowserBridge(port=_free_port())
    assert later.start(), later.error
    try:
        assert json.loads((folder / "connection.json").read_text())["port"] == later.port
        assert (folder / "page.js").read_text("utf-8") != "old"
        assert not (folder / "gone.js").exists()
    finally:
        later.stop()


def test_nobody_gets_the_extension_who_did_not_ask_for_it(bridge):
    assert not extension_folder().exists()


@pytest.mark.parametrize("system", ["windows", "macos"])
def test_the_installed_app_has_the_extension(system):
    """It came without, and nothing said where to get it."""
    spec = Path(__file__).parent.parent / "packaging" / system / "cagentic.spec"
    assert '(str(ROOT / "extension"), "extension")' in spec.read_text("utf-8")
