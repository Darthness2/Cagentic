"""Settings says what is so, and does what it says (Dec 2026).

Three people used the app for an hour each and wrote down what annoyed them. Around Settings it
was sentences that weren't true (what is deleted, whether commands are confined), switches that
did nothing yet, a permission that stayed on for good without a sign of it, and words that need
the app's inside to be understood.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
from imap_stand_in import MailServer, mail

from cagentic import (
    browser,
    config,
    desktop,
    github,
    inbox,
    paired_devices,
    personal_os,
    sessions,
    storage,
    workspaces,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.tool_labels import GROUP_LABELS

DAY = 24 * 3600


class _NullClient:
    def chat(self, _model, _messages, **_kwargs):
        return {"content": ""}

    def chat_stream(self, _model, _messages, **_kwargs):
        yield ""

    def list_models(self):
        return []


@pytest.fixture
def make_gateway(tmp_path, monkeypatch):
    """A gateway of its own settings folder, working in tmp_path/work."""
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    work = tmp_path / "work"
    work.mkdir()

    def make(cfg: dict | None = None) -> Gateway:
        agent = Agent(_NullClient(), "test-model", work, stream=True)
        return Gateway(agent, {} if cfg is None else cfg, port=18974)

    return make


# -- backups go by age ---------------------------------------------------------


def _backup_ages(now: float) -> list[int]:
    return [round((now - storage._made_at(copy)) / DAY) for copy in storage.list_backups()]


def test_somebody_who_opens_the_app_once_a_week_keeps_no_old_chats(tmp_path, monkeypatch):
    # Seven copies were kept, whatever their age: 42 days for one start a week, while the page
    # says that a deleted chat is out of the backups after 7 days.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    start = time.time()

    for week in range(7):
        now = start + week * 7 * DAY + week * 60
        assert storage.maybe_backup(now) is not None
        assert max(_backup_ages(now)) <= 7

    assert _backup_ages(now) == [0]


def test_old_backups_go_also_on_a_day_that_makes_none(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    storage.backup_now(now - 9 * DAY)
    storage.backup_now(now - 3600)

    assert storage.maybe_backup(now) is None, "an hour ago is recent enough"
    assert _backup_ages(now) == [0]


def test_the_newest_backup_is_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    for age in (30, 20):
        storage.backup_now(now - age * DAY)
    monkeypatch.setattr(storage, "backup_now", lambda _now=None: 1 / 0)

    assert storage.maybe_backup(now) is None
    assert _backup_ages(now) == [20]


def test_a_copy_somebody_made_by_hand_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    storage.backups_dir().mkdir()
    own = storage.backups_dir() / "state-before-the-trip.sqlite3"
    own.write_bytes(b"mine")

    storage.maybe_backup(time.time())

    assert own.read_bytes() == b"mine"
    assert own not in storage.list_backups()


def test_a_backup_made_while_the_clock_was_wrong_holds_nothing_up(tmp_path, monkeypatch):
    # It counted as the newest one until 2031, so no copy was made any more.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    now = time.time()
    storage.backup_now(now + 5 * 365 * DAY)

    assert storage.maybe_backup(now) is not None
    assert _backup_ages(now) == [0]


def test_half_a_backup_does_not_count_as_one(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("sessions", "s1", {"id": "s1"})
    real = sqlite3.connect

    class Full:
        """The database as it is when the disk is full: it can't be copied."""

        def __init__(self, db):
            self.db = db

        def backup(self, _target):
            raise sqlite3.OperationalError("database or disk is full")

        def close(self):
            self.db.close()

    def connect(path, **kw):
        db = real(path, **kw)
        return Full(db) if kw and path == storage.database_path() else db

    monkeypatch.setattr(storage.sqlite3, "connect", connect)
    assert storage.maybe_backup() is None
    assert storage.list_backups() == []


# -- deleting says exactly what happens ----------------------------------------


def test_a_deleted_chat_is_only_in_the_backups(make_gateway):
    # The page says it is deleted. Its words could still be read in the database file, where
    # SQLite had only marked their place as free.
    gw = make_gateway()
    for word in ("walrus", "ocelot"):
        chat = sessions.make("test")
        chat["id"] = word
        for turn in range(3):  # saved again and again, as a chat is
            chat["messages"] = [{"role": "user", "content": f"the {word} plan {turn} " * 400}]
            sessions.save(chat)
    storage.backup_now()

    assert "error" not in gw.delete_chat("walrus")

    holding = {
        path.name
        for path in config.config_dir().rglob("*")
        if path.is_file() and b"walrus" in path.read_bytes()
    }
    assert holding == {copy.name for copy in storage.list_backups()}
    assert sessions.load("ocelot")["messages"][0]["content"].startswith("the ocelot plan 2")


# -- the folder Cagentic works in ----------------------------------------------


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder of the test's own."""
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(Path, "home", lambda: folder)
    return folder


def _attach(gw: Gateway, name: str = "cat.png") -> str:
    """Send a picture in the open chat, and keep the chat. Returns where the page finds it."""
    sent, status = gw.save_upload(name, base64.b64encode(b"a picture").decode())
    assert status == 200, sent
    gw.engine.messages.append({"role": "user", "content": f"@{sent['path']} what is this?"})
    gw._save_current()
    return sent["path"]


def test_a_folder_picked_in_settings_is_where_cagentic_works_from_then_on(
    make_gateway, tmp_path, home
):
    chosen = tmp_path / "elsewhere" / "Work"
    chosen.mkdir(parents=True)
    cfg = config.load()
    gw = make_gateway(cfg)
    with pytest.raises(workspaces.WorkspaceError):
        gw.set_workspace(str(chosen))  # a path that comes over HTTP is held to the allowed ones

    assert gw.choose_workspace(str(chosen)) == {"workspace": str(chosen)}

    assert gw.agent.state.workspace == chosen
    assert str(chosen) in gw.engine.messages[0]["content"], "the model is told"
    assert gw.new_chat()["id"] and gw.agent.state.workspace == chosen
    assert workspaces.at_start(config.load(), home) == (chosen, "")
    # A chat that belongs to a folder in the home folder goes on opening after the next start.
    (home / "garden").mkdir()
    allowed = workspaces.WorkspacePolicy.from_config(config.load(), chosen)
    assert allowed.validate(str(home / "garden")) == home / "garden"

    assert "error" not in gw.choose_workspace(str(home))
    assert config.load()["gateway"]["workspace"] is None, "the home folder is what it starts with"


def test_a_folder_that_is_not_there_at_a_start_is_named_and_stays_chosen(tmp_path, home):
    drive = tmp_path / "usb" / "Work"
    cfg = {"gateway": {"workspace": str(drive)}}

    folder, said = workspaces.at_start(cfg, home)
    assert folder == home
    assert str(drive) in said and "home folder" in said

    drive.mkdir(parents=True)
    assert workspaces.at_start(cfg, home) == (drive, "")


def test_folders_somebody_wrote_down_as_the_limit_stay_the_limit(make_gateway, tmp_path):
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    outside.mkdir()
    limit = {"workspace_roots": [str(work)]}
    gw = make_gateway({"gateway": dict(limit)})

    assert "allows only" in gw.choose_workspace(str(outside))["error"]
    assert gw.agent.state.workspace == work
    picked_before = {"gateway": {**limit, "workspace": str(outside)}}
    assert workspaces.at_start(picked_before, work)[0] == work


def test_the_folder_does_not_change_under_a_running_reply(make_gateway, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    gw = make_gateway()
    with gw._turn_lock:
        assert "still working" in gw.choose_workspace(str(other))["error"]
    assert gw.agent.state.workspace == tmp_path / "work"
    assert "error" not in gw.choose_workspace(str(other))


def test_pictures_of_earlier_chats_are_found_and_deleted_after_the_folder_changed(
    make_gateway, tmp_path, home
):
    other = tmp_path / "other"
    other.mkdir()
    gw = make_gateway()
    chats = {}
    for name in ("first", "second"):
        path = _attach(gw)
        chats[name] = (gw.session["id"], path)
        gw.new_chat()
    chat_id, path = chats["first"]
    copy = tmp_path / "work" / path
    assert copy.is_file()

    gw.choose_workspace(str(other))
    gw.load_chat(chat_id)
    assert gw.read_picture(path) == (b"a picture", "image/png")

    gw.delete_chat(chat_id)
    assert not copy.parent.exists()
    gw.delete_all_chats()
    assert not (tmp_path / "work" / ".cagentic" / "uploads").exists()
    assert gw._folders_with_uploads() == []


def test_the_window_asks_for_a_folder_in_the_systems_own_way(tmp_path, monkeypatch):
    asked: list[tuple] = []

    class Window:
        picks: object = None

        def create_file_dialog(self, kind, directory=""):
            asked.append((kind, directory))
            return self.picks

    class Working:
        chosen: list[str] = []

        def workspace_folder(self) -> Path:
            return tmp_path

        def choose_workspace(self, path: str) -> dict:
            self.chosen.append(path)
            return {"workspace": path}

    app = desktop.DesktopApp(tmp_path / "desktop.log")
    app.window, app.gateway = Window(), Working()
    api = desktop.DesktopApi(app)

    # pywebview 6 names its kinds of windows in one place, 5 had a constant for each.
    six = types.SimpleNamespace(FileDialog=types.SimpleNamespace(FOLDER=20))
    five = types.SimpleNamespace(FOLDER_DIALOG=20)
    for library in (six, five):
        monkeypatch.setitem(sys.modules, "webview", library)
        for nothing in (None, (), ("",)):
            app.window.picks = nothing
            assert api.choose_workspace() == {}
        app.window.picks = ("/there/Work",)
        assert api.choose_workspace() == {"workspace": "/there/Work"}
    assert set(asked) == {(20, str(tmp_path))}
    assert app.gateway.chosen == ["/there/Work"] * 2

    opened: list[Path] = []
    monkeypatch.setattr(desktop, "open_folder", opened.append)
    api.open_workspace()
    assert opened == [tmp_path]


# -- acting without asking -----------------------------------------------------


def test_acting_without_asking_ends_when_the_app_quits(make_gateway):
    # One click, no sign of it anywhere, and it was still on after a restart, for good.
    cfg = config.load()
    gw = make_gateway(cfg)

    assert gw.update_settings({"yolo": True})["yolo"] is True
    assert gw.agent.state.yolo
    gw.update_settings({"user_name": "Mete"})  # a save of something else doesn't take it along
    assert config.load()["yolo"] is False

    assert gw.update_settings({"yolo": False})["yolo"] is False
    assert gw.handle_cmd("yolo", "on")["ok"]
    assert gw.get_settings()["yolo"] and config.load()["yolo"] is False


def test_turning_it_off_also_takes_back_what_was_saved_elsewhere(make_gateway):
    # The terminal keeps it, and so did the app before.
    config.save({**config.load(), "yolo": True})
    gw = make_gateway(config.load())
    gw.update_settings({"yolo": True})
    gw.update_settings({"yolo": False})
    assert config.load()["yolo"] is False


def test_the_command_says_what_it_means_and_for_which_folder(make_gateway, monkeypatch, home):
    gw = make_gateway()
    monkeypatch.setattr(gw, "_commands_confined", lambda: True)
    said = gw.handle_cmd("yolo", "on")["text"]
    assert (
        "\u201cwork\u201d" in said and "until you quit" in said and "any of your files" not in said
    )

    gw.choose_workspace(str(home))
    monkeypatch.setattr(gw, "_commands_confined", lambda: False)
    said = gw.handle_cmd("yolo", "on")["text"]
    assert "your home folder" in said and "any of your files" in said


# -- tools: what a person gets, what is missing, and the truth about commands ----


@pytest.mark.parametrize(
    "backend, powershell, confined",
    [
        ("seatbelt", False, True),
        ("bwrap", False, True),
        ("appcontainer", True, True),
        ("none", False, False),
        ("bwrap", True, False),  # PowerShell is confined on Windows only
    ],
)
def test_the_commands_row_says_what_a_command_can_reach_here(
    make_gateway, monkeypatch, backend, powershell, confined
):
    # It said "each one confined to the workspace" on every computer, also where the approval
    # card said "it can change any file you can".
    monkeypatch.setattr("cagentic.sandbox.backend", lambda _config=None: backend)
    monkeypatch.setattr(
        gateway_module.shutil, "which", lambda name: "/bin/pwsh" if powershell else None
    )
    gw = make_gateway()

    settings = gw.get_settings()
    row = next(g for g in settings["tool_groups"] if g["name"] == "shell")
    assert settings["commands_confined"] is confined
    assert ("only change files in its folder" in row["hint"]) is confined
    assert ("any of your files" in row["hint"]) is not confined
    assert gw._confinement("run_bash", {}).get("unconfined", False) is (backend == "none")

    gw.config["shell"] = {"sandbox": "off"}
    assert gw.get_settings()["commands_confined"] is False


def test_tools_are_listed_by_what_a_person_gets_and_the_insides_are_folded(make_gateway):
    from cagentic.tools import TOOL_GROUPS

    gw = make_gateway()
    groups = gw.get_settings()["tool_groups"]
    assert {g["name"] for g in groups} == set(TOOL_GROUPS), "none can go missing"
    assert [g["label"] for g in groups if not g["more"]] == [
        "Files",
        "Web",
        "Commands",
        "Memory",
        "Notes",
        "Reminders",
        "Calendar and goals",
        "Browser",
        "GitHub",
        "Pictures",
        "Charts and tables",
        "Connected services",  # was folded away, where nobody found Notion
    ]
    assert all(g["hint"].endswith(".") for g in groups)

    gw.config["mcp"] = {"servers": {"notion": {"command": ["x"]}, "slack": {"command": ["y"]}}}
    mcp = next(g for g in gw.get_settings()["tool_groups"] if g["name"] == "mcp")
    assert not mcp["more"] and "notion, slack" in mcp["hint"]


def test_browser_says_whether_chrome_is_there(make_gateway):
    gw = make_gateway({"browser": {"enabled": False, "port": 0}})
    assert gw.connections()["browser"] == {} and gw.agent.state.browser is None, "it is off"

    # Switching it on is what somebody does who wants it, whatever the settings file said.
    says = gw.update_settings({"tool_groups": {"browser": True}})["connections"]["browser"]
    bridge = gw.agent.state.browser
    try:
        assert not says["connected"] and not says["note"]
        assert (Path(says["folder"]) / "manifest.json").is_file(), "there is something to load"
        assert gw.config["browser"]["enabled"] is True
        gw.update_settings({"tool_groups": {"browser": True}})
        assert gw.agent.state.browser is bridge

        bridge.note_auth_failure()
        assert gw.connections()["browser"]["note"] == browser.OLD_KEY
        bridge._seen["chrome"] = time.monotonic()
        assert gw.connections()["browser"] == {"connected": True, "note": "", "folder": ""}
        assert bridge.token not in json.dumps(gw.get_settings()), "the key lies in the folder"
    finally:
        bridge.stop()


# A server with one tool, for a computer without npx.
SERVER = r"""
import json, sys
for line in sys.stdin:
    asked = json.loads(line)
    result = {"protocolVersion": "2025-06-18", "capabilities": {}, "tools": [{"name": "search"}]}
    if "id" in asked:
        print(json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result}), flush=True)
"""


def test_a_server_is_added_where_it_is_switched_on(make_gateway, tmp_path):
    """The only way was to write into a file whose place Settings didn't name, and to restart."""
    key = "ntn_" + "5" * 30
    (tmp_path / "server.py").write_text(SERVER, encoding="utf-8")
    entry = {"command": sys.executable, "args": [str(tmp_path / "server.py")], "env": {"KEY": key}}
    gw = make_gateway(config.load())

    def servers(said: dict) -> dict[str, str]:
        assert key not in json.dumps(said), "a key never goes to the page"
        return {one["name"]: one["said"] for one in said["connections"]["mcp"]["servers"]}

    try:
        assert (
            "isn't a whole block" in gw.change_server({"do": "add", "text": '{"notes": {'})["error"]
        )
        said = gw.change_server({"do": "add", "text": json.dumps({"mcpServers": {"notes": entry}})})
        assert servers(said) == {"notes": "1 tool"}
        assert config.load()["mcp"]["servers"] == {"notes": entry}
        running = gw.agent.state.mcp.servers["notes"]
        assert running.running

        said = gw.change_server({"do": "switch", "name": "notes", "on": False})
        assert servers(said) == {"notes": "Switched off"}
        group = next(g for g in said["tool_groups"] if g["name"] == "mcp")
        assert "notes" not in group["hint"] and not group["more"], "and it is still to be found"
        until = time.monotonic() + 5
        while running.running and time.monotonic() < until:
            time.sleep(0.02)
        assert not running.running
        assert servers(gw.change_server({"do": "switch", "name": "notes", "on": True})) == {
            "notes": "1 tool"
        }

        assert servers(gw.change_server({"do": "remove", "name": "notes"})) == {}
        assert config.load()["mcp"]["servers"] == {}
        assert "error" in gw.change_server({"do": "remove", "name": "notes"})
        assert "error" in gw.change_server({})
    finally:
        gw.agent.state.mcp.shutdown()


@pytest.fixture
def calendar_address():
    """The private address of a calendar, on this computer."""
    text = (
        "BEGIN:VCALENDAR\r\nX-WR-CALNAME:Work\r\nBEGIN:VEVENT\r\nUID:a\r\nSUMMARY:Dentist\r\n"
        "DTSTART;VALUE=DATE:20270104\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
    )

    class Feed(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/private-5f3a/basic.ics" else 404)
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, *_said):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Feed)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/private-5f3a/basic.ics"
    server.shutdown()
    server.server_close()


def _accounts(said: dict, *secrets: str) -> dict[str, dict]:
    assert not said.get("error"), said
    assert not [one for one in secrets if one in json.dumps(said)], "no password goes to the page"
    return {one["name"]: one for one in said["connections"]["life"]["all"]}


def test_a_calendar_is_connected_where_it_is_switched_on(make_gateway, calendar_address):
    """The only way was to paste the private address into a chat, where it stays, and where a model
    in the cloud reads it."""
    gw = make_gateway()
    assert gw.connections()["life"] == {}
    gw.update_settings({"tool_groups": {"life": True}})
    assert gw.connections()["life"] == {"all": []}
    add = {"do": "add", "kind": "calendar", "address": calendar_address.replace("5f3a", "old")}
    assert "no calendar at this address" in gw.change_account(add)["error"]
    assert gw.connections()["life"] == {"all": []}, "what can't be read isn't kept"

    work = _accounts(gw.change_account({**add, "address": calendar_address}), "5f3a")["Work"]
    assert work["said"].startswith("1 event, read today at ")
    assert [event["title"] for event in personal_os.list_events()] == ["Dentist"]
    assert _accounts(gw.change_account({"do": "read", "kind": "calendar", "id": work["id"]}))
    assert (
        _accounts(gw.change_account({"do": "remove", "kind": "calendar", "id": work["id"]})) == {}
    )
    assert personal_os.list_events() == []
    assert "error" in gw.change_account({})


def test_a_mailbox_is_connected_where_it_is_switched_on(make_gateway):
    gw = make_gateway()
    gw.update_settings({"tool_groups": {"life": True}})
    with MailServer() as server:
        server.folders["INBOX"] = [mail(1, "Invoice")]
        add = {"do": "add", "kind": "mailbox", "address": "me@example.test"}
        add["host"] = f"127.0.0.1:{server.port}"
        assert "was not accepted" in gw.change_account({**add, "password": "typo"})["error"]
        secrets = ("app-password", "new-one")
        said = _accounts(gw.change_account({**add, "password": "app-password"}), *secrets)
        mine = said["me@example.test"]
        assert mine["said"].startswith("1 unread, checked today at ") and not mine["refused"]

        server.people["me@example.test"] = "new-one"
        there = {"kind": "mailbox", "id": mine["id"]}
        said = _accounts(gw.change_account({"do": "read", **there}), *secrets)
        assert said["me@example.test"]["refused"]
        assert "type the new one here." in said["me@example.test"]["said"], "and there is the field"
        for wrong in ("typo", " "):
            assert "error" in gw.change_account({"do": "password", **there, "password": wrong})
        change = {"do": "password", **there, "password": "new-one"}
        said = _accounts(gw.change_account(change), *secrets)
        assert said["me@example.test"]["said"].startswith("1 unread")
        assert not said["me@example.test"]["refused"]

        assert len(inbox.list_items()) == 1
        assert _accounts(gw.change_account({"do": "remove", **there})) == {}
        assert inbox.list_items() == []


def test_cancel_ends_the_connecting(make_gateway):
    gw = make_gateway()
    gw.update_settings({"tool_groups": {"life": True}})
    with MailServer() as server:
        server.silent = True
        add = {"do": "add", "kind": "mailbox", "address": "me@example.test"}
        add |= {"host": f"127.0.0.1:{server.port}", "password": "app-password"}
        said: list[dict] = []
        waits = threading.Thread(target=lambda: said.append(gw.change_account(add)))
        waits.start()
        time.sleep(0.3)
        gw.change_account({"do": "stop"})
        waits.join(3)
        assert not waits.is_alive() and "error" in said[0]
        assert gw.connections()["life"] == {"all": []}


@pytest.mark.parametrize(
    ("path", "change"),
    [
        ("/api/servers", {"do": "add", "text": '{"x": {"command": "calc"}}'}),
        ("/api/accounts", {"do": "stop"}),
    ],
)
def test_only_this_computer_can_be_told_what_to_connect(make_gateway, path, change):
    """A server is a program. A paired phone, or whoever holds its key, mustn't get to name one,
    and a password is given at the computer."""
    gw = make_gateway()
    gw.port = gw.requested_port = 18975
    assert gw.start()
    try:
        phone, _device = paired_devices.pair("phone")

        def ask(token: str) -> requests.Response:
            headers = {"X-Cagentic-Token": token}
            url = f"http://127.0.0.1:{gw.port}{path}"
            return requests.post(url, json=change, headers=headers, timeout=5)

        assert ask("wrong").status_code == 403
        refused = ask(phone)
        assert refused.status_code == 403 and "on the computer" in refused.json()["error"]
        assert "servers" not in gw.config.get("mcp", {})
        assert ask(gw.token).status_code == 200
    finally:
        gw.stop()


def test_the_extension_comes_with_the_app():
    assert browser._shipped_version()
    root = Path(__file__).resolve().parent.parent
    for spec in ("windows", "macos"):
        text = (root / "packaging" / spec / "cagentic.spec").read_text(encoding="utf-8")
        assert '(str(ROOT / "extension"), "extension")' in text


class _GitHub:
    """What api.github.com answers to one question."""

    def __init__(self, monkeypatch) -> None:
        self.asked: list[str] = []
        self.status, self.body = 200, {"login": "octocat"}
        monkeypatch.setattr(github.hang_up, "get", self.get)
        for name in ("GITHUB_TOKEN", "GH_TOKEN"):
            monkeypatch.delenv(name, raising=False)

    def get(self, url, headers=None, **_kw):
        self.asked.append(headers["Authorization"])
        if self.status == 0:
            raise requests.ConnectionError("offline")
        return types.SimpleNamespace(status_code=self.status, json=lambda: self.body)


def test_a_github_token_is_asked_for_checked_and_never_sent_back(make_gateway, monkeypatch):
    hub = _GitHub(monkeypatch)
    gw = make_gateway(config.load())
    assert gw.connections()["github"] == {"token": False, "hint": "", "from_env": False}

    secret = "github_pat_0123456789WXYZ"
    answer = gw.update_settings({"github_token": f"GITHUB_TOKEN={secret}"})

    assert answer["connections"]["github"] == {
        "token": True,
        "hint": "WXYZ",
        "from_env": False,
        "login": "octocat",
    }
    assert hub.asked == [f"Bearer {secret}"]
    assert secret not in json.dumps(answer) + json.dumps(gw.bootstrap())
    assert gw.agent.state.github_token == secret and config.load()["github"]["token"] == secret

    assert not gw.update_settings({"github_token": ""})["connections"]["github"]["token"]
    assert gw.agent.state.github_token is None and config.load()["github"]["token"] is None
    assert len(hub.asked) == 1


def test_a_github_token_that_github_refuses_says_so_at_once(make_gateway, monkeypatch):
    hub = _GitHub(monkeypatch)
    gw = make_gateway()
    hub.status = 401
    said = gw.update_settings({"github_token": "half-a-token"})["connections"]["github"]
    assert "didn't accept" in said["problem"]

    hub.status = 0  # offline: that says nothing about the token
    said = gw.update_settings({"github_token": "another-token"})["connections"]["github"]
    assert said["token"] and "problem" not in said and "login" not in said

    assert "token" in gw.update_settings({"github_token": "two words"})["error"]
    assert gw.agent.state.github_token == "another-token"


def test_a_github_token_from_the_environment_is_named_as_that(make_gateway, monkeypatch):
    _GitHub(monkeypatch)
    monkeypatch.setitem(os.environ, "GH_TOKEN", "from-the-shell-0123")
    said = make_gateway().connections()["github"]
    assert said["token"] and said["from_env"] and said["hint"] == "0123"


def test_a_tool_that_a_sentence_sends_you_to_is_there_under_that_name():
    """ "Goals and calendar" had become "Calendar and goals" in the list it told you to look in."""
    page = "".join(
        gateway_module._asset_text(name).replace(r"\u201c", "“").replace(r"\u201d", "”")
        for name in ("index.html", "app.js")
    )
    named = re.findall(r"“([^”]+)”(?: is off)? under Tools", page)
    assert len(named) == page.count("under Tools") >= 3
    assert set(named) <= {label for label, _hint in GROUP_LABELS.values()}
