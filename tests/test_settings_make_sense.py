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
import sqlite3
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import requests

from cagentic import (
    browser,
    config,
    desktop,
    github,
    paired_devices,
    personal_os,
    proactive,
    reminders,
    sessions,
    storage,
    workspaces,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway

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


# -- notices say what they are about -------------------------------------------


@pytest.fixture
def own_store(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    storage._MIGRATED.clear()


def _afternoon() -> float:
    """14:05 today, so that no minute or two of a test crosses midnight."""
    today = time.localtime()
    return time.mktime((today.tm_year, today.tm_mon, today.tm_mday, 14, 5, 0, 0, 0, -1))


def test_a_reminder_goes_off_in_its_own_words(own_store):
    # The notice said "1 overdue deadline", and with a second one "2 overdue deadlines" and the
    # words of the first: what the second was about was never said.
    now = _afternoon()
    reminders.add("Call the landlord", due_at=now)
    reminders.add("Send the invoice", due_at=now + 120)

    (first,) = proactive.scan(now=now)
    assert first["title"] == "Call the landlord"
    assert first["body"] == "Cagentic reminder, due at 14:05"
    assert proactive.scan(now=now + 60) == []
    (second,) = proactive.scan(now=now + 120)
    assert second["title"] == "Send the invoice"
    assert proactive.scan(now=now + 180) == []


def test_a_reminder_that_is_not_done_comes_back_the_next_day(own_store):
    now = _afternoon()
    call = reminders.add("Call the landlord", due_at=now)
    bins = reminders.add("Take the bins out", due_at=now + 60)
    assert len(proactive.scan(now=now + 60)) == 2

    reminders.update(bins.id, status="done")
    assert proactive.scan(now=now + 60 + DAY - 120) == [], "not at midnight, and not before"
    (again,) = proactive.scan(now=now + DAY)
    assert (again["title"], again["body"]) == (
        "Call the landlord",
        "Cagentic reminder, due yesterday at 14:05",
    )

    # Put off to another time: it comes then, and says that time.
    later = now + 2 * DAY + 600
    reminders.update(call.id, due_at=later)
    assert proactive.scan(now=later - 600) == []
    (moved,) = proactive.scan(now=later)
    assert moved["body"] == time.strftime("Cagentic reminder, due at %H:%M", time.localtime(later))

    reminders.update(call.id, status="cancelled", due_at=now + 3 * DAY)
    assert proactive.scan(now=now + 3 * DAY) == []


def test_a_pile_of_reminders_is_one_notice_with_all_their_words(own_store):
    now = _afternoon()
    for n, words in enumerate(("Water the plants", "Pay the rent", "Call Ada", "Buy milk")):
        reminders.add(words, due_at=now - (4 - n) * DAY)

    (notice,) = proactive.scan(now=now)
    assert notice["title"] == "4 reminders are due"
    assert notice["body"] == "Water the plants \u00b7 Pay the rent \u00b7 Call Ada \u00b7 Buy milk"
    assert proactive.scan(now=now + 60) == []


def test_a_long_reminder_is_readable_to_its_end(own_store):
    now = _afternoon()
    words = "Ask the landlord about the heating, the window in the kitchen and the second key"
    reminders.add(words, due_at=now)

    (notice,) = proactive.scan(now=now)
    assert notice["title"] == words
    assert notice["body"].startswith(words + "\n")


def test_an_event_is_announced_once_and_not_every_minute(own_store):
    # "Dentist starts in 40 min", "in 39 min", "in 38 min": sixty notices for one event.
    now = _afternoon()
    personal_os.create_event("Dentist", start_at=now + 40 * 60, end_at=now + 70 * 60)

    told = [item for minute in range(41) for item in proactive.scan(now=now + minute * 60)]

    assert [(item["title"], item["body"]) for item in told] == [
        ("Dentist starts in 40 min", "At 14:45.")
    ]


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_a_reminder_in_any_language_reaches_the_screen(monkeypatch, platform):
    ran: list[list[str]] = []
    monkeypatch.setattr(proactive.sys, "platform", platform)
    monkeypatch.setattr(proactive.os, "name", "posix")
    monkeypatch.setattr(proactive.subprocess, "run", lambda cmd, **_kw: ran.append(cmd))

    proactive._desktop_notify({"title": '-- "M\u00fcll" rausbringen', "body": "a\nb"})

    if platform == "darwin":  # a string AppleScript can read: it knows \" and \n, not \u00fc
        assert ran[0][-1] == (
            'display notification "a\\nb" with title "-- \\"M\u00fcll\\" rausbringen"'
        )
    else:
        assert ran[0] == ["notify-send", "--", '-- "M\u00fcll" rausbringen', "a\nb"]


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
    assert ("only change files in the workspace" in row["hint"]) is confined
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
        "Charts and tables",
    ]
    assert all(g["hint"].endswith(".") for g in groups)

    gw.config["mcp"] = {"servers": {"notion": {"command": ["x"]}, "slack": {"command": ["y"]}}}
    mcp = next(g for g in gw.get_settings()["tool_groups"] if g["name"] == "mcp")
    assert not mcp["more"] and "notion, slack" in mcp["hint"]


def test_browser_says_whether_chrome_is_there(make_gateway, monkeypatch):
    gw = make_gateway({"browser": {"enabled": False, "port": 0}})
    assert gw.connections()["browser"]["state"] == "closed"
    assert gw.browser_code() == {"code": ""}

    opened: list[browser.BrowserBridge] = []

    def start(self) -> bool:
        self.token, self._server = "a-code", object()
        opened.append(self)
        return True

    monkeypatch.setattr(browser.BrowserBridge, "start", start)
    # Switching it on is what somebody does who wants it, whatever the settings file said.
    state = gw.update_settings({"tool_groups": {"browser": True}})["connections"]["browser"]
    assert state["state"] == "waiting" and gw.config["browser"]["enabled"] is True
    assert gw.browser_code() == {"code": "a-code"}
    gw.update_settings({"tool_groups": {"browser": True}})
    assert len(opened) == 1

    opened[0].note_auth_failure()
    assert gw.connections()["browser"]["state"] == "refused", "it has another code"
    opened[0]._heartbeat()
    assert gw.connections()["browser"]["state"] == "connected"
    assert "a-code" not in json.dumps(gw.get_settings())


def test_the_extension_comes_with_the_app():
    folder = browser.extension_folder()
    assert folder is not None and json.loads((folder / "manifest.json").read_text())["name"]
    root = Path(__file__).resolve().parent.parent
    for spec in ("windows", "macos"):
        text = (root / "packaging" / spec / "cagentic.spec").read_text(encoding="utf-8")
        assert '(str(ROOT / "extension"), "extension")' in text


def test_only_this_computers_page_gets_the_code_for_chrome(make_gateway, monkeypatch):
    gw = make_gateway({"gateway": {"auto_port": True}})
    monkeypatch.setattr(gw, "browser_code", lambda: {"code": "a-code"})
    phone, _device = paired_devices.pair("phone")
    assert gw.start()
    try:

        def ask(token: str) -> tuple[int, str]:
            request = urllib.request.Request(
                f"http://127.0.0.1:{gw.port}/api/browser/code",
                data=b"{}",
                headers={"X-Cagentic-Token": token},
            )
            try:
                with urllib.request.urlopen(request, timeout=10) as answer:
                    return answer.status, answer.read().decode()
            except urllib.error.HTTPError as refused:
                return refused.code, ""

        assert ask(gw.token) == (200, json.dumps({"code": "a-code"}))
        assert ask(phone) == (403, "")
    finally:
        gw.stop()


class _GitHub:
    """What api.github.com answers to one question."""

    def __init__(self, monkeypatch) -> None:
        self.asked: list[str] = []
        self.status, self.body = 200, {"login": "octocat"}
        monkeypatch.setattr(github.requests, "get", self.get)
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
