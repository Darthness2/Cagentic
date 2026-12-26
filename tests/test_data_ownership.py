"""Your data has a second copy, a way out, and a way to be erased.

The Dec 2026 checklist audit found one SQLite file holding everything with no
backup (gap 7), an export that covered chats only, and no way to erase it all
short of finding the folder by hand (gap 8).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time

import pytest

from cagentic import (
    config,
    learn,
    memory,
    notes,
    paired_devices,
    personal_os,
    sessions,
    skills,
    storage,
)
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.gateway import Gateway


class _NullClient:
    def chat(self, _model, _messages, **_kwargs):
        return {"content": ""}

    def chat_stream(self, _model, _messages, **_kwargs):
        yield ""

    def list_models(self):
        return []


DAY = 24 * 3600


def _gateway(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    agent = Agent(_NullClient(), "test-model", tmp_path, stream=True)
    return Gateway(agent, {}, port=18986)


# -- backups -------------------------------------------------------------------


def test_a_backup_is_a_working_copy_of_the_database(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1", "title": "run a 10k"})

    copy = storage.backup_now()
    assert copy is not None and copy.exists()

    import sqlite3

    db = sqlite3.connect(copy)
    try:
        row = db.execute("SELECT payload FROM objects WHERE key='g1'").fetchone()
    finally:
        db.close()
    assert "run a 10k" in row[0]


def test_backups_happen_at_most_daily_and_keep_a_week(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1"})
    start = time.time()

    assert storage.maybe_backup(start) is not None
    assert storage.maybe_backup(start + 60) is None  # too soon

    for day in range(1, 12):  # each day a little later than the day before
        assert storage.maybe_backup(start + day * (DAY + 60)) is not None
    assert len(storage.list_backups()) == 7


def test_the_daily_copies_do_not_fill_the_disk(tmp_path, monkeypatch):
    """The photos in a chat are in every copy of it: with 300 MB of them, a week took 2 GB."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1", "title": "x" * 500_000})
    size = storage.backup_now(1.8e9).stat().st_size
    for room, kept in ((size * 4.5, 4), (size, 2)):
        monkeypatch.setattr(storage, "BACKUP_ROOM", room)
        for day in range(1, 6):
            now = 1.8e9 + day * (DAY + 60)
            assert storage.maybe_backup(now) or room == size
        copies = storage.list_backups()
        assert len(copies) == kept and storage._made_at(copies[-1]) == int(now)


def test_nobody_waits_until_the_daily_copy_is_made(tmp_path, monkeypatch):
    """The first start of a day began with a copy of everything, and the window stayed empty until
    that was done."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1", "title": "run a 10k"})
    connect = storage._connect

    class Copying:
        def __init__(self, db) -> None:
            self.db = db

        def backup(self, *args, **kwargs) -> None:
            other = threading.Thread(target=storage.put, args=("os_goals", "g2", {"id": "g2"}))
            other.start()
            other.join(5)
            assert not other.is_alive()
            self.db.backup(*args, **kwargs)

    @contextlib.contextmanager
    def connected():
        with connect() as db:
            yield Copying(db) if threading.current_thread() is copying else db

    copying = threading.current_thread()
    monkeypatch.setattr(storage, "_connect", connected)
    copy = storage.backup_now()
    monkeypatch.setattr(storage, "_connect", connect)
    assert copy and storage._sound(copy)
    assert len(storage.list_values("os_goals")) == 2


def test_a_copy_that_was_never_finished_does_not_stay(tmp_path, monkeypatch):
    """It holds every chat, those as well that have been deleted since."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1"})
    storage.backup_now()
    now = time.time()
    left, at_work = (storage.backups_dir() / f"state-20260101-00000{n}.part" for n in (1, 2))
    for part in (left, at_work):
        part.write_bytes(b"half a copy")
    os.utime(left, (now - 7200, now - 7200))
    storage.delete_old_backups(now)
    assert not left.exists() and at_work.exists() and len(storage.list_backups()) == 1


def test_a_failed_backup_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    storage.put("os_goals", "g1", {"id": "g1"})
    monkeypatch.setattr(storage, "backup_now", lambda _now=None: 1 / 0)
    assert storage.maybe_backup() is None


# -- export everything ---------------------------------------------------------


def test_export_everything_has_more_than_chats_and_no_secrets(tmp_path, monkeypatch):
    gw = _gateway(tmp_path, monkeypatch)
    memory.remember("Mete prefers tea")
    notes.write("groceries", "oat milk")
    steps = "1. Ferns first, with a full can.\n2. Then the rest, half a can each.\n3. Empty the saucers."
    skills.save_skill("Water the plants", "How the plants in the living room are watered", steps)
    personal_os.create_goal("ship 0.6")
    storage.put(
        "os_calendar_connections",
        "c1",
        {"id": "c1", "name": "Work", "password": "hunter2", "username": "me"},
    )
    paired_devices.pair("phone")
    gw.config.setdefault("providers", {}).setdefault("openai", {})["api_key"] = "sk-live-9876543210"
    # Whoever has a calendar's private address can read it, and an MCP server's keys go by any name.
    private = "https://calendar.google.com/calendar/ical/me/private-5f3a9c/basic.ics"
    # What a failed update leaves behind: requests quotes the whole address.
    failed = f"HTTPError: 404 Client Error: Not Found for url: {private}"
    storage.put(
        "os_integrations", "g1", {"id": "g1", "name": "Home", "url": private, "last_error": failed}
    )
    gw.config["mcp"] = {
        "servers": {
            "db": {"command": "pg-mcp", "env": {"DATABASE_URL": "postgres://me:hunter3@db/x"}},
            "web": {"url": "https://mcp.example.com", "headers": {"X-Pass": "hunter4"}},
            # Many servers are set up with the key in the command line or in the address itself.
            "list": {"command": ["npx", "-y", "maps-mcp", "--key", "hunter5"], "enabled": True},
            "args": {"command": "uvx", "args": ["pg", "postgres://me:hunter6@db/x"]},
            "hosted": {"url": "https://mcp.example.org/s/hunter7/mcp?key=hunter8"},
        }
    }
    gw.config["hooks"] = {"Stop": [{"command": "curl -d done https://chat.example/T0/hunter9"}]}
    gw.config["providers"]["openai"]["base_url"] = "https://me:hunter10@models.example.net/v1"
    rule = "run_bash(curl -H 'Authorization: Bearer ghp_0123456789abcdefghijABCDEFGHIJ' x.example)"
    gw.config["permissions"] = {"allow": [rule, "run_bash(git status)"], "deny": []}

    out = gw.export_everything()
    text = json.dumps(out)

    assert "Mete prefers tea" in text
    assert out["notes"]["groceries"].strip() == "oat milk"
    assert "Ferns first" in out["skills"]["water-the-plants"]  # "everything" had no skills in it
    assert "ship 0.6" in text
    # Not even a masked piece of a key: the page says they are left out.
    for secret in ("hunter", "5f3a9c", "sk-l", "3210", "ghp_"):
        assert secret not in text, secret
    for kept in ("pg-mcp", "calendar.google.com", "npx", "mcp.example.org", "run_bash(git status)"):
        assert kept in text, kept
    assert out["settings"]["providers"]["openai"]["base_url"] == "https://models.example.net/v1"
    assert paired_devices.NAMESPACE not in out["store"]


# -- erase all data ------------------------------------------------------------


def test_erase_removes_every_kind_of_data_but_keeps_settings(tmp_path, monkeypatch):
    gw = _gateway(tmp_path, monkeypatch)
    root = config.config_dir()
    cfg = config.load()
    cfg["model"] = "qwen3:8b"
    config.save(cfg)

    session = sessions.make("test")
    session["messages"] = [{"role": "user", "content": "secret plans"}]
    sessions.save(session)
    memory.remember("Mete lives in a lighthouse")
    notes.write("diary", "dear diary")
    personal_os.create_goal("learn the cello")
    token, _device = paired_devices.pair("phone")
    storage.backup_now()
    (root / "screenshots").mkdir()
    (root / "screenshots" / "shot-1.png").write_bytes(b"a page in their browser")

    result = gw.erase_all_data()
    assert "error" not in result and result["left_behind"] == []
    assert not (root / "screenshots").exists()

    assert memory.list_memories(everything=True) == []
    assert not (root / "notes").exists() or not any((root / "notes").iterdir())
    assert personal_os.list_goals() == []
    assert not paired_devices.token_is_paired(token)
    assert storage.list_backups() == []
    every_chat = [sessions.load(e["id"]) for e in sessions.list_all()]
    assert all("secret plans" not in json.dumps(c) for c in every_chat if c)
    # Settings survive: the app still opens set up.
    assert config.load()["model"] == "qwen3:8b"
    # And the app is left with a fresh chat to type into.
    assert result["current"]["id"]


def test_erase_needs_explicit_confirmation_over_http(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request

    gw = _gateway(tmp_path, monkeypatch)
    gw.port = gw.requested_port = 18985
    assert gw.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw.port}/api/data/erase",
            data=b"{}",
            headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            status = 200
        except urllib.error.HTTPError as exc:
            status = exc.code
        assert status == 400
    finally:
        gw.stop()


def test_erased_text_is_not_left_readable_in_any_file(tmp_path, monkeypatch):
    # Rows were deleted, but SQLite keeps their text in freed pages and in the log beside the file.
    gw = _gateway(tmp_path, monkeypatch)
    for n in range(30):
        memory.remember(f"Pangolin number {n} lives in lighthouse {n * 7}")
    session = sessions.make("test")
    session["messages"] = [{"role": "user", "content": "pangolin plans " * 400}]
    sessions.save(session)
    storage.backup_now()

    assert gw.erase_all_data()["left_behind"] == []

    for path in config.config_dir().rglob("*"):
        if path.is_file():
            assert b"angolin" not in path.read_bytes(), path.name


def test_a_deleted_chat_is_gone_from_every_file(tmp_path, monkeypatch):
    # The transcript of each chat stayed behind: every word of it, and every file a tool had read.
    from cagentic.services import transcript

    gw = _gateway(tmp_path, monkeypatch)
    ids = {}
    for word in ("walrus", "ocelot"):
        session = sessions.make("test")
        session["messages"] = [{"role": "user", "content": f"the {word} plan"}]
        sessions.save(session)
        transcript.record(session["id"], "user", f"the {word} plan")
        ids[word] = session["id"]
    transcript.record("deleted-long-ago", "user", "the pangolin plan")

    def holding(word):
        found = (p for p in config.config_dir().rglob("*") if p.is_file())
        return sorted(p.name for p in found if word.encode() in p.read_bytes())

    gw.delete_chat(ids["walrus"])
    assert f"{ids['walrus']}.jsonl" not in holding("walrus")
    assert f"{ids['ocelot']}.jsonl" in holding("ocelot")

    gw.delete_all_chats()
    assert holding("walrus") == holding("ocelot") == holding("pangolin") == []


@pytest.mark.parametrize("wipe", ["erase_all_data", "delete_all_chats"])
def test_a_wipe_takes_the_attachments_of_every_chat(tmp_path, monkeypatch, wipe):
    # They sit in the workspace, not in the data folder, so nothing removed them.
    import base64

    folder = tmp_path / "thesis"
    folder.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", os.pathsep.join([str(tmp_path), str(folder)]))
    gw = _gateway(tmp_path, monkeypatch)
    (tmp_path / ".cagentic").mkdir()
    (tmp_path / ".cagentic" / "settings.json").write_text("{}")
    assert gw.save_upload("passport.txt", base64.b64encode(b"number 123").decode())[1] == 200
    pinned = sessions.make("test")
    pinned["project"] = {"kind": "gatewayFolder", "value": str(folder)}
    sessions.save(pinned)
    kept = folder / ".cagentic" / "uploads" / pinned["id"]
    kept.mkdir(parents=True)
    (kept / "draft.txt").write_text("chapter one")

    assert not getattr(gw, wipe)().get("left_behind")

    assert not (tmp_path / ".cagentic" / "uploads").exists()
    assert not (folder / ".cagentic" / "uploads").exists()
    assert (tmp_path / ".cagentic" / "settings.json").exists(), "the folder's own settings stay"


@pytest.mark.parametrize("wipe", ["erase_all_data", "delete_all_chats"])
def test_a_wipe_that_has_to_wait_says_what_for(tmp_path, monkeypatch, wipe):
    # It said "a chat is busy in another request", and nothing about what to do.
    gw = _gateway(tmp_path, monkeypatch)
    chat = sessions.make("test")
    chat["messages"] = [{"role": "user", "content": "hello"}]
    sessions.save(chat)
    stop = gw._interrupt_turn
    monkeypatch.setattr(gw, "_interrupt_turn", lambda chat, timeout=0.1: stop(chat, timeout))
    with gw._find_chat(chat["id"]).lock:  # a reply that doesn't end when it is asked to
        said = getattr(gw, wipe)()["error"]
    assert "still being written" in said and "Try again" in said
    assert sessions.load(chat["id"]), "nothing is deleted halfway"
    assert not gw._turn_lock.locked()


def test_a_deleted_chat_takes_only_its_own_attachments(tmp_path, monkeypatch):
    # "Delete all chats" removed these copies and deleting one chat left them in the workspace.
    folder = tmp_path / "thesis"
    folder.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", os.pathsep.join([str(tmp_path), str(folder)]))
    gw = _gateway(tmp_path, monkeypatch)
    copies = {}
    for name, where in (("gone", folder), ("kept", folder), ("also kept", tmp_path)):
        chat = sessions.make("test", title=name)
        if where is folder:
            chat["project"] = {"kind": "gatewayFolder", "value": str(folder)}
        chat["messages"] = [{"role": "user", "content": name}]
        sessions.save(chat)
        copies[name] = where / ".cagentic" / "uploads" / chat["id"] / "draft.txt"
        copies[name].parent.mkdir(parents=True)
        copies[name].write_text(name)

    gw.delete_chat(copies["gone"].parent.name)

    assert not copies["gone"].parent.exists()
    assert copies["kept"].exists() and copies["also kept"].exists()


class _Slow(_NullClient):
    """Answers the learning pass only once the test says so."""

    def __init__(self):

        self.began, self.go = threading.Event(), threading.Event()
        self.asked = 0

    def chat(self, model=None, messages=(), **_kwargs):
        self.asked += 1
        self.began.set()
        self.go.wait(5)
        fact = {"said": "my cat is called Miso", "text": "Mete has a cat called Miso"}
        return {"content": json.dumps({"memories": [fact], "skill": None})}


def _talk(gw):
    for said in ("my cat is called Miso", "she likes boxes"):
        name = f"{said} {len(gw.engine.messages)}"
        gw.engine.messages.append({"role": "user", "content": said, "_id": name})
        gw.engine.learner.note_turn(gw.session["id"], name, "test-model", 0)
    gw._save_current()


@pytest.mark.parametrize(
    "wipe",
    [
        lambda gw: gw.erase_all_data(),
        lambda gw: gw.delete_all_chats(),
        lambda gw: gw.delete_chat(gw.session["id"]),
        lambda gw: gw.memory_forget({"all": True}),
        lambda gw: gw.update_settings({"memory_learn": False}),
        lambda gw: gw.update_settings({"memory_enabled": False}),
    ],
)
def test_nothing_erased_is_learned_back(wipe, tmp_path, monkeypatch):
    # A chat that ends gets one last learning pass. So did a chat being erased: a few seconds
    # after "Erase all data", Cagentic knew the person's cat again.
    monkeypatch.setattr(learn, "passes", learn._Passes())
    monkeypatch.setattr(learn, "QUIET_SECONDS", 0.0)
    gw = _gateway(tmp_path, monkeypatch)
    client = gw._open.client = gw.engine.client = _Slow()

    # A pass already waiting for the model when the person erases...
    _talk(gw)
    gw.engine.maybe_learn(ending=True)
    running = learn.passes.thread
    assert client.began.wait(5)
    # ...and more that was said after it.
    _talk(gw)
    assert "error" not in wipe(gw)
    client.go.set()
    running.join(5)
    assert client.asked == 1
    assert memory.list_memories(everything=True) == []

    # Learning itself still works in what is said next.
    gw.update_settings({"memory_learn": True, "memory_enabled": True})
    _talk(gw)
    gw.engine.maybe_learn(ending=True)
    learn.passes.thread.join(5)
    assert [m.text for m in memory.list_memories()] == ["Mete has a cat called Miso"]
