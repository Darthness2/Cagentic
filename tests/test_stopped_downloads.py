"""A stopped download leaves no half model on the computer.

Mete, Dec 2026: "make sure that cancelling downloads and just overall when a download is
stopped the half model doesnt stay on the pc".
"""

import json
import os
import shutil
import socket
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from cagentic import (
    model_hub,
    pull_cleanup,
    pull_progress,
    pull_records,
    pull_repair,
    storage,
)
from cagentic.ollama_client import OllamaClient

NEW, OLD, OTHER = "a" * 64, "b" * 64, "c" * 64
MODEL = "hf.co/a/b:Q4"


@pytest.fixture
def blobs(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(pull_cleanup, "SETTLE", 0.02)
    monkeypatch.setattr(pull_cleanup.pull_repair, "_model_dirs", lambda: [])
    folder = tmp_path / "models" / "blobs"
    folder.mkdir(parents=True)
    (folder.parent / "manifests").mkdir()
    (folder / f"sha256-{OLD}").write_bytes(b"installed long ago")
    yield folder
    while _managers:  # a worker left running would write into the next test
        _managers.pop().stop(2)


class _Ollama:
    """Writes the files a real one writes while it downloads."""

    host = "http://127.0.0.1:11434"

    def __init__(self, blobs, digest=NEW, end=None):
        self.blobs, self.digest, self.end = blobs, digest, end
        self.started = threading.Event()

    def models_folder(self):
        return self.blobs.parent

    def pull_stream(self, model):
        yield {"status": "pulling", "digest": f"sha256:{OLD}", "total": 5, "completed": 5}
        yield {"status": "pulling", "digest": f"sha256:{self.digest}", "total": 9, "completed": 0}
        _half(self.blobs, self.digest)
        self.started.set()
        while self.end is None:
            time.sleep(0.005)
            yield {"status": "pulling", "digest": f"sha256:{self.digest}", "total": 9}
        yield self.end


class _Finishing(_Ollama):
    """All bytes have arrived. Ollama 0.40 now checks and registers the model whoever hangs up."""

    def __init__(self, blobs, installed=()):
        super().__init__(blobs)
        self.installed = list(installed)
        self.go_on = threading.Event()

    def list_models_detailed(self):
        return [{"name": name} for name in self.installed]

    def delete_model(self, model):
        self.installed.remove(f"{model}:latest" if ":" not in model else model)
        (self.blobs / f"sha256-{NEW}").unlink()

    def pull_stream(self, model):
        yield {"status": "pulling", "digest": f"sha256:{NEW}", "total": 9, "completed": 9}
        (self.blobs / f"sha256-{NEW}").write_bytes(b"weights")
        try:
            yield {"status": "verifying sha256 digest"}
            self.started.set()
            self.go_on.wait(5)
            yield {"status": "writing manifest"}
        finally:
            self.installed.append(f"{model}:latest" if ":" not in model else model)
        yield {"status": "success"}


class _Silent(_Ollama):
    """A small file is in and a big one has begun before a word is said about either."""

    def has_blob(self, digest):
        return (self.blobs / digest.replace(":", "-")).exists()

    def list_models_detailed(self):
        return []

    def pull_stream(self, model):
        (self.blobs / f"sha256-{OTHER}").write_bytes(b"{}")
        _half(self.blobs, NEW)
        self.started.set()
        while True:
            time.sleep(0.005)
            yield {"status": "pulling manifest"}


PLAN = pull_repair.Plan("https://registry/v2/a", {f"sha256:{d}": 9 for d in (NEW, OLD, OTHER)})


def _half(blobs, digest):
    (blobs / f"sha256-{digest}-partial").write_bytes(b"half")
    (blobs / f"sha256-{digest}-partial-0").write_text("{}")


def _names(blobs):
    return sorted(p.name.replace("sha256-", "")[:1] + p.name[71:] for p in blobs.iterdir())


_managers = []


def _manager(ollama, **kw):
    manager = model_hub.PullManager(
        lambda: ollama,
        retry_delays=(),
        track=lambda name: pull_cleanup.Unfinished(ollama, name),
        **kw,
    )
    manager.CLEANUP_DELAYS = (0.05, 0.05, 0.05)
    _managers.append(manager)
    return manager


def _until(check):
    deadline = time.time() + 5
    while not check() and time.time() < deadline:
        time.sleep(0.01)
    assert check()


class _Mute:
    """A server that takes a request and never says a word."""

    def __init__(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.host = f"http://127.0.0.1:{self.server.getsockname()[1]}"

    def asked(self):
        conn, _ = self.server.accept()
        conn.settimeout(5)
        assert conn.recv(4096)
        return conn

    @staticmethod
    def hung_up(conn):
        """Reads to the end of what was sent; there is one only once the other side is gone."""
        while conn.recv(4096):
            pass
        conn.close()
        return True


@pytest.mark.parametrize("who", ["registry", "ollama"])
def test_cancel_works_while_the_registry_says_nothing(blobs, monkeypatch, who):
    # The flag was only looked at when a line arrived. Ollama sends none while it waits for the
    # registry, so the download, and the clearing up after it, went on for ten minutes.
    mute = _Mute()
    ollama = _Silent(blobs)
    if who == "ollama":
        ollama.pull_stream = OllamaClient(mute.host).pull_stream
    look = (lambda _name: pull_repair._get(mute.host, 9)) if who == "registry" else lambda _n: None
    manager = _manager(ollama, plan=look)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    manager.start(MODEL)
    conn = mute.asked()
    worker = manager._runs[model_hub.pull_key(MODEL)].thread
    manager.cancel(MODEL)
    assert manager.list()[0]["state"] == "cancelled"
    worker.join(3)
    assert not worker.is_alive()
    assert mute.hung_up(conn)  # which is what stops Ollama
    mute.server.close()


def test_a_registry_that_stays_silent_is_asked_again(blobs, monkeypatch):
    # Ollama asks without a limit. After the computer slept, that can be on a line long dead.
    mute = _Mute()
    ollama = _Silent(blobs)
    ollama.pull_stream = OllamaClient(mute.host).pull_stream
    monkeypatch.setattr(model_hub.PullManager, "SILENCE", 0.2)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    manager = _manager(ollama)
    manager._delays = (60.0,)
    manager.start(MODEL)
    conn = mute.asked()
    _until(lambda: manager.list()[0]["waiting"])
    row = manager.list()[0]
    assert row["state"] == "running" and "isn't answering" in row["status"]
    assert mute.hung_up(conn)
    # A busy computer can need longer than that between opening the line and asking.
    monkeypatch.setattr(model_hub.PullManager, "SILENCE", 5)
    manager.start(MODEL)
    mute.asked().close()  # asked anew
    manager.cancel(MODEL)
    mute.server.close()


def test_try_now_opens_a_new_line_when_the_old_one_is_dead(blobs, monkeypatch):
    # "No data is coming in. Still trying…" has a "Try now", which ended the wait between two tries.
    # On a silent line there is no such wait, so the button did nothing until Ollama gave up on it.
    mute = _Mute()
    ollama = _Silent(blobs)
    ollama.pull_stream = OllamaClient(mute.host).pull_stream
    monkeypatch.setattr(model_hub.PullManager, "QUIET", 1)
    monkeypatch.setattr(model_hub.pull_progress, "_BREATH", 0.5)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    manager = _manager(ollama)
    manager._delays = (60.0,)
    manager.start(MODEL)
    conn = mute.asked()
    manager.start(MODEL)  # the same press while all is well: a second click on Download
    assert not manager._runs[model_hub.pull_key(MODEL)].call.ended
    _until(lambda: manager.list()[0]["waiting"])
    manager.start(MODEL)
    assert mute.hung_up(conn)
    mute.asked().close()  # at once, not a minute later
    manager.cancel(MODEL)
    mute.server.close()


def test_cancelling_removes_the_half_model_and_says_so(blobs):
    ollama = _Ollama(blobs)
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    assert len(_names(blobs)) == 3
    manager.cancel(MODEL)
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert _names(blobs) == ["b"]  # what was there before stays
    assert storage.list_values("unfinished_downloads") == []


def test_cancelling_while_ollama_checks_the_files_removes_the_model_it_goes_on_to_install(blobs):
    # Seen with a real Ollama: "Cancelled. Nothing was kept.", and the model was installed.
    ollama = _Finishing(blobs)
    manager = _manager(ollama)
    manager.start("xbig")
    assert ollama.started.wait(5)
    manager.cancel("xbig")
    assert manager.list()[0]["state"] == "cancelled"
    ollama.go_on.set()
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert ollama.installed == [] and _names(blobs) == ["b"]
    assert storage.list_values("unfinished_downloads") == []


def test_cancel_stops_a_file_that_is_fetched_again_because_it_was_damaged(blobs):
    # Ollama had been checking it, and from then on every Cancel waited for the whole download.
    class _Damaged(_Ollama):
        tries = 0

        def pull_stream(self, model):
            self.tries += 1
            if self.tries == 1:
                yield {"status": "verifying sha256 digest"}
                yield {"error": "digest mismatch, file must be downloaded again"}
            yield from super().pull_stream(model)

    ollama = _Damaged(blobs)
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    _until(lambda: _names(blobs) == ["b"])
    _until(lambda: manager.list()[0]["status"] == "Cancelled. Nothing was kept.")


def test_cancelling_an_update_too_late_keeps_the_model_and_says_it_is_there(blobs):
    ollama = _Finishing(blobs, installed=["xbig:latest"])
    manager = _manager(ollama)
    manager.start("xbig")
    assert ollama.started.wait(5)
    manager.cancel("xbig")
    ollama.go_on.set()
    _until(lambda: manager.list()[0]["state"] == "done")
    row = manager.list()[0]
    assert "already finished" in row["status"] and not row["can_retry"]
    assert "xbig:latest" in ollama.installed and "a" in _names(blobs)


@pytest.mark.parametrize("last_byte_is_in", [False, True])
def test_cancelling_deletes_nothing_from_an_ollama_it_was_not_for(blobs, last_byte_is_in):
    # The address was changed in the settings while it ran, to another computer that has the model.
    # Cancel looked there whether the model had been installed after all, and deleted that one.
    here = (_Finishing if last_byte_is_in else _Silent)(blobs)
    there = _Finishing(blobs, installed=["xbig:latest"])
    there.host = "http://192.168.1.9:11434"
    manager = _manager(here, plan=None if last_byte_is_in else lambda _name: PLAN)
    manager.start("xbig")
    assert here.started.wait(5)
    manager._client_factory = lambda: there
    manager.cancel("xbig")
    if last_byte_is_in:
        here.go_on.set()
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert there.installed == ["xbig:latest"] and _names(blobs) == ["b"]
    assert not last_byte_is_in or here.installed == []


def test_cancelling_before_ollama_has_named_a_file_still_removes_everything(blobs):
    # Seen with a real Ollama: Cancel within the first second left 18 MB for good, and the
    # small files (a config, a licence) stayed after every cancel, "Nothing was kept" or not.
    ollama = _Silent(blobs)
    manager = _manager(ollama, plan=lambda _name: PLAN)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert _names(blobs) == ["b"]  # what was there before stays
    assert storage.list_values("unfinished_downloads") == []


def test_a_model_that_cannot_fit_is_refused_before_it_fills_the_disk(blobs, monkeypatch):
    ollama = _Silent(blobs)
    monkeypatch.setattr(
        pull_cleanup.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 12_300_000_000})
    )
    plan = PLAN._replace(files={f"sha256:{NEW}": 36_000_000_000, f"sha256:{OLD}": 5_000_000_000})
    manager = _manager(ollama, plan=lambda _name: plan)
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["state"] == "error")
    error = manager.list()[0]["error"]
    assert "36 GB" in error and "12.3 GB" in error  # one file of it is here already
    assert not ollama.started.is_set() and _names(blobs) == ["b"]


@pytest.mark.parametrize("sparse", [True, False])
def test_what_is_free_for_a_download_is_what_the_running_ones_leave(blobs, monkeypatch, sparse):
    # Two that fit alone filled the disk together, hours later. The room is taken as the bytes
    # come, except on a drive without sparse files (exFAT), where it is gone from the first on.
    disk = type("Usage", (), {"free": 50_000_000_000})
    monkeypatch.setattr(pull_cleanup.shutil, "disk_usage", lambda _path: disk)
    monkeypatch.setattr(
        pull_cleanup,
        "_on_disk",
        lambda path: 36_000_000_000 if path.exists() and not sparse else 0,
    )
    ollama = _Silent(blobs)
    plans = {
        MODEL: pull_repair.Plan("", {f"sha256:{NEW}": 36_000_000_000}),
        "qwen3:8b": pull_repair.Plan("", {f"sha256:{'d' * 64}": 20_000_000_000}),
    }
    manager = _manager(ollama, plan=plans.get)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    ollama.started.clear()
    manager.start("qwen3:8b")
    if sparse:
        _until(lambda: manager._pulls["qwen3:8b"]["state"] == "error")
        drive = f"drive {blobs.drive}" if blobs.drive else "the drive Ollama saves models on"
        assert manager._pulls["qwen3:8b"]["error"] == (
            f"This download needs 20 GB of disk space, and {drive} has "
            "50 GB free, but 36 GB of that is for downloads already running. Free some space "
            "or delete a model you no longer use, then try again."
        )
    else:
        assert ollama.started.wait(5)
    assert manager._pulls[model_hub.pull_key(MODEL)]["state"] == "running"


def test_a_disk_that_something_else_filled_names_what_is_missing(blobs, monkeypatch):
    disk = type("Usage", (), {"free": 50_000_000_000})
    monkeypatch.setattr(pull_cleanup.shutil, "disk_usage", lambda _path: disk)
    ollama = _Silent(blobs)

    def pull(_model):
        yield {"status": "pulling", "digest": f"sha256:{NEW}", "total": 9, "completed": 5}
        _half(blobs, NEW)
        disk.free = 21_000_000_000
        yield {"error": "write /models/blobs/sha256-1-partial: no space left on device"}

    ollama.pull_stream = pull
    plan = pull_repair.Plan("", {f"sha256:{NEW}": 36_000_000_000})
    manager = _manager(ollama, plan=lambda _name: plan)
    manager.start(MODEL)
    _until(lambda: "a retry starts over" in manager.list()[0]["error"])
    row = manager.list()[0]
    assert "needs 36 GB" in row["error"] and "has 21 GB free." in row["error"]
    assert row["completed"] == 0 and _names(blobs) == ["b"]


def test_a_download_that_fails_for_good_is_removed(blobs):
    manager = _manager(_Ollama(blobs, end={"error": "no space left on device"}))
    manager.start(MODEL)
    _until(lambda: not manager.active())
    assert "disk space" in manager.list()[0]["error"]  # the reason doesn't wait for the clearing
    _until(lambda: "a retry starts over" in manager.list()[0]["error"])
    assert _names(blobs) == ["b"]


def test_a_finished_download_stays(blobs):
    manager = _manager(_Ollama(blobs, end={"status": "success"}))
    manager.start(MODEL)
    _until(lambda: not manager.active())
    assert manager.clear_interrupted() == 0 and len(_names(blobs)) == 3


def test_a_download_cut_off_by_a_quit_is_removed_at_the_next_start(blobs):
    stream = _Ollama(blobs)
    seen = pull_cleanup.Unfinished(stream, MODEL)
    seen.saw(f"sha256:{OLD}")
    seen.saw(f"sha256:{NEW}")
    _half(blobs, NEW)
    _half(blobs, OTHER)  # someone else's, from a terminal
    manager = _manager(stream)  # the app again
    assert manager.clear_interrupted() == 1
    assert _names(blobs) == ["b", "c-partial", "c-partial-0"]


# Quitting in the middle of a night's download deleted it at the next start, and nothing said
# that it had ever been asked for: no row, no sentence, no model (Dec 2026).


def _app(ollama, closes="Cagentic", **kw):
    manager = _manager(ollama, records=pull_records.Records(closes), **kw)
    manager.recall()
    return manager


@pytest.fixture
def process():
    """Ends the process that has downloaded so far: the system lets go of its lock, no more."""
    held = []

    def another():
        """Go on as a second process, while the first one lives. Returns what ends that one."""
        signs, pull_records._signs = pull_records._signs, {}
        held.extend(signs.values())
        return lambda: [file.close() for file in signs.values()]

    yield another
    for file in [*held, *pull_records._signs.values()]:
        file.close()
    pull_records._signs.clear()


def test_quitting_removes_the_half_model_and_the_next_start_says_it_did_not_finish(blobs, process):
    ollama = _Ollama(blobs)
    app = _app(ollama)
    app.start(MODEL, "A B (Q4)")
    assert ollama.started.wait(5)
    assert [row["label"] for row in app.unfinished()] == ["A B (Q4)"]
    app.stop()
    assert _names(blobs) == ["b"] and not app.unfinished()
    process()()
    for _start in range(2):  # until somebody has read it
        (row,) = _app(ollama).list()
        assert (row["model"], row["label"], row["state"]) == (MODEL, "A B (Q4)", "error")
        assert row["interrupted"] and row["can_retry"]
        assert row["error"] == (
            "This download didn't finish, because Cagentic was closed. "
            "What had arrived was removed, so a retry starts over."
        )
        process()()
    app = _app(ollama)
    app.dismiss(MODEL)
    process()()
    assert _app(ollama).list() == []


def test_a_crash_is_cleared_up_at_the_next_start_and_told(blobs, process):
    ollama = _Ollama(blobs)
    crashed = _app(ollama)
    crashed.start(MODEL)
    assert ollama.started.wait(5)
    process()()
    app = _app(ollama)
    assert app.list()[0]["error"].endswith("was closed. What had arrived is being removed.")
    assert app.clear_interrupted() == 1 and _names(blobs) == ["b"]
    (row,) = app.list()
    assert row["error"].endswith(
        "was closed. What had arrived was removed, so a retry starts over."
    )
    ollama.end = {"status": "success"}  # "Try again"
    app.start(MODEL)
    _until(lambda: app.list()[0]["state"] == "done")
    process()()
    assert _app(ollama).list() == []


def test_a_download_a_terminal_is_still_at_is_neither_cleared_nor_called_unfinished(blobs, process):
    # Waiting for the internet, it looks just like one that was cut off: nothing moves.
    ollama = _Ollama(blobs)
    terminal = _app(ollama, "its terminal")
    terminal.start(MODEL)
    assert ollama.started.wait(5)
    close = process()
    app = _app(ollama)
    assert app.list() == [] and app.clear_interrupted() == 0 and len(_names(blobs)) == 3
    close()
    app = _app(ollama)
    assert app.list()[0]["error"].startswith(
        "This download didn't finish, because its terminal was closed."
    )
    assert app.clear_interrupted() == 1 and _names(blobs) == ["b"]


@pytest.mark.parametrize("how", ["cancelled", "failed", "closed"])
def test_what_ends_here_leaves_the_files_to_a_download_that_goes_on_elsewhere(blobs, process, how):
    # Ollama has one set of files for both. The terminal's was waiting for the internet when it was
    # cancelled in the app, so nothing moved, and it lost what it had. It ran to its end all the
    # same, and failed then: "Ollama can't write to its models folder".
    half = ["a-partial", "a-partial-0", "b"]
    first = _Ollama(blobs)
    terminal = _app(first, "its terminal")
    terminal.start(MODEL)
    assert first.started.wait(5)
    close = process()
    ollama = _Ollama(blobs)
    app = _app(ollama)
    app.start(MODEL)
    assert ollama.started.wait(5)
    if how == "cancelled":
        app.cancel(MODEL)
        _until(lambda: "is still downloading it" in app.list()[0]["status"])
    elif how == "failed":
        ollama.end = {"error": "write: no space left on device"}
        _until(lambda: app.list()[0]["state"] == "error" and not app._tracked)
        assert "removed" not in app.list()[0]["error"]
    else:
        app.stop()
        process()()
        app = _app(ollama)
        assert app.list()[0]["error"].endswith("because Cagentic was closed.")
    assert _names(blobs) == half
    assert app.clear_interrupted() == 0 and _names(blobs) == half
    close()  # and once nobody is at it any more, it goes
    assert app.clear_interrupted() == 1 and _names(blobs) == ["b"]


@pytest.mark.parametrize("finished", [True, False])
def test_a_download_cancelled_here_says_what_became_of_the_other_one(blobs, process, finished):
    # "… is still downloading it" stood there for five minutes, beside "Delete", when the terminal
    # had long been through with it, or had given it up as well.
    first = _Ollama(blobs)
    terminal = _app(first, "its terminal")
    terminal.start(MODEL)
    assert first.started.wait(5)
    close = process()
    ollama = _Ollama(blobs)
    here: list[dict] = []
    ollama.list_models_detailed = lambda: here
    told = []
    app = _app(ollama, on_change=lambda: told.append("changed"))
    app.LOOK_EVERY = 0.0
    app.start(MODEL)
    assert ollama.started.wait(5)
    app.cancel(MODEL)
    _until(lambda: "is still downloading it" in app.list()[0]["status"])
    time.sleep(0.1)
    assert "is still downloading it" in app.list()[0]["status"]  # it is
    here.extend([{"name": MODEL}] if finished else [])
    close()
    if finished:
        _until(lambda: app.list()[0]["state"] == "done")
        row = app.list()[0]
        assert row["status"] == "Ready to use. Another Cagentic went on downloading it."
        assert row["usable"] and told == ["changed"]
    else:
        _until(lambda: app.list()[0]["status"] == "Cancelled")
        assert app.list()[0]["state"] == "cancelled"


def test_of_two_that_would_write_one_file_only_the_later_waits(blobs, process):
    # A model in several files. After a dropped line each saw the other one at it, and both waited.
    first, later = pull_records.Records("its terminal"), pull_records.Records("Cagentic")
    first.begin("m", "m", "m")
    time.sleep(0.05)  # within one step of Windows' clock, 16 ms, it goes by a name made at random
    theirs = pull_records._signs
    process()
    later.begin("m", "m", "m")
    assert later.elsewhere("m") and later.elsewhere("m", sooner=True)
    mine, pull_records._signs = pull_records._signs, theirs
    try:
        assert first.elsewhere("m") and not first.elsewhere("m", sooner=True)
    finally:
        pull_records._signs = mine


def test_cancel_never_deletes_a_model_that_another_cagentic_downloaded_as_well(blobs, monkeypatch):
    ollama = _Finishing(blobs)
    app = _app(ollama)
    both = [True]
    monkeypatch.setattr(app._records, "elsewhere", lambda _key, **_kw: bool(both))
    app.start(MODEL)
    assert ollama.started.wait(5)
    app.cancel(MODEL)
    both.clear()  # that one is through a moment sooner
    ollama.go_on.set()
    _until(lambda: app.list()[0]["state"] == "done")
    assert "had already finished" in app.list()[0]["status"] and ollama.installed == [MODEL]


class _InATerminalToo(_Silent):
    """`ollama pull` in a terminal fetches the same model, and goes on with it."""

    def __init__(self, blobs):
        super().__init__(blobs)
        self.installed = []

    def list_models_detailed(self):
        return [{"name": name} for name in self.installed]

    def delete_model(self, model):
        self.installed.remove(model)

    def pull_stream(self, model):
        self.started.set()
        while True:
            time.sleep(0.005)
            yield {"status": "pulling", "digest": f"sha256:{NEW}", "total": 900, "completed": 300}


@pytest.mark.parametrize("rate, whose", [(50, "the terminal's"), (400, "this one's")])
def test_cancel_never_deletes_what_ollama_pull_finished_in_a_terminal(
    blobs, monkeypatch, rate, whose
):
    # Seen with a real Ollama: Cancel in the app at a third of it, "success" in the terminal nine
    # seconds later, and the model was deleted in the same second. Being installed after a cancel
    # was taken for a last byte that crossed with it. That holds only when hardly any was missing.
    ollama = _InATerminalToo(blobs)
    manager = _manager(ollama, plan=lambda _name: PLAN)
    figures = {"rate": rate, "eta": None, "stalled": 0}
    monkeypatch.setattr(pull_progress.Meter, "figures", lambda *_a: figures)
    monkeypatch.setattr(manager, "_discard", lambda _run: ollama.installed.append(MODEL))
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["completed"] >= 300)
    manager.cancel(MODEL)
    if whose == "this one's":
        _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
        assert ollama.installed == []
        return
    _until(lambda: manager.list()[0]["state"] == "done")
    assert ollama.installed == [MODEL]
    assert "Another program" in manager.list()[0]["status"]


@pytest.mark.parametrize("how", ["cancelled", "ready", "failed", "failed and dismissed"])
def test_what_has_an_end_is_not_brought_up_at_the_next_start(blobs, process, how):
    ollama = _Ollama(blobs)
    app = _app(ollama)
    app.start(MODEL)
    assert ollama.started.wait(5)
    if how == "cancelled":
        app.cancel(MODEL)
        _until(lambda: _names(blobs) == ["b"])
    else:
        ollama.end = {"status": "success"} if how == "ready" else {"error": "file does not exist"}
        if "dismissed" in how:  # after hours, when a failure is kept until it has been read
            app._pulls[model_hub.pull_key(MODEL)]["started"] -= 3600
        _until(lambda: not app.active())
        app.stop()
        if "dismissed" in how:
            app.dismiss(MODEL)
    process()()
    assert _app(ollama).list() == []


def test_why_a_download_failed_overnight_is_still_there_after_a_restart(
    blobs, process, monkeypatch
):
    ollama = _Ollama(blobs, end={"error": "write /models/x: no space left on device"})
    app = _app(ollama)
    app.start(MODEL)
    app._pulls[model_hub.pull_key(MODEL)]["started"] -= 3600
    _until(lambda: "a retry starts over" in app.list()[0]["error"])
    row = app.list()[0]
    app.stop()
    process()()
    assert _app(ollama).list() == [row]


def test_closed_while_ollama_checks_the_files_the_model_is_not_lost(blobs, process):
    # Every byte is here and Ollama installs the model by itself, but until it has, the next start
    # took the file for the rest of a stopped download, and deleted it under its hands.
    ollama = _Finishing(blobs)
    app = _app(ollama)
    app.start(MODEL)
    assert ollama.started.wait(5)
    assert not app.unfinished()  # nothing to warn of
    app.stop()
    process()()
    app = _app(ollama)
    app.clear_interrupted()
    ollama.go_on.set()
    _until(lambda: app.list()[0]["state"] == "done")
    assert app.list()[0]["status"] == "Ready to use" and _names(blobs) == ["a", "b"]
    process()()
    assert _app(ollama).list() == []


def test_an_update_that_was_cut_off_is_called_one(blobs, process):
    ollama = _Finishing(blobs, installed=[MODEL])
    ollama.pull_stream = lambda _model: _Ollama.pull_stream(ollama, _model)
    app = _app(ollama)
    app.start(MODEL)
    assert ollama.started.wait(5)
    app.stop()
    process()()
    app = _app(ollama)
    app.LOOK_EVERY = 0.0
    for _look in range(3):  # the one that was there before doesn't make it "Ready to use"
        assert app.list()[0]["error"].startswith("This update didn't finish, because Cagentic was")
        time.sleep(0.02)


def test_starting_again_during_the_check_of_the_cancelled_one_is_written_down(blobs, process):
    # Download, Cancel, Download: once the check of the first came back, it ended the record of the
    # second. Closed after that, the next start knew nothing of a download that had not finished.
    ollama, asked, answer = _Ollama(blobs), threading.Event(), threading.Event()

    def check(_name):
        if not asked.is_set():
            asked.set()
            answer.wait(5)
        return ""

    app = _app(ollama, check=check)
    app.start(MODEL)
    assert asked.wait(5)
    first = app._runs[model_hub.pull_key(MODEL)].thread
    app.cancel(MODEL)
    app.start(MODEL)
    assert ollama.started.wait(5)
    answer.set()
    first.join(5)
    app.stop()
    process()()
    assert [row["interrupted"] for row in _app(ollama).list()] == [True]


def test_a_disk_without_room_for_a_note_does_not_keep_a_finished_download_running(
    blobs, monkeypatch
):
    # The model had taken the last bytes of the disk, so nothing could be written about it any
    # more, not even that it was ready: "Finishing up…" until Cagentic was closed.
    manager = _manager(_Ollama(blobs, end={"status": "success"}))

    def full(*_args):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(storage, "delete", full)
    manager.start(MODEL)
    _until(lambda: not manager.active())
    assert manager.list()[0]["status"] == "Ready to use"


def test_a_complete_file_goes_too_unless_an_installed_model_uses_it(blobs):
    def leave(digest):
        seen = pull_cleanup.Unfinished(_Ollama(blobs), MODEL)
        seen.saw(f"sha256:{digest}")
        (blobs / f"sha256-{digest}").write_bytes(b"weights")
        return seen

    # A config names the files as well, without the model being installed.
    (blobs / f"sha256-{'d' * 64}").write_text(json.dumps({"rootfs": {"diff_ids": [NEW]}}))
    assert leave(NEW).discard() and _names(blobs) == ["b", "d"]

    manifest = {"layers": [{"digest": f"sha256:{NEW}"}]}
    (blobs.parent / "manifests" / "latest").write_text(json.dumps(manifest))
    assert leave(NEW).discard() and _names(blobs) == ["a", "b", "d"]

    # Newer Ollamas keep manifests among the files.
    manifest = {"layers": [{"digest": f"sha256:{OTHER}"}]}
    (blobs / f"sha256-{'e' * 64}").write_text(json.dumps(manifest))
    assert leave(OTHER).discard() and "c" in _names(blobs)


def test_a_file_that_is_still_being_written_is_left_alone(blobs, monkeypatch):
    # And so is one that `ollama pull` has finished already, on its way to the next: without it,
    # that download would run to its end and fail.
    seen = pull_cleanup.Unfinished(_Ollama(blobs), MODEL)
    seen.saw(f"sha256:{NEW}", f"sha256:{OTHER}")
    _half(blobs, NEW)
    data, whole = blobs / f"sha256-{NEW}-partial", blobs / f"sha256-{OTHER}"
    whole.write_bytes(b"weights")

    ticks = iter(range(1, 1000))

    def a_terminal_goes_on(_seconds):
        now = next(ticks)
        os.utime(data, (now, now))

    monkeypatch.setattr(pull_cleanup.time, "sleep", a_terminal_goes_on)
    assert not seen.discard() and data.exists() and whole.exists()
    monkeypatch.setattr(pull_cleanup.time, "sleep", lambda _s: None)
    assert pull_cleanup.clear_interrupted() == 1 and not data.exists() and not whole.exists()


def test_ollamas_last_words_after_a_cancel_do_not_save_the_half_model(blobs, monkeypatch):
    # It writes its notes a few milliseconds after the connection closed. That was taken for a
    # download still going on: the first-run screen gave up there, and every other cancel took
    # a second round.
    seen = pull_cleanup.Unfinished(_Ollama(blobs), MODEL)
    seen.saw(f"sha256:{NEW}")
    _half(blobs, NEW)
    notes, real, naps = blobs / f"sha256-{NEW}-partial-0", time.sleep, []

    def nap(seconds):
        if not naps:
            notes.write_text('{"Completed": 5}')
            os.utime(notes, (5, 5))
        naps.append(seconds)
        real(0.001)

    monkeypatch.setattr(pull_cleanup.time, "sleep", nap)
    assert seen.discard() and _names(blobs) == ["b"]


def test_a_file_that_vanishes_during_the_search_does_not_end_it(blobs, monkeypatch):
    # Another download was finishing: the search for models that use the file stumbled, the file
    # was left where it was, and "Nothing was kept" said the opposite.
    seen = pull_cleanup.Unfinished(_Ollama(blobs), MODEL)
    seen.saw(f"sha256:{NEW}")
    (blobs / f"sha256-{NEW}").write_bytes(b"weights")
    real = pull_cleanup.Path.read_bytes

    def read(path, error=FileNotFoundError):
        if path.name == f"sha256-{OLD}":
            raise error("gone")
        return real(path)

    monkeypatch.setattr(pull_cleanup.Path, "read_bytes", lambda p: read(p, PermissionError))
    assert not seen.discard() and "a" in _names(blobs)  # can't tell: not deleted, not forgotten
    assert storage.list_values("unfinished_downloads")
    monkeypatch.setattr(pull_cleanup.Path, "read_bytes", read)
    assert seen.discard() and _names(blobs) == ["b"]


def test_what_cannot_be_deleted_keeps_its_notes_and_is_tried_again(blobs, monkeypatch):
    # Windows refuses to delete a file Ollama still has open.
    real, refused = pull_cleanup.Path.unlink, []

    def unlink(path, missing_ok=False):
        if path.name.endswith("-partial") and len(refused) < 2:
            refused.append(path)
            raise PermissionError("in use")
        real(path, missing_ok=missing_ok)

    monkeypatch.setattr(pull_cleanup.Path, "unlink", unlink)
    ollama = _Ollama(blobs)
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert len(refused) == 2 and _names(blobs) == ["b"]


def test_a_file_another_download_needs_stays(blobs):
    one, two = _Ollama(blobs), _Ollama(blobs)
    clients = {MODEL: one, "qwen3:8b": two}
    manager = model_hub.PullManager(
        lambda: two if two.started.is_set() or one.started.is_set() else one,
        retry_delays=(),
        track=lambda name: pull_cleanup.Unfinished(clients[name], name),
    )
    manager.CLEANUP_DELAYS = ()
    manager.start(MODEL)
    assert one.started.wait(5)
    manager.start("qwen3:8b")
    assert two.started.wait(5)
    manager.cancel(MODEL)
    _until(lambda: model_hub.pull_key(MODEL) not in manager._tracked)
    assert f"sha256-{NEW}-partial" in {p.name for p in blobs.iterdir()}
    manager.cancel("qwen3:8b")
    _until(lambda: _names(blobs) == ["b"])


def test_starting_again_right_after_a_cancel_is_not_undone(blobs):
    ollama = _Ollama(blobs)
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    ollama.end = {"status": "success"}
    manager.start(MODEL)
    _until(lambda: not manager.active())
    time.sleep(0.2)
    assert manager.list()[0]["state"] == "done"
    assert storage.list_values("unfinished_downloads") == []


def test_an_ollama_on_another_computer_is_left_alone(blobs):
    ollama = _Ollama(blobs)
    ollama.host = "http://192.168.1.5:11434"
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    time.sleep(0.2)
    assert manager.list()[0]["status"] == "Cancelled"  # no claim about its files
    assert len(_names(blobs)) == 3


@pytest.mark.parametrize("where", ["in a container", "of a service"])
def test_what_stays_in_a_folder_out_of_reach_is_not_called_gone(
    blobs, monkeypatch, tmp_path, where
):
    # In Docker or WSL, Ollama answers at localhost all the same. The folder in the person's own
    # home was looked through instead, another Ollama's, and "Nothing was kept" said about that.
    # A Linux service's can be read and not changed: "removes them later", and it never could.
    folder = tmp_path / "far away" / "blobs"
    folder.mkdir(parents=True)
    ollama = _Ollama(folder)
    monkeypatch.setattr(pull_cleanup.pull_repair, "_model_dirs", lambda: [blobs.parent])
    if where == "of a service":
        allowed = os.access
        monkeypatch.setattr(os, "access", lambda p, *a: Path(p) != folder and allowed(p, *a))
    else:
        monkeypatch.setattr(ollama, "models_folder", lambda: tmp_path / "root" / "models")
    _half(folder, NEW)

    def pull_stream(_model):
        while True:
            yield {"status": "pulling", "digest": f"sha256:{NEW}", "total": 9, "completed": 4}
            time.sleep(0.005)

    monkeypatch.setattr(ollama, "pull_stream", pull_stream)
    manager = _manager(ollama)
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["completed"] == 4)
    manager.cancel(MODEL)
    _until(lambda: manager.over(MODEL))
    assert manager.list()[0]["status"] == (
        "Cancelled. Ollama keeps what had arrived, in a folder that Cagentic can't change."
    )
    assert _names(blobs) == ["b"] and storage.list_values("unfinished_downloads") == []


def test_a_model_that_is_whole_in_the_folder_from_before_can_be_cancelled(
    blobs, monkeypatch, tmp_path
):
    # The models were moved to another drive and the old folder is still there. The model in it
    # passed for one that Ollama has, so its half files on the new drive belonged to nobody.
    old = tmp_path / "before" / "blobs"
    old.mkdir(parents=True)
    (old / f"sha256-{NEW}").write_bytes(b"whole")
    monkeypatch.setattr(pull_cleanup.pull_repair, "_model_dirs", lambda: [old.parent])
    ollama = _Ollama(blobs)
    manager = _manager(ollama)
    manager.start(MODEL)
    assert ollama.started.wait(5)
    manager.cancel(MODEL)
    _until(lambda: manager.over(MODEL))
    assert manager.list()[0]["status"] == "Cancelled. Nothing was kept."
    assert _names(blobs) == ["b"] and (old / f"sha256-{NEW}").exists()


def test_a_refused_model_s_file_is_left_to_a_download_that_still_writes_it(blobs):
    # Ollama refused the model, which clears its file (`split_models._drop_refused`). Another
    # download, of a terminal say, may be fetching the very same one.
    _half(blobs, NEW)
    pull_cleanup.drop(blobs, NEW)
    assert _names(blobs) == ["a-partial", "a-partial-0", "b"]


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right of its own there")
@pytest.mark.parametrize("linked", ["manifests", "library"])
def test_an_installed_model_s_file_stays_when_a_folder_is_a_link(blobs, tmp_path, linked):
    # Half of the store moved to another drive and linked back. Its lists weren't read then, and a
    # file that no list named was deleted, with a model that runs from it.
    real = tmp_path / "other drive"
    lists = real if linked == "manifests" else real / "library"
    lists.mkdir(parents=True)
    model = (lists / "library" if linked == "manifests" else lists) / "qwen3"
    model.mkdir(parents=True)
    (model / "8b").write_text(json.dumps({"layers": [{"digest": f"sha256:{NEW}"}]}))
    (real / "round").symlink_to(blobs.parent, target_is_directory=True)  # and one in a circle
    manifests = blobs.parent / "manifests"
    if linked == "manifests":
        shutil.rmtree(manifests, ignore_errors=True)
        manifests.symlink_to(real, target_is_directory=True)
    else:
        manifests.mkdir(exist_ok=True)
        (manifests / "library").symlink_to(lists, target_is_directory=True)
    (blobs / f"sha256-{NEW}").write_bytes(b"whole")
    pull_cleanup.drop(blobs, NEW)
    assert (blobs / f"sha256-{NEW}").exists()


def test_the_models_folder_is_known_before_the_first_model_is_installed(monkeypatch):
    # With a folder chosen in Ollama's settings, nothing was noted about somebody's very first
    # download, so stopping it left the half model for good.
    from cagentic.ollama_client import PROBE_MODEL

    folder = "D:\\AI\\models"
    here: list[str] = ["gpt-oss:120b-cloud"]  # runs in the cloud, so it says nothing about disks

    class _Answer:
        status_code = 200

        def __init__(self, body):
            self._body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self._body

    def post(_url, json=None, **_kw):
        cloud = "cloud" in json["model"]
        assert json["model"] in here
        return _Answer({"modelfile": "" if cloud else f"FROM {folder}\\blobs\\sha256-{NEW}\n"})

    def create(_self, name, _files):
        here.append(name)
        yield {"status": "success"}

    monkeypatch.setattr("cagentic.ollama_client.requests.post", post)
    monkeypatch.setattr(
        OllamaClient, "list_models_detailed", lambda _self: [{"name": n} for n in here]
    )
    monkeypatch.setattr(OllamaClient, "put_blob", lambda *_a: None)
    monkeypatch.setattr(OllamaClient, "create_stream", create)
    monkeypatch.setattr(OllamaClient, "delete_model", lambda _self, name: here.remove(name))
    assert str(OllamaClient().models_folder()) == folder
    assert PROBE_MODEL not in here
