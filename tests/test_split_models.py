"""Models Hugging Face stores in several files: fetched part by part, never joined."""

import hashlib
import threading
import time

import pytest
import requests

from cagentic import model_hub, pull_cleanup, split_models, storage

REPO = "someone/Big-GGUF"
MODEL = f"hf.co/{REPO}:Q4_K_M"
PARTS = {
    "Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf": b"first" * 1000,
    "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf": b"second" * 1000,
    "mmproj-F16.gguf": b"eyes" * 100,
    "mmproj-F32.gguf": b"bigger eyes" * 100,
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Ollama:
    """The calls split_models makes, over a dict instead of a store."""

    host = "http://elsewhere:11434"  # not local, so parts wait in Cagentic's own folder

    def __init__(self, version=(0, 40, 25)):
        self._version = version
        self.blobs = {}
        self.created = {}

    def version(self):
        return self._version

    def has_blob(self, digest):
        return digest in self.blobs

    def put_blob_file(self, digest, path, cancel):
        data = path.read_bytes()
        if f"sha256:{_sha(data)}" != digest:
            raise RuntimeError("HTTP 400: digest mismatch, expected x, got y")
        self.blobs[digest] = data

    def create_stream(self, model, files):
        assert all(d in self.blobs for d in files.values())
        self.created[model] = files
        yield {"status": "parsing GGUF"}
        yield {"status": "success"}

    def pull_stream(self, model):
        yield {"status": "success"}

    def load_check(self, model):
        return None


class _Hub:
    """huggingface.co's file server. `cut` drops a path's first answer after N bytes."""

    def __init__(self, files):
        self.files = files
        self.cut = {}
        self.status = 200
        self.ranges = []

    def get(self, url, headers=None, **_kw):
        path = url.split("/resolve/main/")[1]
        start = int((headers.get("Range") or "bytes=0-")[6:-1])
        self.ranges.append((path, start))
        return _Answer(self.status, self.files[path][start:], self.cut.pop(path, None), start)


class _Answer:
    def __init__(self, status, body, cut, start):
        self.status_code = 206 if status == 200 and start else status
        self._body, self._cut = body, cut

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def iter_content(self, _size):
        yield self._body[: self._cut]
        if self._cut is not None:
            raise requests.ConnectionError("Connection refused")


@pytest.fixture
def hub(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    fake = _Hub(dict(PARTS))
    tree = [
        {"type": "file", "path": p, "size": len(d), "lfs": {"oid": _sha(d), "size": len(d)}}
        for p, d in reversed(list(PARTS.items()))
    ]
    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)
    monkeypatch.setattr(split_models.requests, "get", fake.get)
    monkeypatch.setattr(split_models, "_TICK", 0.01)
    monkeypatch.setattr(pull_cleanup, "SETTLE", 0.02)
    yield fake
    model_hub.clear_cache()


def _manager(ollama):
    return model_hub.PullManager(
        lambda: ollama,
        retry_delays=(0.0, 0.0),
        split=lambda name, cancel: split_models.pull(ollama, name, cancel),
        track=lambda name: pull_cleanup.Unfinished(ollama, name),
    )


def _run(ollama, model=MODEL):
    manager = _manager(ollama)
    manager.start(model)
    deadline = time.time() + 10
    # What had arrived is removed after the row says how it ended.
    while (manager.active() or manager._tracked) and time.time() < deadline:
        time.sleep(0.01)
    return manager.list()[0]


def _waiting(tmp_path):
    return sorted(p.name for p in (tmp_path / "cfg/cagentic/downloads").rglob("*.part"))


def test_every_part_reaches_ollama_in_order_with_one_projector(hub, tmp_path):
    ollama = _Ollama()
    entry = _run(ollama)

    assert (entry["state"], entry["error"]) == ("done", "")
    paths = list(PARTS)
    assert ollama.created == {
        MODEL: {
            "model-00001-of-00002.gguf": f"sha256:{_sha(PARTS[paths[0]])}",
            "model-00002-of-00002.gguf": f"sha256:{_sha(PARTS[paths[1]])}",
            "mmproj.gguf": f"sha256:{_sha(PARTS['mmproj-F16.gguf'])}",
        }
    }
    assert entry["completed"] == entry["total"] == sum(len(d) for d in ollama.blobs.values())
    assert _waiting(tmp_path) == [] and storage.list_values("split_downloads") == []


def test_a_dropped_connection_continues_where_it_stopped(hub):
    second = list(PARTS)[1]
    hub.cut[second] = 1234
    ollama = _Ollama()

    assert _run(ollama)["state"] == "done"
    assert [start for path, start in hub.ranges if path == second] == [0, 1234]


def test_a_stopped_download_blames_the_right_server_and_leaves_no_parts(hub, tmp_path):
    hub.files[list(PARTS)[1]] = b""  # never sends anything
    manager = _manager(_Ollama())
    manager.start(MODEL)
    deadline = time.time() + 10
    while "is kept" not in manager.list()[0]["status"] and time.time() < deadline:
        time.sleep(0.01)
    row = manager.list()[0]
    assert row["waiting"] and "download server dropped" in row["status"]  # and not Ollama
    assert _waiting(tmp_path)
    manager.cancel(MODEL)
    while "Nothing was kept" not in manager.list()[0]["status"] and time.time() < deadline:
        time.sleep(0.01)
    assert _waiting(tmp_path) == [] and storage.list_values("split_downloads") == []


def test_a_damaged_part_is_fetched_again(hub):
    first = list(PARTS)[0]
    good = hub.files[first]
    hub.files[first] = b"x" * len(good)
    ollama = _Ollama()
    real = ollama.put_blob_file

    def put(digest, path, cancel):
        hub.files[first] = good
        real(digest, path, cancel)

    ollama.put_blob_file = put
    assert _run(ollama)["state"] == "done"
    assert hub.ranges.count((first, 0)) == 2


@pytest.mark.parametrize(
    "version,status,free,words",
    [
        ((0, 34, 9), 200, 10**12, "newer Ollama"),
        ((0, 40), 403, 10**12, "open repositories"),
        ((0, 40), 200, 10, "disk space"),
    ],
)
def test_what_cannot_work_fails_at_once_and_says_why(
    hub, monkeypatch, version, status, free, words
):
    hub.status = status
    monkeypatch.setattr(
        split_models.shutil, "disk_usage", lambda _p: type("U", (), {"free": free})()
    )
    entry = _run(_Ollama(version))
    assert entry["state"] == "error" and entry["attempt"] == 1
    assert words in entry["error"]


def test_only_the_parts_of_one_model_are_put_together(hub, monkeypatch):
    names = ["A-Q4_K_M-00001-of-00002.gguf", "B-Q4_K_M-00002-of-00002.gguf"]
    tree = [{"type": "file", "path": p, "size": 5} for p in [*names, "C-Q8_0.gguf"]]
    model_hub.clear_cache()
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: tree)

    quants = {q["quant"]: q["downloadable"] for q in model_hub.hf_files(REPO)["quants"]}
    assert quants == {"Q4_K_M": False, "Q8_0": True}
    assert model_hub.split_files(MODEL) is None
    # A model in one file, and one from ollama.com, stay Ollama's to download.
    for name in (f"hf.co/{REPO}:Q8_0", "qwen3:8b"):
        assert split_models.pull(_Ollama(), name, threading.Event()) is None


def test_parts_left_by_a_quit_are_cleared_at_the_next_start(hub, tmp_path):
    hub.files[list(PARTS)[1]] = b""
    stream = split_models.pull(_Ollama(), MODEL, threading.Event())
    with pytest.raises(split_models.SplitDownloadError):
        list(stream)  # nobody cleans up, as when the app is killed
    assert _waiting(tmp_path)

    precious = tmp_path / "precious"
    precious.mkdir()
    storage.put("split_downloads", "x", {"folder": str(precious), "model": "x"})
    assert pull_cleanup.clear_interrupted(busy=lambda model: model == MODEL) == 0
    assert _waiting(tmp_path)  # still downloading
    assert pull_cleanup.clear_interrupted() == 1
    assert _waiting(tmp_path) == [] and precious.is_dir()
