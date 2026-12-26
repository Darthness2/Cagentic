"""Models Hugging Face stores in several files: fetched part by part, never joined."""

import hashlib
import itertools
import threading
import time

import pytest
import requests

from cagentic import hang_up, model_hub, pull_cleanup, split_models, storage
from cagentic.ollama_client import OllamaClient, OllamaError, OllamaUnreachableError

REPO = "someone/Big-GGUF"
MODEL = f"hf.co/{REPO}:Q4_K_M"
PARTS = {
    "Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf": b"first" * 1000,
    "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf": b"second" * 1000,
    "mmproj-F16.gguf": b"eyes" * 100,
    "mmproj-F32.gguf": b"bigger eyes" * 100,
}


_REAL_GET = split_models._get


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
        self.answers = []  # given before any file
        self.silent = set()  # paths whose every answer breaks off before the first byte

    def get(self, url, headers):
        path = url.split("/resolve/main/")[1]
        start = int((headers.get("Range") or "bytes=0-")[6:-1])
        self.ranges.append((path, start))
        if self.answers:
            return self.answers.pop(0)
        data = self.files[path]
        cut = 0 if path in self.silent else self.cut.pop(path, None)
        answer = _Answer(self.status, data[start:], cut)
        if self.status == 200 and start:
            answer.status_code = 206
            answer.headers = {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"}
        return answer


class _Answer:
    def __init__(self, status, body, cut=None, kind="application/octet-stream"):
        self.status_code, self._body, self._cut = status, body, cut
        self.headers = {"Content-Length": str(len(body)), "Content-Type": kind}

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
    monkeypatch.setattr(split_models, "_get", fake.get)
    monkeypatch.setattr(split_models, "_TICK", 0.01)
    monkeypatch.setattr(pull_cleanup, "SETTLE", 0.02)
    yield fake
    while _managers:  # one still clearing up would delete the parts of the next test
        _managers.pop().stop(5)
    model_hub.clear_cache()


_managers = []


def _manager(ollama):
    manager = model_hub.PullManager(
        lambda: ollama,
        retry_delays=(0.02, 0.02),
        split=split_models.find,
        track=lambda name: pull_cleanup.Unfinished(ollama, name),
    )
    _managers.append(manager)
    return manager


def _run(ollama, model=MODEL):
    manager = _manager(ollama)
    manager.start(model)
    deadline = time.time() + 10
    # What had arrived is removed after the row says how it ended, and the reason is made exact last.
    while not all(run.over for run in manager._runs.values()) and time.time() < deadline:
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


def _until(check):
    deadline = time.time() + 10
    while not check() and time.time() < deadline:
        time.sleep(0.01)
    assert check()


def test_a_stopped_download_blames_the_right_server_and_leaves_no_parts(hub, tmp_path):
    hub.silent.add(list(PARTS)[1])
    manager = _manager(_Ollama())
    manager.start(MODEL)
    _until(lambda: "is kept" in manager.list()[0]["status"])
    row = manager.list()[0]
    assert row["waiting"] and "download server dropped" in row["status"]  # and not Ollama
    assert _waiting(tmp_path)
    manager.cancel(MODEL)
    _until(lambda: "Nothing was kept" in manager.list()[0]["status"])
    assert _waiting(tmp_path) == [] and storage.list_values("split_downloads") == []


def test_a_hugging_face_that_is_busy_does_not_end_what_has_begun(hub, monkeypatch, tmp_path):
    # Asked for the files again after a dropped line, it answered 429. So the model went to Ollama
    # like an ordinary one, which refuses those in several files: a night's download, deleted.
    second = list(PARTS)[1]
    hub.silent.add(second)
    ollama = _Ollama()
    ollama.pull_stream = lambda _model: pytest.fail("Ollama can't pull these")
    manager = _manager(ollama)
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["waiting"])

    def busy(_model):
        raise model_hub.HubError("Hugging Face is rate limiting requests.")

    monkeypatch.setattr(model_hub, "split_files", busy)
    tries = len(hub.ranges)
    _until(lambda: len(hub.ranges) > tries + 3)
    assert _waiting(tmp_path)
    hub.silent.clear()
    manager.start(MODEL)  # "Try now"
    _until(lambda: manager.list()[0]["state"] == "done")


def test_a_hugging_face_that_is_busy_at_the_start_is_waited_for(hub, monkeypatch):
    # Ollama's refusal read "Cagentic couldn't tell which files belong together", with no Retry.
    real, busy = model_hub.split_files, [True]

    def split_files(model):
        if busy:
            raise model_hub.HubError("Hugging Face is rate limiting requests.")
        return real(model)

    monkeypatch.setattr(model_hub, "split_files", split_files)
    ollama = _Ollama()
    refusal = {"error": "The specified repository contains sharded GGUF. Ollama does not support"}
    ollama.pull_stream = lambda _model: iter([refusal])
    manager = _manager(ollama)
    manager.start(MODEL)
    _until(lambda: "doesn't say at the moment which files" in manager.list()[0]["status"])
    assert manager.list()[0]["waiting"]
    busy.clear()
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["state"] == "done")


@pytest.mark.parametrize(
    "answer, says",
    [
        (_Answer(200, b"<html>Sign in", kind="text/html; charset=utf-8"), "Something on this net"),
        (_Answer(416, b""), ""),
        (_Answer(200, b"another file"), ""),
        (_Answer(404, b"Entry not found", kind="text/plain"), ""),
    ],
)
def test_only_the_rest_of_the_same_file_is_added_to_what_has_arrived(hub, tmp_path, answer, says):
    # A web filter's page came with 200, as if the server had started over: 40 GB gone for 3 KB
    # of HTML, which the next try then continued.
    second = list(PARTS)[1]
    hub.silent.update(PARTS)
    manager = _manager(_Ollama())
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["waiting"])
    part = next((tmp_path / "cfg/cagentic/downloads").iterdir()) / "00001.part"
    part.write_bytes(PARTS[second][:1234])
    real = hub.get

    def get(url, headers):
        return answer if second in url and headers.get("Range") else real(url, headers)

    hub.silent.clear()
    split_models._get, before = get, split_models._get
    try:
        if says:
            _until(lambda: says in manager.list()[0]["status"])
            assert part.read_bytes() == PARTS[second][:1234]  # and it is waited for
            split_models._get = before
            _until(lambda: manager.list()[0]["state"] == "done")
            assert (second, 1234) in hub.ranges
        else:
            _until(lambda: manager.list()[0]["state"] == "error")
            assert "was changed on Hugging Face" in manager.list()[0]["error"]
            assert manager.list()[0]["can_retry"]
    finally:
        split_models._get = before


def test_an_old_worker_does_not_touch_the_file_of_a_new_download(monkeypatch, tmp_path):
    # Cancelled while the server was silent, and started again at once: the first one's answer
    # came after all, and it opened the file for writing from the start.
    target, stop = tmp_path / "00000.part", threading.Event()

    def get(_url, _headers):
        stop.set()
        target.write_bytes(b"the new one's")
        return _Answer(200, b"x" * 20)

    monkeypatch.setattr(split_models, "_get", get)
    with pytest.raises(split_models._Stopped):
        split_models._fetch("a/b", {"path": "x.gguf", "size": 20}, target, stop)
    assert target.read_bytes() == b"the new one's"


def test_cancel_hangs_up_on_a_file_server_that_says_nothing(hub, monkeypatch, tmp_path):
    import socket

    server = socket.create_server(("127.0.0.1", 0))
    monkeypatch.setattr(split_models, "_get", _REAL_GET)
    monkeypatch.setattr(split_models, "HF_FILES", f"http://127.0.0.1:{server.getsockname()[1]}")
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    manager = _manager(_Ollama())
    manager.start(MODEL)
    lines = [server.accept()[0] for _ in range(3)]
    began = time.monotonic()
    manager.cancel(MODEL)
    manager._runs[model_hub.pull_key(MODEL)].thread.join(5)
    assert time.monotonic() - began < 4 and not _waiting(tmp_path)
    assert not [t for t in threading.enumerate() if t.name.startswith("cagentic-part")]
    for line in [*lines, server]:
        line.close()


def test_cancelled_and_started_again_at_once_only_one_of_them_writes(hub, monkeypatch, tmp_path):
    # The first one went on writing for half a second. The second had begun to add to the same
    # file by then, and 40 GB came out as damaged.
    monkeypatch.setattr(split_models, "_TICK", 0.5)
    flowing = threading.Event()

    def slowly(self, _size):
        for i in range(0, len(self._body), 500):
            flowing.set()
            time.sleep(0.02)
            yield self._body[i : i + 500]

    monkeypatch.setattr(_Answer, "iter_content", slowly)
    ollama = _Ollama()
    given, real = [], ollama.put_blob_file
    ollama.put_blob_file = lambda d, path, c: (given.append(path.read_bytes()), real(d, path, c))
    manager = _manager(ollama)
    for _ in range(3):
        manager.start(MODEL)
        assert flowing.wait(5)
        time.sleep(0.05)
        manager.cancel(MODEL)
        flowing.clear()
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["state"] == "done")
    assert sorted(given) == sorted(d for p, d in PARTS.items() if "F32" not in p)


@pytest.mark.parametrize("asks", ["a copy of a part", "the model itself"])
def test_cancel_hangs_up_on_an_ollama_that_says_nothing(tmp_path, asks):
    # It was only noted, and looked at again when Ollama answered or ten minutes had passed.
    import socket

    server = socket.create_server(("127.0.0.1", 0))
    client = OllamaClient(host=f"http://127.0.0.1:{server.getsockname()[1]}")
    (tmp_path / "part").write_bytes(b"GGUF")
    call, said = hang_up.Call(), []

    def ask():
        with hang_up.on(call), pytest.raises(OllamaError) as caught:
            if asks == "the model itself":
                list(client.create_stream("a", {"m.gguf": "sha256:1"}))
            else:
                client.put_blob_file("sha256:1", tmp_path / "part", threading.Event())
        said.append(str(caught.value))

    thread = threading.Thread(target=ask, daemon=True)
    thread.start()
    line = server.accept()[0]
    line.recv(65536)
    call.hang_up()
    thread.join(3)
    assert said and not thread.is_alive()
    line.close()
    server.close()


@pytest.mark.parametrize("asks", ["whether it has a file", "to take a small one"])
def test_an_ollama_that_dies_meanwhile_is_not_taken_for_the_internet(asks):
    # "The connection to the download server dropped", and nobody started Ollama again.
    import socket

    server = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=lambda: server.accept()[0].close(), daemon=True).start()
    client = OllamaClient(host=f"http://127.0.0.1:{server.getsockname()[1]}")
    with pytest.raises(OllamaUnreachableError) as caught:
        client.put_blob("sha256:1", b"x") if "take" in asks else client.has_blob("sha256:1")
    assert model_hub.pull_problem(str(caught.value)).text.startswith("Ollama isn't running")
    server.close()


def test_time_left_is_known_from_the_whole_model(hub):
    hub.silent.add(list(PARTS)[1])
    manager = _manager(_Ollama())
    manager.start(MODEL)
    _until(lambda: manager.list()[0]["waiting"])
    run = manager._runs[model_hub.pull_key(MODEL)]
    assert run.whole and manager.list()[0]["total"] == sum(
        len(PARTS[p]) for p in PARTS if "F32" not in p
    )
    manager.cancel(MODEL)


@pytest.mark.parametrize("room", [True, False])
def test_an_ollama_that_restarts_while_it_is_given_the_parts(hub, monkeypatch, tmp_path, room):
    # At its start Ollama deletes files no model uses, so the parts it had been given are gone.
    # Looked at twice a try: before the parts are fetched, and with all of them here.
    free = itertools.cycle([10**12, 10**12 if room else 0])
    usage = lambda _path: type("U", (), {"free": next(free)})()  # noqa: E731
    monkeypatch.setattr(split_models.shutil, "disk_usage", usage)
    ollama = _Ollama()
    real, puts = ollama.put_blob_file, []

    def put(digest, path, cancel):
        puts.append(digest)
        if len(puts) == 2:
            ollama.blobs.clear()
            raise RuntimeError("Ollama closed the download before it finished")
        real(digest, path, cancel)

    ollama.put_blob_file = put
    assert _run(ollama)["state"] == "done"
    fetched_again = len(hub.ranges) - 3
    assert fetched_again == (0 if room else 1)
    assert _waiting(tmp_path) == []


def test_ollamas_folder_is_left_as_it_was(hub, monkeypatch, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    ollama = _Ollama()
    ollama.host, ollama.models_folder = "http://127.0.0.1:11434", lambda: models
    seen = []
    real = ollama.create_stream
    ollama.create_stream = lambda *a: (seen.extend(models.iterdir()), real(*a))[1]
    assert _run(ollama)["state"] == "done"
    assert [p.name for p in seen] == ["cagentic-downloads"] and not list(models.iterdir())


def test_two_cagentics_do_not_write_the_same_file(hub, monkeypatch, tmp_path):
    ollama = _Ollama()
    manager = _manager(ollama)
    elsewhere = [True]
    monkeypatch.setattr(manager._records, "elsewhere", lambda _key, **_kw: bool(elsewhere))
    manager.start(MODEL)
    _until(lambda: "Another Cagentic" in manager.list()[0]["status"])
    assert manager.list()[0]["waiting"] and not hub.ranges and not _waiting(tmp_path)
    elsewhere.clear()  # it is through, or was cancelled there
    _until(lambda: manager.list()[0]["state"] == "done")


def test_damaged_parts_are_fetched_again_and_leave_nothing(hub, monkeypatch, tmp_path):
    # Ollama refuses such a file, but keeps it under the name its content really has. And each of
    # these is damaged for the first time: counted together, the third one ended the download.
    models = tmp_path / "models"
    (models / "blobs").mkdir(parents=True)
    good = dict(hub.files)
    for path, data in good.items():
        hub.files[path] = path.encode()[-9:] + data[9:]
    ollama = _Ollama()
    ollama.host, ollama.models_folder = "http://127.0.0.1:11434", lambda: models
    kept = []

    def put(digest, path, cancel):
        data = path.read_bytes()
        real = f"sha256:{_sha(data)}"
        (models / "blobs" / real.replace(":", "-")).write_bytes(data)
        if real != digest:
            kept.append(real)
            hub.files.update({p: d for p, d in good.items() if f"sha256:{_sha(d)}" == digest})
            said = f'digest mismatch, expected "{digest}", got "{real}"'
            raise RuntimeError(f"HTTP 400: {said}")
        ollama.blobs[digest] = data

    ollama.put_blob_file = put
    assert _run(ollama)["state"] == "done" and len(kept) == 3
    left = {p.name.replace("-", ":") for p in (models / "blobs").iterdir()}
    assert left == set(ollama.blobs)
    # One file that is damaged each time does end it.
    monkeypatch.setattr(ollama, "blobs", {})
    good.update(dict.fromkeys(good, b""))
    first = list(PARTS)[0]
    hub.files[first] = b"x" * len(PARTS[first])
    entry = _run(ollama)
    assert entry["state"] == "error" and "damaged" in entry["error"] and len(kept) == 6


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


def test_a_disk_that_something_else_filled_names_what_is_missing(hub, monkeypatch, tmp_path):
    models = tmp_path / "models"
    (models / "blobs").mkdir(parents=True)
    ollama = _Ollama()
    ollama.host, ollama.models_folder = "http://127.0.0.1:11434", lambda: models
    free = [10**9]
    usage = lambda _path: type("U", (), {"free": free[0]})()  # noqa: E731
    monkeypatch.setattr(split_models.shutil, "disk_usage", usage)

    def fetch(_repo, _part, target, _stop):
        target.write_bytes(b"some")
        free[0] = 12_000
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(split_models, "_fetch", fetch)
    entry = _run(ollama)
    # 5,000 + 6,000 + 400, and for a moment the biggest of them once more.
    assert entry["error"].startswith("This download needs 17 KB of disk space")
    assert "12 KB free" in entry["error"] and "What had arrived was removed" in entry["error"]
    assert not list(models.rglob("*.part"))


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
        assert split_models.find(name) is None


def test_parts_left_by_a_quit_are_cleared_at_the_next_start(hub, tmp_path):
    hub.cut[list(PARTS)[1]] = 1000
    stream = split_models.find(MODEL).download(_Ollama(), threading.Event())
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
