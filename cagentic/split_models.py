"""Download a Hugging Face model that is stored in several files.

Hugging Face caps a file at about 50 GB, so big models come as `…-00001-of-00003.gguf`.
Its Ollama endpoint refuses those ("sharded GGUF is not supported"), and for a while so
did Cagentic. Ollama itself has no such limit: since 0.35 its *create* call takes the
parts as they are and runs them together. So Cagentic downloads the parts, hands each one
to Ollama, and asks it to register them under the name a normal download would have had.
The parts are never joined, which would need the model's size in free space again.

The trades:

  * **The parts wait in a folder of Cagentic's own until all of them are there.** Ollama
    throws away files no model uses when it starts, so parts given to it one by one would
    be gone if it restarted a day into a 100 GB download. This way a download survives that
    and a dropped connection, and continues at the byte it had reached. (Once it is stopped
    for good, `pull_cleanup` deletes the parts.)
    It costs the size of the largest part in extra space while the parts are copied over, and
    all of them where there is room for that: an Ollama that restarts just then has thrown away
    the ones it was given.
  * **Cagentic does this download, not Ollama,** so Ollama's Hugging Face key isn't used
    and a gated model in several files can't be fetched.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import shutil
import threading
from collections.abc import Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from . import hang_up, model_hub, pull_cleanup, pull_repair, storage
from .config import config_dir

_log = logging.getLogger(__name__)

HF_FILES = "https://huggingface.co"
MIN_OLLAMA = (0, 35)
_AT_ONCE = 3
_CHUNK = 1024 * 1024
_ARRIVING = 64 * 1024  # small, or a slow line seems to stand still between two of them
_TIMEOUT = (15.0, 60.0)
_TICK = 0.5
_FOLDER = "cagentic-downloads"
_NAMESPACE = "split_downloads"


class SplitDownloadError(RuntimeError):
    """A download failed; the text is matched by `model_hub.pull_problem`."""


class _Stopped(Exception):
    pass


# ---------------------------------------------------------------- where parts wait --


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write-test"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def _staging_root(client: Any) -> Path:
    """A folder on the drive Ollama keeps its models on, or Cagentic's own as a fallback.

    People move Ollama's models to a big drive because the system one is small, so that is
    where 100 GB of parts belongs too. Ollama is asked first: on Windows the folder chosen
    in its settings shows up in no environment variable Cagentic can see.
    """
    from .desktop import _is_local_host

    if _is_local_host(str(getattr(client, "host", ""))):
        asked = client.models_folder()
        for models in [*([asked] if asked else []), *pull_repair._model_dirs()]:
            if models.is_dir() and _writable(models / _FOLDER):
                return models / _FOLDER
    root = config_dir() / "downloads"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _staging_folder(client: Any, model: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", model)[-80:]
    folder = _staging_root(client) / f"{name}-{hashlib.sha256(model.encode()).hexdigest()[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    # Remembered so an interrupted download can be cleared later, whatever drive it is on.
    storage.put(_NAMESPACE, str(folder), {"folder": str(folder), "model": model})
    return folder


def _forget(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    if not folder.exists():
        storage.delete(_NAMESPACE, str(folder))
        if folder.parent.name == _FOLDER:  # Ollama's folder is left as it was found
            with contextlib.suppress(OSError):  # another one's parts are waiting there
                folder.parent.rmdir()


def _folders() -> list[tuple[str, Path]]:
    """(model, folder) of every unfinished download."""
    found = []
    for record in storage.list_values(_NAMESPACE):
        if not isinstance(record, dict):
            continue
        folder = Path(str(record.get("folder") or ""))
        # Only ever a folder this module made: the record is data, and this deletes.
        if folder.is_absolute() and folder.parent.name in (_FOLDER, "downloads"):
            found.append((str(record.get("model") or ""), folder))
    return found


def unfinished() -> set[str]:
    return {model for model, _ in _folders()}


def discard(model: str) -> bool | None:
    """Delete the parts fetched for *model*. See `pull_cleanup`.

    Whether there was anything to delete; None if some of it can't be deleted yet.
    """
    found = False
    for name, folder in _folders():
        if name != model:
            continue
        if not folder.parent.is_dir():  # its drive may only be unplugged
            return None
        found = found or folder.is_dir() and any(p.stat().st_size for p in folder.iterdir())
        _forget(folder)
        if folder.exists():
            return None
    return found


_writers: dict[Path, threading.Lock] = {}  # by the folder they write in


@contextlib.contextmanager
def _alone(folder: Path, cancel: threading.Event) -> Iterator[None]:
    """Wait for a download that was cancelled a moment ago to let go of its files.

    Pressed right after Cancel, Download began to add to a part that the last run was still
    writing. All 40 GB of it had to be fetched again, once Ollama had found it damaged.
    """
    lock = _writers.setdefault(folder, threading.Lock())
    while not lock.acquire(timeout=_TICK):
        if cancel.is_set():
            raise _Stopped
    try:
        yield
    finally:
        lock.release()


def _drop_refused(folder: Path, said: str) -> None:
    """Delete a part that Ollama found damaged. It keeps what it refuses, named for what is in it,
    until it is started the next time."""
    got = re.search(r'got "?sha256:([0-9a-f]{64})', said)
    if got and folder.parent.name == _FOLDER:
        pull_cleanup.drop(folder.parent.parent / "blobs", got[1])


# ------------------------------------------------------------------- one part --


@contextlib.contextmanager
def _get(url: str, headers: dict[str, str]) -> Iterator[requests.Response]:
    """A download that ends with the one it belongs to, also while the server says nothing."""
    with requests.Session() as session:
        hang_up.listen(session)
        with session.get(url, headers=headers, stream=True, timeout=_TIMEOUT) as r:
            yield r


def _begins_at(r: requests.Response, have: int, size: int) -> int:
    """The byte an answer starts with, asked for the rest of a file of *size* from *have* on.

    Something else can answer as well: the page of a web filter that reads along in HTTPS once
    took the place of what had arrived. And the file can have been replaced since yesterday.
    """
    if r.status_code in (401, 403):
        raise SplitDownloadError("split model is gated on huggingface")
    if r.status_code in (404, 416):  # it isn't there any more, or it is shorter
        raise SplitDownloadError("the files of this model changed on huggingface")
    if r.status_code not in (200, 206):
        raise SplitDownloadError(f"HTTP {r.status_code} from huggingface")
    part = re.fullmatch(r"bytes (\d+)-\d+/(\d+)", r.headers.get("Content-Range") or "")
    begins = have if r.status_code == 206 else 0
    whole = int(part[2]) if part else begins + int(r.headers.get("Content-Length") or size - begins)
    if whole == size and (part is None or int(part[1]) == begins):
        return begins
    if "text/" in (r.headers.get("Content-Type") or "").lower():
        raise SplitDownloadError("huggingface: a web page came instead of the file")
    raise SplitDownloadError("the files of this model changed on huggingface")


def _fetch(repo: str, part: dict, target: Path, stop: threading.Event) -> None:
    """Download one part to *target*, continuing from what is already there."""
    from . import __version__

    size = int(part["size"])
    have = target.stat().st_size if target.exists() else 0
    if have > size:
        target.unlink()
        have = 0
    if have == size:
        return
    headers = {"User-Agent": f"cagentic/{__version__}", "Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        with _get(f"{HF_FILES}/{repo}/resolve/main/{quote(part['path'])}", headers) as r:
            have = _begins_at(r, have, size)
            # A worker that was cancelled while it waited must not touch the file: a new run can
            # own it by now. So this is asked before opening, and between reading and writing,
            # which is unbuffered for the same reason.
            if stop.is_set():
                raise _Stopped
            with open(target, "ab" if have else "wb", buffering=0) as out:
                for chunk in r.iter_content(_ARRIVING):
                    if stop.is_set():
                        raise _Stopped
                    have += len(chunk)
                    if have > size:
                        raise SplitDownloadError("size mismatch: more data than expected")
                    out.write(chunk)
    except requests.RequestException as exc:
        if stop.is_set():
            raise _Stopped from exc
        # requests words this like an Ollama that isn't running ("connection refused").
        _log.warning("downloading %s failed: %s", part["path"], exc)
        raise SplitDownloadError("connection to huggingface dropped: connection reset") from exc
    if have != size:
        raise SplitDownloadError("connection to huggingface dropped: unexpected EOF")


def _sha256(path: Path, stop: threading.Event) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            if stop.is_set():
                raise _Stopped
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------- the download --


def find(model: str) -> Parts | None:
    """The parts of a model in several files; None when *model* isn't one.

    Raises HubError when Hugging Face can't be asked.
    """
    found = model_hub.split_files(model)
    return Parts(model, found["repo"], found["parts"]) if found else None


def _key(part: dict) -> str:
    return f"sha256:{part['sha256']}" if part["sha256"] else str(part["path"])


class Parts:
    """A model Cagentic fetches itself, as Hugging Face listed its files when that began.

    One of these serves every try of a download. Asked again for each, a Hugging Face that was
    busy at that moment made it look like an ordinary model: Ollama got it, refused it for being
    in several files, and what had arrived in a night was deleted.
    """

    def __init__(self, model: str, repo: str, parts: list[dict]) -> None:
        self.model, self.repo, self.parts = model, repo, parts
        self._keys = [_key(p) for p in parts]
        self.files = {key: int(p["size"]) for key, p in zip(self._keys, parts)}
        # Needed for a moment on top: Ollama gets a copy of each part before ours is deleted.
        self.extra = max(self.files.values())
        self._folder: Path | None = None  # the same one for every try, whatever Ollama says then

    def download(self, client: Any, cancel: threading.Event, taken: int = 0) -> Iterator[dict]:
        """Events like `OllamaClient.pull_stream`'s. *taken* is how much of what is free on the
        drive the other downloads will still fill."""
        yield {"status": "pulling manifest"}
        version = client.version()
        if (0, 0) < version[:2] < MIN_OLLAMA:
            raise SplitDownloadError("a split model requires a newer version of Ollama")
        if self._folder is None or not self._folder.is_dir():
            self._folder = _staging_folder(client, self.model)
        with contextlib.suppress(_Stopped), _alone(self._folder, cancel):
            yield from self._download(client, cancel, taken, self._folder)

    def _download(
        self, client: Any, cancel: threading.Event, taken: int, folder: Path
    ) -> Iterator[dict]:
        parts = self.parts
        files = [folder / f"{i:05d}.part" for i in range(len(parts))]
        stored = [bool(p["sha256"]) and client.has_blob(f"sha256:{p['sha256']}") for p in parts]

        def progress(i: int) -> int:
            if stored[i]:
                return int(parts[i]["size"])
            try:
                return min(files[i].stat().st_size, int(parts[i]["size"]))
            except OSError:
                return 0

        def events() -> Iterator[dict]:
            for i, key in enumerate(self._keys):
                yield {
                    "status": "downloading",
                    "digest": key,
                    "total": int(parts[i]["size"]),
                    "completed": progress(i),
                }

        waiting = [i for i in range(len(parts)) if not stored[i]]
        if waiting:
            needed = sum(int(parts[i]["size"]) - progress(i) for i in waiting) + self.extra
            free = shutil.disk_usage(folder).free
            taken = min(free, taken)
            if needed > free - taken:
                raise SplitDownloadError(pull_repair.no_room(needed, free, folder.parent, taken))
        yield from events()

        stop = threading.Event()
        calls = [hang_up.Call() for _ in parts]

        def fetch(i: int) -> None:
            with hang_up.on(calls[i]):
                _fetch(self.repo, parts[i], files[i], stop)

        pool = ThreadPoolExecutor(max_workers=_AT_ONCE, thread_name_prefix="cagentic-part")
        jobs = [pool.submit(fetch, i) for i in waiting]
        try:
            running = set(jobs)
            while running:
                finished, running = wait(running, timeout=_TICK, return_when=FIRST_EXCEPTION)
                yield from events()  # also where a cancelled run is closed by its reader
                for job in finished:
                    job.result()

            size = sum(int(parts[i]["size"]) for i in waiting)
            spare = shutil.disk_usage(folder).free > size + taken
            for i in waiting:
                adding = f"Adding to Ollama ({i + 1} of {len(parts)})…"
                yield {"status": adding}
                sha = parts[i]["sha256"] or _sha256(files[i], cancel)
                digest = f"sha256:{sha}"
                if not client.has_blob(digest):
                    yield {"status": adding, "stored": digest}
                    try:
                        client.put_blob_file(digest, files[i], cancel)
                    except Exception as exc:
                        if "digest mismatch" in str(exc).lower():
                            files[i].unlink(missing_ok=True)  # damaged: fetch it again
                            _drop_refused(folder, str(exc))
                        raise
                parts[i]["sha256"], stored[i] = sha, True
                if not spare:
                    files[i].unlink(missing_ok=True)

            # llama.cpp's naming is how Ollama tells which files belong together, and in what
            # order; the repository's own names may sit in folders it wouldn't accept.
            shards = [p for p in parts if not p["projector"]]
            names = {
                f"model-{n:05d}-of-{len(shards):05d}.gguf": f"sha256:{p['sha256']}"
                for n, p in enumerate(shards, 1)
            }
            names.update({"mmproj.gguf": f"sha256:{p['sha256']}" for p in parts if p["projector"]})
            for event in client.create_stream(self.model, names):
                if event.get("status") == "success":
                    _forget(folder)
                elif not event.get("error"):
                    event = {"status": "writing manifest"}
                yield event
        finally:
            stop.set()
            for call in calls:
                call.hang_up()
            pool.shutdown(wait=False, cancel_futures=True)
            # Windows can't delete a file that a worker still has open. One that is only just
            # connecting isn't waited for.
            wait(jobs, timeout=2.0)
