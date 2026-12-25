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
    It costs the size of the largest part in extra space while the parts are copied over.
  * **Cagentic does this download, not Ollama,** so Ollama's Hugging Face key isn't used
    and a gated model in several files can't be fetched.
"""

from __future__ import annotations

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

from . import model_hub, pull_repair, storage
from .config import config_dir

_log = logging.getLogger(__name__)

HF_FILES = "https://huggingface.co"
MIN_OLLAMA = (0, 35)
_AT_ONCE = 3
_CHUNK = 1024 * 1024
_TIMEOUT = (15.0, 60.0)
_TICK = 0.5
_FOLDER = "cagentic-downloads"
_NAMESPACE = "split_downloads"


class SplitDownloadError(RuntimeError):
    """A download failed; the text is matched by `model_hub.explain_pull_error`."""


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
    folder.mkdir(exist_ok=True)
    # Remembered so an interrupted download can be cleared later, whatever drive it is on.
    storage.put(_NAMESPACE, str(folder), {"folder": str(folder), "model": model})
    return folder


def _forget(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    if not folder.exists():
        storage.delete(_NAMESPACE, str(folder))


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


# ------------------------------------------------------------------- one part --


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
    url = f"{HF_FILES}/{repo}/resolve/main/{quote(part['path'])}"
    try:
        with requests.get(url, headers=headers, stream=True, timeout=_TIMEOUT) as r:
            if r.status_code in (401, 403):
                raise SplitDownloadError("split model is gated on huggingface")
            if r.status_code not in (200, 206):
                raise SplitDownloadError(f"HTTP {r.status_code} from huggingface")
            if have and r.status_code == 200:  # the server ignored Range and starts over
                have = 0
            # Unbuffered, and stop is checked between reading and writing: a worker that was
            # cancelled while waiting must not write once a new run owns this file.
            with open(target, "ab" if have else "wb", buffering=0) as out:
                for chunk in r.iter_content(_CHUNK):
                    if stop.is_set():
                        raise _Stopped
                    have += len(chunk)
                    if have > size:
                        raise SplitDownloadError("size mismatch: more data than expected")
                    out.write(chunk)
    except requests.RequestException as exc:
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


def pull(client: Any, model: str, cancel: threading.Event) -> Iterator[dict] | None:
    """Events like `OllamaClient.pull_stream`'s for a model in several files.

    None when *model* isn't one, or when Hugging Face can't be asked: then the ordinary
    download goes ahead, and its error is the one to explain.
    """
    try:
        found = model_hub.split_files(model)
    except model_hub.HubError as exc:
        _log.warning("could not look up the files of %s: %s", model, exc)
        return None
    return _download(client, model, found, cancel) if found else None


def _download(client: Any, model: str, found: dict, cancel: threading.Event) -> Iterator[dict]:
    yield {"status": "pulling manifest"}
    version = client.version()
    if (0, 0) < version[:2] < MIN_OLLAMA:
        raise SplitDownloadError("a split model requires a newer version of Ollama")
    parts: list[dict] = found["parts"]
    folder = _staging_folder(client, model)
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
        for i, part in enumerate(parts):
            yield {
                "status": "downloading",
                "digest": part["path"],
                "total": int(part["size"]),
                "completed": progress(i),
            }

    waiting = [i for i in range(len(parts)) if not stored[i]]
    if waiting:
        missing = sum(int(parts[i]["size"]) - progress(i) for i in waiting)
        needed = missing + max(int(parts[i]["size"]) for i in waiting)
        free = shutil.disk_usage(folder).free
        if needed > free:
            raise SplitDownloadError(pull_repair.no_room(needed, free, folder.parent))
    yield from events()

    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=_AT_ONCE, thread_name_prefix="cagentic-part")
    try:
        running = {pool.submit(_fetch, found["repo"], parts[i], files[i], stop) for i in waiting}
        while running:
            finished, running = wait(running, timeout=_TICK, return_when=FIRST_EXCEPTION)
            yield from events()  # also where a cancelled run is closed by its reader
            for job in finished:
                job.result()

        for i in waiting:
            adding = f"Adding to Ollama ({i + 1} of {len(parts)})…"
            yield {"status": adding}
            if not parts[i]["sha256"]:
                parts[i]["sha256"] = _sha256(files[i], cancel)
            digest = f"sha256:{parts[i]['sha256']}"
            if not client.has_blob(digest):
                yield {"status": adding, "stored": digest}
                try:
                    client.put_blob_file(digest, files[i], cancel)
                except Exception as exc:
                    if "digest mismatch" in str(exc).lower():
                        files[i].unlink(missing_ok=True)  # damaged: fetch it again
                    raise
            stored[i] = True
            files[i].unlink(missing_ok=True)

        # llama.cpp's naming is how Ollama tells which files belong together, and in what
        # order; the repository's own names may sit in folders it wouldn't accept.
        shards = [p for p in parts if not p["projector"]]
        names = {
            f"model-{n:05d}-of-{len(shards):05d}.gguf": f"sha256:{p['sha256']}"
            for n, p in enumerate(shards, 1)
        }
        names.update({"mmproj.gguf": f"sha256:{p['sha256']}" for p in parts if p["projector"]})
        for event in client.create_stream(model, names):
            if event.get("status") == "success":
                _forget(folder)
            elif not event.get("error"):
                event = {"status": "writing manifest"}
            yield event
    except _Stopped:
        return
    finally:
        stop.set()
        # Not waited for: a stalled connection may take a minute to notice.
        pool.shutdown(wait=False, cancel_futures=True)
