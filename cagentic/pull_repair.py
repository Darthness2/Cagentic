"""What an Ollama download needs from us: a look ahead, and help where it is stuck for good.

**The look ahead** (`plan`). Ollama names a file, and says how big it is, only once it comes
to it. So the total grew as it went ("100% of 167 MB", then "63% of 266 MB"), a disk that was
too small filled up before anyone was told, and small files arrived unmentioned, so nobody
knew that they were part of a download that had to be removed. The registry has the whole
list, and is asked for it first. Without an answer the download goes on as before.

Most failed downloads pass on a retry, and `model_hub.PullManager` does that. Two
never do, however often they are retried, so they are fixed here instead:

  * **Hugging Face's small files.** Ollama fetches each file of a model by asking the
    registry where it is and insisting on a redirect. Hugging Face redirects for the
    weights, but serves small plain files (a licence, a chat template, parameters)
    itself, and Ollama fails the whole download with "http: no Location header in
    response" (Mete, Dec 2026: after 12.5 GB of weights, on an 11 KB LICENSE; still so
    in Ollama 0.40.25). Ollama skips a file it already has, so Cagentic fetches the
    small ones, checks them against their SHA-256, and hands them over first.
  * **Damaged leftovers.** Ollama keeps notes on a half-finished file in
    `sha256-…-partial-N`. If the computer lost power while one was being written, it is
    empty or zeros, and every later try dies reading it, with a bare "EOF". Deleting
    that one file's leftovers starts it over; everything already complete stays.

The trade: Cagentic itself talks to huggingface.co or registry.ollama.ai before Ollama
does. It sends no token, so a private or gated repo is left to Ollama, whose error says
what to do about it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

import requests

from . import hang_up

_log = logging.getLogger(__name__)

_HF_MODEL_RX = re.compile(
    r"^(?:hf\.co|huggingface\.co)/(?P<repo>[\w.-]+/[\w.-]+?)(?::(?P<tag>[\w.-]+))?$", re.IGNORECASE
)
_LIBRARY_RX = re.compile(
    r"^(?:registry\.ollama\.ai/)?(?:(?P<user>[\w.-]+)/)?(?P<name>[\w.-]+)(?::(?P<tag>[\w.-]+))?$"
)
_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
_DIGEST_RX = re.compile(r"^sha256:[0-9a-f]{64}$")
_PART_RX = re.compile(r"^(sha256-[0-9a-f]{64}-partial)-\d+$")
_TIMEOUT = (10.0, 30.0)
# Hugging Face stores anything over 10 MB in its large-file storage, which redirects, so
# what it serves directly is always below this. The files are held in memory.
_SMALL = 16 * 1024 * 1024


def _get(url: str, limit: int, accept: str = "*/*") -> bytes:
    from . import __version__

    headers = {"User-Agent": f"cagentic/{__version__}", "Accept": accept}
    with requests.Session() as session:
        hang_up.listen(session)  # a cancel doesn't sit out a server that says nothing
        with session.get(url, timeout=_TIMEOUT, stream=True, headers=headers) as r:
            r.raise_for_status()
            body = bytearray()
            for chunk in r.iter_content(65536):
                body += chunk
                if len(body) > limit:
                    raise ValueError(f"{url} is larger than its manifest said")
            return bytes(body)


class Plan(NamedTuple):
    """What a model is made of, as its registry says before any of it is fetched."""

    source: str  # a file is at {source}/blobs/{digest}
    files: dict[str, int]  # digest -> bytes


def plan(model: str) -> Plan | None:
    """The files *model* consists of; None when its registry can't be asked or doesn't say.

    Never raises: whatever is wrong, Ollama is about to run into it too, and its error is the
    one worth explaining.
    """
    if hub := _HF_MODEL_RX.match(model or ""):
        source, tag = f"https://huggingface.co/v2/{hub['repo']}", hub["tag"]
    elif library := _LIBRARY_RX.match(model or ""):
        source = f"https://registry.ollama.ai/v2/{library['user'] or 'library'}/{library['name']}"
        tag = library["tag"]
    else:
        return None
    try:
        manifest = json.loads(_get(f"{source}/manifests/{tag or 'latest'}", _SMALL, _MANIFEST))
        files = {}
        for entry in [*manifest["layers"], manifest.get("config") or {}]:
            digest, size = str(entry.get("digest") or ""), int(entry.get("size") or 0)
            if not _DIGEST_RX.match(digest) or size <= 0:
                raise ValueError(f"unexpected entry {entry}")
            files[digest] = size
        return Plan(source, files) if files else None
    except Exception as exc:
        _log.info("could not look up the files of %s: %s", model, exc)
        return None


def hand_over_small_files(
    client: Any, model: str, cancel: threading.Event | None = None, known: Plan | None = None
) -> int:
    """Give Ollama the small files of a Hugging Face model; how many it was missing.

    Best effort and safe to repeat: whatever goes wrong is logged and left for the
    download itself to report, because Ollama's error is the one worth explaining.
    """
    if not _HF_MODEL_RX.match(model or ""):
        return 0
    known = known or plan(model)
    given = 0
    try:
        for digest, size in (known.files if known else {}).items():
            if cancel is not None and cancel.is_set():
                break
            if size > _SMALL or client.has_blob(digest):
                continue
            assert known is not None
            data = _get(f"{known.source}/blobs/{digest}", size)
            if hashlib.sha256(data).hexdigest() != digest.split(":", 1)[1]:
                raise ValueError(f"{digest} did not match its checksum")
            client.put_blob(digest, data)
            given += 1
    except Exception as exc:
        _log.warning("could not fetch the small files of %s: %s", model, exc)
    return given


def no_room(needed: int, free: int, folder: Path, taken: int = 0) -> str:
    """The error for a download that can't fit; `model_hub.pull_problem` words it.

    *taken* is how much of what is free the downloads that are running will still fill."""
    said = f"not enough space: {needed} bytes needed in {folder}, {free} bytes free"
    return f"{said}, {taken} bytes taken" if taken else said


def is_damaged_leftover(message: str) -> bool:
    """Whether a pull error is Ollama failing to read its own `-partial-N` notes.

    It passes the JSON decoder's error on bare. A network failure always comes wrapped
    ("max retries exceeded: EOF", 'Head "https://…": EOF').
    """
    return bool(
        re.fullmatch(
            r"(?:unexpected )?EOF|unexpected end of JSON input|invalid character .+|json: .+",
            (message or "").strip(),
        )
    )


def _model_dirs() -> list[Path]:
    dirs = [Path.home() / ".ollama" / "models"]
    configured = os.environ.get("OLLAMA_MODELS", "").strip()
    if configured:
        dirs.insert(0, Path(configured))
    return dirs


def _unreadable(path: Path) -> bool:
    try:
        return not isinstance(json.loads(path.read_bytes()), dict)
    except ValueError:
        return True
    except OSError:
        return False  # gone or locked: not ours to judge


def clear_damaged_leftovers(host: str, *, settle: float = 0.5, folder: Path | None = None) -> int:
    """Delete the leftovers of half-downloaded files whose notes can't be read.

    *folder* is where Ollama says it keeps its models, which no variable may tell.

    Only for an Ollama on this computer. Another download may be rewriting its notes at
    this very moment, which looks the same for an instant, so a file has to be unreadable
    twice, *settle* seconds apart, without having changed in between.
    """
    from .desktop import _is_local_host

    if not _is_local_host(host):
        return 0
    suspects: dict[Path, int] = {}
    for root in dict.fromkeys([*([folder] if folder else []), *_model_dirs()]):
        try:
            for path in (root / "blobs").iterdir():
                if _PART_RX.match(path.name) and _unreadable(path):
                    suspects[path] = path.stat().st_mtime_ns
        except OSError:
            continue
    if not suspects:
        return 0
    time.sleep(settle)
    cleared = 0
    for path, modified in suspects.items():
        try:
            if path.stat().st_mtime_ns != modified or not _unreadable(path):
                continue
        except OSError:
            continue  # already removed with its siblings
        match = _PART_RX.match(path.name)
        assert match is not None
        stem = match[1]
        for part in [p for p in path.parent.iterdir() if p.name == stem or _part_of(p, stem)]:
            try:
                part.unlink()
            except OSError as exc:  # Windows won't delete a file something has open
                _log.warning("could not delete %s: %s", part, exc)
        if not path.exists():
            cleared += 1
            _log.info("cleared the damaged leftovers of %s", stem)
    return cleared


def _part_of(path: Path, stem: str) -> bool:
    match = _PART_RX.match(path.name)
    return bool(match and match[1] == stem)
