"""Whether the installed Ollama can run a kind of model, answered before downloading it.

A model file names its architecture ("llama", "qwen3moe"), and Ollama's llama.cpp runs
only the ones it was built with. A new one downloads fine and then can't start: Mete,
Dec 2026, waited for 7.7 GB of NVIDIA's Dory2.0 to be told "unknown model architecture".

Ollama has no list to ask for, and one kept here would be wrong after its next update. So
it is asked by trying: a file of some fifty bytes that holds nothing but the architecture's
name. llama.cpp reads the name first, so it says either that it doesn't know it, or, when it
does, that the rest is missing. That takes about a third of a second, on the processor, and
leaves models in memory alone. The answer is remembered until Ollama's version changes.

What this can't see is a vision part of a new type, or a file with unexpected contents. The
load after a download still catches those, and `remember_failure` keeps what it found.
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import threading
from typing import Any

from . import storage
from .ollama_client import CANT_RUN, PROBE_MODEL, OllamaError, explain_unknown_architecture

_log = logging.getLogger(__name__)

_ARCH_NAMESPACE = "ollama_architectures"
_MODEL_NAMESPACE = "ollama_cannot_run"
_lock = threading.Lock()  # one probe at a time: they share a model name


def _header(architecture: str) -> bytes:
    """A GGUF file with no tensors and one value: `general.architecture`."""

    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + text("general.architecture")
        + struct.pack("<I", 8)
        + text(architecture)
    )


def _version(client: Any) -> str:
    return ".".join(str(n) for n in client.version())


def _probe(client: Any, architecture: str) -> bool | None:
    data = _header(architecture)
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    client.put_blob(digest, data)
    try:
        for event in client.create_stream(PROBE_MODEL, {"model.gguf": digest}):
            if event.get("error"):
                return None
        answer = client.load_error(PROBE_MODEL, {"num_gpu": 0, "num_ctx": 256}).lower()
    finally:
        try:
            client.delete_model(PROBE_MODEL)
        except OllamaError:
            _log.debug("the test model could not be deleted", exc_info=True)
    if re.search(r"(unknown|unsupported) (model )?architecture", answer):
        return False
    # Only an answer that proves it got past the name counts as a yes.
    return True if f"{architecture.lower()}." in answer or "hyperparameters" in answer else None


def can_run(client: Any, architecture: str) -> bool | None:
    """Whether this Ollama knows *architecture*; None when it can't be told. Never raises."""
    # "clip" is a vision part, which is never the model itself.
    if not re.fullmatch(r"[A-Za-z0-9][\w.\-]{0,63}", architecture or "") or architecture == "clip":
        return None
    try:
        key = f"{getattr(client, 'host', '')} {_version(client)} {architecture}"
        with _lock:
            known = storage.get(_ARCH_NAMESPACE, key)
            if isinstance(known, dict):
                return bool(known.get("runs"))
            runs = _probe(client, architecture)
            if runs is not None:
                storage.put(_ARCH_NAMESPACE, key, {"runs": runs})
            return runs
    except Exception:
        _log.debug("could not check architecture %s", architecture, exc_info=True)
        return None


def why_not(client: Any, architecture: str) -> str:
    """Why this Ollama can't run *architecture*, for the person; "" if it can or may."""
    if can_run(client, architecture) is not False:
        return ""
    return explain_unknown_architecture(architecture)


def remember_failure(client: Any, model: str, reason: str | None) -> None:
    """Keep (or, with no reason, forget) that *model* didn't start after its download."""
    try:
        if reason and reason.startswith(CANT_RUN):
            storage.put(_MODEL_NAMESPACE, model, {"version": _version(client), "reason": reason})
        else:
            # Anything else, too little free memory above all, can be different tomorrow.
            storage.delete(_MODEL_NAMESPACE, model)
    except Exception:
        _log.debug("could not record the load check of %s", model, exc_info=True)


def installed_problem(client: Any, model: str, architecture: str) -> str:
    """Why an installed model can't be used with this Ollama; "" when nothing is known."""
    try:
        failure = storage.get(_MODEL_NAMESPACE, model)
        if isinstance(failure, dict) and failure.get("version") == _version(client):
            return str(failure.get("reason") or "")
    except Exception:
        _log.debug("could not look up %s", model, exc_info=True)
    return why_not(client, architecture)
