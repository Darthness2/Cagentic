"""Whether the installed Ollama can run a kind of model, answered before downloading it.

A model file names its architecture ("llama", "qwen3moe"), and Ollama's llama.cpp runs
only the ones it was built with. A new one downloads fine and then can't start: Mete,
Dec 2026, waited for 7.7 GB of NVIDIA's Dory2.0 to be told "unknown model architecture".

Ollama has no list to ask for, and one kept here would be wrong after its next update. So
it is asked by trying: a file of some fifty bytes that holds nothing but the architecture's
name. llama.cpp reads the name first, so it says either that it doesn't know it, or, when it
does, that the rest is missing. That takes about a third of a second, on the processor, and is
left for later where it would cost a model in memory its place. The answer is remembered until
Ollama's version changes.

The other thing that can be new is how a file packs its numbers ("PTQ1_0"). Files say that in
their name, so Ollama is shown one tensor packed that way and says at once if it can't read it.

What this can't see is a vision part of a new type, or a file with unexpected contents. Only a
load shows those: the one after a download, if nothing is in memory that it would push out, or
the one when the model is chosen. `remember_failure` keeps what either found, for that very file
and version of Ollama, and `installed_problem` is the question for every list of models.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from typing import Any

from . import storage
from .ollama_client import (
    CANT_RUN,
    PROBE_MODEL,
    OllamaError,
    explain_unknown_architecture,
    model_key,
)

_log = logging.getLogger(__name__)

_ARCH_NAMESPACE = "ollama_architectures"
_FORMAT_NAMESPACE = "ollama_formats"
_MODEL_NAMESPACE = "ollama_cannot_run"
_TEST_NAMESPACE = "ollama_test_model"  # by address, while there is one
_lock = threading.Lock()  # one probe at a time: they share a model name


# The ways to pack a model's numbers that some version of Ollama can't read: what a file's name
# says, and the number its tensors have for it (read from real files, Dec 2026). The first three
# were dropped from llama.cpp in 2024; the last ones are in nobody's llama.cpp but their makers'.
_FORMATS = {
    "Q4_0_4_4": 31, "Q4_0_4_8": 32, "Q4_0_8_8": 33, "TQ1_0": 34, "TQ2_0": 35, "NVFP4": 40,
    "Q1_0": 41, "Q2_0": 42, "FP8": 43, "MXFP8": 63, "IQ1_XS": 64, "ROCMFP": 101, "PQ2_0": 142,
    "PTQ1_0": 143, "PTQ1_S": 146, "TQ3_0": 149,
    **{f"EQ{bits}": 10100 + bits for bits in range(1, 9)},  # Magnitude's own
}  # fmt: skip
# The first one in the name counts, as what follows is about a part ("PQ2_0-MTP-Q8_0"). "FP8" and
# more after it only says what the file was made from, and unsloth's "UD-TQ1_0" isn't a TQ1_0.
_FORMAT_RX = re.compile(
    r"(?<![A-Z0-9])(UD-)?(FP8(?=$|\.GGUF$)|ROCMFP|(?:%s)(?![A-Z0-9]))"
    % "|".join(name for name in _FORMATS if name not in ("FP8", "ROCMFP"))
)


def _header(architecture: str, packed: int | None = None) -> bytes:
    """A GGUF file with one value, `general.architecture`, and no tensors.

    Or with one, of 256 zeros *packed* in the format of that number.
    """

    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    head = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0 if packed is None else 1, 1)
        + text("general.architecture")
        + struct.pack("<I", 8)
        + text(architecture)
    )
    if packed is None:
        return head
    head += text("test") + struct.pack("<IQIQ", 1, 256, packed, 0)
    return head + bytes(-len(head) % 32) + bytes(1024)  # 32 bits for each is the most there is


def _version(client: Any) -> str:
    return ".".join(str(n) for n in client.version())


@contextmanager
def _test_model(client: Any, data: bytes) -> Iterator[str]:
    """Give Ollama a file as a model for a moment: what it says against it, "" if nothing."""
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    client.put_blob(digest, data)
    storage.put(_TEST_NAMESPACE, client.host, {})
    try:
        events = client.create_stream(PROBE_MODEL, {"model.gguf": digest})
        yield next((str(event["error"]) for event in events if event.get("error")), "")
    finally:
        _delete_test_model(client)


def _delete_test_model(client: Any) -> None:
    try:
        client.delete_model(PROBE_MODEL)
    except OllamaError:
        _log.debug("the test model could not be deleted", exc_info=True)
        return  # `_clear_up` tries again
    storage.delete(_TEST_NAMESPACE, client.host)


def _clear_up(client: Any) -> None:
    """Delete a test model that was left behind.

    It exists for a quarter of a second. When Ollama or Cagentic is ended in it, it stays: hidden
    here, but `ollama list` and other programs show it among the person's models.
    """
    if storage.get(_TEST_NAMESPACE, client.host) is not None and _lock.acquire(blocking=False):
        try:
            _delete_test_model(client)
        finally:
            _lock.release()


# So many models Ollama keeps in memory, for each graphics card, unless it was told otherwise.
_HOLDS = 3


def _pushes_out(client: Any) -> bool:
    """Whether loading anything, however small, could cost a model that is in memory its place.

    Ollama makes room before it looks at the file. Told to keep one model, as many do whose model
    is as big as their computer, it freed that one for the test file (0.40.25), and what had taken
    minutes to load was gone because somebody looked at a repository.
    """
    from .desktop import _is_a_service, _is_local_host

    inside = len(client.loaded_models(strict=True, timeout=3))
    # A service, or another computer, has settings of its own that can't be seen from here.
    if _is_a_service(client.host) or not _is_local_host(client.host):
        return inside > 0
    told = os.environ.get("OLLAMA_MAX_LOADED_MODELS", "").strip()
    return inside >= (int(told) if told.isdigit() and int(told) else _HOLDS)


def _probe(client: Any, architecture: str) -> bool | None:
    if _pushes_out(client):
        return None
    with _test_model(client, _header(architecture)) as refusal:
        if refusal:
            return None
        answer = client.load_error(PROBE_MODEL, {"num_gpu": 0, "num_ctx": 256}).lower()
    # The app and a terminal can ask at the same moment, and then one hears about the other's.
    no = re.search(r"(?:unknown|unsupported) (?:model )?architecture(?:: *'([^']*)')?", answer)
    if no and no[1] in (None, architecture.lower()):
        return False
    # Only an answer that proves it got past the name counts as a yes.
    return True if f"{architecture.lower()}." in answer or "hyperparameters" in answer else None


def _probe_format(client: Any, packed: int) -> bool | None:
    # Ollama reads the tensors of a file as it takes it in, so it needn't be loaded.
    with _test_model(client, _header("llama", packed)) as refusal:
        if "unsupported tensor" in refusal:
            return False
        return None if refusal else True


class _Once:
    """What `storage` holds, read once for a whole list of models."""

    def __init__(self) -> None:
        self._all = functools.cache(self._read)

    @staticmethod
    def _read(namespace: str) -> dict[str, Any]:
        found = {}
        for key, text in storage.texts(namespace):
            with suppress(ValueError):  # a damaged record says nothing, as in `storage.get`
                found[key] = json.loads(text)
        return found

    def get(self, namespace: str, key: str) -> Any:
        return self._all(namespace).get(key)

    def list_values(self, namespace: str) -> list[Any]:
        return list(self._all(namespace).values())


def _kept(client: Any) -> Any:
    return getattr(client, "kept", storage)


def _answer(client: Any, namespace: str, what: Any, ask: Callable | None) -> bool | None:
    """What *ask* finds out about *what*, kept until Ollama's version changes. Without *ask* it is
    only looked up.

    None when it can't be told. Never raises.
    """
    try:
        key = f"{getattr(client, 'host', '')} {_version(client)} {what}"
        known = _kept(client).get(namespace, key)
        if ask is None or isinstance(known, dict):
            return bool(known.get("runs")) if isinstance(known, dict) else None
        with _lock:
            known = storage.get(namespace, key)  # somebody else may have asked meanwhile
            if isinstance(known, dict):
                return bool(known.get("runs"))
            runs = ask(client, what)
            if runs is not None:
                storage.put(namespace, key, {"runs": runs})
            return runs
    except Exception:
        _log.debug("could not ask Ollama about %s", what, exc_info=True)
        return None


def can_run(client: Any, architecture: str, *, ask: bool = True) -> bool | None:
    """Whether this Ollama knows *architecture*; None when it can't be told. Never raises."""
    # "clip" is a vision part, which is never the model itself.
    if not re.fullmatch(r"[A-Za-z0-9][\w.\-]{0,63}", architecture or "") or architecture == "clip":
        return None
    return _answer(client, _ARCH_NAMESPACE, architecture, _probe if ask else None)


def known_kinds(client: Any) -> dict[str, str]:
    """The kinds of model this Ollama has been asked about: why it can't run each, "" if it can.

    For a list of a hundred models, where it isn't asked about the others. Raises when Ollama
    can't be asked for its version, because another one may give other answers.
    """
    asked = f"{getattr(client, 'host', '')} {_version(client)} "
    _clear_up(client)
    said = {
        key.removeprefix(asked): json.loads(answer).get("runs")
        for key, answer in storage.texts(_ARCH_NAMESPACE)
        if key.startswith(asked)
    }
    return {kind: "" if runs else explain_unknown_architecture(kind) for kind, runs in said.items()}


class Asking:
    """Finds out which kinds of model an Ollama can run, for lists that can't wait for it.

    NVIDIA's Dory2.0 was sixth among the trending models, and nothing said that this Ollama can't
    run it until somebody had opened it. So what a list shows is asked about on a thread, one kind
    after the other. *client* is asked for on every use, because the address can change. *rests*
    says whether nobody needs Ollama right now: a question waits behind a load, and takes a moment
    of the processor from a reply.
    """

    # Seconds until a question that Ollama had no clear answer to may be worth asking again.
    AGAIN = 60.0

    def __init__(self, client: Callable[[], Any], rests: Callable[[], bool]) -> None:
        self._client, self._rests = client, rests
        self._news = threading.Condition()
        self._open: list[str] = []  # what to ask, the next one first
        self._clear: set[str] = set()
        self._unclear: dict[str, float] = {}
        self._at_it = False

    def about(self, kinds: Iterable[str], patience: float = 0.0) -> bool:
        """Ask about *kinds* that aren't known yet, and wait up to *patience* seconds for that.
        Whether there may be more to know about them later."""
        now = time.monotonic()
        with self._news:
            again = {kind for kind, then in self._unclear.items() if now - then > self.AGAIN}
            for kind in again:
                del self._unclear[kind]
            wanted = [k for k in dict.fromkeys(kinds) if k not in self._unclear]
            self._clear.difference_update(wanted)  # known to another version, it seems
            self._open += [k for k in wanted if k not in self._open]
            if self._open and not self._at_it:
                self._at_it = True
                threading.Thread(target=self._work, name="cagentic-kinds", daemon=True).start()
            self._news.wait_for(
                lambda: not self._at_it or not set(wanted) & set(self._open), patience
            )
            return any(k not in self._clear and k not in self._unclear for k in wanted)

    def _work(self) -> None:
        while True:
            rests = self._rests()
            with self._news:
                if not rests or not self._open:
                    # What is left is asked at the next look at a list.
                    self._open, self._at_it = [], False
                    self._news.notify_all()
                    return
                kind = self._open[0]
            answer = can_run(self._client(), kind)
            with self._news:
                self._open.remove(kind)
                if answer is None:
                    self._unclear[kind] = time.monotonic()
                else:
                    self._clear.add(kind)
                self._news.notify_all()


def why_not(client: Any, architecture: str, *, ask: bool = True) -> str:
    """Why this Ollama can't run *architecture*, for the person; "" if it can or may."""
    if can_run(client, architecture, ask=ask) is not False:
        return ""
    return explain_unknown_architecture(architecture)


def _digest(client: Any, model: str) -> str:
    """Which file *model* is, as Ollama lists it; "" if it doesn't say."""
    try:
        rows = client.list_models_detailed()
    except Exception:
        return ""
    key = model_key(model)
    return next((str(m.get("digest") or "") for m in rows if model_key(str(m["name"])) == key), "")


def format_of(model: str) -> str:
    """The format not every engine can read that a Hugging Face file is in, by its name; or ""."""
    name = model.upper()
    # In Ollama's own library, "nvfp4" is a model for the other engine it has on a Mac.
    if not name.startswith(("HF.CO/", "HUGGINGFACE.CO/")):
        return ""
    found = _FORMAT_RX.search(name.partition(":")[2])
    return found[2] if found and not found[1] else ""


def unreadable(client: Any, model: str, *, ask: bool = True) -> str:
    """Why this Ollama can't open the file that *model* names; "" if it can or may."""
    packed = format_of(model)
    if not packed:
        return ""
    question = _probe_format if ask else None
    if _answer(client, _FORMAT_NAMESPACE, _FORMATS[packed], question) is not False:
        return ""
    return (
        f'{CANT_RUN}: this file is in a format ("{packed}") that your Ollama can\'t open. '
        "Another file of the same model may work."
    )


def remember_failure(client: Any, model: str, reason: str | None) -> None:
    """Keep (or, with no reason, forget) that loading *model* failed because of its file."""
    try:
        if reason and reason.startswith(CANT_RUN):
            failure = {"version": _version(client), "reason": reason}
            storage.put(_MODEL_NAMESPACE, model, {**failure, "digest": _digest(client, model)})
        else:
            # Anything else, too little free memory above all, can be different tomorrow.
            storage.delete(_MODEL_NAMESPACE, model)
    except Exception:
        _log.debug("could not record the load check of %s", model, exc_info=True)


def installed_problem(
    client: Any, model: str, architecture: str, digest: str = "", *, ask: bool = True
) -> str:
    """Why a model can't be used with this Ollama; "" when nothing is known against it.

    *digest* is the model's in Ollama's list (`/api/tags`). With it a newer file under the same
    name doesn't pay for the old one, and the same file is known under another name. What was never
    found out is asked of Ollama, unless *ask* is off: it answers that behind a load it is busy with.
    """
    try:
        failure = _kept(client).get(_MODEL_NAMESPACE, model)
        if digest and not (isinstance(failure, dict) and failure.get("digest") in ("", None)):
            kept = [f for f in _kept(client).list_values(_MODEL_NAMESPACE) if isinstance(f, dict)]
            failure = next((f for f in kept if f.get("digest") == digest), None)
        if isinstance(failure, dict) and failure.get("version") == _version(client):
            return str(failure.get("reason") or "")
    except Exception:
        _log.debug("could not look up %s", model, exc_info=True)
    return unreadable(client, model, ask=ask) or why_not(client, architecture, ask=ask)


def listed_problem(client: Any, listed: dict, *, ask: bool = True) -> str:
    """The same for a model as Ollama lists it (`/api/tags`)."""
    name, details = str(listed.get("name")), listed.get("details")
    # Ollama's own library only has what Ollama runs, so for those only a failure seen before counts.
    from_hub = name.startswith(("hf.co/", "huggingface.co/"))
    family = str(details.get("family") or "") if from_hub and isinstance(details, dict) else ""
    return installed_problem(client, name, family, str(listed.get("digest") or ""), ask=ask)


def known_problems(client: Any, listed: list[dict], *, ask: bool = False) -> list[str]:
    """What is known against each of these models. Ollama is asked for its version, no more; with
    *ask* also about what nobody has asked it before.

    Each model on its own was two or three looks into the database: 514 of them for 204 models, a
    quarter of a second for every list, and more on Windows (Dec 2026).
    """

    @functools.cache
    def version() -> tuple[int, ...]:
        try:
            return client.version()
        except OllamaError:
            return ()

    one = copy.copy(client)
    one.version, one.kept = version, _Once()
    return [listed_problem(one, m, ask=ask) for m in listed]
