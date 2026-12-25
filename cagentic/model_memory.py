"""Loading models into memory and freeing them on request, for the gateway's UI.

Ollama loads a model on the first message and frees it a while after the last
one (`ollama.keep_alive`). That is fine until someone wants the graphics card
back for a game, or doesn't want to wait on their first message, and until
Dec 2026 the app could neither do it nor show it (Mete asked for both).

A load can take minutes, so it runs on a daemon thread and the page polls
`status()`, the same shape as downloads in `model_hub.PullManager`: a load
outlives the menu that started it. What is in memory is always Ollama's own
answer (`/api/ps`), never a guess kept here, because Ollama evicts models by
itself. Only the in-between states live in this file: `loading`, `unloading`,
and the `error` a load ended in. The threads begin and end them, each only once Ollama's answer shows the result;
`status()` just puts them on top of that answer.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from .hang_up import Call
from .ollama_client import (
    OllamaError,
    OllamaUnreachableError,
    _is_apple_silicon,
    model_key,
    used_briefly,
)

_log = logging.getLogger(__name__)

# How long a delete waits for its model to leave memory.
UNLOAD_GRACE = 20.0
# A big model takes minutes to fail, and by then nobody is looking at the screen. The reason
# stays until something is done about that model, or this long.
ERROR_TTL = 30 * 60.0
# How long a look or a click waits for an engine that is slow to answer.
PATIENCE = 1.0
# keep_alive -1 comes back as an expiry centuries away: that is "stays loaded".
_FOREVER = 365 * 24 * 3600


def seconds_left(raw: Any) -> float | None:
    """Until Ollama frees a model by itself; below 0 it is overdue, None is unreadable."""
    # Go writes up to nine fraction digits, and Python 3.10 reads only three or six.
    text = re.sub(r"\.\d+", "", str(raw)).replace("Z", "+00:00")
    try:
        when = datetime.fromisoformat(text)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return (when - datetime.now(timezone.utc)).total_seconds()
    except (ValueError, OverflowError):
        return None


def _expires_in(raw: Any) -> int | None:
    left = seconds_left(raw)
    return None if left is None or left > _FOREVER else max(0, int(left))


@dataclass(frozen=True)
class Answer:
    number: int  # which question it answers
    value: Any  # the last good answer; None before the first
    error: Exception | None  # why the newest question has none
    late: bool = False  # the question just asked is still open


class Latest:
    """The newest answer to one question put to an engine, without waiting long for it.

    Ollama tells what is loaded in a millisecond, except when the machine is out of breath or a
    model hangs: then every look takes as long as you let it. A page that looks each second must
    get the last answer meanwhile. So the question is asked on a thread, by one at a time.
    """

    def __init__(self, ask: Callable[[], Any]) -> None:
        self._ask = ask
        self._news = threading.Condition()
        self._asked = 0
        self._last = Answer(0, None, None)

    def mark(self) -> int:
        """A line in time: an answer with a higher number was asked for after it."""
        with self._news:
            return self._asked

    def last(self) -> Answer:
        with self._news:
            return self._last

    def still_asking(self) -> bool:
        with self._news:
            return self._asked > self._last.number

    def look(self, patience: float, after: int = 0) -> Answer:
        """Ask, and wait up to *patience* seconds for an answer newer than *after*."""
        deadline = time.monotonic() + patience
        with self._news:
            wanted = max(after + 1, self._asked + (self._asked == self._last.number))
            while self._last.number < wanted:
                if self._asked == self._last.number:
                    self._asked += 1
                    threading.Thread(target=self._run, name="cagentic-look", daemon=True).start()
                left = deadline - time.monotonic()
                if left <= 0 or not self._news.wait(left):
                    return replace(self._last, late=True)
            return self._last

    def _run(self) -> None:
        value, error = None, None
        try:
            value = self._ask()
        except Exception as exc:
            error = exc
        with self._news:
            if error is not None:
                value = self._last.value
            self._last = Answer(self._asked, value, error)
            self._news.notify_all()


class ModelMemory:
    """Loads, unloads and reports on Ollama's models. *client* is asked for on every
    use, so a changed address or context length applies to the next load. *make_room* runs
    before each load, to free what the other local engine holds; it says what that waits for, and
    hears whether the load is still wanted. *answering* tells whether
    a reply of ours is being written by a model. *start_ollama* brings an Ollama back that
    isn't running; it returns "" once that answers, else why it doesn't, as a sentence."""

    def __init__(
        self,
        client: Callable[[], Any],
        make_room: Callable[[Callable[[str], bool]], None] | None = None,
        answering: Callable[[str], bool] = lambda model: False,
        start_ollama: Callable[[], str] | None = None,
    ):
        self._client = client
        self._make_room = make_room
        self._answering = answering
        self._start_ollama = start_ollama or (lambda: _not_running(self._host()))
        self._lock = threading.Lock()
        self._ops: dict[str, dict] = {}
        self._ollama = Latest(self._ask)
        self.still_asking = self._ollama.still_asking

    def _host(self) -> str:
        return getattr(self._client(), "host", "")

    def _ask(self) -> tuple[str, list[dict] | None]:
        """What is loaded, and where that was asked; None when Ollama isn't running."""
        client = self._client()
        host = getattr(client, "host", "")
        try:
            listed = client.loaded_models(strict=True, timeout=30)
        except OllamaUnreachableError:
            return host, None
        return host, [{**m, "reload": client.loads_again(m)} for m in listed]

    def load(self, model: str) -> None:
        key = model_key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "loading":
                return
            op = {"model": model, "state": "loading", "call": Call(), "since": time.monotonic()}
            self._ops[key] = op
        threading.Thread(
            target=self._load, args=(key, op), name="cagentic-model-load", daemon=True
        ).start()

    def _load(self, key: str, op: dict) -> None:
        error = ""

        def hold(reason: str) -> bool:
            op["waits_for"] = reason
            return not op["call"].ended

        try:
            if self._make_room is not None and hold("room"):
                self._make_room(hold)
            self._bring_in(op)
            if not op["call"].ended:
                self._ollama.look(10, after=self._ollama.mark())
        except (OllamaError, RuntimeError, OSError) as exc:
            error = str(exc)
            op["code"] = getattr(exc, "code", "other")
        except Exception:
            _log.exception("loading a model failed")
            error = "The model could not be loaded."
        with self._lock:
            current = self._ops.get(key)
            if current is op:
                if error:
                    op.update(state="error", error=error, since=time.monotonic(), waits_for="")
                    op["asked"] = None
                else:
                    del self._ops[key]
                return
        if current is None and not error:
            # Cancelled in the moment between Ollama being done and its answer reaching us.
            try:
                self._client().unload(op["model"])
            except (OllamaError, RuntimeError, OSError):
                _log.warning("unloading after a cancelled load failed", exc_info=True)

    def _bring_in(self, op: dict) -> None:
        """Load the model, and once more if Ollama went away under it: its tray app quits, or
        restarts to update itself, and the person asked for a model, not for advice."""
        for again in (False, True):
            if op["call"].ended:
                return
            op.update(waits_for="", file_size=self._size_on_disk(op["model"]))
            # Only to tell which came first. Python 3.12's monotonic clock moves in steps of 16 ms
            # on Windows, so two loads could have been asked for at the same time.
            op["asked"] = time.perf_counter()
            try:
                self._client().load(op["model"], op["call"])
                return
            except OllamaUnreachableError as exc:
                if op["call"].ended:
                    return
                answer = self._ollama.look(10, after=self._ollama.mark())
                if answer.late or answer.error is not None:
                    raise OllamaError(
                        "Ollama isn't answering. Restart it, then try again."
                    ) from exc
                if answer.value[1] is not None:  # it is there: the connection broke, no more
                    if again:
                        raise OllamaError(
                            "Ollama closed the connection while it was loading this model. Try "
                            "again, and restart Ollama if it keeps happening."
                        ) from exc
                    continue
                op.update(waits_for="engine", asked=None)
                problem = _not_running(self._host()) if again else self._start_ollama()
                if problem:
                    raise OllamaUnreachableError(problem) from exc

    def _size_on_disk(self, model: str) -> int:
        """How much there is to load; 0 when Ollama doesn't say."""
        try:
            files = self._client().list_models_detailed()
        except (OllamaError, RuntimeError, OSError):
            return 0
        same = [m for m in files if model_key(str(m.get("name"))) == model_key(model)]
        return int(same[0].get("size") or 0) if same else 0

    def unload(self, model: str) -> None:
        """Free *model*, or stop loading it. Raises OllamaError when Ollama refused at once."""
        op = self._begin_unload(model)
        if op:
            op["told"].wait(PATIENCE)
            if op.get("error"):
                raise OllamaError(op["error"])

    def reply_over(self) -> None:
        """Call this when a reply has ended, or is about to: with "Unload right away" its models
        go as soon as nothing uses them any more. Never waits."""
        for model in used_briefly(self._host()):
            if self._ops.get(model_key(model), {}).get("state") != "loading":
                self._begin_unload(model)

    def _begin_unload(self, model: str) -> dict | None:
        key = model_key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "unloading":
                return None
            if op and op["state"] == "loading":
                # Ollama frees nothing that is still on its way in: its answer is "done", and the
                # model comes in all the same. Hanging up on the load is what makes it stop.
                del self._ops[key]
                op["call"].hang_up()
                return None
            op = {
                "model": model,
                "state": "unloading",
                "since": time.monotonic(),
                "told": threading.Event(),  # set once a click can be answered
            }
            self._ops[key] = op
        threading.Thread(
            target=self._unload, args=(key, op), name="cagentic-model-unload", daemon=True
        ).start()
        return op

    def _unload(self, key: str, op: dict) -> None:
        model = op["model"]
        while self._ops.get(key) is op:
            if self._answering(model):
                # One reply is several requests: the chat's name, each step with a tool. Freed
                # between two of them, the model would be loaded all over again for the next one,
                # and that one would keep it.
                op["told"].set()
                time.sleep(0.25)
                continue
            try:
                # A slow yes is a yes: 5 seconds used to be the limit, and "Ollama didn't unload
                # the model" was then said about one that it freed a moment later.
                taken = self._client().unload(model, timeout=60)
            except (OllamaError, RuntimeError, OSError):
                taken = False
            if not taken:
                op["error"] = "Ollama didn't unload the model. Check that it is running."
                break
            op["told"].set()
            if self._left(key, op) or not self._answering(model):
                break
        with self._lock:
            if self._ops.get(key) is op:
                del self._ops[key]
        op["told"].set()

    def _left(self, key: str, op: dict) -> bool:
        """Wait until the model Ollama agreed to free is gone. False when it isn't going:
        Ollama forgets about it when another request for the model comes in first."""
        after = self._ollama.mark()
        while self._ops.get(key) is op:
            answer = self._ollama.look(10, after=after)
            if not answer.late and answer.error is None:
                after = answer.number
                m = self._listed(answer).get(key)
                if m is None:
                    return True
                if (seconds_left(m.get("expires_at")) or 0) > 1:
                    return False
            time.sleep(0.25)
        return True

    def free(self, model: str, timeout: float = UNLOAD_GRACE) -> None:
        """Get *model* out of memory and wait until it is, before its files are deleted.
        Best-effort: whatever is still in the way, the delete itself reports."""
        key = model_key(model)
        if not any(model_key(row["name"]) == key for row in self.status()["models"]):
            return
        try:
            self.unload(model)
        except (OllamaError, RuntimeError, OSError):
            return
        deadline = time.monotonic() + timeout
        while key in self._ops and time.monotonic() < deadline:
            time.sleep(0.1)

    def unload_all(self) -> None:
        failed: OllamaError | None = None
        for row in self.status()["models"]:
            if row["state"] not in ("loaded", "loading"):
                continue
            try:
                self.unload(row["name"])
            except OllamaError as exc:
                failed = exc
        if failed:
            raise failed

    def rows(self) -> list[dict]:
        return self.status()["models"]

    def _listed(self, answer: Answer) -> dict[str, dict]:
        """What Ollama said about each model; nothing for an answer from another address."""
        host, listed = answer.value or ("", None)
        if listed is None or host != self._host():
            return {}
        return {model_key(str(m.get("name") or m.get("model") or "")): m for m in listed}

    def status(self) -> dict:
        """Every model in memory or on its way in or out. Never raises, and never waits long:
        with `ollama` "slow", the rows are what it answered last, and without `available` it
        hasn't answered yet."""
        late = self._ollama.look(PATIENCE).late
        with self._lock:
            # Taken under the lock: a load that ended just now left its row to this answer.
            answer = self._ollama.last()
            asked, listed = answer.value or ("", None)
            host = self._host()
            available = listed is not None and asked == host
            # Also when this look is late: Windows needs two seconds to say that nobody is there.
            off = listed is None and asked == host and answer.error is None
            slow = not off and (late or answer.error is not None or not available)
            rows = {key: _loaded_row(m) for key, m in self._listed(answer).items()}
            now = time.monotonic()
            loading = [op["asked"] for op in self._ops.values() if op.get("asked")]
            for key, op in list(self._ops.items()):
                age = now - op["since"]
                if op["state"] == "error" and (
                    key in rows
                    or age > ERROR_TTL
                    or (op.get("code") == "not_running" and available and not slow)
                ):
                    del self._ops[key]
                    continue
                inside = key in rows
                row = rows.setdefault(key, blank_row(op["model"]))
                row.update(
                    state=op["state"],
                    since=round(age),
                    waits_for=op.get("waits_for", ""),
                    file_size=op.get("file_size", 0),
                    error=op.get("error", ""),
                    code=op.get("code", "") or ("other" if op.get("error") else ""),
                )
                if op.get("asked") and op["asked"] > min(loading):
                    row["waits_for"] = "load"  # Ollama brings in one model at a time
                if op["state"] == "unloading" and inside:
                    # It is all Ollama waits for too, when another program uses the model.
                    if age > 3 or self._answering(op["model"]):
                        row["waits_for"] = "reply"
        if not available and _is_starting(host):
            off, ollama = False, "starting"
        else:
            ollama = "stopped" if off else "slow" if slow else "running"
        return {
            "available": available,
            "ollama": ollama,
            # Why starting it from here is no way out, while it is off; "" when it may be one.
            "problem": _cannot_start(host) if off else "",
            # Apple silicon has one memory for everything, so a "processor share" means nothing.
            "unified": _is_apple_silicon(),
            "total": sum(r["size"] for r in rows.values()),
            "models": list(rows.values()),
        }


def _is_starting(host: str) -> bool:
    from .desktop import ollama_is_starting

    return ollama_is_starting(host)


def _cannot_start(host: str) -> str:
    from .desktop import _can_start, _is_local_host, ollama_launch_command

    if _can_start(host):
        return ""
    if _is_local_host(host) and ollama_launch_command() is None:
        return "Ollama isn't installed on this computer."
    return _not_running(host)


def _not_running(host: str) -> str:
    from .desktop import _is_a_service, _is_local_host

    if _is_a_service(host):
        return "Ollama isn't running. Start its service with: sudo systemctl start ollama"
    if _is_local_host(host):
        return "Ollama isn't running. Start it, then try again."
    return f"Ollama can't be reached at {host}. Check that it is running there, then try again."


def blank_row(name: str) -> dict:
    """What the page is told about a model, whichever engine runs it."""
    return {
        "name": name,
        "state": "loaded",
        "since": None,  # how many seconds that has been so; None for a model that is simply there
        # What an in-between state is held up by: "reply", the answer being written; "room", the
        # other engine freeing memory; "engine", the program that runs the model starting; or
        # "load", another model being loaded first.
        "waits_for": "",
        "file_size": 0,  # on disk, known while it is loading
        "reload": False,  # loaded with other memory settings than the next message asks for
        "size": 0,
        "vram": 0,
        "cpu_percent": 0,
        "context": 0,
        "expires_in": None,
        "error": "",
        "code": "",  # what kind of error, see ERROR_CODES in ollama_client.py
    }


def _loaded_row(m: dict) -> dict:
    size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
    return {
        **blank_row(str(m.get("name") or m.get("model") or "")),
        "size": size,
        "vram": vram,
        "cpu_percent": round(max(0, size - vram) / size * 100) if size else 0,
        "context": int(m.get("context_length") or 0),
        "expires_in": _expires_in(m.get("expires_at")),
        "reload": bool(m.get("reload")),
    }
