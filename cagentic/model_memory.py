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
and the `error` one of them ended in. The threads begin and end them, each only once Ollama's
answer shows the result; `status()` just puts them on top of that answer.
"""

from __future__ import annotations

import itertools
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from requests.exceptions import SSLError

from . import hardware
from .hang_up import Call
from .ollama_client import (
    ModelLoadError,
    OllamaError,
    OllamaUnreachableError,
    _is_apple_silicon,
    asks,
    is_ours,
    model_key,
    names_of,
    used_briefly,
)
from .picture_part import loads_size
from .tuning import frees_at_once

_log = logging.getLogger(__name__)

# How long a delete waits for its model to leave memory.
UNLOAD_GRACE = 20.0
# A big model takes minutes to fail, and by then nobody is looking at the screen. The reason
# stays until something is done about that model, or this long.
ERROR_TTL = 30 * 60.0
# How long a look or a click waits for an engine that is slow to answer.
PATIENCE = 1.0
# After so long without a word it isn't slow, it hangs. The page's header goes by the same.
SILENT_AFTER = 8.0
# Why a model that was to go is still there.
_NOT_FREED = "Ollama didn't free this model. Try again, or restart Ollama."
_USED_ELSEWHERE = "Another program is using this model, so it stays in memory."
# keep_alive -1 comes back as an expiry centuries away: that is "stays loaded".
_FOREVER = 365 * 24 * 3600
# Every load takes the next number when it is asked for, whichever engine it is for: of two that
# somebody waits for, the first goes first. Going by the time they waited for each other for ever
# when it was the same one, and Windows' clock stands still for 16 ms (Dec 2026).
turns = itertools.count(1)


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
    asked: float = 0.0  # when the question it answers was put (`time.monotonic`)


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
        self._owed = 0.0  # since when an answer has been missing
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

    def is_silent(self) -> bool:
        """Has it said nothing for a while, not even that something is wrong?"""
        with self._news:
            return bool(self._owed) and time.monotonic() - self._owed > SILENT_AFTER

    def look(self, patience: float, after: int = 0) -> Answer:
        """Ask, and wait up to *patience* seconds for an answer newer than *after*."""
        deadline = time.monotonic() + patience
        with self._news:
            wanted = max(after + 1, self._asked + (self._asked == self._last.number))
            while self._last.number < wanted:
                if self._asked == self._last.number:
                    self._asked += 1
                    self._owed = self._owed or time.monotonic()
                    threading.Thread(target=self._run, name="cagentic-look", daemon=True).start()
                left = deadline - time.monotonic()
                if left <= 0 or not self._news.wait(left):
                    return replace(self._last, late=True)
            return self._last

    def _run(self) -> None:
        value, error, began = None, None, time.monotonic()
        try:
            value = self._ask()
        except Exception as exc:
            error = exc
        with self._news:
            if error is not None:
                value = self._last.value
            if error is None or time.monotonic() - began < SILENT_AFTER:
                self._owed = 0.0  # and not when it was the asking that was given up
            self._last = Answer(self._asked, value, error, asked=began)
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
        make_room: Callable[[Callable[[str], bool], int], None] | None = None,
        answering: Callable[[str], bool] = lambda model: False,
        start_ollama: Callable[[], str] | None = None,
    ):
        self._client = client
        self._make_room = make_room
        self._answering = answering
        self._start_ollama = start_ollama or (lambda: _not_running(self._host()))
        self._lock = threading.Lock()
        self._ops: dict[str, dict] = {}
        self._cancelled: set[str] = set()  # models whose last load somebody ended
        self._freeing: list[str] = []  # what Ollama was asked to free and hasn't answered yet
        self._ollama = Latest(self._ask)
        self.is_silent = self._ollama.is_silent

    def _host(self) -> str:
        return getattr(self._client(), "host", "")

    def _key(self, model: str, digest: str = "") -> str:
        """One key for all the names of one file: it is in memory once, whoever asked for it. The
        one that something under way was begun with, should there be another name since."""
        keys = [model_key(name) for name in names_of(self._host(), model, digest)]
        return next((key for key in keys if key in self._ops), keys[0])

    def never_says(self) -> bool:
        """Is something there that answers, but not what is loaded? Only slow is something else."""
        return not self._ollama.still_asking() and self._ollama.last().error is not None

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
        key = self._key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "loading":
                return
            op = {"model": model, "state": "loading", "call": Call(), "turn": next(turns)}
            op["since"] = time.monotonic()
            op["host"] = self._host()
            self._ops[key] = op
            self._cancelled.discard(key)
        threading.Thread(
            target=self._load, args=(key, op), name="cagentic-model-load", daemon=True
        ).start()

    def turn_of(self, model: str) -> int | None:
        """The number of the load of *model* that is under way (see `turns`), None without one."""
        with self._lock:
            op = self._ops.get(self._key(model)) or {}
            return op["turn"] if op.get("state") == "loading" else None

    def are_here(self, models: Iterable[str], asked: float) -> None:
        """These were installed when that was *asked* (`time.monotonic`). One that wasn't when it
        was loaded has come back since, mostly because somebody downloaded it as its row advised;
        that said "isn't installed" for another half an hour."""
        with self._lock:
            for key in {model_key(m) for m in models}.intersection(self._ops):
                op = self._ops[key]
                if op.get("code") == "not_installed" and asked > op["since"]:
                    del self._ops[key]

    def was_cancelled(self, model: str) -> bool:
        """Whether *model* isn't there because somebody ended its last load."""
        with self._lock:
            return self._key(model) in self._cancelled

    def _load(self, key: str, op: dict) -> None:
        error = ""
        file_is_bad: bool | None = None

        def hold(reason: str) -> bool:
            op["waits_for"] = reason
            return not op["call"].ended

        try:
            # Ollama that stood still for a while answers whatever waited in any order, so a load
            # that overtook the request to free the same model was undone by it (Dec 2026).
            while key in self._freeing and not op["call"].wait(0.1):
                pass
            if self._make_room is not None:
                self._make_room(hold, op["turn"])
            while (first := self._goes_first(key, op)) and hold(first):
                op["call"].wait(0.25)
            self._bring_in(op)
            if not op["call"].ended:
                file_is_bad = False
                self._ollama.look(10, after=self._ollama.mark())
        except (OllamaError, RuntimeError, OSError) as exc:
            error = str(exc)
            op["code"] = getattr(exc, "code", "other")
            if isinstance(exc, ModelLoadError):
                file_is_bad = True
        except Exception:
            _log.exception("loading a model failed")
            error = "Something went wrong. Try again."
        # Cancelled in the moment between Ollama being done and its answer reaching us, or while the
        # model was in memory already: what somebody has just called off doesn't stay there.
        undo = None
        inside = op["call"].ended and (not error or self._inside(key, unsure=False))
        with self._lock:
            current = self._ops.get(key)
            if current is op:
                if error:
                    op.update(state="error", error=error, since=time.monotonic(), waits_for="")
                    op["asked"] = None
                else:
                    del self._ops[key]
            elif current is None and inside and key in self._cancelled:  # and not loaded since
                undo = {"model": op["model"], "state": "unloading", "since": time.monotonic()}
                self._ops[key] = undo
        if undo is not None:
            self._unload(key, undo, asked_for=False)
        if file_is_bad is not None:
            from . import ollama_support

            # The lists say "Can't run" then, or no longer.
            ollama_support.remember_failure(
                self._client(), op["model"], error if file_is_bad else None
            )

    def _goes_first(self, key: str, op: dict) -> str:
        """What a load has to wait for among Ollama's own models: "reply" while another one writes
        an answer of ours and there is no room for both, "load" while one that such an answer waits
        for comes in, or "".

        Ollama has it wait for the request under way and no longer, and never says that it does. So
        a model chosen in a second chat was "Loading" for as long as the first one's step took, and
        then pushed out the model between two steps of its reply: with tools, two loads of a big
        one for nothing (Dec 2026).
        """
        with self._lock:  # before the look: one that is in by then is in the list
            coming = {k: o for k, o in self._ops.items() if o["state"] == "loading" and k != key}
        inside = self._listed(self._ollama.look(PATIENCE))
        if key in inside:
            return ""  # there is nothing to make room for
        loads = [o for o in coming.values() if self._answering(o["model"])]
        for other in coming.values():
            # A model that was only picked, in another chat: Ollama would load it to the end, minutes
            # with a big one, and then free it again for ours, which was asked for since (Dec 2026).
            if other in loads or other["turn"] > op["turn"]:
                continue
            if "file_size" not in other:
                self._weigh(other)
            size = other.get("file_size", 0)
            if not self._fits_beside(op, {**inside, "": {"size": size, "size_vram": size}}):
                self.unload(other["model"])
        if any(o["turn"] < op["turn"] for o in loads) or loads and not self._answering(op["model"]):
            return "" if self._fits_beside(op, inside) else "load"
        there = [str(m.get("name") or m.get("model")) for k, m in inside.items() if k not in coming]
        writes = any(self._answering(name) for name in there)
        return "reply" if writes and not self._fits_beside(op, inside) else ""

    def _fits_beside(self, op: dict, inside: dict[str, dict]) -> bool:
        """Can Ollama hold this model and the ones it has? An estimate, and no if in doubt."""
        from . import hardware
        from .desktop import _is_local_host

        client = self._client()
        if not _is_local_host(getattr(client, "host", "")):
            return False
        if "file_size" not in op:
            self._weigh(op)
            op.setdefault("file_size", 0)  # once is enough
        loaded = [(int(m.get("size") or 0), int(m.get("size_vram") or 0)) for m in inside.values()]
        context = getattr(client, "num_ctx", None) or hardware.DEFAULT_CONTEXT
        return hardware.has_room_beside(
            hardware.detect(), op.get("file_size", 0), loaded, name=op["model"], context=context
        )

    @staticmethod
    def _in_the_way(op: dict, there: list[dict], inside: bool, asked: float) -> list[str]:
        """Which of the models in memory (*there*, when that was *asked*) Ollama has a load wait for.

        It never says that a load waits. One that has to make room goes at once, though, unless
        somebody is getting an answer from it. So it is one that has no time left and is still here,
        or, as an earlier answer's time goes on being told, any that is still here after a moment
        and that there can't be room beside. An older Ollama lists the one on its way in as well
        (it is *inside*): then nothing is waited for.
        """
        going = [row["name"] for row in there if row["expires_in"] == 0]
        soon = asked - op.get("told", asked) < 1.5
        if going or inside or soon or not there or op.get("hw") is None:
            return going
        from . import hardware

        loaded = [(row["size"], row["vram"]) for row in there]
        crowded = hardware.no_room_beside(op["hw"], op.get("file_size", 0), loaded)
        return [row["name"] for row in there] if crowded else []

    def _bring_in(self, op: dict) -> None:
        """Load the model, and once more if Ollama went away under it: its tray app quits, or
        restarts to update itself, and the person asked for a model, not for advice."""
        for again in (False, True):
            if op["call"].ended:
                return
            op["waits_for"] = ""
            if not again:
                # Beside the load, not before it: with a busy disk the list takes seconds, and all
                # it is asked for is the "(24 GB)" in "Loading…".
                threading.Thread(
                    target=self._weigh, args=(op,), name="cagentic-look", daemon=True
                ).start()
            # Only to tell which came first. Python 3.12's monotonic clock moves in steps of 16 ms
            # on Windows, so two loads could have been asked for at the same time.
            with self._lock:  # not in the middle of `status`, which goes by it more than once
                op["asked"] = time.perf_counter()
                op["told"] = time.monotonic()  # and this to compare it with a look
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
                with self._lock:
                    op.update(waits_for="engine", asked=None)
                problem = _not_running(self._host()) if again else self._start_ollama()
                if problem:
                    raise OllamaUnreachableError(problem) from exc
            except OllamaError as exc:
                if why := _refused(self._host(), exc):
                    text = f"{why} Check the address in Settings > Models."
                    raise OllamaError(text, retry=False) from exc
                raise

    def _weigh(self, op: dict) -> None:
        """How much there is to load, and into what; nothing when Ollama doesn't say."""
        from . import hardware
        from .desktop import _is_local_host

        client = self._client()
        try:
            files = client.list_models_detailed()
        except (OllamaError, RuntimeError, OSError):
            return
        for m in files:
            if model_key(str(m.get("name"))) == model_key(op["model"]):
                op["file_size"] = loads_size(m)
        # With a number of layers set by hand, how two models share the card is anybody's guess.
        by_hand = getattr(client, "load_options", {}).get("num_gpu") is not None
        if _is_local_host(getattr(client, "host", "")) and not by_hand:
            op["hw"] = hardware.detect()

    def keep_as_set(self) -> None:
        """Call this when the setting for how long a model stays was changed: it holds for what we
        have in memory already too, not from the next message on. Waits a moment at most."""

        def apply() -> None:
            now, client = self._ollama.look(10, after=self._ollama.mark()), self._client()
            if now.late or now.error is not None:
                return
            for m in self._listed(now).values():
                if not frees_at_once(client.keep_alive):
                    client.keep(m)
                elif is_ours(client.host, m["name"]):
                    self.unload(m["name"], asked_for=False)

        work = threading.Thread(target=apply, name="cagentic-model-stay", daemon=True)
        work.start()
        work.join(PATIENCE)

    def reply_over(self) -> None:
        """Call this when a reply has ended, or is about to: with "Unload right away" its models
        go as soon as nothing uses them any more. Never waits."""
        for model in used_briefly(self._host()):
            if self._ops.get(self._key(model), {}).get("state") != "loading":
                self.unload(model, asked_for=False)

    def unload(self, model: str, asked_for: bool = True) -> None:
        """Free *model*, or stop loading it. Never waits: its row says how far that is, and, when
        somebody *asked for* it, why the model is still there afterwards."""
        key = self._key(model)
        with self._lock:
            op = self._ops.get(key)
            if op and op["state"] == "unloading":
                op["wanted"] = asked_for or op.get("wanted")
                return
            if op and op["state"] == "loading":
                # Ollama frees nothing that is still on its way in: its answer is "done", and the
                # model comes in all the same. Hanging up on the load is what makes it stop.
                del self._ops[key]
                self._cancelled.add(key)
                op["call"].hang_up()
                return
            op = {"model": model, "state": "unloading", "since": time.monotonic()}
            op["wanted"] = asked_for
            self._ops[key] = op
        threading.Thread(
            target=self._unload,
            args=(key, op, asked_for),
            name="cagentic-model-unload",
            daemon=True,
        ).start()

    def _unload(self, key: str, op: dict, asked_for: bool) -> None:
        model, error = op["model"], ""
        # Cancel pressed twice asks to free a model that isn't there. That waited for the reply that
        # was itself waiting for the model, and so for ever (Dec 2026).
        gone = self._answering(model) and not self._inside(key)
        while self._ops.get(key) is op and not gone:
            if self._answering(model):
                # One reply is several requests: the chat's name, each step with a tool. Freed
                # between two of them, the model would be loaded all over again for the next one,
                # and that one would keep it.
                time.sleep(0.25)
                continue
            with self._lock:
                if self._ops.get(key) is not op:
                    return
                self._freeing.append(key)
            try:
                agreed = self._client().unload(model, timeout=60)
                op["agreed"] = time.monotonic()
            except (OllamaError, RuntimeError, OSError):
                agreed = False
            finally:
                self._freeing.remove(key)
            # What it lists afterwards counts, not what it answered. On a busy computer its yes
            # can take longer than anybody waits, and "Ollama didn't unload the model" was then
            # said about one that was gone.
            if self._left(key, op):
                break
            if not self._answering(model):
                error = _USED_ELSEWHERE if agreed else _NOT_FREED
                break
        with self._lock:
            if self._ops.get(key) is not op:
                return
            if error and (asked_for or op.get("wanted")):
                op.update(state="kept", error=error, since=time.monotonic())
            else:
                del self._ops[key]

    def _inside(self, key: str, unsure: bool = True) -> bool:
        """Is the model in memory right now? *unsure* is the answer when Ollama has none."""
        now = self._ollama.look(10, after=self._ollama.mark())
        return unsure if now.late or now.error is not None else key in self._listed(now)

    def _left(self, key: str, op: dict) -> bool:
        """Wait until the model Ollama was asked to free is gone. False when it isn't going:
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
        if len(names_of(self._host(), model)) > 1:
            return  # its file stays, for the other name, and so does the model
        key = self._key(model)
        if not any(self._key(row["name"]) == key for row in self.status()["models"]):
            return
        self.unload(model)
        deadline = time.monotonic() + timeout
        while self._ops.get(key, {}).get("state") == "unloading" and time.monotonic() < deadline:
            time.sleep(0.1)

    def unload_all(self) -> None:
        never_looked = self._ollama.last().number == 0
        for row in self.status(wait=never_looked)["models"]:
            if row["state"] in ("loaded", "loading"):
                self.unload(row["name"])

    def rows(self) -> list[dict]:
        return self.status()["models"]

    def _listed(self, answer: Answer) -> dict[str, dict]:
        """What Ollama said about each model; nothing for an answer from another address."""
        host, listed = answer.value or ("", None)
        if listed is None or host != self._host():
            return {}
        return {
            self._key(str(m.get("name") or m.get("model") or ""), str(m.get("digest") or "")): m
            for m in listed
        }

    def status(self, wait: bool = True) -> dict:
        """Every model in memory or on its way in or out. Never raises, and never waits long:
        with `ollama` "slow", the rows are what it answered last, and without `available` it
        hasn't answered yet. The answer to a click doesn't *wait* at all: it goes by the last
        look, and by what the click began."""
        late = self._ollama.look(PATIENCE if wait else 0).late and wait
        with self._lock:
            # Taken under the lock: a load that ended just now left its row to this answer.
            answer = self._ollama.last()
            asked, listed = answer.value or ("", None)
            host = self._host()
            refused = _refused(host, answer.error)
            available = listed is not None and asked == host and not refused
            # Also when this look is late: Windows needs two seconds to say that nobody is there.
            off = bool(refused) or listed is None and asked == host and answer.error is None
            slow = not off and (late or answer.error is not None or not available)
            rows = {
                key: _named(_loaded_row(m), host, str(m.get("digest") or ""))
                for key, m in self._listed(answer).items()
            }
            client = self._client()
            spilled, context_of = (
                getattr(client, "spilled", None),
                getattr(client, "context_of", None),
            )
            for row in rows.values():
                asked = getattr(client, "num_ctx", None) or 0
                if context_of and asked and context_of(row["name"]) != asked:
                    row["context_asked"] = asked
                row["spilled"] = bool(spilled and spilled(row["name"]))
            now = time.monotonic()
            loading = [op["asked"] for op in self._ops.values() if op.get("asked")]
            there = list(rows.values())
            for key, op in list(self._ops.items()):
                age, inside = now - op["since"], key in rows
                if op["state"] == "kept":  # it was to go and didn't
                    if inside and age <= ERROR_TTL:
                        rows[key]["error"] = op["error"]
                    else:
                        del self._ops[key]
                    continue
                if op["state"] == "error" and (
                    inside
                    or age > ERROR_TTL
                    or op.get("host", host) != host  # the address is another one by now
                    or (op.get("code") == "not_running" and available and not slow)
                ):
                    del self._ops[key]
                    continue
                # "Unload right away" is for after the reply, and another chat's can still go on.
                stays = inside and not op.get("wanted", True) and "agreed" not in op
                if stays and key not in self._freeing and self._answering(op["model"]):
                    rows[key]["expires_in"] = 1  # as good as gone, so the page looks again soon
                    continue
                row = rows.setdefault(key, _named(blank_row(op["model"]), host))
                row.update(
                    state=op["state"],
                    since=round(age),
                    waits_for=op.get("waits_for", ""),
                    file_size=op.get("file_size", 0),
                    error=op.get("error", ""),
                    code=op.get("code", "") or ("other" if op.get("error") else ""),
                )
                if op["state"] == "loading" and op.get("asked"):
                    # It goes on with the settings it was asked for with.
                    row["reload"] = self._client().loads_again({"name": op["model"]})
                if op.get("asked") and op["asked"] > min(loading):
                    row["waits_for"] = "load"  # Ollama brings in one model at a time
                elif op.get("asked") and (
                    busy := self._in_the_way(op, there, inside, answer.asked)
                ):
                    ours = any(asks(host, name) for name in busy)
                    row["waits_for"] = "reply" if ours else "program"
                if op.get("asked") and self.is_silent():
                    row["waits_for"] = "silent"  # whether it is loading at all nobody can tell
                if op["state"] == "unloading" and inside:
                    # It is all Ollama waits for once it has said yes, another program's too.
                    if self._answering(op["model"]) or now - op.get("agreed", now) > 3:
                        row["waits_for"] = "reply"
        if not available and _is_starting(host):
            off, ollama = False, "starting"
        else:
            ollama = "stopped" if off else "slow" if slow else "running"
        return {
            "available": available,
            "ollama": ollama,
            # Why starting it from here is no way out, while it is off; "" when it may be one.
            "problem": refused or (_cannot_start(host) if off else ""),
            # Apple silicon has one memory for everything, so a "processor share" means nothing.
            "unified": _is_apple_silicon(),
            "total": sum(r["size"] for r in rows.values()),
            "models": list(rows.values()),
        }


def _is_starting(host: str) -> bool:
    from .desktop import ollama_is_starting

    return ollama_is_starting(host)


def _refused(host: str, error: Exception | None) -> str:
    """Why nothing gets through to the Ollama at an https address, "" for any other *error*. It
    was taken for one that hangs, and the app's advice was to quit it and start it again."""
    if not isinstance(error and error.__cause__, SSLError) or host not in str(error):
        return ""
    why = (
        "this computer doesn't trust its certificate. An address with http:// needs none."
        if "certificate" in str(error)
        else "it takes no secure connection. Its address has to start with http://."
    )
    return f"Ollama can't be reached at {host}, because {why}"


def _cannot_start(host: str) -> str:
    from .desktop import _can_start, ollama_is_missing

    if _can_start(host):
        return ""
    if ollama_is_missing(host):
        return "Ollama isn't installed on this computer."
    return _not_running(host)


def _not_running(host: str) -> str:
    from .desktop import _is_a_service, _is_local_host

    if _is_a_service(host):
        return "Ollama isn't running. Start its service with: sudo systemctl start ollama"
    if _is_local_host(host):
        return "Ollama isn't running. Start it, then try again."
    return f"Ollama can't be reached at {host}. Check that it is running there, then try again."


def answers(row: dict) -> bool:
    """Whether the model of *row* can be asked without a load.

    With "Unload right away" it is on its way out as soon as a reply is over, but not before
    everything else that asks it is done. A helper in the background took that for gone, and ended.
    """
    waits = row.get("state") == "unloading" and row.get("waits_for") == "reply"
    return (row.get("state") == "loaded" or waits) and not row.get("reload")


def blank_row(name: str) -> dict:
    """What the page is told about a model, whichever engine runs it."""
    return {
        "name": name,
        "also": [],  # the other names it is installed under: "gemma4" is "gemma4:12b", for one
        "state": "loaded",
        "since": None,  # how many seconds that has been so; None for a model that is simply there
        # What an in-between state is held up by: "reply", the answer being written; "program", one
        # that another program gets; "room", the other engine freeing memory; "engine", the program
        # that runs the model starting; "load", another model being loaded first; or "silent", an
        # Ollama that has stopped answering.
        "waits_for": "",
        "file_size": 0,  # on disk, known while it is loading
        "reload": False,  # loaded with other memory settings than the next message asks for
        "size": 0,
        "vram": 0,
        "cpu_percent": 0,
        "spilled": False,  # a part missed the graphics card for want of room, also on a Mac
        "mixture": False,  # of experts: with a part on the processor it is still quick
        "context": 0,
        "context_asked": 0,  # the longer one from the settings, which had no room
        "expires_in": None,
        "error": "",  # why it couldn't be loaded; on a loaded one, why it couldn't be freed
        "code": "",  # what kind of error, see ERROR_CODES in ollama_client.py
    }


def _named(row: dict, host: str, digest: str = "") -> dict:
    """*row* by a name that is installed: Ollama lists a model by one that can be deleted since."""
    names, key = names_of(host, row["name"], digest), model_key(row["name"])
    row["name"] = next((name for name in names if model_key(name) == key), names[0])
    row["also"] = [name for name in names if name != row["name"]]
    return row


def _loaded_row(m: dict) -> dict:
    size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
    name, details = str(m.get("name") or m.get("model") or ""), m.get("details")
    family = str(details.get("family") or "") if isinstance(details, dict) else ""
    return {
        **blank_row(name),
        "size": size,
        "vram": vram,
        "cpu_percent": round(max(0, size - vram) / size * 100) if size else 0,
        "mixture": hardware.is_mixture(name, family),
        "context": int(m.get("context_length") or 0),
        "expires_in": _expires_in(m.get("expires_at")),
        "reload": bool(m.get("reload")),
    }
