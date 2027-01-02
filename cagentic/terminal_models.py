"""What a terminal does with the two local engines.

The app has rows and buttons for a download. The terminal has one line that it draws over itself,
and Ctrl+C. Everything behind that is the app's own (`model_hub.PullManager` and its twin for
Magnitude, `local_models.Downloads`), with the same checks before it, the same patience with a bad
line, and nothing left behind when it is stopped. The terminal used to put a downloader of its own
together, which lacked each thing the app's had learned since.

The trades made here:

  * **Ctrl+C is what stops things**, and what a stopped download brought in is removed while the
    terminal waits: it says "Nothing was kept" when that is true, not before.
  * **One set for the whole run.** The first question, the setup and the chat all come here, so
    what one of them began the next one knows, and `close` ends all of it.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import requests

from . import (
    hang_up,
    hardware,
    local_models,
    magnitude,
    magnitude_builds,
    magnitude_verdicts,
    model_hub,
    model_memory,
    model_names,
    ollama_support,
    tuning,
    typeahead,
    ui,
)
from .fmt import fmt_bytes
from .ollama_client import OllamaClient, OllamaError, _is_apple_silicon
from .providers import (
    build_client,
    list_all_models,
    ollama_host,
    on_this_computer,
    parse_model,
    sent_to,
)

EMBEDS = "It only makes embeddings, which are for searching, so it can't chat."


def display_name(spec: str, others: Iterable[str] | None = None) -> str:
    """What a model is called here: "Qwen3 0.6B" for `hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.

    With another build of it among *others* it is "Qwen3 0.6B (Q4_K_M)", as in the app. Those are
    the models that were last seen on this computer, unless somebody has a list at hand.
    """
    if others is None:
        others = [m for group in list_all_models({}, cached_only=True).values() for m in group]
    return model_names.title(spec, others)


def name_to_type(spec: str) -> str:
    """What to type for a model: "llama3.2:3b" as it is, and what it is called for the 80 letters of
    a Hugging Face file, which `/model` takes as well."""
    if "/" in spec or local_models.is_big(spec):
        return display_name(spec)
    return spec.removesuffix(":latest")


def size_text(size: float) -> str:
    return fmt_bytes(size) if size else ""


def _key(spec: str) -> str:
    """One key per model, for a spec and for a row of what is in memory."""
    provider, name = parse_model(spec)
    return model_memory.model_key(spec if provider == "magnitude" else name)


def this_computer(cfg: dict) -> tuple[hardware.Hardware, int]:
    """What `hardware.verdict` needs to know: the computer that runs the models, and how many
    tokens of context they are loaded with."""
    from .desktop import _is_local_host

    context = int(tuning.read(cfg, "num_ctx") or hardware.DEFAULT_CONTEXT)
    # With Ollama on another computer, this one's memory says nothing about what fits.
    if not _is_local_host(ollama_host(cfg)):
        return hardware.Hardware(elsewhere=True), context
    return hardware.detect(), context


class _Line:
    """One line that says how something is going, drawn over itself.

    Where nothing can be drawn over (a file, a terminal without motion) there is a line for each
    tenth of the way instead.
    """

    EVERY = 0.1  # seconds between two drawings

    def __init__(self) -> None:
        self._frames = ui._default_frames() if ui.motion_enabled() else ()
        self._drawn = 0
        self._tenth = 0

    def show(self, name: str, text: str, share: float = 0.0) -> None:
        if not self._frames:
            if int(share * 10) > self._tenth:
                self._tenth = int(share * 10)
                ui.meta(f"{name}  {text}")
            return
        frame = self._frames[self._drawn % len(self._frames)]
        self._drawn += 1
        room = ui.width() - ui._vlen(frame) - 4
        # A long name makes way for how far it is, which is what somebody looks for here.
        name = ui.truncate(ui.single_line(name), max(8, room - ui._vlen(text) - 2))
        said = ui.truncate(f"{name}  {ui.single_line(text)}", room)
        ui.sync_write(f"\r\033[2K  {ui.color(frame, ui.DUSK)} {ui.color(said, ui.MUTED)}")

    def clear(self) -> None:
        """Make way for something that is printed."""
        if self._drawn:
            ui.sync_write("\r\033[2K")

    def __enter__(self) -> _Line:
        return self

    def __exit__(self, *_: Any) -> None:
        self.clear()


def _time_left(seconds: int | None) -> str:
    """As the app words it (`mbLeft` in app.js)."""
    if not seconds or seconds < 0:
        return ""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "less than a minute left"
    step = 1 if minutes < 10 else 5 if minutes < 58 else 10
    about = round(minutes / step) * step
    if about < 60:
        return f"about {about} min left"
    return f"about {about // 60} h" + (f" {about % 60} min" if about % 60 else "") + " left"


def _share(row: dict) -> float:
    return min(1.0, row["completed"] / row["total"]) if row["total"] else 0.0


def _why_it_waits(row: dict) -> tuple[str, str]:
    """Why a download waits, as a sentence, and what of that has room in its line: "trying again in
    12s". "" and "" for one that doesn't.

    The line said "waiting for the connection" whatever it was, also with a server that was busy,
    or an Ollama that wasn't running.
    """
    if not row["waiting"]:
        return "", ""
    why, trying, when = row["status"].partition(" Trying again")
    return why, (trying + when).strip(" …").lower() or "waiting"


def progress(row: dict) -> str:
    """ "42% · 2.2 of 5.2 GB · 38 MB/s · about 2 min left", or what is being done instead."""
    done, total = row["completed"], row["total"]
    waits = _why_it_waits(row)[1]
    if not total or done >= total or not (waits or row["status"].startswith("Downloading")):
        return waits or row["status"].rstrip("…")
    whole = fmt_bytes(total)
    so_far = fmt_bytes(done).removesuffix(whole[whole.index(" ") :])
    going = (
        [waits or "waiting for the connection"]
        if waits or row["stalled"]
        else [f"{fmt_bytes(row['rate'])}/s" if row["rate"] else "", _time_left(row["eta"])]
    )
    return " · ".join(filter(None, [f"{int(_share(row) * 100)}%", f"{so_far} of {whole}", *going]))


@contextlib.contextmanager
def busy(label: str) -> Iterator[ui.Spinner]:
    """A spinner beside *label*, which what is typed meanwhile doesn't end up in."""
    with typeahead.unseen(), ui.Spinner(label) as line:
        yield line


def ask(question: str, default: str = "") -> str:
    """Answers can only be given to a question that is there to read: these come after a wait, and
    an Enter from before it said yes to "Delete it?"."""
    typeahead.forget_typed()
    return ui.input_prompt(question, default).strip()


def _yes(question: str, *, enter: bool = False) -> bool:
    """*enter* is what Enter alone means."""
    answer = ask(question, "Y/n" if enter else "y/N").casefold()
    return answer in ("y", "yes") or enter and not answer


# What a load waits for beside the loading, in the app's words (`loadWaits` in app.js).
_WAITS = {
    "load": "waiting for another model to finish loading",
    "reply": "waiting for an answer to finish",
    "program": "waiting for another program's answer to finish",
    "silent": "waiting for Ollama to answer",
}


_SLOW = "Ollama is slow to answer. It may be busy; try again in a minute."


def _on_its_way(spec: str, row: dict) -> str:
    """ "loading Qwen4-35B-A3B into memory (36 GB)", or what that waits for."""
    why = row.get("waits_for")
    size = size_text(row.get("file_size") or 0)
    loading = f"loading {display_name(spec)} into memory" + (f" ({size})" if size else "")
    # Two of them are steps of the loading, so the line goes on naming the model (`loadStep`).
    if why == "engine":
        return f"{loading}, starting {'Magnitude' if local_models.is_big(spec) else 'Ollama'} first"
    return f"{loading}, making room first" if why == "room" else _WAITS.get(str(why), loading)


def _how(row: dict) -> str:
    """How a loaded model is there, as the app's list has it: " (24 GB, partly on the processor)"."""
    share = (50 if row.get("spilled") else 0) if _is_apple_silicon() else row["cpu_percent"]
    slow = "partly on the processor" if 0 < share < 100 else "on the processor" if share else ""
    said = ", ".join(filter(None, [size_text(row["size"]), slow]))
    return f" ({said})" if said else ""


class NoSuchModel(ValueError):
    """Nothing can be downloaded by that name, so something else was meant."""


@dataclass(frozen=True)
class Offer:
    """A model that can be downloaded, under the name the downloader takes."""

    model: str
    size: int = 0
    fit: str = ""  # as `hardware.verdict` has it, "" where nothing is known
    why: str = ""  # the sentence to that
    chosen: str = ""  # why this size, when the name left that open
    cant: str = ""  # why nobody can chat with it
    here: bool = False  # on this computer already, so this only looks for a newer version
    sizes: dict[str, str] = field(default_factory=dict)  # what to fetch for each size, if it asks

    def __str__(self) -> str:
        about = size_text(self.size)
        return display_name(self.model, ()) + (f" ({about})" if about else "")


_ON_THE_HUB = re.compile(r"(?:hf\.co|huggingface\.co)/([^/]+/[^/:]+)(?::(.+))?", re.IGNORECASE)


@contextlib.contextmanager
def _closing_is_ctrl_c() -> Iterator[None]:
    """Closing the terminal window stops what runs here the way Ctrl+C does, tidying up included.

    Only until the chat is open: from then on that is `cli._shutdown`'s.
    """

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    before = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGHUP", "SIGTERM", "SIGBREAK"):
            number = getattr(signal, name, None)
            if number is not None and signal.getsignal(number) is signal.SIG_DFL:
                before[number] = signal.signal(number, stop)
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def _best_of(name: str, sizes: list[str], best: str) -> str:
    """Why *best* is asked about, and what else there is: it said "comes in 8 sizes" and not which."""
    return f"{name} comes as {', '.join(filter(None, sizes))}, and {best} suits this computer best"


def _yes_or_size(offer: Offer, enter: bool) -> bool | str:
    """The answer to "gemma4 comes as 12b, 26b, …, download 26b?", where typing "12b" was a no.
    What to fetch, for another size."""
    said = ask(f"Download {offer}?", f"{'Y/n' if enter else 'y/N'}, or a size").casefold()
    size = next((what for name, what in offer.sizes.items() if name.casefold() == said), "")
    if not size and re.search(r"\d", said):
        ui.warn(f"It doesn't come as {said}.")
    return size or said in ("y", "yes") or enter and not said


ITS_WORD = 20.0  # seconds to wait for Magnitude to say what fits, when it is running


def _tags_of(q: dict) -> set[str]:
    """Everything a file of a repository goes by: Ollama's tag for it, its label, its name."""
    files = [str(file).rpartition("/")[2] for file in q.get("files") or ()]
    names = [q["model"].rpartition(":")[2], q["quant"], q.get("label") or "", *files]
    return {n.casefold() for name in names for n in (name, name.removesuffix(".gguf")) if n}


class Engines:
    """The downloads of this run, for whichever settings it has at the moment."""

    TIDYING = 20.0  # seconds to wait for the files of a stopped download to go
    LOOK_EVERY = 0.2  # seconds between two looks at a load

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.pulls = model_hub.ollama_downloads(self._ollama, ensure_ollama=self._wake_ollama)
        self.big_pulls = local_models.Downloads(closes="its terminal")
        self.errands: set[hang_up.Errand] = set()  # what a helper in the background asks
        self.memory: model_memory.ModelMemory = model_memory.ModelMemory(
            self._ollama,
            make_room=lambda hold, _turn: self._make_room(self.big_memory, hold),
            answering=self._at_work,
            start_ollama=self._wake_ollama,
        )
        self.big_memory: local_models.Memory = local_models.Memory(
            make_room=lambda hold, _turn: self._make_room(self.memory, hold),
            answering=self._at_work,
        )

    def _ollama(self) -> Any:
        return build_client(self.cfg, "ollama")

    def _wake_ollama(self) -> str:
        from .desktop import ollama_state, wake_ollama
        from .model_choice import what_to_do

        client = self._ollama()
        problem = wake_ollama(client)
        return problem and what_to_do(client.host, problem, ollama_state(client) == "stopped")

    def in_memory(self) -> dict[str, str]:
        """What is in memory, or on its way in or out, by the model's key: "loaded", "loading"…

        Waits a second for an engine that is slow to answer, and then goes by its last answer.
        """
        return {_key(n): r["state"] for r in self._rows() for n in (r["name"], *r["also"])}

    def inside(self) -> list[str]:
        """The specs of what is in memory, or on its way in or out."""
        return [row["name"] for row in self._rows() if row["state"] != "error"]

    def _rows(self) -> list[dict]:
        rows = self.memory.rows()
        return rows + (self.big_memory.rows() if magnitude.executable() is not None else [])

    def _make_room(self, other: Any, hold: Callable[[str], bool]) -> None:
        """Before a load by one engine: have the *other* free what it holds, as the app does (see
        `Gateway._make_room`). Each sizes a model against the memory that is free."""
        if magnitude.executable() is None:
            return
        asked: set[str] = set()
        why, end = "", time.monotonic() + model_memory.UNLOAD_GRACE
        while hold(why) and time.monotonic() < end:
            inside = [r["name"] for r in other.rows() if r["state"] != "error"]
            if not inside and not (other is self.big_memory and other.leaving()):
                return
            for name in inside:
                if name not in asked:
                    asked.add(name)
                    other.unload(name)
            why = "room"
            time.sleep(0.1)

    def _memory_of(self, spec: str) -> Any:
        return self.big_memory if local_models.is_big(spec) else self.memory

    def _inside(self, spec: str) -> tuple[dict, bool]:
        """A model's row, {} when it isn't in memory or on its way, and whether its engine tells."""
        if local_models.is_big(spec):
            rows, tells = self.big_memory.rows(), True
        else:
            status = self.memory.status()
            rows, tells = status["models"], status["ollama"] != "slow"
        key = _key(spec)
        return next((r for r in rows if key in map(_key, (r["name"], *r["also"]))), {}), tells

    def _at_work(self, spec: str) -> bool:
        """Whether a helper needs this model, which "Unload right away" would free under it."""
        return _key(spec) in [_key(e.model) for e in list(self.errands) if not e.ended]

    def _end_errands(self, why: str, only: str = "", but: str = "") -> None:
        """Somebody has decided about the memory: see `Gateway._end_errands`."""
        for errand in list(self.errands):
            same = _key(errand.model) == _key(only or but)
            if (not only or same) and not (but and same):
                errand.why = why
                errand.hang_up()

    def is_there(self, spec: str) -> bool:
        """Whether *spec* can be asked without a load, which can push another model out."""
        row, tells = self._inside(spec)
        return not tells or model_memory.answers(row)

    def bring_in(self, spec: str, stopping: Callable[[], bool] = lambda: False) -> float:
        """Have a local model in memory, and say meanwhile what that waits for.

        Answers how many seconds it took; 0 when it was there. Ctrl+C, or a yes from *stopping*,
        ends the load. Raises OllamaError when the model can't be loaded.
        """
        row, tells = self._inside(spec)
        there = row.get("state") == "loaded" and not row["reload"]
        if there or not (row or tells):
            return 0.0  # it is there, or nobody can tell: then the message itself loads it
        memory, name = self._memory_of(spec), parse_model(spec)[1]
        began, loaded = time.monotonic(), False
        memory.load(name)
        try:
            with busy(_on_its_way(spec, {})) as line:
                while not loaded and not stopping():
                    row, tells = self._inside(spec)
                    if row.get("state") == "error":
                        failed = OllamaError(row["error"], retry=False)
                        failed.code = row["code"]
                        raise failed
                    loaded = row.get("state") == "loaded" or tells and not row
                    line.set_label(_on_its_way(spec, row))
                    if not loaded:
                        time.sleep(self.LOOK_EVERY)
        finally:
            if not loaded and row.get("state") != "error":
                with contextlib.suppress(OllamaError):
                    memory.unload(name)  # which hangs up on the load
        return time.monotonic() - began

    def get_ready(self, engine: Any) -> int:
        """For `QueryEngine.get_ready`: a message has its model loaded as a step of its own.

        Asked while it isn't in memory, its engine loads it first and says nothing until that is
        done: "thinking", for the minutes that a large one takes. Answers the milliseconds.
        """
        spec = str(engine.state.active_model_spec or engine.model)
        if parse_model(spec)[0] not in ("ollama", "magnitude") or sent_to(spec):
            return 0
        if isinstance(engine.client, OllamaClient):
            engine.client.expect_pictures(engine.model, engine.has_pictures())
        took = self.bring_in(spec, engine.stopping)
        if isinstance(engine.client, OllamaClient):
            engine.client.use_briefly(engine.model)  # also when it is stopped before the reply
        return int(took * 1000)

    def load(self, spec: str) -> bool:
        """What `/load` does. Answers whether the model is in memory now."""
        name = display_name(spec)
        if sent_to(spec):
            ui.info(f"{name} runs in the cloud, so it takes up no memory here.")
            return False
        self._end_errands("Another model was loaded meanwhile.", but=spec)
        try:
            self.bring_in(spec)
        except KeyboardInterrupt:
            ui.warn(f"Stopped loading {name}.")
            return False
        except OllamaError as exc:
            ui.error(str(exc))
            return False
        row, tells = self._inside(spec)
        if not row:
            gone = f"{name} left memory again. Another program may have needed the room."
            ui.warn(gone if tells else _SLOW)
            return False
        ui.info(f"{name} is in memory{_how(row)}.")
        return True

    def unload(self, spec: str = "") -> None:
        """What `/unload` does: free one model, or without a name all of them."""
        if spec and sent_to(spec):
            ui.info(f"{display_name(spec)} runs in the cloud, so it takes up no memory here.")
            return
        self._end_errands("Its model was unloaded meanwhile.", only=spec)
        rows = [r for r in self._rows() if r["state"] != "error"]
        inside = [r for r in rows if not spec or _key(r["name"]) == _key(spec)]
        for row in inside:
            self._free(row)
        if inside:
            return
        if self.memory.status()["ollama"] == "slow":
            ui.warn(_SLOW)
        elif spec:
            ui.info(f"{display_name(spec)} isn't in memory.")
        else:
            ui.info("There is no model in memory.")

    def _free(self, row: dict) -> None:
        spec, name, size = row["name"], display_name(row["name"]), size_text(row["size"])
        try:
            self._memory_of(spec).unload(spec)
            with busy(f"unloading {name}") as line:
                while (row := self._inside(spec)[0]) and not row["error"]:
                    if row["waits_for"] == "reply":
                        line.set_label(f"unloading {name}: {_WAITS['reply']}")
                    time.sleep(self.LOOK_EVERY)
        except KeyboardInterrupt:
            ui.meta(f"{name} goes as soon as nothing uses it any more")
        except OllamaError as exc:
            ui.error(str(exc))
        else:
            if row:
                ui.warn(f"{name} is still in memory. {row['error']}")
            else:
                ui.info(f"{name} is unloaded" + (f", which frees {size}." if size else "."))

    @contextlib.contextmanager
    def picture_room(
        self, say: Callable[[str], None], stopping: Callable[[], bool]
    ) -> Iterator[None]:
        """The graphics card for as long as a picture is made: see `Gateway._picture_room`. The
        request after it brings the chat's model back."""
        self._end_errands("A picture was being made, which needs the graphics card.")
        asked: set[str] = set()
        end = time.monotonic() + model_memory.UNLOAD_GRACE
        while (names := self.inside()) and not stopping() and time.monotonic() < end:
            say("making room for it")
            for name in names:
                if name not in asked:
                    asked.add(name)
                    with contextlib.suppress(OllamaError):
                        self._memory_of(name).unload(name)
            time.sleep(self.LOOK_EVERY)
        yield

    def reply_over(self) -> None:
        """Call this after every reply: with "Unload right away", now is when that is."""
        self.memory.reply_over()

    def _pulls_of(self, model: str) -> model_hub.PullManager:
        return self.big_pulls if local_models.is_big(model) else self.pulls

    def _row(self, model: str) -> dict | None:
        rows = self._pulls_of(model).list()
        return next((row for row in rows if row["model"] == model), None)

    def fetch(self, typed: str, *, ask: bool = True) -> str:
        """Download what *typed* means, and answer the name it can be used by now, or "".

        *ask* is for a name that may have been a slip: it was given to choose a model, not to
        download one. What costs more than the time is asked in any case. Raises NoSuchModel.
        """
        try:
            with busy("looking it up"):
                offer = self._look_up(typed)
        except NoSuchModel:
            raise
        except ValueError as exc:
            ui.warn(str(exc))
            return ""
        agreed = self._agreed(offer, ask)
        if isinstance(agreed, str):  # another size of it
            return self.fetch(agreed, ask=False)
        ready = agreed and self.download(offer.model)
        return offer.model if ready and not offer.cant else ""

    def _agreed(self, offer: Offer, ask: bool) -> bool | str:
        if offer.here:
            if offer.chosen:
                ui.meta(offer.chosen)  # another one may have been meant
            return True
        if offer.cant:
            ui.warn(f"{display_name(offer.model, ())} can't be used here. {offer.cant}")
            return not ask and _yes("Download it anyway?")
        if local_models.is_big(offer.model) and offer.fit in ("good", "slow"):
            ui.meta(f"It {local_models.fit_words(offer.fit, True)}. {offer.why}.")
        needs = (
            magnitude.needs(local_models.bare(offer.model))
            if local_models.is_big(offer.model)
            else ""
        )
        if needs == "update":
            ui.info(
                "Only a newer Magnitude can open this file. Cagentic updates it first, and the "
                "models you have stay."
            )
            return _yes(f"Update it and download {offer}?")
        if needs and magnitude_builds.is_ours(local_models.hub_parts(offer.model)[0]):
            ui.info(
                "This version is made for Magnitude, a free, open source program from "
                "magnitude.dev. Cagentic installs it once, for your account only."
            )
            return _yes(f"Install it and download {offer}?")
        if needs:
            ui.info(
                "This model is too big to run the usual way, so it needs one more free program: "
                "Magnitude, open source, from magnitude.dev. Cagentic installs it once, for your "
                "account only, then downloads the model."
            )
            return _yes(f"Install it and download {offer}?")
        if offer.fit == "no" and not local_models.is_big(offer.model):
            ui.warn(f"{offer} is too big for this computer. {offer.why}.")
            return _yes("Download it anyway?")
        if offer.chosen:
            ui.meta(offer.chosen)
            return _yes_or_size(offer, enter=not ask)
        return not ask or _yes(f"Download {offer} now?")

    def _look_up(self, typed: str) -> Offer:
        """What *typed* means as a download. ValueError says why it is none."""
        here = on_this_computer(self.cfg)
        have = {str(m["name"]) for m in (*here.ollama, *here.magnitude)}
        offer = self._offer(typed, have)
        keys = {model_memory.model_key(name) for name in have}
        return replace(offer, here=model_memory.model_key(offer.model) in keys)

    def _offer(self, typed: str, have: set[str]) -> Offer:
        if local_models.is_big(typed):
            return Offer(self.big_pulls._name(typed))
        name = self.pulls._name(typed)
        at_hub = _ON_THE_HUB.fullmatch(name)
        if at_hub:
            return self._on_the_hub(name, at_hub[1], at_hub[2] or "", have)
        family, _, size = name.partition(":")
        rows = model_hub.search_library(family, *this_computer(self.cfg))
        row = next((r for r in rows if r["name"] == family.casefold()), None)
        if row is None or size and size not in row["about"]:
            return Offer(name)  # Ollama knows many more
        chosen, sizes = "", {}
        if not size and row["sizes"]:
            fits = row["fits"]
            # The largest that runs well; else one that runs at all; else the smallest there is.
            size = row["best"] or next((s for s in row["sizes"] if fits[s] != "no"), "")
            size = size or min(row["sizes"], key=lambda s: row["about"][s])
            name = f"{family}:{size}"
            if len(row["sizes"]) > 1 and fits[size] != "no":
                chosen = _best_of(family, row["sizes"], size)
                sizes = {each: f"{family}:{each}" for each in row["sizes"]}
        cant = EMBEDS if "embedding" in row["caps"] else ""
        fit, why = row["fits"][size], row["fit_notes"][size]
        return Offer(name, row["about"][size], fit, why, chosen, cant, sizes=sizes)

    def _on_the_hub(self, name: str, repo: str, tag: str, have: set[str]) -> Offer:
        """The file of a repository that *tag* names, or the one that suits this computer best, by
        the engine that runs it best: what the app's Models window offers (`Gateway.hub_files`)."""
        machine, context = this_computer(self.cfg)
        try:
            info = model_hub.repository(repo)
        except model_hub.HubError as exc:
            if isinstance(exc.__cause__, requests.RequestException):
                return Offer(name)  # offline: the download itself says so, and waits for the line
            unknown = isinstance(exc, model_hub.NoSuchRepo)
            raise (NoSuchModel if unknown else ValueError)(str(exc)) from exc
        if info["cannot_chat"]:
            # A maker's own page has no GGUF file. What others made of it is what was meant.
            other = info["cannot_chat"] == model_hub.cannot_chat({}, [])
            raise (NoSuchModel if other else ValueError)(info["cannot_chat"])
        kind = info["architecture"]
        about = {"context": context, "longest": info["context_length"]}
        spare = bool(tuning.read(self.cfg, "pictures_on_demand"))
        info = model_hub.fit_quants(info, machine, spare, architecture=kind, **about)
        tags = [_tags_of(q) for q in info["quants"]]
        refused = self.big_pulls.refused
        told: dict[str, dict] = {}
        routed = local_models.route_quants(info, kind, machine, have, refused, **about)
        if any(local_models.is_big(q["model"]) for q in routed["quants"]):
            with busy("asking Magnitude what fits"):
                told = magnitude_verdicts.asking.now(info["repo"], machine, ITS_WORD)
        info = local_models.route_quants(info, kind, machine, have, refused, told, **about)
        ollama = self._ollama()
        info = model_hub.mark_unreadable(
            info,
            lambda model: (
                "" if local_models.is_big(model) else ollama_support.unreadable(ollama, model)
            ),
        )
        quants, title = info["quants"], display_name(name, ())
        sizes = [q["label"] or q["quant"] for q in quants]
        if tag and tag.casefold() != "latest":
            named = [q for q, known in zip(quants, tags, strict=True) if tag.casefold() in known]
        else:
            tag = ""
            named = [q for q in quants if q["model"] == info["recommended"]]
        if named:
            q, chosen, others = named[0], "", {}
            if not tag and len(quants) > 1:
                chosen = _best_of(title, sizes, q["label"] or q["quant"] or "this one")
                others = {each: f"{name.removesuffix(':latest')}:{each}" for each in sizes if each}
            return Offer(q["model"], q["size"], q["fit"], q["fit_note"], chosen, sizes=others)
        if not quants:
            raise ValueError(f"There is nothing in {title} that can be downloaded and run here.")
        if tag:
            raise ValueError(
                f"{title} doesn't come as {tag}. It comes as: {', '.join(filter(None, sizes))}"
            )
        least = min(quants, key=lambda q: q["size"] or 0)
        if local_models.is_big(least["model"]) and least["fit"] == "slow":
            chosen = f"The smallest of {title}; none of them fits this computer's memory"
            return Offer(least["model"], least["size"], "slow", least["fit_note"], chosen)
        raise ValueError(f"No size of {title} runs on this computer. {least['fit_note']}.")

    def download(self, name: str) -> bool:
        """Fetch a model from Ollama's library or Hugging Face, showing how far it is.

        Ctrl+C stops it, and as in the app nothing half-finished stays on the disk. Answers whether
        the model can be used now, and has said so when it can't.
        """
        try:
            row = self._pulls_of(name).start(name)
        except ValueError as exc:
            ui.warn(str(exc))
            return False
        model = row["model"]
        try:
            with _closing_is_ctrl_c(), typeahead.unseen(), _Line() as line:
                self._watch(model, line)
        except KeyboardInterrupt:
            self._stop(model)
        row = self._row(model) or row
        if row["state"] == "error" and "file does not exist" in row["detail"]:
            raise NoSuchModel(f"There is no {model} to download.")
        self._say_how_it_ended(row)
        if row["state"] == "done" and row["warning"]:
            self._offer_to_delete(row)
        return bool(row["usable"])

    def _watch(self, model: str, line: _Line) -> None:
        told: set[str] = set()
        while (row := self._row(model)) is not None and row["state"] == "running":
            if row["completed"] < row["total"] and "" not in told:
                told.add("")  # not for a look that finds everything here already
                line.clear()
                ui.meta("Ctrl+C stops the download")
            # Why it waits is said above the line, once. After a minute there is more to say: that
            # what has arrived is kept.
            why = _why_it_waits(row)[0]
            if why and why not in told:
                more = next((why.removeprefix(w) for w in told if w and why.startswith(w)), "")
                told.add(why)
                line.clear()
                (ui.meta if more else ui.warn)(more.strip() or why)
            line.show(display_name(model), progress(row), _share(row))
            time.sleep(_Line.EVERY)

    def _stop(self, model: str) -> None:
        pulls = self._pulls_of(model)
        pulls.cancel(model)
        end = time.monotonic() + self.TIDYING
        with contextlib.suppress(KeyboardInterrupt):  # a second one: then it goes on by itself
            with busy("stopping, and removing what had arrived"):
                while not pulls.over(model) and time.monotonic() < end:
                    time.sleep(0.05)

    def _offer_to_delete(self, row: dict) -> None:
        """A model that turned out to be no use takes up its gigabytes all the same."""
        model = row["model"]
        if not _yes("Delete it?", enter=not row["status"].startswith("Already")):
            return
        try:
            with busy("deleting"):
                if local_models.is_big(model):
                    magnitude.engine.delete(local_models.bare(model))
                else:
                    # Windows won't remove a file that a loaded model still has open.
                    self.memory.free(model)
                    self._ollama().delete_model(model)
        except (OllamaError, RuntimeError) as exc:
            ui.error(str(exc))
        else:
            ui.info(f"Deleted {display_name(model)}.")

    def _say_how_it_ended(self, row: dict) -> None:
        name = display_name(row["model"])
        if row["state"] == "cancelled":
            how, _, rest = row["status"].partition(". ")
            ui.warn(f"Stopped downloading {name}. {rest}" if how == "Cancelled" else row["status"])
        elif row["state"] == "error":
            ui.error(row["error"] or f"{name} couldn't be downloaded.")
        elif row["warning"]:
            ui.error(f"{name} is here, but it can't be used. {row['warning']}")
        elif row["status"].startswith("Already"):
            ui.info(f"{name} is already on this computer.")
        else:
            ui.info(f"{name} is ready.")

    def close(self) -> None:
        """This run is over: what is still on its way is stopped, and removed."""
        end = time.monotonic() + 8.0
        for pulls in (self.pulls, self.big_pulls):
            pulls.stop(0)
        for pulls in (self.pulls, self.big_pulls):
            pulls.stop(max(0.0, end - time.monotonic()))


_engines: Engines | None = None


def engines(cfg: dict) -> Engines:
    """The one set of this run. *cfg* are its settings from now on."""
    global _engines
    if _engines is None:
        _engines = Engines(cfg)
    _engines.cfg = cfg
    return _engines


def close() -> None:
    global _engines
    ours, _engines = _engines, None
    if ours is not None:
        ours.close()


def move_ollama(cfg: dict, typed: str) -> str:
    """Look for Ollama at another address from now on. Raises ValueError for what can't be one."""
    from .gateway import ollama_address

    host = cfg["host"] = ollama_address(typed)
    if os.environ.get("OLLAMA_HOST"):
        # Asked before the settings, so the next `/model` went back to the old address.
        os.environ["OLLAMA_HOST"] = host
    return host
