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
import signal
import threading
import time
from collections.abc import Iterable, Iterator
from typing import Any

from . import local_models, magnitude, model_hub, model_memory, ui
from .fmt import fmt_bytes
from .providers import build_client, list_all_models


def display_name(spec: str, others: Iterable[str] | None = None) -> str:
    """What a model is called here: "Qwen3-0.6B" for `hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.

    With another build of it among *others* it is "Qwen3-0.6B (Q4_K_M)", as in the app. Those are
    the models that were last seen on this computer, unless somebody has a list at hand.
    """
    from .gateway import model_display_name

    if others is None:
        others = [m for group in list_all_models({}, cached_only=True).values() for m in group]
    name, owner = model_display_name(spec)
    key = model_memory.model_key(spec)
    twins = [
        other
        for other in others
        if model_display_name(other)[0] == name and model_memory.model_key(other) != key
    ]
    if not twins:
        return name
    build = _build_of(spec)
    apart = [build, owner if any(_build_of(other) == build for other in twins) else ""]
    return f"{name} ({', '.join(filter(None, apart))})" if any(apart) else name


def _build_of(spec: str) -> str:
    """Which build of a model a name means: "Q4_K_M"."""
    if local_models.is_big(spec):
        return model_hub.quant_of(spec.rsplit("/", 1)[-1])
    return spec.rpartition("/")[2].partition(":")[2]


def size_text(size: float) -> str:
    return fmt_bytes(size) if size else ""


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
    if minutes < 60:
        return f"about {minutes} min left"
    tens = round(minutes / 10) * 10
    return f"about {tens // 60} h" + (f" {tens % 60} min" if tens % 60 else "") + " left"


def _share(row: dict) -> float:
    return min(1.0, row["completed"] / row["total"]) if row["total"] else 0.0


def progress(row: dict) -> str:
    """ "42% · 2.2 of 5.2 GB · 38 MB/s · about 2 min left", or what is being done instead."""
    done, total = row["completed"], row["total"]
    on_its_way = row["waiting"] or row["status"].startswith("Downloading")
    if not total or done >= total or not on_its_way:
        return "waiting for the connection" if row["waiting"] else row["status"].rstrip("…")
    whole = fmt_bytes(total)
    so_far = fmt_bytes(done).removesuffix(whole[whole.index(" ") :])
    going = (
        ["waiting for the connection"]
        if row["waiting"] or row["stalled"]
        else [f"{fmt_bytes(row['rate'])}/s" if row["rate"] else "", _time_left(row["eta"])]
    )
    return " · ".join(filter(None, [f"{int(_share(row) * 100)}%", f"{so_far} of {whole}", *going]))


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


class Engines:
    """The downloads of this run, for whichever settings it has at the moment."""

    TIDYING = 20.0  # seconds to wait for the files of a stopped download to go

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.pulls = model_hub.ollama_downloads(self._ollama, ensure_ollama=self._wake_ollama)
        self.big_pulls = local_models.Downloads(closes="its terminal")
        self.memory = model_memory.ModelMemory(self._ollama)
        self.big_memory = local_models.Memory()

    def _ollama(self) -> Any:
        return build_client(self.cfg, "ollama")

    def _wake_ollama(self) -> bool:
        from .desktop import wake_ollama

        return wake_ollama(self._ollama()) == ""

    def in_memory(self) -> dict[str, str]:
        """What is in memory, or on its way in or out, by the model's key: "loaded", "loading"…

        Waits a second for an engine that is slow to answer, and then goes by its last answer.
        """
        rows = self.memory.rows()
        if magnitude.executable() is not None:
            rows += self.big_memory.rows()
        return {model_memory.model_key(row["name"]): row["state"] for row in rows}

    def _pulls_of(self, model: str) -> model_hub.PullManager:
        return self.big_pulls if local_models.is_big(model) else self.pulls

    def _row(self, model: str) -> dict | None:
        rows = self._pulls_of(model).list()
        return next((row for row in rows if row["model"] == model), None)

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
        ui.meta("Ctrl+C stops the download")
        try:
            with _closing_is_ctrl_c(), _Line() as line:
                self._watch(model, line)
        except KeyboardInterrupt:
            self._stop(model)
        return self._say_how_it_ended(self._row(model) or row)

    def _watch(self, model: str, line: _Line) -> None:
        told: set[str] = set()
        while (row := self._row(model)) is not None and row["state"] == "running":
            # The line only has room for "waiting". Why, and that it goes on by itself, is said
            # once above it, when it isn't over in a moment.
            why = row["status"] if row["waiting"] and "Trying again" not in row["status"] else ""
            if why and why not in told:
                told.add(why)
                line.clear()
                ui.warn(why)
            line.show(display_name(model), progress(row), _share(row))
            time.sleep(_Line.EVERY)

    def _stop(self, model: str) -> None:
        pulls = self._pulls_of(model)
        pulls.cancel(model)
        end = time.monotonic() + self.TIDYING
        with contextlib.suppress(KeyboardInterrupt):  # a second one: then it goes on by itself
            with ui.Spinner("stopping, and removing what had arrived"):
                while not pulls.over(model) and time.monotonic() < end:
                    time.sleep(0.05)

    def _say_how_it_ended(self, row: dict) -> bool:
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
        return bool(row["usable"])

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


def offer_download(name: str, cfg: dict) -> bool:
    """Ask whether to fetch *name*, and do. Answers whether it can be used now."""
    answer = ui.input_prompt(f"Download {name} now?", "y/N").strip().casefold()
    return answer in ("y", "yes") and engines(cfg).download(name)
