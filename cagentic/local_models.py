"""One set of models on this computer, whichever engine runs each of them.

Cagentic has two local engines: Ollama, and Magnitude for models bigger than the graphics card.
At first that was two of everything on the page: a tab, a list, a download bar, a set of buttons
and a group in the model menu. Mete (Dec 2026) wanted it to be one thing, and which program does
the arithmetic isn't something a person picking a model should have to know.

So this file gives Magnitude the surface Ollama's side already has, and the gateway puts the two
together behind one set of routes:

  * `Downloads` looks like `model_hub.PullManager`: the same rows, states and retries.
  * `Memory` looks like `model_memory.ModelMemory`.
  * `engine_for` and `big_picks` decide which model goes where.

A model is told apart by its spec alone: `magnitude:<id>` is Magnitude's, anything else Ollama's.

The trades made here:

  * **Ollama is the default and Magnitude the exception.** It gets a model only when the model is a
    mixture of experts that doesn't fit the graphics card. While Magnitude isn't installed it gets
    only those Ollama can't run at all, so nobody is asked to install a second program for
    something that already worked.
  * **Installing it is part of the first download that needs it**, after a yes on the page
    (`Gateway.start_pull`), rather than a screen of its own.
  * **Its refusal isn't the end.** Whether a model fits is Magnitude's call and it only makes it
    when asked to download. If it says no and Ollama could run the model slowly, Ollama gets it.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from . import hardware, magnitude, model_hub, ollama_support
from .magnitude_client import PREFIX, MagnitudeClient
from .model_memory import seconds_left
from .ollama_client import OllamaClient, model_key

_log = logging.getLogger(__name__)

_GB = hardware.GB
KEEP_FINISHED = 300.0  # as long as a finished Ollama download stays listed
ERROR_TTL = 60.0


def is_big(spec: str) -> bool:
    """Whether *spec* is one of Magnitude's models."""
    return (spec or "").strip().startswith(PREFIX)


def bare(spec: str) -> str:
    return (spec or "").strip().removeprefix(PREFIX)


def hub_parts(model: str) -> tuple[str, str]:
    """`(owner/repo, path of the file)` of Magnitude's id for a Hugging Face model."""
    match = re.fullmatch(r"hf:([^/]+/[^/]+)/(.+)", bare(model))
    return (match[1], match[2]) if match else ("", "")


# ------------------------------------------------------------- which engine ----


def engine_for(
    architecture: str, name: str, size: int, hw: hardware.Hardware, *, installed: bool, **about: Any
) -> str:
    """ "magnitude" or "ollama" for one Hugging Face file; *about* is for `hardware.verdict`."""
    model = {"name": name, "architecture": architecture, **about}
    if not magnitude.suits(architecture, name) or hardware.in_graphics_memory(hw, size, **model):
        return "ollama"
    fit = hardware.fit(hw, size, **model)
    return "magnitude" if fit == "no" or installed and fit != "unknown" else "ollama"


# Of the formats that some version of Ollama can't open, those that Magnitude can (0.3.51 names
# them). The usual ones, which every engine reads, are "".
_READS = frozenset({"", "TQ1_0", "TQ2_0", "NVFP4", "FP8"})


def route_quants(
    info: dict,
    architecture: str,
    hw: hardware.Hardware,
    have: set[str],
    refused: set[str],
    **about: Any,
) -> dict:
    """`model_hub.hf_files` output where the files Magnitude should run carry its spec.

    A file that is already here keeps the engine it is in (*have* holds the installed specs), and
    one Magnitude has *refused* goes back to Ollama. Returns a copy, as the listing is cached.
    """
    installed = magnitude.executable() is not None
    known = {name.lower() for name in have}
    quants, swapped = [], {}
    for q in info["quants"]:
        spec = f"{PREFIX}hf:{info['repo']}/{sorted(q['files'])[0]}" if q.get("files") else ""
        mine = q["model"].lower() in known
        if spec and (
            spec.lower() in known
            or not mine
            and spec not in refused
            and q.get("downloadable", True)
            # Magnitude looks for the other parts by the first one's name.
            and not q.get("shared")
            and ollama_support.format_of(q["model"]) in _READS
            and engine_for(architecture, info["repo"], q["size"], hw, installed=installed, **about)
            == "magnitude"
        ):
            swapped[q["model"]] = spec
            q = {**q, "model": spec}
        quants.append(q)
    recommended = info.get("recommended") or ""
    return {**info, "quants": quants, "recommended": swapped.get(recommended, recommended)}


# Shown until Magnitude has measured this computer and has something of its own to suggest. Its own
# catalog names all of them, and the sizes are Hugging Face's (Dec 2026). The most capable first.
_BIG: tuple[dict[str, Any], ...] = (
    {
        "id": "hf:unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/"
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        "name": "Mistral 5 Nano 95B",
        "size": 53_382_844_864,
        "desc": "Mistral's 95B model. Only 7B of it works at a time.",
    },
    {
        "id": "hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/"
        "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf",
        "name": "Nemotron 3.5 Bolt 74B",
        "size": 22_018_326_528,
        "desc": "NVIDIA's 74B model, trained to be packed this small. Only 9B of it works at a time.",
    },
    {
        "id": "hf:unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "name": "Qwen4 35B A3B",
        "size": 35_184_587_040,
        "desc": "Quick for its size, because only 3B of it works at a time.",
    },
)


def big_picks(
    hw: hardware.Hardware,
    limit: int = 2,
    context: int = hardware.DEFAULT_CONTEXT,
    known: Iterable[str] = (),
) -> list[dict]:
    """Models larger than the graphics card that run well here all the same, beside Ollama's picks.

    *known* are names of models that are here or suggested already.
    """
    seen = {model_hub.identity(name) for name in known}
    picks: list[dict] = []
    for rows in (magnitude.engine.picks(), _BIG):
        for m in rows:
            # Magnitude suggests nothing but mixtures of experts, whatever they are called.
            model: dict[str, Any] = {"name": m["name"], "architecture": "moe", "context": context}
            verdict = hardware.verdict(hw, m["size"], **model)
            # What fits the card is left out, as Ollama's own picks cover that, and so is what only
            # runs off the SSD: Magnitude's one idea for a 64 GB computer was a 240 GB download.
            if verdict["fit"] != "good" or hardware.in_graphics_memory(hw, m["size"], **model):
                continue
            names = {model_hub.identity(m["name"]), model_hub.identity(PREFIX + m["id"])}
            if names & seen:
                continue
            seen |= names
            picks.append(
                {
                    "model": PREFIX + m["id"],
                    "title": m["name"],
                    "family": "",
                    "role": "big",
                    "why": hardware.patience(hw),
                    "desc": m["desc"],
                    "caps": ["tools"] if m.get("tools", True) else [],
                    "size": m["size"],
                    "speed": m.get("speed"),
                    **verdict,
                }
            )
        if picks:
            break
    return picks[:limit]


# --------------------------------------------------------------- the list ----


def _params(row: dict, repo: str) -> str:
    if row["params"]:
        return f"{row['params'] / 1e9:.3g}B"
    # Magnitude only counts for the models in its own catalog. The rest say it in their name.
    named = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?B)(?=[-_]|$)", repo.rpartition("/")[2], re.I)
    return named[1].upper() if named else ""


def facts(row: dict) -> dict:
    """What a list shows about one of Magnitude's models, in the shape of Ollama's rows."""
    repo, path = hub_parts(row["id"])
    quant = (model_hub.quant_of(path) if path else "") or row["quant"]
    return {
        "name": PREFIX + row["id"],
        "title": f"{repo}:{quant}" if repo and quant else repo or row["name"],
        "size": row["size"],
        "params": _params(row, repo),
        "quant": quant,
        "remote": False,
        "source": "huggingface" if repo else "found",
        "found_in": row.get("found_in") or "",
        "external": bool(row.get("external")),
    }


def installed(ollama_names: set[str]) -> list[dict]:
    """Magnitude's models. Never starts it: what it had when it last ran stands in.

    Magnitude also lists the models in Ollama's folder, which it can run in place. Those are
    left out while Ollama lists them itself, or each would be there twice.
    """
    try:
        rows = magnitude.engine.rows()
    except magnitude.MagnitudeError:
        rows = []
    rows = [m for m in rows if m["state"] in magnitude.HAVE] or magnitude.engine.known_models()
    out = []
    for m in rows:
        if m.get("found_in") == "Ollama" and m["name"] in ollama_names:
            continue
        fit = m.get("fit")
        out.append(
            {
                **facts(m),
                "modified": "",
                "family": "",
                "format": "gguf",
                "unsupported": "It needs more memory than this computer has."
                if fit == "no"
                else "Magnitude can't run this kind of model yet."
                if fit == "unsupported"
                else "",
            }
        )
    return out


# --------------------------------------------------------------- downloads ----


class Downloads:
    """Magnitude's downloads as `model_hub.PullManager` shows Ollama's.

    One thread per download asks Magnitude how far it is. *fallback* gets `(model, label)` when
    Magnitude won't take a model, and answers whether Ollama took it instead.
    """

    RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0)
    LOOK_EVERY = 1.5

    def __init__(
        self,
        on_change: Callable[[], None] | None = None,
        fallback: Callable[[str, str], bool] | None = None,
    ) -> None:
        self._on_change = on_change
        self._fallback = fallback
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}
        self.refused: set[str] = set()

    def start(self, spec: str, label: str = "") -> dict:
        model = bare(spec)
        if not magnitude.valid_model(model):
            raise ValueError("That isn't a model name.")
        spec = PREFIX + model
        with self._lock:
            current = self._rows.get(spec)
            if current and current["state"] == "running":
                return dict(current)
            row = {
                "model": spec,
                "label": (label or facts(_blank(model))["title"])[:200],
                "state": "running",
                "status": "Starting download…",
                "completed": 0,
                "total": 0,
                "error": "",
                "detail": "",
                "warning": "",
                "blocked": False,
                "attempt": 1,
                "started": time.time(),
                "finished": 0.0,
            }
            cancel = threading.Event()
            self._rows[spec], self._cancels[spec] = row, cancel
        threading.Thread(
            target=self._run, args=(spec, cancel), name="cagentic-pull", daemon=True
        ).start()
        return dict(row)

    def cancel(self, spec: str) -> bool:
        with self._lock:
            row = self._rows.get(spec)
            if not row or row["state"] != "running":
                return False
            self._cancels[spec].set()
            row.update(state="cancelled", status="Cancelled", finished=time.time())
        return True

    def dismiss(self, spec: str) -> None:
        with self._lock:
            if spec in self._rows and self._rows[spec]["state"] != "running":
                del self._rows[spec], self._cancels[spec]

    def list(self) -> list[dict]:
        now = time.time()
        with self._lock:
            for spec, row in list(self._rows.items()):
                if row["state"] in ("done", "cancelled") and now - row["finished"] > KEEP_FINISHED:
                    del self._rows[spec], self._cancels[spec]
            return [dict(row) for row in self._rows.values()]

    def active(self) -> bool:
        with self._lock:
            return any(row["state"] == "running" for row in self._rows.values())

    def _owns(self, spec: str, cancel: threading.Event) -> bool:
        with self._lock:
            return self._cancels.get(spec, cancel) is cancel

    def _set(self, spec: str, cancel: threading.Event, **changes) -> None:
        with self._lock:
            # A cancelled row is final, and after a new start this one belongs to another thread.
            if self._cancels.get(spec) is cancel and self._rows[spec]["state"] == "running":
                self._rows[spec].update(changes)

    def _run(self, spec: str, cancel: threading.Event) -> None:
        try:
            error = self._download(spec, cancel)
        except magnitude.MagnitudeError as exc:
            error = str(exc)
        except Exception:
            _log.exception("the download of %s failed", spec)
            error = "Something went wrong. Try again."
        if cancel.is_set():
            return
        self._set(
            spec,
            cancel,
            state="error" if error else "done",
            status="Download failed" if error else "Ready to use",
            error=error,
            finished=time.time(),
        )
        if not error and self._on_change is not None:
            self._on_change()

    def _download(self, spec: str, cancel: threading.Event) -> str:
        """Follow one download to its end. Answers why it failed, or ""."""
        engine, model = magnitude.engine, bare(spec)
        if magnitude.executable() is None:
            self._set(spec, cancel, status="Setting up Magnitude, once. This takes a few minutes…")
            engine.install()
        else:
            self._set(spec, cancel, status="Starting…")
            if not engine.ensure():
                return "Magnitude, which runs this model, didn't start. Try again in a minute."
        failures = best = asked = 0
        while not cancel.is_set():
            self._set(spec, cancel, status="Checking that it runs here…")
            try:
                engine.act("pull", model)
            except magnitude.MagnitudeRefused:
                self.refused.add(spec)
                if not cancel.is_set() and self._hand_to_ollama(spec, cancel):
                    cancel.set()
                    return ""
                raise
            asked = 1
            row = self._follow(spec, cancel)
            if cancel.is_set():
                # Unless it was started again meanwhile: then it is the same download.
                if self._owns(spec, cancel):
                    engine.act("cancel", model)
                return ""
            if row is None:
                return "The download stopped. Try again."
            if row["state"] != "failed":
                return ""
            if row["completed"] > best:
                failures, best = 0, row["completed"]  # it was getting somewhere
            if not row["passing"] or failures >= len(self.RETRY_DELAYS):
                engine.give_up(model)
                return f"{row['error']} What had arrived was removed."
            delay = self.RETRY_DELAYS[failures]
            failures += 1
            self._set(
                spec,
                cancel,
                attempt=failures + 1,
                status=f"The connection dropped. Trying again in {delay:g}s…",
            )
            cancel.wait(delay)
        if asked and self._owns(spec, cancel):
            engine.give_up(model)
        return ""

    def _follow(self, spec: str, cancel: threading.Event) -> dict | None:
        """The row it ended with, or None if it went away."""
        missing = 0
        while not cancel.wait(self.LOOK_EVERY):
            try:
                row = magnitude.engine.follow(bare(spec))
            except magnitude.MagnitudeError:
                row = None  # one slow answer isn't the end of a download
            if row is None or row["state"] == "available":
                missing += 1
                if missing >= 4:
                    return None
                continue
            missing = 0
            if row["state"] != "downloading":
                return row
            self._set(
                spec,
                cancel,
                status="Downloading",
                completed=row["completed"],
                total=row["total"],
            )
        return None

    def _hand_to_ollama(self, spec: str, cancel: threading.Event) -> bool:
        with self._lock:
            label = self._rows[spec]["label"] if self._cancels.get(spec) is cancel else ""
        try:
            if not label or self._fallback is None or not self._fallback(spec, label):
                return False
        except Exception:
            _log.warning("handing %s to Ollama failed", spec, exc_info=True)
            return False
        with self._lock:
            if self._cancels.get(spec) is cancel:
                del self._rows[spec], self._cancels[spec]
        return True


def _blank(model: str) -> dict:
    return {"id": model, "name": model, "quant": "", "size": 0, "params": 0}


# ------------------------------------------------------------------ memory ----


class Memory:
    """Loading and freeing Magnitude's models, as `model_memory.ModelMemory` does Ollama's.

    *make_room* runs before a load: each engine sizes a model against the memory that is free,
    and neither can ask the other to move over.
    """

    # A list asked for just before the load began still says "installed", or why the last one failed.
    SETTLE = 3.0

    def __init__(self, make_room: Callable[[], None] | None = None) -> None:
        self._make_room = make_room
        self._lock = threading.Lock()
        self._ops: dict[str, dict] = {}

    def load(self, spec: str) -> None:
        model = bare(spec)
        with self._lock:
            op = self._ops.get(model)
            if op and op["state"] == "loading":
                return
            op = {"state": "loading", "error": "", "since": time.monotonic()}
            self._ops[model] = op
        threading.Thread(
            target=self._load, args=(model, op), name="cagentic-model-load", daemon=True
        ).start()

    def _load(self, model: str, op: dict) -> None:
        error = ""
        try:
            if self._make_room is not None:
                self._make_room()
            if not magnitude.engine.ensure():
                error = "Magnitude, which runs this model, didn't start. Try again in a minute."
            elif op["state"] == "loading":
                magnitude.engine.act("load", model)
        except magnitude.MagnitudeError as exc:
            error = str(exc)
        except Exception:
            _log.exception("loading a model failed")
            error = "The model could not be loaded."
        with self._lock:
            if self._ops.get(model) is not op:
                return
            if error:
                op.update(state="error", error=error, since=time.monotonic())
            else:
                # From here Magnitude's own list says how far it is, and why if it fails.
                op.update(state="watched", since=time.monotonic())

    def unload(self, spec: str) -> None:
        model = bare(spec)
        with self._lock:
            op = self._ops.pop(model, None)
            if op:
                op["state"] = "cancelled"  # seen by a load that is still starting the engine
        if magnitude.alive(magnitude.base_url()):
            magnitude.engine.act("stop", model)

    def unload_all(self) -> None:
        for row in self.rows():
            if row["state"] in ("loaded", "loading"):
                self.unload(row["name"])

    def rows(self) -> list[dict]:
        """Every model in memory or on its way in or out. Never raises."""
        try:
            listed = magnitude.engine.rows()
        except magnitude.MagnitudeError:
            listed = []
        rows: dict[str, dict] = {}
        now = time.monotonic()
        with self._lock:
            for m in listed:
                op = self._ops.get(m["id"])
                if m["state"] in ("loading", "loaded", "unloading"):
                    held = m["gpu"] + m["ram"]
                    size = (m["memory"] or held) if m["state"] == "loaded" else 0
                    share = m["ram"] / held if held else 0
                    rows[m["id"]] = {
                        **_row(m["id"], m["state"], ""),
                        "size": size,
                        "vram": round(size * (1 - share)),
                        "cpu_percent": round(share * 100),
                        "context": m["context"],
                    }
                    if m["state"] == "loaded" and op and op["state"] == "watched":
                        del self._ops[m["id"]]
                elif op and op["state"] == "watched" and now - op["since"] > self.SETTLE:
                    if m["error"]:
                        op.update(state="error", error=m["error"], since=now)
                    else:
                        del self._ops[m["id"]]
            for model, op in list(self._ops.items()):
                if op["state"] == "error" and now - op["since"] > ERROR_TTL:
                    del self._ops[model]
                elif model not in rows:
                    state = "error" if op["state"] == "error" else "loading"
                    rows[model] = _row(model, state, op["error"])
        return list(rows.values())


def in_memory(client: Any, model: str) -> bool:
    """Can *model* answer now, without being loaded first? A cloud model always can."""
    if isinstance(client, MagnitudeClient):
        try:
            rows = magnitude.engine.rows()
        except magnitude.MagnitudeError:
            return False
        return any(m["id"] == model and m["state"] == "loaded" for m in rows)
    if not isinstance(client, OllamaClient) or re.search(r"[:-]cloud$", model):
        return True
    for m in client.loaded_models():
        if model_key(str(m.get("name") or "")) == model_key(model):
            # One that is overdue is being freed; one with other options would load again.
            staying = (seconds_left(m.get("expires_at")) or 0) > 1
            return staying and not client.loads_again(m)
    return False


def _row(model: str, state: str, error: str) -> dict:
    return {
        "name": PREFIX + model,
        "state": state,
        "size": 0,
        "vram": 0,
        "cpu_percent": 0,
        "context": 0,
        "expires_in": None,
        "error": error,
    }
