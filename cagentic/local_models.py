"""One set of models on this computer, whichever engine runs each of them.

Cagentic has two local engines: Ollama, and Magnitude for models bigger than the graphics card.
At first that was two of everything on the page: a tab, a list, a download bar, a set of buttons
and a group in the model menu. Mete (Dec 2026) wanted it to be one thing, and which program does
the arithmetic isn't something a person picking a model should have to know.

So this file gives Magnitude the surface Ollama's side already has, and the gateway puts the two
together behind one set of routes:

  * `Downloads` is a `model_hub.PullManager`: one downloader, asking the other engine.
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
  * **Magnitude's own builds are its own.** What its makers put out (`magnitude_builds`) goes to it
    whatever kind of model it is: Ollama can't open half of them, and leaves out the helper that
    makes the others quick.
  * **Its refusal isn't the end.** Whether a model fits is Magnitude's call. It says so when the
    model's page is open (`magnitude_verdicts`), or else when asked to download. If that is a no and
    Ollama could run the model slowly, Ollama gets it.
  * **One file, either engine.** Magnitude opens the files in Ollama's folder where they are, the
    part for pictures too. A model moves to it without a download, when somebody says so
    (`take_over`), and stays one row in every list. The files remain Ollama's, to delete as well.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from . import (
    hardware,
    magnitude,
    magnitude_builds,
    magnitude_verdicts,
    model_hub,
    ollama_support,
    picture_part,
    pull_progress,
    pull_records,
    storage,
)
from .fmt import fmt_bytes
from .magnitude_client import PREFIX, MagnitudeClient, explain
from .model_memory import ERROR_TTL, blank_row, seconds_left, turns
from .ollama_client import OllamaClient, OllamaError, OllamaUnreachableError, model_key

_log = logging.getLogger(__name__)

_GB = hardware.GB


def is_big(spec: str) -> bool:
    """Whether *spec* is one of Magnitude's models."""
    return (spec or "").strip().startswith(PREFIX)


def whereabouts(models: Iterable[str], ollama_host: str) -> str:
    """The heading over models that aren't in the cloud. Ollama's can be on another computer,
    Magnitude's are always on this one."""
    from .desktop import _is_local_host

    big = {is_big(name) for name in models}
    if big == {True} or _is_local_host(ollama_host):
        return "On this computer"
    return "On your computers" if True in big else "On another computer"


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


# How large a file Magnitude takes on. It keeps the experts that are at work on the graphics card,
# the next ones in memory, and reads the rest from the SSD. Its makers publish DeepSeek V4.1 Flash,
# 258 GB, on a card of 32 GB with 64 GB of memory; with a card of 16 GB it suggested one of 240 GB
# (Dec 2026). So: three times all the memory, of which a sixteenth has to fit the card.
_FROM_DISK = 3
_ON_THE_CARD = 16


def with_magnitude(judged: dict[str, str], size: int, hw: hardware.Hardware) -> dict[str, str]:
    """`hardware.verdict` of a mixture of experts that Magnitude would run: what has no room in
    memory is slow with it, where every list said "Too big" (Mete, Jan 2027).

    Without a graphics card it stays too big: there Magnitude 0.3.60 says "DoesNotFit" of whatever
    the memory can't hold. This is an estimate. It decides itself before it downloads anything.
    """
    most = min(_FROM_DISK * (hw.ram + hw.vram), _ON_THE_CARD * hardware._rooms(hw)[0])
    if judged["fit"] != "no" or size > most:
        return judged
    note = "Larger than this computer's memory. Magnitude reads what doesn't fit from the disk"
    return {"fit": "slow", "fit_note": f"{note}, so replies are slow"}


def as_told(told: dict, judged: dict[str, str], size: int, hw: hardware.Hardware) -> dict[str, str]:
    """`fit` and `fit_note` of a file by what Magnitude says of it (`magnitude.judgement`).

    It knows whether the file fits and what has to stay on the disk. How quick that is it doesn't
    say (its estimates run high), so there *judged*, which is `hardware.verdict`, still counts.
    """
    if told["fit"] == "no":
        short = f", {fmt_bytes(told['short_by'])} more than it can have" if told["short_by"] else ""
        return {"fit": "no", "fit_note": f"It needs more memory than this computer has{short}"}
    if told["fit"] != "yes":
        return judged
    if told["streamed"] and (judged["fit"] != "good" or told["disk"] > size * _A_BIT):
        note = "Too large for this computer's memory, so part of it stays on the disk"
        return {"fit": "slow", "fit_note": f"{note} and replies are slow"}
    if hw.vram and told["gpu"] and not told["ram"] and not told["disk"]:
        cards = f"graphics card{'s' if hw.cards > 1 else ''}"
        return {"fit": "good", "fit_note": f"Fits your {cards}"}
    if judged["fit"] == "no":
        note = "Takes nearly all of this computer's memory, so replies are slow"
        return {"fit": "slow", "fit_note": note}
    return judged


_A_BIT = 0.1  # of a file: read from the disk now and then, that isn't felt


def fit_words(fit: str, big: bool) -> str:
    """How a model does here, for the terminal; *big* is for one that Magnitude runs. The page has
    the same words in `fitName`."""
    words = {"good": "runs well", "slow": "runs slowly"}.get(fit, "")
    if fit == "no":
        return "too big for this computer"
    if big:
        return f"{words} with Magnitude" if words else "uses Magnitude"
    return words if fit == "slow" else ""  # there, what runs well goes without saying


def name_engine(rows: Iterable[dict], hw: hardware.Hardware, context: int) -> None:
    """Mark the search results (`model_hub.find`) that Magnitude would run with `big`, and say how
    they do with it. Ollama runs the others."""
    installed = magnitude.executable() is not None
    for row in rows:
        size, kind = int(row.get("fit_size") or 0), str(row.get("architecture") or "")
        own = magnitude_builds.is_ours(row["id"])
        row["big"] = False
        told = magnitude_verdicts.known(row["id"], hw) if magnitude.suits(kind, row["id"]) else {}
        if hw.elsewhere or row.get("fit") not in ("good", "slow", "no"):
            continue
        about = {"longest": int(row.get("context_length") or 0)}
        if own:
            row["big"] = True
        else:
            engine = engine_for(
                kind, row["id"], size, hw, installed=installed, context=context, **about
            )
            row["big"] = engine == "magnitude"
            if row["big"] and told and all(t["fit"] != "yes" for t in told.values()):
                row["big"] = False  # it has been asked, and takes none of the files
                continue
        if row["big"] and row["fit"] == "no" and magnitude.suits(kind, row["id"]):
            room = its_context(context)
            model = {"name": row["id"], "architecture": kind, "context": room, **about}
            judged = with_magnitude(hardware.verdict(hw, size, **model), size, hw)
            if judged["fit"] in ("slow", "no"):
                row |= judged
            else:  # only the smallest file is known, and the others may not do as well
                row |= {"fit": "unknown", "fit_note": ""}


def its_context(context: int, own: int = 0) -> int:
    """How many tokens Magnitude loads a model with: *own* is what it says itself, if it has.

    The context length in Settings (*context*) is Ollama's. Set to 1024K it made every one of
    Magnitude's models "Too big for this computer", also those that had been answering (Dec 2026).
    """
    return own or min(context, magnitude.MAX_CONTEXT)


# Of the formats that some version of Ollama can't open, those that Magnitude can (0.3.51 names
# them, and 0.3.60 its own). The usual ones, which every engine reads, are "".
_ELASTIC = frozenset(f"EQ{bits}" for bits in range(1, 9))
_READS = frozenset({"", "TQ1_0", "TQ2_0", "NVFP4", "FP8"}) | _ELASTIC


def route_quants(
    info: dict,
    architecture: str,
    hw: hardware.Hardware,
    have: set[str],
    refused: set[str],
    told: dict[str, dict] | None = None,
    **about: Any,
) -> dict:
    """`model_hub.hf_files` output where the files Magnitude should run carry its spec.

    A file that is already here keeps the engine it is in (*have* holds the installed specs), and
    one Magnitude has *refused* goes back to Ollama, as does one it says no to in *told*
    (`magnitude_verdicts.known`). Returns a copy, as the listing is cached.
    """
    told = told or {}
    installed = magnitude.executable() is not None
    known = {name.lower() for name in have}
    own = magnitude_builds.is_ours(info["repo"])
    quants, swapped = [], {}
    for q in info["quants"]:
        packed = ollama_support.format_of(q["model"])
        # Its own runs with it, whatever kind of model it is. Nothing else opens an "EQ3".
        its = packed in _ELASTIC or own and not hw.elsewhere
        if its and q.get("downloadable", True):
            model = {"name": info["repo"], "architecture": architecture, **about}
            hint = magnitude_builds.hint(str(q.get("label") or ""))
            q = {**q, **magnitude_builds.judged(hw, int(q["size"] or 0), **model), "hint": hint}
        spec = f"{PREFIX}hf:{info['repo']}/{sorted(q['files'])[0]}" if q.get("files") else ""
        mine = q["model"].lower() in known
        said = told.get(bare(spec)) or {}
        no = said.get("fit") in ("no", "unsupported")
        if spec and (
            spec.lower() in known
            or not mine
            and (its or not no)
            and (spec not in refused or packed in _ELASTIC)
            and q.get("downloadable", True)
            # Magnitude looks for the other parts by the first one's name, except for its own.
            and (its or not q.get("shared"))
            and packed in _READS
            and (
                its
                or engine_for(
                    architecture, info["repo"], q["size"], hw, installed=installed, **about
                )
                == "magnitude"
            )
        ):
            swapped[q["model"]] = spec
            q = {**q, "model": spec}
            if not its and not q.get("unsupported"):  # its own were judged above
                model = {"name": info["repo"], "architecture": architecture, **about}
                model["context"] = its_context(model.get("context", hardware.DEFAULT_CONTEXT))
                q |= hardware.verdict(hw, q["size"], **model)
            if said and not q.get("unsupported"):
                size = int(q["size"] or 0)
                q |= {**as_told(said, q, size, hw), "said": said["fit"]}
                if said["fit"] == "unsupported":
                    q["unsupported"] = _cannot_run(said)
        quants.append(q)
    if own or told:  # the fit of its files has just changed, and with it which one suits
        recommended = model_hub.recommended(
            [q for q in quants if not (told.get(bare(q["model"])) or {}).get("streamed")]
        )
    else:
        recommended = info.get("recommended") or ""
        recommended = swapped.get(recommended, recommended)
    # After the choice: what has to come off the disk can be had, and is nothing to recommend.
    if magnitude.suits(architecture, info["repo"]):
        quants = [
            {**q, **with_magnitude(q, int(q["size"] or 0), hw)}
            if is_big(q["model"]) and not q.get("said")
            else q
            for q in quants
        ]
    return {**info, "quants": quants, "recommended": recommended}


def why_magnitude(info: dict, architecture: str, hw: hardware.Hardware, **about: Any) -> list[dict]:
    """What is better about one of Magnitude's own builds here (`magnitude_builds.reasons`), for
    `route_quants` output; empty for everybody else's, and when none of its files suits."""
    if not magnitude_builds.is_ours(info["repo"]):
        return []
    file = next((q for q in info["quants"] if q["model"] == info["recommended"]), None)
    if file is None or not is_big(file["model"]):
        return []
    model = {"name": info["repo"], "architecture": architecture, **about}
    return magnitude_builds.reasons(info["repo"], file, hw, bool(info.get("helper")), **model)


# Shown until Magnitude has measured this computer and has something of its own to suggest. Its own
# catalog names all of them, and the sizes are Hugging Face's (Dec 2026). The most capable first.
_BIG: tuple[dict[str, Any], ...] = (
    {
        "id": "hf:unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/"
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        "name": "Mistral 5 Nano 95B",
        "size": 53_382_844_864,
        # Its heading is what the file is called, like everywhere else.
        "desc": "Also called Mistral 5 Nano. It uses 7 of its 95 billion parameters for each word, "
        "which keeps it quick.",
    },
    {
        "id": "hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/"
        "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf",
        "name": "Nemotron 3.5 Bolt 74B",
        "size": 22_018_326_528,
        "desc": "NVIDIA trained it to stay good at this small size. It uses 9 of its 74 billion "
        "parameters for each word, which keeps it quick.",
    },
    {
        "id": "hf:unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "name": "Qwen4 35B A3B",
        "size": 35_184_587_040,
        "desc": "Alibaba's newest, for long tasks, code and images. It uses 3 of its 35 billion "
        "parameters for each word, which keeps it quick.",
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
    context = its_context(context)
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
            told = magnitude_verdicts.known(hub_parts(m["id"])[0], hw).get(m["id"])
            if told and as_told(told, verdict, m["size"], hw)["fit"] != "good":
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
                    "why": hardware.patience(hw, m["size"]),
                    "desc": m["desc"],
                    "caps": ["tools"] if m.get("tools", True) else [],
                    "size": m["size"],
                    **verdict,
                }
            )
        if picks:
            break
    return picks[:limit]


def runs_better(model: str, hw: hardware.Hardware, context: int, than: str = "slow") -> dict | None:
    """A file of a model that runs well here, for one that is slow as Ollama's library has it, or
    one that runs at all where that is too big; *than* is the fit of Ollama's.

    *model* is what `model_hub.which_model` calls it. Mistral 5 Nano was "Runs well, about 53.4 GB"
    on the first tab and "Runs slowly, about 58 GB" in the library: two files of one model, which
    nobody could know.
    """
    context = its_context(context)
    for m in _BIG:
        if model_hub.which_model(PREFIX + m["id"]) == model:
            about: dict[str, Any] = {"name": m["name"], "architecture": "moe", "context": context}
            verdict = with_magnitude(hardware.verdict(hw, m["size"], **about), m["size"], hw)
            if verdict["fit"] == "good" or verdict["fit"] == "slow" and than == "no":
                return {"model": PREFIX + m["id"], "size": m["size"], **verdict}
    return None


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
        "architecture": row.get("architecture") or "",
        "sees": row.get("vision"),
        "context": int(row.get("context") or 0),
        "runs": row.get("fit") or "",  # by Magnitude, which has tried: see `fit_here`
        "streamed": bool(row.get("streamed")),
        **{key: int(row.get(key) or 0) for key in ("gpu", "ram", "disk")},
    }


def fit_here(
    row: dict, reckoned: dict[str, str], hw: hardware.Hardware = hardware.Hardware()
) -> dict[str, str]:
    """`fit` and `fit_note` of a model of Magnitude's that is here, where *reckoned* is what
    `hardware.verdict` makes of its size.

    That counts the graphics card and the memory. Magnitude can leave a part of a mixture of experts
    on the disk as well, and it has tried the model out: one that had been answering was "Too big for
    this computer" in the list (NemoChonk Nano 95B, Dec 2026).
    """
    if row.get("runs") in ("yes", "no"):
        keys = ("streamed", "gpu", "ram", "disk")
        told = {"fit": row["runs"], "short_by": 0, **{key: row.get(key) or 0 for key in keys}}
        return as_told(told, reckoned, int(row.get("size") or 0), hw)
    if reckoned["fit"] != "no":
        return reckoned
    return {"fit": "unknown", "fit_note": "Whether it fits is known once Magnitude has run it"}


def fit_installed(row: dict, hw: hardware.Hardware, context: int) -> dict[str, str]:
    """`fit` and `fit_note` of one of the rows of `installed`, for every list that has it."""
    # What was downloaded for Magnitude is a mixture of experts, though not every name says so
    # (Inkling 2 Mini, "Runs well" in the search and slow once it was here). Magnitude doesn't
    # say what kind it is. A file of another program's it only found can be of any kind.
    kind = row.get("architecture") or "" if row.get("external") else "moe"
    room = its_context(context, row.get("context") or 0)
    about: dict[str, Any] = {"name": row.get("title") or row["name"], "architecture": kind}
    return fit_here(row, hardware.verdict(hw, row["size"], context=room, **about), hw)


def installed(ollama_names: set[str] | None, patience: float = 60.0) -> list[dict]:
    """Magnitude's models. Never starts it: what it had when it last ran stands in, and what it
    said last when it takes longer than *patience* seconds to answer.

    Magnitude also lists the models in Ollama's folder, which it can run in place. Those are
    left out while Ollama lists them itself, or each would be there twice, and until it has said
    what it has (None): offered as Magnitude's own, they were gone again once it answered. One that
    was handed to Magnitude (`take_over`) is listed, with Ollama's names for it under `shared`, and
    the lists leave Ollama's row out.
    """
    listed = magnitude.engine.look(patience).value or []
    now = [m for m in listed if m["state"] in magnitude.HAVE]
    rows = now or magnitude.engine.known_models()
    moved = _moved()
    if now:
        _gone.intersection_update(m["id"] for m in now)

    def shown(m: dict) -> bool:
        if m.get("found_in") != "Ollama":
            return True
        if m["id"] in _gone or picture_part.is_copy(m["name"]):
            return False
        names = {m["name"], *moved.get(m["id"], ())}
        if m["id"] in moved:  # needs no Ollama, so it is there also while that is off
            return ollama_names is None or not names.isdisjoint(ollama_names) or bool(now)
        return ollama_names is not None and m["name"] not in ollama_names

    return [
        {
            **facts(m),
            "modified": "",
            "family": "",
            "format": "gguf",
            # What it said last time refuses nothing: the computer may have more memory by now, and
            # choosing the model is what has Magnitude look again.
            "unsupported": _cannot_run(m) if now else "",
            "shared": list(moved.get(m["id"], ())),
        }
        for m in rows
        if shown(m)
    ]


def _cannot_run(row: dict) -> str:
    """Why Magnitude can't run a model that is here; "" when it can, or may."""
    if row.get("fit") == "no":
        return "It needs more memory than this computer has."
    if row.get("fit") == "unsupported":
        return "Magnitude can't run this kind of model yet."
    return ""


# ----------------------------------------------- Ollama's files, run by Magnitude ----

_MOVED = "magnitude_moved"  # by Magnitude's id: {"id", "names": Ollama's, "on"}
# Deleted in Ollama a moment ago. Magnitude looks again every few seconds, and until it has, a model
# that was just deleted stood in the list as one of Magnitude's own.
_gone: set[str] = set()
_moving: set[str] = set()  # by `model_key`: on their way to Magnitude


def _records() -> list[dict]:
    return [r for r in storage.list_values(_MOVED) if isinstance(r, dict) and r.get("names")]


def _moved() -> dict[str, list[str]]:
    """Ollama's models that Magnitude runs for the person: its id, and Ollama's names for each."""
    return {str(r["id"]): [str(n) for n in r["names"]] for r in _records() if r.get("on")}


def _run_by_magnitude() -> set[str]:
    return {model_key(n) for names in _moved().values() for n in names} | _moving


picture_part.run_elsewhere = _run_by_magnitude


def names_in_ollama(spec: str) -> list[str]:
    """Ollama's names for one of the models that it handed to Magnitude; [] for any other."""
    return _moved().get(bare(spec), []) if is_big(spec) else []


def as_run(spec: str) -> str:
    """*spec* by the engine its model was given to. A chat or a setting can name the other one."""
    if is_big(spec):
        back = next((r for r in _records() if r["id"] == bare(spec) and not r.get("on")), None)
        return str(back["names"][0]) if back else spec
    if not spec or re.match(r"(?:openai|anthropic):", spec):
        return spec
    key = model_key(spec.removeprefix("ollama:"))
    its = [model for model, names in _moved().items() if key in map(model_key, names)]
    if not its:  # as nearly always: then Magnitude isn't even looked for
        return spec
    here = {m["id"] for m in magnitude.engine.known_models()}
    return next((PREFIX + model for model in its if model in here), spec)


def _found(names: Iterable[str], rows: Iterable[dict]) -> dict | None:
    """Magnitude's row for the file that Ollama has under *names*. It gives a file one name, and that
    can be the one of its copy without the picture part."""
    keys = {model_key(name) for name in names}
    for m in rows:
        if m.get("found_in") == "Ollama" and model_key(picture_part.model_of(m["name"])) in keys:
            return m
    return None


def can_take(row: dict, names: list[str], hw: hardware.Hardware, context: int) -> str:
    """Whether Magnitude could run this model of Ollama's: "", "yes", or "better" for one that is
    what it is for, a mixture of experts larger than the graphics card.

    Only where Magnitude is installed already. What works isn't a reason to ask for a second program.
    """
    if hw.elsewhere or magnitude.executable() is None or row.get("remote"):
        return ""
    listed = magnitude.engine.look(0).value or magnitude.engine.known_models()
    its, size, kind = _found(names, listed), int(row.get("size") or 0), str(row.get("family") or "")
    if its and its["fit"] in ("no", "unsupported"):
        return ""
    for name in names:
        if magnitude.suits(kind, name):
            if engine_for(kind, name, size, hw, installed=True, context=context) == "magnitude":
                return "better"
    return "yes" if its else ""


TAKES_A_LOOK = 60.0  # seconds for Magnitude to find a file and try it out


def take_over(names: list[str], clear: Callable[[], None] = lambda: None) -> str:
    """Have Magnitude run the model that Ollama has under *names*, from the same file. Returns its
    spec from now on. Starts Magnitude, as only that can tell. Raises MagnitudeError.

    *clear* deletes the model's copy without the picture part. No new one is made from here on.
    """
    if not magnitude.engine.ensure():
        raise magnitude.MagnitudeError(magnitude.engine.trouble)
    ours = {model_key(name) for name in names}
    _moving.update(ours)
    try:
        clear()
        return _take_over(names)
    finally:
        _moving.difference_update(ours)


def _take_over(names: list[str]) -> str:
    engine = magnitude.engine
    began = time.monotonic()
    while True:
        engine.changed()
        listed = engine.rows()
        its, waited = _found(names, listed), time.monotonic() - began
        if its and picture_part.is_copy(its["name"]):
            its = None  # it hasn't seen yet that this one is gone, and would do without pictures
        if its and its["fit"] != "checking" or waited > TAKES_A_LOOK:
            break
        if not its and waited > TAKES_A_LOOK / 4:  # it lists what it finds within a second or two
            break
        time.sleep(0.5)
    if its is None:
        raise magnitude.MagnitudeRefused("Magnitude can't run this model, so it stays with Ollama.")
    if why := _cannot_run(its):
        raise magnitude.MagnitudeRefused(f"{why} So it stays with Ollama.")
    _gone.discard(its["id"])  # downloaded again
    record = {"id": its["id"], "names": sorted({*names, its["name"]}), "on": True}
    storage.put(_MOVED, its["id"], record)
    return PREFIX + its["id"]


def give_back(spec: str) -> str:
    """Have Ollama run a model of its own again. Returns its name there, "" if it wasn't moved."""
    names = _moved().get(bare(spec))
    if not names:
        return ""
    # Kept, for the chats that name Magnitude's.
    storage.put(_MOVED, bare(spec), {"id": bare(spec), "names": names, "on": False})
    return names[0]


def deleted_in_ollama(names: Iterable[str]) -> None:
    """These are gone. Magnitude kept them in mind, and listed them as another program's."""
    keys = {model_key(name) for name in names}
    gone = [
        m["id"]
        for m in magnitude.engine.known_models()
        if m.get("found_in") == "Ollama" and model_key(m["name"]) in keys
    ]
    if gone:
        _gone.update(gone)
        magnitude.engine.forget_found(gone)
    for record in _records():
        left = [name for name in record["names"] if model_key(name) not in keys]
        if not left:
            storage.delete(_MOVED, record["id"])
        elif left != record["names"]:
            storage.put(_MOVED, record["id"], {**record, "names": left})


# --------------------------------------------------------------- downloads ----


class _Shelf:
    """What `PullManager` asks about installed models, answered by Magnitude."""

    @staticmethod
    def list_models_detailed() -> list[dict]:
        rows = [m for m in magnitude.engine.rows() if m["state"] in magnitude.HAVE]
        return [{"name": PREFIX + m["id"]} for m in rows or magnitude.engine.known_models()]

    @staticmethod
    def delete_model(name: str) -> None:
        magnitude.engine.delete(bare(name))


class _Arriving:
    """The files of one download, with the surface of `pull_cleanup.Unfinished`."""

    def __init__(self, spec: str) -> None:
        self._model = bare(spec)
        self.seen: dict[str, int] = {}
        self.touched = self.removed = False
        magnitude.engine.note(self._model)

    def saw(self, *files: str) -> None:
        self.touched = True

    def settle(self) -> None:
        """Magnitude ends a download at once, so there is nothing to wait for."""

    def room(self, _files: Any) -> None:
        """Magnitude looks for itself whether the drive has room, before it begins."""

    def remove(self, _used: Any) -> bool:
        gone = magnitude.engine.discard(self._model)
        self.removed = self.removed or (gone and self.touched)
        return gone

    def finished(self) -> None:
        magnitude.engine.finished(self._model)


class Downloads(model_hub.PullManager):
    """Magnitude's downloads, by the same rules as Ollama's: the rows, their words, what is waited
    out, what is tried again, and that a stopped one leaves nothing.

    Its own until Dec 2026, this gave up after four short breaks of the line in a whole night, and
    showed an error of Magnitude's as it came. Here is only what differs: Magnitude is asked how
    far it is, and the first download may have to install it.

    *fallback* gets `(model, label)` when Magnitude won't take a model, and answers whether Ollama
    took it instead.
    """

    ENGINE = "Magnitude"
    LOOK_EVERY = 30.0  # each look is a process, see `magnitude.Engine.look`
    ASK_EVERY = 0.5  # seconds between two questions how far a download is
    MISSING = 6.0  # seconds after which one that isn't listed is really gone
    # Magnitude tries a new model out right after its download, and the computer itself before the
    # first one: a minute to five. A message sent meanwhile waits for that without a word.
    SETTLING = 900.0

    def __init__(
        self,
        on_change: Callable[[], None] | None = None,
        fallback: Callable[[str, str], bool] | None = None,
        *,
        on_ready: Callable[[str], None] | None = None,
        closes: str = "",
    ) -> None:
        super().__init__(
            _Shelf,
            on_change,
            on_ready=on_ready,
            load_check=self._settles,
            track=_Arriving,
            records=pull_records.Records(closes, table="magnitude_downloads"),
        )
        self._fallback = fallback
        self.refused: set[str] = set()

    def _name(self, model: str) -> str:
        name = bare(model)
        if magnitude.valid_model(name):
            return PREFIX + name
        return PREFIX + _hub_file(name)

    def _start(self, run: model_hub._Run, label: str) -> dict:
        run.whole = True  # Magnitude adds up all the files before it begins
        return super()._start(run, label or facts(_blank(bare(run.model)))["title"])

    def _pull(self, run: model_hub._Run, client: Any, silence: threading.Timer) -> str:
        """One request to Magnitude, followed to its end. It goes on where the last one stopped."""
        engine, model = magnitude.engine, bare(run.model)
        self._set_up(run)
        if run.had is None:
            run.had = self._was_installed(client, run.model)
            if run.had:
                return "here"
        if run.cancel.is_set():
            return "cancelled"
        run.at, run.meter = model_hub.LOOKING, pull_progress.Meter(_as_of)
        run.meter.count(0)
        try:
            engine.act("pull", model)
        except magnitude.MagnitudeRefused:
            self.refused.add(run.model)
            raise
        began = {model: run.here}  # what the first look finds beyond this has just come
        seen = time.monotonic()
        while not run.cancel.wait(self.ASK_EVERY):
            try:
                row, trouble = engine.follow(model), None
            except magnitude.MagnitudeError as exc:
                row, trouble = None, exc
            if row is None or row["state"] == "available":
                if not magnitude.alive(magnitude.base_url()):
                    raise magnitude.MagnitudeError("Magnitude closed or restarted.")
                # One slow answer isn't the end of a download, nor is a list that is behind.
                if time.monotonic() - seen < self.MISSING:
                    continue
                if trouble is not None:
                    raise trouble
                raise magnitude.MagnitudeError(
                    "The download was stopped in Magnitude.", model_hub.STAYS
                )
            seen = time.monotonic()
            if row["state"] != "downloading":
                if row["short_of"]:
                    (need, free), whole = row["short_of"], run.layers.get(model, (0, 0))[1]
                    raise magnitude.MagnitudeError(*magnitude.no_room(need, free, whole))
                if row["problem"] is not None:
                    raise magnitude.MagnitudeError(*row["problem"])
                self._update(run, **run.all_here())
                return "done"
            if row["stage"] in ("verifying", "publishing"):  # some of these come with "0 of 0"
                self._update(run, **run.all_here())
                self._busy(run, "Downloaded. Checking the files…")
            elif row["stage"] == "downloading" and row["total"]:
                tracked = self._tracked.get(run.key)
                if tracked is not None:
                    tracked.saw(model)
                began[model] = min(began[model], row["completed"])  # a damaged file starts over
                if run.count(model, row["completed"], row["total"], began) and run.problem:
                    run.problem, run.failures = None, 0  # it goes on
                    self._update(run, detail="")
                self._moving(run)
        return "cancelled"

    def _set_up(self, run: model_hub._Run) -> None:
        engine, needs = magnitude.engine, magnitude.needs(bare(run.model))
        if needs == "update":
            self._busy(run, "Updating Magnitude. This takes a few minutes…")
            engine.install(lambda: not run.cancel.is_set(), update=True)
        elif needs:
            self._busy(run, "Setting up Magnitude, once. This takes a few minutes…")
            engine.install(lambda: not run.cancel.is_set())
        elif not magnitude.alive(magnitude.base_url()):
            self._busy(run, "Starting Magnitude…")
            if not engine.ensure():
                raise magnitude.MagnitudeError(engine.trouble)

    def _settles(self, spec: str, cancel: threading.Event) -> str | None:
        """Wait until Magnitude is through with a new model; why it can't run, or None."""
        end = time.monotonic() + self.SETTLING
        while time.monotonic() < end and not cancel.wait(self.ASK_EVERY):
            row = magnitude.engine.follow(bare(spec))
            if row is None or not row["tuning"] and row["fit"] != "checking":
                return _cannot_run(row or {}) or None
        return None

    def _end(
        self, run: model_hub._Run, state: str, problem: model_hub.PullProblem | None, detail: str
    ) -> None:
        if state != "error" or not self._hand_to_ollama(run):
            super()._end(run, state, problem, detail)

    def recall(self) -> None:
        super().recall()
        noted = magnitude.engine.unfinished()
        with self._lock:
            for entry in self._pulls.values():
                # It stays noted until Magnitude runs again, and the row may say already what
                # became of its files: that sentence came once more with every start.
                told = "What had arrived" in entry["error"]
                if entry["interrupted"] and not told and bare(entry["model"]) in noted:
                    entry["error"] += " What had arrived is being removed."

    def clear_interrupted(self) -> int:
        gone = magnitude.engine.clean_up()
        for model in gone:
            self._cleared(model_hub.pull_key(PREFIX + model), True)
        return len(gone)

    def _hand_to_ollama(self, run: model_hub._Run) -> bool:
        label = self._look_up(run).get("label")
        if run.model not in self.refused or run.cancel.is_set() or self._fallback is None:
            return False
        try:
            if not label or not self._fallback(run.model, label):
                return False
        except Exception:
            _log.warning("handing %s to Ollama failed", run.model, exc_info=True)
            return False
        with self._files:
            if self._owns(run):
                self._forget(run)
                self._records.end(run.key)
        with self._lock:
            if self._runs.get(run.key) is run:
                self._drop(run.key)
        return True


def _as_of() -> float:
    """The time of the last look at Magnitude. Between two of them nothing is known, so a speed
    must not sink until the next one. When none comes any more, time goes on."""
    now, looked = time.monotonic(), magnitude.engine.looked
    return looked if now - looked < 10 else now


def _hub_file(name: str) -> str:
    """Magnitude's id for `owner/repo:size`, as somebody typed it. ValueError says what is wrong.

    Magnitude takes such a name too, but lists the model under the id: looked for under the typed
    name, a download was "stopped" while it went on, and couldn't be cancelled (Dec 2026).
    """
    typed = re.fullmatch(
        r"([\w.-]+/[\w.-]+?)(?::([\w.-]+))?",
        model_hub.clean_model_name(name).removeprefix("hf.co/"),
    )
    if not typed:
        raise ValueError(
            "That isn't a model name. Paste the address of the model's page on huggingface.co."
        )
    try:
        info = model_hub.hf_files(typed[1])
    except model_hub.HubError as exc:
        raise ValueError(str(exc)) from exc
    size = (typed[2] or info.get("recommended", "").rpartition(":")[2]).lower()
    for q in info["quants"]:
        if size in (q["quant"].lower(), q["model"].rpartition(":")[2].lower()) and q["files"]:
            return f"hf:{info['repo']}/{sorted(q['files'])[0]}"
    raise ValueError("That size isn't in this repository. Pick one from the list.")


def _blank(model: str) -> dict:
    return {"id": model, "name": model, "quant": "", "size": 0, "params": 0}


# ------------------------------------------------------------------ memory ----


class Memory:
    """Loading and freeing Magnitude's models, as `model_memory.ModelMemory` does Ollama's.

    A click is answered at once. What it asks for happens on a thread, because every question and
    every order to Magnitude is a process: a second or more on a busy computer, and until Dec 2026
    each press on Load or Unload waited for two of them. The rows say how far it is.

    *make_room* runs before a load: each engine sizes a model against the memory that is free,
    and neither can ask the other to move over. It says what that waits for, and hears whether the
    load is still wanted. *answering* tells whether a reply of ours is being written by a model.
    """

    # A list asked for just before the load began still says "installed", or why the last one failed.
    SETTLE = 3.0
    # What isn't listed by then, or only as a model to download, has lost its files. Not sooner,
    # because the first lists after Magnitude's start are short.
    LOST = 10.0
    GONE_WITHIN = 20.0  # seconds a model may take to leave the memory

    def __init__(
        self,
        make_room: Callable[[Callable[[str], bool], int], None] | None = None,
        answering: Callable[[str], bool] = lambda spec: False,
    ) -> None:
        self._make_room = make_room
        self._answering = answering
        self._lock = threading.Lock()
        self._ops: dict[str, dict] = {}
        self._cancelled: set[str] = set()  # models whose last load somebody ended

    def _begin(self, model: str, state: str, work: Callable[[str, dict], None]) -> None:
        """Put *work* on a thread, to begin once whatever was going on with this model is over: two
        commands on their way to Magnitude overtake each other, and it does what it hears last."""
        before = self._ops.get(model)
        over = threading.Event()
        op = {"state": state, "since": time.monotonic(), "over": over, "before": before or {}}
        op["turn"] = next(turns)
        self._ops[model] = op

        def run() -> None:
            try:
                while before is not None and not before["over"].wait(0.1):
                    op["waits_for"] = before.get("waits_for", "")
                work(model, op)
            finally:
                op["before"] = {}  # or each would hold on to all that came before it
                over.set()

        threading.Thread(target=run, name=f"cagentic-model-{state}", daemon=True).start()

    def load(self, spec: str) -> None:
        model = bare(spec)
        listed = _states()  # as last heard, for nothing here waits
        with self._lock:
            op = self._ops.get(model, {})
            if op.get("state") == "watched":
                coming = listed.get(model) == "loading"
                if coming or time.monotonic() - op["since"] < self.SETTLE:
                    return
            if op.get("state") != "loading":
                self._cancelled.discard(model)
                self._begin(model, "loading", self._load)

    def _load(self, model: str, op: dict) -> None:
        engine, error, code = magnitude.engine, "", "other"

        def hold(reason: str) -> bool:
            op["waits_for"] = reason
            return op["state"] == "loading"

        try:
            if hold("") and self._make_room is not None:
                self._make_room(hold, op["turn"])
            if hold("" if magnitude.alive(magnitude.base_url()) else "engine"):
                if not engine.ensure():
                    raise OllamaUnreachableError(engine.trouble)
                # Magnitude has one model in memory. Once it has heard of the next one it throws
                # the last one out after its answer, also when nobody wants the next any more, and
                # one that is still on its way at once.
                while (first := self._goes_first(model, op["turn"])) and hold(first):
                    time.sleep(0.25)
                if hold(""):
                    op["asked"] = True
                    engine.act("load", model, lambda: op["state"] == "loading")
        except OllamaError as exc:
            error, code = str(exc), exc.code
            if op.get("asked") and code == "not_running":
                # As `rows` says it of one that goes a moment later.
                error, code = _CLOSED, "crashed"
        except Exception:
            _log.exception("loading a model failed")
            error = "Something went wrong. Try again."
        with self._lock:
            if op["state"] != "loading":  # cancelled; `_free` does the rest
                return
            op.update(since=time.monotonic(), began=op["since"], waits_for="")
            if error:
                op.update(state="error", error=error, code=code)
            else:
                # From here Magnitude's own list says how far it is, and why if it fails.
                op["state"] = "watched"

    def turn_of(self, model: str) -> int | None:
        """The number of the load of *model* that is under way; see `ModelMemory`."""
        with self._lock:
            op = self._ops.get(model) or {}
        return op["turn"] if op.get("state") in ("loading", "watched") else None

    def was_cancelled(self, model: str) -> bool:
        """Whether *model* isn't there because somebody ended its last load."""
        with self._lock:
            return bare(model) in self._cancelled

    def leaving(self) -> bool:
        """Is a load that was called off still on its way out? It has no row any more."""
        with self._lock:
            return any(op["state"] == "cancelled" for op in self._ops.values())

    def _goes_first(self, model: str, turn: int) -> str:
        """What the load with that *turn* has to wait for among Magnitude's own models: "reply"
        while another one writes an answer of ours, "load" while one that such an answer waits for
        comes in and was asked for earlier, or ""."""
        states = _states()
        with self._lock:
            others = {*states, *self._ops} - {model}
        first = ""
        for other in others:
            its_turn, state = self.turn_of(other), states.get(other)
            if state == "loaded" and self._answering(PREFIX + other):
                return "reply"
            coming = its_turn is not None or state == "loading"
            if coming and (its_turn or 0) < turn and self._answering(PREFIX + other):
                first = "load"
        return first

    def unload(self, spec: str) -> None:
        """Free a model, or stop loading it. Never waits: its row says how far that is, and why
        the model is still there afterwards. A load that is stopped leaves no row at all."""
        model = bare(spec)
        listed = _states()
        with self._lock:
            before = self._ops.get(model, {})
            state = before.get("state")
            if state in ("unloading", "cancelled"):
                return
            coming = state == "loading" or listed.get(model) == "loading"
            if coming or state == "watched" and listed.get(model) != "loaded":
                before["state"] = "cancelled"  # seen by a load that hasn't asked Magnitude yet
                self._cancelled.add(model)
                self._begin(model, "cancelled", self._free)
            else:
                self._begin(model, "unloading", self._free)

    def _free(self, model: str, op: dict) -> None:
        wanted, kept = op["state"] == "unloading", False
        # A load that was called off before Magnitude had heard of it leaves nothing to stop.
        there = wanted or op["before"].get("asked") or _states().get(model) in _RESIDENT
        while there and self._ops.get(model) is op:
            if wanted and self._answering(PREFIX + model):
                # Freed between two steps of a reply it would be loaded again for the next one.
                op["waits_for"] = "reply"
                time.sleep(0.25)
                continue
            op["waits_for"] = ""
            try:
                if magnitude.alive(magnitude.base_url()):
                    magnitude.engine.act("stop", model)
            except magnitude.MagnitudeError as exc:
                _log.warning("Magnitude didn't free %s: %s", model, exc)
            # What it lists afterwards counts, not what it answered.
            there = not self._left(model, op)
            if there and not self._answering(PREFIX + model):
                kept = True
                break
        with self._lock:
            if self._ops.get(model) is not op:
                return
            if kept and wanted:
                op.update(state="kept", error=_NOT_FREED, since=time.monotonic())
            else:
                del self._ops[model]

    def _left(self, model: str, op: dict) -> bool:
        """Wait until the model is out of memory; False when it stays."""
        deadline = time.monotonic() + self.GONE_WITHIN
        while self._ops.get(model) is op and time.monotonic() < deadline:
            answer = magnitude.engine.look(10)
            if not answer.late and answer.error is None:
                if _states(answer).get(model) not in _RESIDENT:
                    return True
            time.sleep(0.25)
        return self._ops.get(model) is not op

    def unload_all(self) -> None:
        for row in self.rows(0 if magnitude.engine.looked else 10):
            if row["state"] in ("loaded", "loading"):
                self.unload(row["name"])

    def rows(self, patience: float = 60.0) -> list[dict]:
        """Every model in memory or on its way in or out. Never raises, and waits no longer than
        *patience* seconds: what Magnitude said last stands in for an answer that takes longer."""
        answer = magnitude.engine.look(patience)
        listed, states = answer.value or [], _states(answer)
        # Outside the lock, because it looks through the chats.
        writing = any(
            m["state"] in ("loaded", "unloading") and self._answering(PREFIX + m["id"])
            for m in (listed if self._ops else ())
        )
        leaving = any(m["state"] == "unloading" for m in listed)
        # A program that is gone lists nothing, so nothing said that its load was over either.
        gone = not listed and bool(self._ops) and not magnitude.alive(magnitude.base_url())
        rows: dict[str, dict] = {}
        now = time.monotonic()
        with self._lock:
            for m in listed:
                model, op = m["id"], self._ops.get(m["id"]) or {}
                if m["state"] in _RESIDENT:
                    if op.get("state") == "watched" and m["state"] == "loaded":
                        del self._ops[model]
                    rows[model] = _held(m)
                elif (
                    op.get("state") == "watched"
                    and now - op["since"] > self.SETTLE
                    and not answer.late  # or this is what it said before the load
                    and m["state"] != "available"
                ):
                    if m["error"]:
                        op.update(state="error", error=m["error"], code=m["code"], since=now)
                        _log.warning("Magnitude couldn't load %s: %s", model, m["said"])
                    else:
                        del self._ops[model]
            for model, op in list(self._ops.items()):
                here = not answer.late and states.get(model, "available") != "available"
                if here and op.get("code") == "not_installed" and now - op["since"] > self.SETTLE:
                    del self._ops[model]  # downloaded since, as its row advised
                    continue
                watched_for = now - op["since"] if op["state"] == "watched" else 0
                if gone and watched_for > self.SETTLE:
                    op.update(state="error", error=_CLOSED, code="crashed", since=now)
                elif watched_for > self.LOST and listed and not here and not answer.late:
                    # It takes the order to load a model whose files were deleted by hand, too, and
                    # that was "Loading" for ever.
                    lost, code = explain({"code": "model_not_installed"})
                    op.update(state="error", error=lost, code=code, since=now)
                state, inside = op["state"], model in rows
                if state in ("error", "kept") and now - op["since"] > ERROR_TTL:
                    del self._ops[model]
                elif state == "cancelled":
                    rows.pop(model, None)
                elif state == "kept":
                    if inside:
                        rows[model]["error"], rows[model]["code"] = op["error"], "other"
                    else:
                        del self._ops[model]
                elif state == "error" and inside:
                    del self._ops[model]  # it came in after all
                else:
                    watched, waits = state == "watched", op.get("waits_for", "")
                    if state in ("loading", "watched") and not inside and not waits:
                        # One leaves before the next comes, and finishes its answer first.
                        waits = "reply" if writing else "room" if leaving else ""
                    row = rows.setdefault(model, blank_row(PREFIX + model))
                    row.update(
                        state="loading" if watched else state,
                        since=round(now - op["began" if watched else "since"]),
                        waits_for=waits,
                        file_size=_size(model),
                        error=op.get("error", ""),
                        code=op.get("code", ""),
                    )
        return list(rows.values())


_RESIDENT = ("loading", "loaded", "unloading")
_NOT_FREED = "Magnitude didn't free this model. Try again, or restart Cagentic."
_CLOSED = (
    "Magnitude closed while it was loading this model. Try again, and pick another model if it "
    "keeps happening."
)


def _states(answer: Any = None) -> dict[str, str]:
    """What Magnitude said last about each model, without waiting for it to say it again."""
    answer = answer or magnitude.engine.look(0)
    return {m["id"]: m["state"] for m in answer.value or []}


def _size(model: str) -> int:
    """Its size on disk, for "Loading … (35 GB)", also while Magnitude isn't running."""
    return next((m["size"] for m in magnitude.engine.known_models() if m["id"] == model), 0)


def _held(m: dict) -> dict:
    """The row of a model that Magnitude has in memory, or on its way there."""
    held = m["gpu"] + m["ram"]
    size = (m["memory"] or held) if m["state"] == "loaded" else 0
    share = m["ram"] / held if held else 0
    return {
        **blank_row(PREFIX + m["id"]),
        "state": m["state"],
        "size": size,
        "vram": round(size * (1 - share)),
        "cpu_percent": round(share * 100),
        # As in the list of models: what it only found, of another program, can be of any kind.
        "mixture": hardware.is_mixture(m["id"], "" if m.get("external") else "moe"),
        "context": m["context"],
        "file_size": m["size"] if m["state"] == "loading" else 0,
        "idle_minutes": magnitude.idle_minutes(),
    }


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


def for_one_request(client: Any) -> Any:
    """*client* for a request that isn't part of a reply (a chat's name, a summary): with "Unload
    right away" its model goes as soon as that is answered."""
    return client.for_one_request() if isinstance(client, OllamaClient) else client
