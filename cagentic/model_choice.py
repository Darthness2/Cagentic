"""The models the terminal offers, and what it makes of the name somebody types.

The desktop app has a menu and a dialog for this, the terminal a numbered list and a name. That
name used to be read in five ways: `/model`, `-m`, `--setup`, `--doctor` and the question at the
first start each had their own idea of what was installed. They all come here now, and what they
show is what the app shows: Ollama's and Magnitude's models as one list, under the same names,
and after them a cloud provider's once there is a key for it.

`prepare` is what every start goes through: it finds the model, gets its engine going, and asks
when that doesn't work. A chat used to open on whatever name it was given, and then every message
failed.

The trades made here:

  * **Nothing is remembered.** The list is asked for whenever it is looked at, because the app
    beside this terminal may have downloaded or deleted a model a second ago, and Ollama answers
    in milliseconds. Only a cloud provider's list travels over the internet, so it is left alone
    until a name isn't found on this computer.
  * **Looking starts nothing, choosing does.** An installed Ollama or Magnitude that isn't running
    is started when a model of theirs is wanted. Until then Magnitude's list is what it had when
    it last ran.
  * **What can't chat is explained, not offered.** An embedding model, or a file this Ollama can't
    run, gets no number, and naming it gets a sentence. It used to be a choice like any other
    whose every message failed.
  * **A model that isn't here is a download away**, which is `terminal_models`' part.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import (
    hardware,
    local_models,
    magnitude,
    model_hub,
    model_names,
    ollama_support,
    terminal_models,
    ui,
)
from .model_hub import clean_model_name
from .model_memory import model_key
from .ollama_client import can_chat, names_of
from .picture_part import loads_size
from .providers import (
    CLOUD,
    PATIENCE,
    _cloud_models,
    build_client,
    cloud_key,
    cloud_status,
    on_this_computer,
    parse_model,
    service_name,
)
from .terminal_models import EMBEDS, display_name, size_text

_LIST = "/models shows what there is"


@dataclass(frozen=True)
class Model:
    spec: str  # what `-m` and `/model` take, and what is saved
    name: str  # what the app calls it
    facts: str = ""  # "unsloth · 0.6B · Q4_K_M · 397 MB"
    group: str = "On this computer"  # the heading it stands under
    cant: str = ""  # why it can't be talked to, "" when it can
    # What sets it apart: "in memory", "runs slowly", "too big for this computer".
    notes: tuple[str, ...] = field(default=(), compare=False)
    row: dict = field(default_factory=dict, compare=False)  # what Ollama's own list says of it


class Unusable(Exception):
    """Why a name didn't lead to a model, as a sentence for a person.

    `choices` holds the models it could have meant, and `missing` the name of one that isn't here
    but may be downloadable. `in_chat` and `outside` say what to do next, because a slash command
    can't be typed at the shell's prompt, nor an option in the chat. `asked` is for what an engine
    that was asked just now had to say: asking it again would only take as long again. `near` is
    the model that a slip of the finger most likely meant.
    """

    def __init__(
        self,
        message: str,
        *,
        choices: list[Model] | None = None,
        missing: str = "",
        in_chat: str = "",
        outside: str = "",
        asked: bool = False,
        near: str = "",
    ) -> None:
        super().__init__(message)
        self.choices = choices or []
        self.missing = missing
        self.in_chat = in_chat
        self.outside = outside or in_chat
        self.asked = asked
        self.near = near


class CannotChat(Unusable):
    """It is here, and nobody can talk to it, whatever is done."""


def same(spec: str, other: str) -> bool:
    """Whether two spellings are one model: `qwen3`, `QWEN3:latest` and `ollama:qwen3` are."""
    (provider, name), (theirs, their_name) = parse_model(spec), parse_model(other)
    return provider == theirs and model_key(name) == model_key(their_name)


# ------------------------------------------------------------------------- the list ----


class _Here:
    """What the list says of a model beside its size, asked once for the whole list."""

    MEMORY = {
        "loaded": "in memory",
        "loading": "loading",
        "unloading": "being unloaded",
        "error": "couldn't be loaded",
    }

    def __init__(self, cfg: dict) -> None:
        self._inside = terminal_models.engines(cfg).in_memory()
        self._machine, self._context = terminal_models.this_computer(cfg)

    def notes(self, spec: str, family: str = "", size: int = 0) -> tuple[str, ...]:
        """*size* 0 is for one this computer doesn't size, a cloud model."""
        fit, note = hardware.verdict(
            self._machine, size, name=spec, architecture=family, context=self._context
        ).values()
        words = local_models.fit_words(fit, False)
        if fit == "no" and note.startswith("With a context length"):
            words = "too big with your context length"
        return self._said(words, spec)

    def magnitudes(self, row: dict) -> tuple[str, ...]:
        """The same for one of Magnitude's, which also says that it is."""
        fit = local_models.fit_installed(row, self._machine, self._context)["fit"]
        return self._said(local_models.fit_words(fit, True), row["name"])

    def _said(self, words: str, spec: str) -> tuple[str, ...]:
        said = (words, self.MEMORY.get(self._inside.get(model_key(spec), "")))
        return tuple(filter(None, said))


def _model(
    spec: str,
    params: str,
    quant: str,
    size: int,
    *,
    where: str = "",
    cant: str = "",
    notes: tuple[str, ...] = (),
    row: dict | None = None,
) -> Model:
    name, owner = display_name(spec, ()), model_names.parts(spec).owner
    facts = " · ".join(filter(None, [owner, params, quant, size_text(size), where]))
    return Model(spec, name, facts, cant=cant, notes=notes, row=row or {})


def _magnitudes(rows: list[dict], here: _Here) -> list[Model]:
    return [
        _model(
            m["name"],
            m["params"],
            m["quant"],
            m["size"],
            cant=m["unsupported"],
            notes=here.magnitudes(m),
        )
        for m in rows
    ]


def local(cfg: dict, *, wake: bool = False) -> tuple[list[Model], Unusable | None]:
    """What is on this computer, in the app's order, and why Ollama didn't answer if it didn't.

    Without an answer, what it had earlier in this run stands in. With *wake*, an installed Ollama
    that isn't running is started first.
    """
    from . import desktop

    client = build_client(cfg, "ollama")
    with terminal_models.busy("looking for models") as spinner:
        here = on_this_computer(cfg)
        problem = here.problem
        stopped = bool(problem) and desktop.ollama_state(client) == "stopped"
        if wake and stopped:
            if desktop._can_start(client.host):
                spinner.set_label("starting Ollama")
            problem = desktop.wake_ollama(client)
            if not problem:
                here = on_this_computer(cfg)
                problem, stopped = here.problem, False
        about = _Here(cfg)
        moved = {
            n
            for m in here.magnitude
            for name in m.get("shared") or ()
            for n in names_of(client.host, name)
        }
        models = [
            *_magnitudes(here.magnitude, about),
            *_ollamas(client, [m for m in here.ollama if m["name"] not in moved], about),
        ]
        specs = [m.spec for m in models]
        where = local_models.whereabouts(
            (m.spec for m in models if not m.row.get("remote_host")), client.host
        )
        models = [replace(m, name=display_name(m.spec, specs), group=where) for m in models]
    return models, _trouble(client.host, problem, stopped) if problem else None


def _trouble(host: str, problem: str, stopped: bool) -> Unusable:
    """Why Ollama's list didn't come, with what to do about it in a terminal."""
    from . import desktop

    # Anywhere but at the usual address, a wrong address is likelier than no Ollama.
    usual = desktop._is_local_host(host) and urlparse(host).port == 11434
    if stopped and usual and desktop.ollama_is_missing(host):
        page = desktop.OLLAMA_DOWNLOAD_URL
        return Unusable(
            problem,
            in_chat=f"get it at {page}, then try again",
            outside=f"get it at {page}, then run this again. For a cloud model instead: "
            "cagentic --login openai (or anthropic)",
            asked=True,
        )
    if "long to answer" in problem:
        return Unusable(
            problem, in_chat="it may be busy; try again in a minute, or restart it", asked=True
        )
    if usual:
        return Unusable(problem, asked=True)  # it says what to do
    return Unusable(
        problem,
        in_chat=f"is {host} the right address? /host changes it",
        outside=f"is {host} the right address? It comes from --host, OLLAMA_HOST or your settings",
        asked=True,
    )


def what_to_do(host: str, problem: str, stopped: bool) -> str:
    """*problem* with the next step behind it, for a place that has one line for both."""
    return in_one_line(problem, _trouble(host, problem, stopped).in_chat)


def in_one_line(problem: object, step: str) -> str:
    return f"{problem} {step[:1].upper()}{step[1:]}".strip()


def _ollamas(client: Any, rows: list[dict], here: _Here) -> list[Model]:
    models = []
    for row, problem in zip(rows, ollama_support.known_problems(client, rows, ask=True)):
        raw = row.get("details")
        details: dict = raw if isinstance(raw, dict) else {}
        name, size = str(row["name"]), int(row.get("size") or 0)
        family, away = str(details.get("family") or ""), bool(row.get("remote_host"))
        cant = problem if can_chat(row) else EMBEDS
        models.append(
            _model(
                name,
                str(details.get("parameter_size") or ""),
                model_hub.exact_quant(name, str(details.get("quantization_level") or "")),
                size,
                where="runs on Ollama's servers" if away else "",
                cant=cant,
                notes=() if away else here.notes(name, family, loads_size(row)),
                row=row,
            )
        )
    return models


def cloud(cfg: dict) -> tuple[list[Model], list[Unusable]]:
    """The chat models of every provider there is a key for, and each key that isn't accepted."""
    models, refused = [], []
    with terminal_models.busy("looking at your cloud providers"):
        for provider in CLOUD:
            try:
                listed = _cloud_models(cfg, provider)
            except RuntimeError:  # no key
                continue
            label = service_name(cfg, provider)
            models += [Model(spec, display_name(spec, listed), group=label) for spec in listed]
            known = cloud_status(cfg, provider)
            if known.problem and known.status != "refused":
                # Without internet, or with an address where something else answers.
                refused.append(Unusable(known.problem))
            elif not listed:
                wrong, step = "needs a key, and there is none yet", "add one"
                if cloud_key(cfg, provider):
                    wrong, step = "doesn't accept the saved key", "put in a new one"
                refused.append(
                    Unusable(
                        f"{label} {wrong}.",
                        in_chat=f"{step} with /login {provider}",
                        outside=f"{step} with: cagentic --login {provider}",
                    )
                )
    return models, refused


def everything(cfg: dict, *, wake: bool = False) -> tuple[list[Model], list[Unusable]]:
    """The whole list, and what is missing from it and why."""
    models, trouble = local(cfg, wake=wake)
    clouds, refused = cloud(cfg)
    return models + clouds, [trouble, *refused] if trouble else refused


def show(models: list[Model], current: str = "", cfg: dict | None = None) -> list[str]:
    """Print the numbered list, grouped as in the app's menu, and below it what can't be chosen.

    Answers the specs in the order shown, so that a number keeps meaning the row it stood beside.
    """
    provider = parse_model(current)[0]
    label = service_name(cfg or {}, provider) if provider in CLOUD else ""
    if label and not any(same(m.spec, current) for m in models):
        # A provider's newest models aren't always in its list, and this one is being used.
        ours = Model(current, display_name(current), group=label)
        others = [m.group for m in models]
        models = list(models)
        models.insert(others.index(label) if label in others else len(models), ours)
    columns = ui.width()
    unfit = [m for m in models if m.cant]
    models = [m for m in models if not m.cant]
    used = [bool(current) and same(m.spec, current) for m in models]
    facts = [
        " · ".join(filter(None, [m.facts, *m.notes, "current" if mine else ""]))
        for m, mine in zip(models, used, strict=True)
    ]
    # Facts sit beside the names while the longest name leaves them room, else below.
    longest = max((ui._vlen(m.name) for m in models), default=0)
    beside = longest + max(map(ui._vlen, facts), default=0) + 9 <= columns
    group = ""
    for number, model in enumerate(models, 1):
        if model.group != group:
            group = model.group
            print()
            for line in ui._wrap_visible(group, max(1, columns - 2)):
                print("  " + ui.color(line, ui.MUTED))
        lead = ui.color("●" if used[number - 1] else " ", ui.GLOW)
        lead += ui.color(f" {number:>2}  ", ui.DUSK)
        name = ui.truncate(ui.single_line(model.name), max(1, columns - 9))
        said = facts[number - 1]
        if beside and said:
            name = ui._pad(name, longest)
            print(f"  {lead}{ui.color(name, ui.SURFACE)}  {ui.color(said, ui.MUTED)}")
            continue
        print(f"  {lead}{ui.color(name, ui.SURFACE)}")
        for line in ui._wrap_visible(said, max(1, columns - 10)) if said else []:
            print("        " + ui.color(line, ui.MUTED))
    if unfit:
        print()
    for model in unfit:
        ui.meta(f"not in the list: {model.name}. {model.cant}")
    return [m.spec for m in models]


def _wake_magnitude() -> None:
    with terminal_models.busy("starting Magnitude, which runs this model"):
        running = magnitude.engine.ensure()
    if not running:
        # It knows why, such as another program at its port.
        raise Unusable(magnitude.engine.trouble)


# --------------------------------------------------------------------- naming one ----


def _spaced(name: str) -> str:
    """A name without what somebody leaves out or swaps: "Qwen3 8B", "qwen3:8b" and "qwen3-8b"."""
    return re.sub(r"[-_:\s]+", " ", name).strip().casefold()


def find(typed: str, models: list[Model]) -> list[Model]:
    """The models a name can mean: one when it is clear, more when it isn't, or none.

    A whole name wins over parts of names, so `qwen3` is `qwen3:latest` and never a choice between
    that and `qwen3:8b`. Parts are looked for in the model's own name only: the provider's was
    searched too, and "llama" fitted every model because "ollama" contains it.
    """
    text = clean_model_name(" ".join(typed.split()))
    provider, name = parse_model(text)
    if name != text:  # it said which provider
        models = [m for m in models if parse_model(m.spec)[0] == provider]
    whole = [m for m in models if model_key(parse_model(m.spec)[1]) == model_key(name)]
    whole = whole or [m for m in models if _spaced(m.name) == _spaced(name)]
    if whole:
        return whole[:1]
    words = name.casefold().split()
    return [m for m in models if words and all(w in f"{m.spec} {m.name}".casefold() for w in words)]


def in_memory(typed: str, cfg: dict, *, shown: list[str] | None = None) -> str:
    """The model that *typed* means of those in memory, which can be one that nobody chats with."""
    inside = terminal_models.engines(cfg).inside()
    number = _number(typed)
    if number is not None:
        return _row(number, shown if shown is not None else inside)
    if not inside or parse_model(typed)[0] in CLOUD:
        return typed  # `Engines.unload` says what about it
    found = find(typed, [Model(spec, display_name(spec)) for spec in inside])
    if len(found) == 1:
        return found[0].spec
    raise Unusable(
        f"'{typed}' fits more than one model in memory." if found else f"{typed} isn't in memory.",
        in_chat=_names(found or [Model(spec, display_name(spec)) for spec in inside], "in memory"),
    )


def _number(typed: str) -> int | None:
    text = typed.strip().removeprefix("#")
    return int(text) if text.isdecimal() else None


def resolve(
    typed: str,
    cfg: dict,
    *,
    shown: list[str] | None = None,
    exact: bool = False,
    wake: bool = True,
) -> Model:
    """The one model *typed* means, with its engine running unless *wake* is off.

    Raises `Unusable` when it means none, or several. *shown* are the specs of the list a number
    refers to; without one it is the list `/models` would show now. A name out of the settings is
    *exact*: with `qwen3:8b` gone, answering with `qwen3:8b-q8_0` instead would be another model
    than the one that was chosen.
    """
    typed = local_models.as_run(typed.strip())
    provider, name = parse_model(typed)
    if provider in CLOUD:
        return _cloud_model(provider, name, cfg, look=not exact)
    number = None if exact else _number(typed)
    if number is not None and shown is not None:
        return resolve(_row(number, shown), cfg, wake=wake)
    if provider == "magnitude":
        if magnitude.executable() is None:
            raise Unusable(
                f"{display_name(typed)} runs with Magnitude, which isn't installed here.",
                in_chat="the Cagentic app sets it up when you download a model that needs it",
            )
        with terminal_models.busy("looking for the model"):
            # Ollama is asked for a second at most, and only because it can have the same model,
            # which would go by the same name.
            on_this_computer(cfg, hurry=True, patience=PATIENCE)
            models, trouble = _magnitudes(local_models.installed(set()), _Here(cfg)), None
            models = [replace(m, name=display_name(m.spec)) for m in models]
    else:
        models, trouble = local(cfg, wake=wake)
    if number is not None:
        listed = [m.spec for m in [*models, *cloud(cfg)[0]] if not m.cant]
        if not listed and trouble:
            raise trouble
        return resolve(_row(number, listed), cfg, wake=wake)
    found = [m for m in find(typed, models) if not exact or same(m.spec, typed)]
    if not found and not exact:
        found = find(typed, cloud(cfg)[0])
    if len(found) > 1:
        found = [m for m in found if not m.cant] or found[:1]
    if len(found) > 1:
        raise Unusable(
            f"'{typed}' fits more than one model.",
            choices=found,
            outside=_names(found, "it could be"),
        )
    if not found:
        raise trouble or _not_installed(typed, models)
    if found[0].cant:
        raise CannotChat(
            f"{found[0].name} can't be used here. {found[0].cant}",
            in_chat=_LIST,
            outside=_names(models, "installed"),
        )
    if wake and parse_model(found[0].spec)[0] == "ollama" and trouble:
        raise trouble  # the list is an earlier one, and nothing runs the model
    if wake and local_models.is_big(found[0].spec):
        _wake_magnitude()
    return found[0]


def for_later(typed: str, cfg: dict) -> tuple[str, str]:
    """What `cagentic setup --model` saves, and what is still missing before it can be used.

    A script can set a computer up before its models are there, so one that isn't is saved as it
    was typed. Raises `CannotChat` for one that will never do.
    """
    try:
        return resolve(typed, cfg, wake=False).spec, ""
    except CannotChat:
        raise
    except Unusable as exc:
        return typed, in_one_line(exc, exc.outside)


def _row(number: int, shown: list[str]) -> str:
    if 1 <= number <= len(shown):
        return shown[number - 1]
    count = f"it has {len(shown)}" if shown else "it's empty"
    raise Unusable(
        f"There is no number {number} in the list: {count}.",
        in_chat=_LIST,
        outside=_names([Model(spec, display_name(spec, shown)) for spec in shown], "installed"),
    )


def _names(models: list[Model], lead: str, limit: int = 6) -> str:
    names = [m.name for m in models if not m.cant]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return f"{lead}: {', '.join(names[:limit])}{more}" if names else "no model is installed"


def _not_installed(typed: str, models: list[Model]) -> Unusable:
    provider, name = parse_model(clean_model_name(typed))
    here = [m.spec for m in models]
    # As it is typed; a file of Hugging Face, which has 80 letters, as the lists call it.
    short = provider == "ollama" and "/" not in name
    message = f"{name if short else display_name(typed, here)} isn't installed."
    # By what it is called and by what is typed for it: "Phi 4 14B" and "phi4:14b".
    names = {
        _spaced(said): m for m in models if not m.cant for said in (m.name, parse_model(m.spec)[1])
    }
    # Wide enough for a slip of the finger, and too narrow to offer 8b for 14b.
    near = difflib.get_close_matches(_spaced(name), names, n=1, cutoff=0.85)
    meant = names[near[0]] if near else None
    if meant:
        message += f" Did you mean {display_name(meant.spec, [typed, *here])}?"
    # A single word is somebody looking for an installed model, unless it names one of Ollama's.
    known = any(name.casefold() == entry["name"] for entry in model_hub.OLLAMA_LIBRARY)
    full = known or ":" in name or "/" in name
    missing = name if provider == "ollama" and full and model_hub.valid_model_name(name) else ""
    return Unusable(
        message,
        missing=missing,
        near=meant.spec if meant else "",
        in_chat=_LIST,
        outside=f"download it with: ollama pull {missing}"
        if missing
        else _names(models, "installed"),
    )


def _cloud_model(provider: str, name: str, cfg: dict, *, look: bool = True) -> Model:
    label = service_name(cfg, provider)
    try:
        client = build_client(cfg, provider)
    except RuntimeError:
        raise Unusable(
            f"{display_name(f'{provider}:{name}')} runs at {label}, and there is no {label} key yet.",
            in_chat=f"add one with /login {provider}",
            outside=f"add one with: cagentic --login {provider}",
        ) from None
    spec = f"{provider}:{name}"
    if look:
        with terminal_models.busy(f"asking {label}"):
            listed = {known.casefold(): known for known in client.list_models()}
        # A provider's newest models aren't always in its list, so an unknown name stays as typed.
        spec = listed.get(spec.casefold(), spec)
    return Model(spec, display_name(spec), group=label)


# ------------------------------------------------------------------------ choosing ----


def _engine_note(pick: dict) -> str:
    """That Magnitude runs a suggestion; for the others it goes without saying how they do."""
    big = local_models.is_big(pick["model"])
    return local_models.fit_words(pick["fit"], True) if big else ""


def _suggested(cfg: dict) -> list[Model]:
    """What the app's "For this PC" page suggests: `Gateway.model_recommendations`."""
    with terminal_models.busy("looking at this computer"):
        machine, context = terminal_models.this_computer(cfg)
        here = on_this_computer(cfg)
        found = model_hub.recommend(machine, context, [*here.ollama, *here.magnitude])
        picks = [p for p in found if not p["have"]]
        limit = 2 - sum(p["role"] == "big" for p in picks)
        known = [str(m["name"]) for m in (*here.ollama, *here.magnitude)]
        known += [p["model"] for p in found]
        picks += local_models.big_picks(machine, limit, context, known)
    facts = hardware.describe(machine, context)["facts"]
    title = f"Suggested for this computer ({', '.join(facts)})" if facts else "Suggested"
    return [
        Model(
            p["model"],
            p.get("title") or p["model"],
            f"about {size_text(p['size'])} · {p['why']}",
            group=title,
            notes=tuple(filter(None, [_engine_note(p)])),
        )
        for p in picks
    ]


def _found(typed: str, cfg: dict) -> list[Model]:
    """Models to download that somebody can mean by *typed*: the top of what the app's search
    shows."""
    machine, context = terminal_models.this_computer(cfg)
    trouble, repos = "", []
    family, _, size = clean_model_name(typed).casefold().partition(":")
    with terminal_models.busy(f"looking for {typed}"):
        families = model_hub.search_library(typed, machine, context)[:4]
        named = model_hub.search_library(family, machine, context) if size else []
        try:
            here = model_hub.Here(machine, context)
            repos = model_hub.find(typed, here=lambda: here)["results"]
        except model_hub.HubError as exc:
            trouble = str(exc)
        local_models.name_engine(repos, machine, context)
        repos = [r for r in repos if not r["cannot_chat"] and r["fit"] not in ("no", "none")]
        cannot_run = _kinds_ollama_cannot_run(repos[:6], cfg)
    if trouble:
        ui.warn(trouble)
    # With the right name and a size that there isn't, as in "qwen3:9b", it is one of its sizes that
    # was meant, or that size of a family with almost the same name.
    its = [(row, s, "") for row in named if row["name"] == family for s in row["about"]]
    others = [row for row in families if not its or row["name"] != family and size in row["about"]]
    picks = [(row, size if size in row["about"] else row["best"], row["desc"]) for row in others]
    found = []
    for row, size, desc in [*its, *picks]:
        size = size or next(iter(row["about"]))
        spec = f"{row['name']}:{size}" if size else row["name"]
        facts = " · ".join(filter(None, [f"about {size_text(row['about'][size])}", desc]))
        notes = tuple(filter(None, [local_models.fit_words(row["fits"][size], False)]))
        found.append(Model(spec, spec, facts, group="Ollama's library", notes=notes))
    for repo in repos[: 3 if its else 6]:
        spec, by = f"hf.co/{repo['id']}", repo["author"]
        facts = f"{by} · {repo['downloads']:,} downloads"
        cannot = repo.get("architecture") in cannot_run
        runs = local_models.fit_words(repo["fit"], repo["big"])
        notes = tuple(filter(None, ["can't run yet" if cannot else runs]))
        found.append(Model(spec, display_name(spec, ()), facts, group="Hugging Face", notes=notes))
    return found


def _kinds_ollama_cannot_run(repos: list[dict], cfg: dict) -> set[str]:
    """The architectures among *repos* that this Ollama doesn't know. It is asked about each once,
    which takes a moment; a frozen one says nothing, and nothing is said against a model then."""
    client = build_client(cfg, "ollama")
    kinds = {
        kind
        for repo in repos
        if model_hub.is_kind(kind := str(repo.get("architecture") or ""))
        and not magnitude.suits(kind, repo["id"])
    }
    late = ollama_support.Asking(lambda: client, lambda: True).about(kinds, patience=3.0)
    if late:
        return set()
    return {kind for kind in kinds if ollama_support.can_run(client, kind, ask=False) is False}


def _which(question: str, default: str = "") -> str:
    """The answer to "Number or name", where the chat's commands don't work.

    "quit" was looked up as a model, and then Hugging Face's models of that name were offered.
    """
    from .prompt import LEAVE_WORDS

    while True:
        answer = terminal_models.ask(question, default)
        if answer.casefold().removeprefix("/") in {*LEAVE_WORDS, "q", "bye"}:
            raise KeyboardInterrupt
        if not answer.startswith("/"):
            return answer
        ui.meta(f"{answer.split()[0]} is a command, not a model; Ctrl+C leaves this question")


def _pick_download(typed: str, cfg: dict) -> str:
    """Ask which model to download, of those that *typed* finds or that suit this computer."""
    offers = _found(typed, cfg) if typed else _suggested(cfg)
    if not offers:
        why = "nothing like that was found" if typed else "what suits this computer best is here"
        ui.meta(f"{why}; /pull with a few words searches, like: qwen coder")
        return ""
    print()
    ui.heading("Download a model")
    shown = show(offers)
    print()
    ui.meta("or any other name from ollama.com/library or huggingface.co")
    typed = _which("Number or name to download")
    number = _number(typed)
    try:
        return typed if number is None else _row(number, shown)
    except Unusable as exc:
        ui.warn(str(exc))
        return ""


def fetch(typed: str, cfg: dict, *, ask: bool = True) -> str:
    """Download what *typed* means, and answer the name it can be used by now, or "".

    Words that are no name, and a name that leads nowhere, lead to a list of what they can have
    meant. *ask* as for `Engines.fetch`. Ctrl+C and Ctrl+D go through to the caller.
    """
    while typed:
        if " " in clean_model_name(typed):
            typed, ask = _pick_download(typed, cfg), False
            continue
        try:
            return terminal_models.engines(cfg).fetch(typed, ask=ask)
        except terminal_models.NoSuchModel as exc:
            ui.warn(str(exc))
            typed, ask = _pick_download(typed, cfg), False
    return ""


def pull(typed: str, cfg: dict) -> Model | None:
    """What `/pull` does: `fetch`, where no name at all is one of the models that suit this
    computer. Answers the model when it can be used now."""
    if not local_models.is_big(typed):
        # A download waits for an Ollama that went away. One that isn't there is said.
        trouble = local(cfg, wake=True)[1]
        if trouble:
            ui.warn(str(trouble))
            if trouble.in_chat:
                ui.meta(trouble.in_chat)
            return None
    fetched = fetch(typed or _pick_download("", cfg), cfg, ask=False)
    if not fetched:
        return None
    try:
        return resolve(fetched, cfg, exact=True, wake=False)
    except Unusable as exc:  # what a model is for is only known for sure once it is here
        ui.warn(str(exc))
        return None


def choose(
    cfg: dict,
    *,
    current: str = "",
    among: list[Model] | None = None,
    trouble: Unusable | None = None,
    first: bool = False,
    near: str = "",
    numbers: list[str] | None = None,
) -> Model:
    """Ask which model to use until the answer is one that can be talked to.

    *current* is the one marked in the list and taken on Enter, *near* the one that a slip most
    likely meant, which Enter takes first. *among* are the few to list when the name already given
    fits those, and *trouble* is why Ollama has none to add. On a *first* start
    with just one model there is nothing to ask. *numbers* takes in what each number on the screen
    stands for. Raises `Unusable` when there is nothing to choose from; Ctrl+C and Ctrl+D go through
    to the caller.
    """
    from . import desktop

    models = among or []
    refused: list[Unusable] = []
    if not among:
        if trouble:
            models = _magnitudes(local_models.installed(set()), _Here(cfg))
        else:
            models, trouble = local(cfg, wake=True)
        clouds, refused = cloud(cfg)
        models += clouds
    usable = [m for m in models if not m.cant]
    if not usable and trouble:
        raise trouble
    if first and len(usable) == 1:
        if local_models.is_big(usable[0].spec):
            _wake_magnitude()
        ui.info(f"Using {usable[0].name}, the only model here.")
        return usable[0]
    print()
    ui.heading("Choose a model")
    for exc in [trouble, *refused] if trouble else refused:
        ui.warn(str(exc))
    offers = [] if usable else _suggested(cfg)
    if not usable:
        ui.info("There is no model here to chat with yet, so the first step is a download.")
    shown = show([*models, *offers], current, cfg)
    print()
    default = ""
    if usable:
        start = near if near in shown else ""
        start = start or next((s for s in shown if current and same(s, current)), "")
        start = start or desktop.pick_installed_model([m.row for m in usable if m.row]) or shown[0]
        default = str(shown.index(start) + 1)
        ui.meta("or type another model's name, like qwen3:8b, to download it")
    else:
        ui.meta("or any other name from ollama.com/library or huggingface.co")
    label = "Number or name" if usable else "Number or name to download"
    while True:
        if numbers is not None:
            numbers[:] = shown
        answer = _which(label, default) or default
        if not answer:
            ui.meta("type one of the numbers, or Ctrl+C to leave")
            continue
        try:
            return resolve(answer, cfg, shown=shown)
        except Unusable as exc:
            missing, number = exc.missing, _number(answer)
            if offers and not (exc.choices or exc.asked) and (missing or number is None):
                missing = missing or answer  # nothing is here, so it is a download or a search
            else:
                ui.warn(str(exc))
            if exc.choices:
                shown, default = show(exc.choices, current, cfg), ""
                print()
            elif exc.near in shown:
                default = str(shown.index(exc.near) + 1)  # Enter is a yes to "Did you mean"
            elif not missing and exc.outside and number is None:  # the list stands above
                ui.meta(exc.outside)
        # Asked for a download, a name is an answer. Asked for a model, it may be a slip.
        fetched = missing and fetch(missing, cfg, ask=not offers)
        if fetched:
            try:
                return resolve(fetched, cfg)
            except Unusable as exc:
                ui.warn(str(exc))


def project_model(workspace: Path) -> str:
    """The model a project's own settings name, or "".

    Its `settings.json` is committed and arrives with `git clone`, so it may not send a chat that
    runs on this computer to a cloud provider. Only the person's own `settings.local.json` may.
    """
    from .permissions import project_settings

    named = ""
    for filename, data in project_settings(workspace):
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            continue
        if parse_model(model.strip())[0] in CLOUD and not filename.endswith(".local.json"):
            continue
        named = model.strip()
    return named


def prepare(
    cfg: dict, *, named: str = "", project: str = "", ask: bool = False
) -> tuple[str, bool]:
    """The model a run starts with, its engine running, and whether it was chosen just now.

    *named* is what this run asked for (`-m`, CAGENTIC_MODEL) and *project* what the project's
    settings name; otherwise it is the saved one. When it can't be used, *ask* leads to the
    question which one to use instead, and without it `Unusable` says what is wrong.
    """
    raw = cfg.get("model")
    saved = raw.strip() if isinstance(raw, str) else ""
    if project and not named:
        try:
            model = resolve(project, cfg, exact=True)
            if ask and not (saved and same(model.spec, saved)):
                ui.meta(f"this project uses {model.name}")
            return model.spec, False
        except Unusable as exc:
            if ask or not saved:
                ui.warn(f"This project is set to {project}. {exc}")
    among, trouble, near = None, None, ""
    if named or saved:
        try:
            return resolve(named or saved, cfg, exact=not named).spec, False
        except Unusable as exc:
            if not named and exc.missing:
                exc.args = (f"{exc} It's the one in your settings.",)
            if not ask:
                raise
            if exc.asked:
                trouble = exc  # said beside what there is to choose from without that engine
            else:
                ui.warn(str(exc))
                if parse_model(named or saved)[0] in CLOUD:  # no answer to what is asked next
                    ui.meta(exc.outside)
            among, near = exc.choices, exc.near
    elif not ask:
        raise Unusable(
            "No model is chosen yet.",
            outside="choose one with: cagentic --setup, or name one with -m",
        )
    first = not (named or saved)
    return choose(cfg, among=among, trouble=trouble, first=first, near=near).spec, not named
