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
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import hardware, local_models, magnitude, model_hub, ollama_support, terminal_models, ui
from .model_hub import clean_model_name
from .model_memory import model_key
from .ollama_client import OllamaError, can_chat
from .providers import build_client, parse_model
from .terminal_models import display_name, size_text

_LIST = "/models shows what there is"
LOCAL = "On this computer"
CLOUD = {"openai": "OpenAI", "anthropic": "Anthropic"}
START_SECONDS = 25.0  # what the desktop app gives an Ollama it has started


@dataclass(frozen=True)
class Model:
    spec: str  # what `-m` and `/model` take, and what is saved
    name: str  # what the app calls it
    facts: str = ""  # "unsloth · 0.6B · Q4_K_M · 397 MB"
    group: str = LOCAL
    cant: str = ""  # why it can't be talked to, "" when it can
    row: dict = field(default_factory=dict, compare=False)  # what Ollama's own list says of it


class Unusable(Exception):
    """Why a name didn't lead to a model, as a sentence for a person.

    `choices` holds the models it could have meant, and `missing` the name of one that isn't here
    but may be downloadable. `in_chat` and `outside` say what to do next, because a slash command
    can't be typed at the shell's prompt, nor an option in the chat.
    """

    def __init__(
        self,
        message: str,
        *,
        choices: list[Model] | None = None,
        missing: str = "",
        in_chat: str = "",
        outside: str = "",
    ) -> None:
        super().__init__(message)
        self.choices = choices or []
        self.missing = missing
        self.in_chat = in_chat
        self.outside = outside or in_chat


def same(spec: str, other: str) -> bool:
    """Whether two spellings are one model: `qwen3`, `QWEN3:latest` and `ollama:qwen3` are."""
    (provider, name), (theirs, their_name) = parse_model(spec), parse_model(other)
    return provider == theirs and model_key(name) == model_key(their_name)


# ------------------------------------------------------------------------- the list ----


def _model(
    spec: str,
    params: str,
    quant: str,
    size: int,
    *,
    where: str = "",
    cant: str = "",
    row: dict | None = None,
) -> Model:
    from .gateway import model_display_name

    name, owner = model_display_name(spec)
    facts = [owner, params, quant, size_text(size), where]
    return Model(spec, name, " · ".join(fact for fact in facts if fact), cant=cant, row=row or {})


def _magnitudes(ollama_names: set[str]) -> list[Model]:
    return [
        _model(m["name"], m["params"], m["quant"], m["size"], cant=m["unsupported"])
        for m in local_models.installed(ollama_names)
    ]


def local(
    cfg: dict, client: Any = None, *, wake: bool = False
) -> tuple[list[Model], Unusable | None]:
    """What is on this computer, in the app's order, and why Ollama didn't answer if it didn't.

    With *wake*, an installed Ollama that isn't running is started first.
    """
    client = client or build_client(cfg, "ollama")
    with ui.Spinner("looking for models") as spinner:
        if wake:
            rows, trouble = wake_ollama(client, spinner.set_label)
        else:
            rows, exc = _ollama_rows(client)
            trouble = _ollama_trouble(client, exc) if exc else None
        return _listed(client, rows), trouble


def _listed(client: Any, rows: list[dict]) -> list[Model]:
    models = _magnitudes({str(row["name"]) for row in rows})
    for row in rows:
        raw = row.get("details")
        details: dict = raw if isinstance(raw, dict) else {}
        name = str(row["name"])
        if not can_chat(row):
            cant = "It only makes embeddings, which are for searching, so it can't chat."
        elif name.startswith(("hf.co/", "huggingface.co/")):
            # Ollama's own library only has what Ollama runs, so that isn't asked.
            cant = ollama_support.installed_problem(client, name, str(details.get("family") or ""))
        else:
            cant = ""
        models.append(
            _model(
                name,
                str(details.get("parameter_size") or ""),
                str(details.get("quantization_level") or ""),
                int(row.get("size") or 0),
                where="runs on Ollama's servers" if row.get("remote_host") else "",
                cant=cant,
                row=row,
            )
        )
    return models


def cloud(cfg: dict) -> list[Model]:
    """The models of every provider there is a key for."""
    models = []
    for provider, label in CLOUD.items():
        try:
            listed = build_client(cfg, provider).list_models()
        except RuntimeError:  # no key
            continue
        models += [Model(spec, parse_model(spec)[1], group=label) for spec in listed]
    return models


def show(models: list[Model], current: str = "") -> list[str]:
    """Print the numbered list, grouped as in the app's menu, and below it what can't be chosen.

    Answers the specs in the order shown, so that a number keeps meaning the row it stood beside.
    """
    columns = ui.width()
    unfit = [m for m in models if m.cant]
    models = [m for m in models if not m.cant]
    # Facts sit beside the names while the longest name leaves them room, else below.
    longest = max((ui._vlen(m.name) for m in models), default=0)
    room = max((ui._vlen(m.facts) for m in models), default=0) + 12
    beside = longest + room + 9 <= columns
    group = ""
    for number, model in enumerate(models, 1):
        if model.group != group:
            group = model.group
            print()
            print("  " + ui.color(group, ui.MUTED))
        used = bool(current) and same(model.spec, current)
        facts = " · ".join(filter(None, [model.facts, "current" if used else ""]))
        lead = ui.color("●" if used else " ", ui.GLOW) + ui.color(f" {number:>2}  ", ui.DUSK)
        name = ui.truncate(ui.single_line(model.name), max(1, columns - 9))
        if beside and facts:
            name = ui._pad(name, longest)
            print(f"  {lead}{ui.color(name, ui.SURFACE)}  {ui.color(facts, ui.MUTED)}")
            continue
        print(f"  {lead}{ui.color(name, ui.SURFACE)}")
        for line in ui._wrap_visible(facts, max(1, columns - 10)) if facts else []:
            print("        " + ui.color(line, ui.MUTED))
    if unfit:
        print()
    for model in unfit:
        ui.meta(f"not in the list: {model.name}. {model.cant}")
    return [m.spec for m in models]


# ---------------------------------------------------------------- getting an engine going ----


def _ollama_rows(client: Any) -> tuple[list[dict], Exception | None]:
    try:
        return client.list_models_detailed(), None
    except (OllamaError, AttributeError) as exc:  # AttributeError: JSON that isn't Ollama's
        return [], exc


def _ollama_trouble(client: Any, exc: Exception) -> Unusable:
    """Why Ollama's list didn't come, without the exception's own words."""
    import requests

    host = str(getattr(client, "host", ""))

    def wrong_address(message: str) -> Unusable:
        return Unusable(
            message,
            in_chat="is that address right? /host changes it",
            outside="is that address right? It comes from --host, OLLAMA_HOST or your settings",
        )

    cause = exc.__cause__
    if isinstance(cause, requests.exceptions.SSLError):
        return wrong_address(f"A secure connection to {host} couldn't be made.")
    if isinstance(cause, requests.Timeout) and not isinstance(cause, requests.ConnectTimeout):
        return Unusable(
            f"Ollama didn't answer in time at {host}.",
            in_chat="it may be busy; try again in a minute, or restart Ollama",
        )
    if isinstance(cause, requests.HTTPError):
        status = getattr(cause.response, "status_code", 0)
        return Unusable(
            f"Ollama answered with an error ({status}) at {host}.",
            in_chat="restart Ollama, then try again",
        )
    if isinstance(cause, ValueError) or isinstance(exc, AttributeError):
        return wrong_address(f"Something other than Ollama answers at {host}.")
    return wrong_address(f"Ollama isn't running at {host}.")


def _is_a_service() -> bool:
    """Whether Ollama is set up as a Linux service, the way its installer does it.

    That one runs as a user of its own and keeps the models in that user's folder. Started from
    here instead, Ollama would answer with an empty list.
    """
    folders = ("/etc/systemd/system", "/usr/lib/systemd/system", "/lib/systemd/system")
    return sys.platform.startswith("linux") and any(
        Path(folder, "ollama.service").exists() for folder in folders
    )


def wake_ollama(
    client: Any, say: Callable[[str], None] = lambda _what: None
) -> tuple[list[dict], Unusable | None]:
    """Ollama's list, starting it when it is installed here but idle, or what is wrong.

    The app does this when it opens. The terminal waited ten seconds for it to happen by itself
    and then asked "Is `ollama serve` running?". *say* is told when it takes longer than a look.
    """
    import requests

    from . import desktop

    rows, exc = _ollama_rows(client)
    if exc is None:
        return rows, None
    silent = isinstance(exc.__cause__, requests.ConnectionError) and not isinstance(
        exc.__cause__, (requests.Timeout, requests.exceptions.SSLError)
    )
    if not silent or not desktop._is_local_host(str(getattr(client, "host", ""))):
        return [], _ollama_trouble(client, exc)
    service, command = _is_a_service(), desktop.ollama_launch_command()
    if not service and not command:
        page = desktop.OLLAMA_DOWNLOAD_URL
        return [], Unusable(
            "Ollama, which runs models on this computer, isn't installed.",
            in_chat=f"get it at {page}, then try again",
            outside=f"get it at {page}, then run this again. For a cloud model instead: "
            "cagentic --login openai (or anthropic)",
        )
    say("starting Ollama")
    # A service comes up by itself with the computer, which may be happening right now.
    if service or desktop.start_ollama(command or []):
        end = time.monotonic() + (5.0 if service else START_SECONDS)
        while time.monotonic() < end:
            time.sleep(0.5)
            rows, exc = _ollama_rows(client)
            if exc is None:
                return rows, None
    if service:
        return [], Unusable(
            "Ollama is installed, but its service isn't running.",
            in_chat="start it with: sudo systemctl start ollama",
        )
    return [], Unusable(
        "Ollama is installed, but it didn't start.",
        in_chat="open it yourself, then try again",
        outside="open it yourself, then run this again",
    )


def _wake_magnitude(model: Model) -> None:
    with ui.Spinner("starting Magnitude, which runs this model"):
        running = magnitude.engine.ensure()
    if not running:
        raise Unusable(
            f"Magnitude, which runs {model.name}, didn't start.",
            in_chat="try again in a minute, or pick another model",
        )


# --------------------------------------------------------------------- naming one ----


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
    if whole:
        return whole[:1]
    words = name.casefold().split()
    return [m for m in models if words and all(w in f"{m.spec} {m.name}".casefold() for w in words)]


def _number(typed: str) -> int | None:
    text = typed.strip().removeprefix("#")
    return int(text) if text.isdecimal() else None


def resolve(
    typed: str,
    cfg: dict,
    *,
    client: Any = None,
    shown: list[str] | None = None,
    exact: bool = False,
    wake: bool = True,
) -> Model:
    """The one model *typed* means, with its engine running unless *wake* is off.

    Raises `Unusable` when it means none, or several. *client* is an Ollama client that is already
    set up, and *shown* the specs of the list a number refers to; without one it is the list
    `/models` would show now. A name out of the settings is *exact*: with `qwen3:8b` gone, answering
    with `qwen3:8b-q8_0` instead would be another model than the one that was chosen.
    """
    typed = typed.strip()
    provider, name = parse_model(typed)
    if provider in CLOUD:
        return _cloud_model(provider, name, cfg, look=not exact)
    client = client or build_client(cfg, "ollama")
    number = None if exact else _number(typed)
    if number is not None and shown is not None:
        return resolve(_row(number, shown), cfg, client=client, wake=wake)
    if provider == "magnitude":
        if magnitude.executable() is None:
            raise Unusable(
                f"{display_name(typed)} runs with Magnitude, which isn't installed here.",
                in_chat="the Cagentic app sets it up when you download a model that needs it",
            )
        # Ollama isn't asked: on Windows a refused connection to it takes seconds.
        with ui.Spinner("looking for the model"):
            models, trouble = _magnitudes(set()), None
    else:
        models, trouble = local(cfg, client, wake=wake)
    if number is not None:
        listed = [m.spec for m in [*models, *_clouds(cfg)] if not m.cant]
        if not listed and trouble:
            raise trouble
        return resolve(_row(number, listed), cfg, client=client, wake=wake)
    found = [m for m in find(typed, models) if not exact or same(m.spec, typed)]
    if not found and not exact:
        found = find(typed, _clouds(cfg))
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
        raise Unusable(f"{found[0].name} can't be used here. {found[0].cant}", in_chat=_LIST)
    if wake and local_models.is_big(found[0].spec):
        _wake_magnitude(found[0])
    return found[0]


def _row(number: int, shown: list[str]) -> str:
    if 1 <= number <= len(shown):
        return shown[number - 1]
    count = f"it has {len(shown)}" if shown else "it's empty"
    raise Unusable(f"There is no number {number} in the list: {count}.", in_chat=_LIST)


def _names(models: list[Model], lead: str, limit: int = 6) -> str:
    names = [m.name for m in models if not m.cant]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return f"{lead}: {', '.join(names[:limit])}{more}" if names else "no model is installed"


def _not_installed(typed: str, models: list[Model]) -> Unusable:
    provider, name = parse_model(clean_model_name(typed))
    message = f"{name if provider == 'ollama' else display_name(typed)} isn't installed."
    # Wide enough for a slip of the finger, and too narrow to offer 8b for 14b.
    names = {m.name.casefold(): m.name for m in models if not m.cant}
    near = difflib.get_close_matches(name.casefold(), names, n=1, cutoff=0.85)
    if near:
        message += f" Did you mean {names[near[0]]}?"
    # A single word is somebody looking for an installed model, unless it names one of Ollama's.
    known = any(name.casefold() == entry["name"] for entry in model_hub.OLLAMA_LIBRARY)
    full = known or ":" in name or "/" in name
    missing = name if provider == "ollama" and full and model_hub.valid_model_name(name) else ""
    return Unusable(
        message,
        missing=missing,
        in_chat=_LIST,
        outside=f"download it with: ollama pull {missing}"
        if missing
        else _names(models, "installed"),
    )


def _clouds(cfg: dict) -> list[Model]:
    with ui.Spinner("looking at your cloud providers"):
        return cloud(cfg)


def _cloud_model(provider: str, name: str, cfg: dict, *, look: bool = True) -> Model:
    label = CLOUD[provider]
    try:
        client = build_client(cfg, provider)
    except RuntimeError:
        raise Unusable(
            f"{name} runs at {label}, and there is no {label} key yet.",
            in_chat=f"add one with /login {provider}",
            outside=f"add one with: cagentic --login {provider}",
        ) from None
    spec = f"{provider}:{name}"
    if look:
        with ui.Spinner(f"asking {label}"):
            listed = {known.casefold(): known for known in client.list_models()}
        # A provider's newest models aren't always in its list, so an unknown name stays as typed.
        spec = listed.get(spec.casefold(), spec)
    return Model(spec, parse_model(spec)[1], group=label)


# ------------------------------------------------------------------------ choosing ----


def _suggested() -> list[Model]:
    """What the app's "For this PC" page suggests, for a computer without models."""
    with ui.Spinner("looking at this computer"):
        machine = hardware.detect()
    facts = hardware.describe(machine)["facts"]
    title = f"Suggested for this computer ({', '.join(facts)})" if facts else "Suggested"
    return [
        Model(p["model"], p["model"], f"about {size_text(p['size'])} · {p['why']}", group=title)
        for p in model_hub.recommend(machine)
    ]


def choose(
    cfg: dict,
    *,
    current: str = "",
    among: list[Model] | None = None,
    client: Any = None,
    first: bool = False,
) -> Model:
    """Ask which model to use until the answer is one that can be talked to.

    *current* is the one marked in the list and taken on Enter, and *among* the few to list when
    the name already given fits those. On a *first* start with just one model there is nothing to
    ask. Raises `Unusable` when there is nothing to choose from; Ctrl+C and Ctrl+D go through to
    the caller.
    """
    from . import desktop

    client = client or build_client(cfg, "ollama")
    trouble = None
    models = among or []
    if not among:
        models, trouble = local(cfg, client, wake=True)
        models += _clouds(cfg)
    usable = [m for m in models if not m.cant]
    if not usable and trouble:
        raise trouble
    if first and len(usable) == 1:
        if local_models.is_big(usable[0].spec):
            _wake_magnitude(usable[0])
        ui.info(f"Using {usable[0].name}, the only model here.")
        return usable[0]
    print()
    ui.heading("Choose a model")
    if trouble:
        ui.warn(str(trouble))
    offers = [] if usable else _suggested()
    if not usable:
        ui.info("There is no model here to chat with yet, so the first step is a download.")
    shown = show([*models, *offers], current)
    print()
    default = ""
    if usable:
        start = next((s for s in shown if current and same(s, current)), "")
        start = start or desktop.pick_installed_model([m.row for m in usable if m.row]) or shown[0]
        default = str(shown.index(start) + 1)
        ui.meta("or type another model's name, like qwen3:8b, to download it")
    else:
        ui.meta("or any other name from ollama.com/library or huggingface.co")
    label = "Number or name" if usable else "Number or name to download"
    while True:
        answer = ui.input_prompt(label, default).strip() or default
        if not answer:
            ui.meta("type one of the numbers, or Ctrl+C to leave")
            continue
        try:
            return resolve(answer, cfg, client=client, shown=shown)
        except Unusable as exc:
            missing = exc.missing
            if not (offers and missing):
                ui.warn(str(exc))
            if exc.choices:
                shown, default = show(exc.choices, current), ""
                print()
            elif not missing and exc.outside:
                ui.meta(exc.outside)
        # Asked for a download, a name is an answer. Asked for a model, it may be a slip.
        if missing and (
            terminal_models.engines(cfg).download(missing)
            if offers
            else terminal_models.offer_download(missing, cfg)
        ):
            return resolve(missing, cfg, client=client)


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
    among = None
    if named or saved:
        try:
            return resolve(named or saved, cfg, exact=not named).spec, False
        except Unusable as exc:
            if not named and exc.missing:
                exc.args = (f"{exc} It's the one in your settings.",)
            if not ask:
                raise
            ui.warn(str(exc))
            among = exc.choices
    elif not ask:
        raise Unusable(
            "No model is chosen yet.",
            outside="choose one with: cagentic --setup, or name one with -m",
        )
    return choose(cfg, among=among, first=not (named or saved)).spec, not named
