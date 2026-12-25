"""The models the terminal offers, and what it makes of the name somebody types.

The desktop app has a menu and a dialog for this, the terminal a numbered list and a name. That
name used to be read in five ways: `/model`, `-m`, `--setup`, `--doctor` and the question at the
first start each had their own idea of what was installed. They all come here now, and what they
show is what the app shows: Ollama's and Magnitude's models as one list, under the same names,
and after them a cloud provider's once there is a key for it.

The trades made here:

  * **Nothing is remembered.** The list is asked for whenever it is looked at, because the app
    beside this terminal may have downloaded or deleted a model a second ago, and Ollama answers
    in milliseconds. Only a cloud provider's list travels over the internet, so it is left alone
    until a name isn't found on this computer.
  * **Looking starts nothing.** Magnitude is started when one of its models is chosen. Until then
    the list has what it had when it last ran.
  * **What can't chat is explained, not offered.** An embedding model, or a file this Ollama can't
    run, gets no number, and naming it gets a sentence. It used to be a choice like any other
    whose every message failed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import local_models, ollama_support, ui
from .model_hub import clean_model_name
from .model_memory import model_key
from .ollama_client import OllamaError, can_chat
from .providers import build_client, parse_model

_LIST = "/models shows what there is"
LOCAL = "On this computer"
CLOUD = {"openai": "OpenAI", "anthropic": "Anthropic"}


@dataclass(frozen=True)
class Model:
    spec: str  # what `-m` and `/model` take, and what is saved
    name: str  # what the app calls it
    facts: str = ""  # "unsloth · 0.6B · Q4_K_M · 397 MB"
    group: str = LOCAL
    cant: str = ""  # why it can't be talked to, "" when it can


class Unusable(Exception):
    """Why a name didn't lead to a model, as a sentence for a person.

    `choices` holds the models it could have meant. `in_chat` and `outside` say what to do next,
    because a slash command can't be typed at the shell's prompt, nor an option in the chat.
    """

    def __init__(
        self,
        message: str,
        *,
        choices: list[Model] | None = None,
        in_chat: str = "",
        outside: str = "",
    ) -> None:
        super().__init__(message)
        self.choices = choices or []
        self.in_chat = in_chat
        self.outside = outside or in_chat


def display_name(spec: str) -> str:
    """What the app calls a model: "Qwen3-0.6B" for `hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M`."""
    from .gateway import model_display_name

    return model_display_name(spec)[0]


def size_text(size: int) -> str:
    """A download's size the way the app's model menu writes it (`mmSize` in app.js)."""
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    return f"{size / 1e6:.0f} MB" if size >= 1e6 else ""


def same(spec: str, other: str) -> bool:
    """Whether two spellings are one model: `qwen3`, `QWEN3:latest` and `ollama:qwen3` are."""
    (provider, name), (theirs, their_name) = parse_model(spec), parse_model(other)
    return provider == theirs and model_key(name) == model_key(their_name)


# ------------------------------------------------------------------------- the list ----


def _model(
    spec: str, params: str, quant: str, size: int, *, where: str = "", cant: str = ""
) -> Model:
    from .gateway import model_display_name

    name, owner = model_display_name(spec)
    facts = [owner, params, quant, size_text(size), where]
    return Model(spec, name, " · ".join(fact for fact in facts if fact), cant=cant)


def local(cfg: dict, client: Any = None) -> tuple[list[Model], str]:
    """What is on this computer, in the app's order, and "" or why Ollama didn't answer."""
    client = client or build_client(cfg, "ollama")
    problem = ""
    try:
        rows = client.list_models_detailed()
    except (OllamaError, AttributeError) as exc:  # AttributeError: JSON that isn't Ollama's
        rows, problem = [], ollama_problem(str(getattr(client, "host", "")), exc)
    models = [
        _model(m["name"], m["params"], m["quant"], m["size"], cant=m["unsupported"])
        for m in local_models.installed({str(row["name"]) for row in rows})
    ]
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
            )
        )
    return models, problem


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


def ollama_problem(host: str, exc: Exception) -> str:
    """Why Ollama's list didn't come, without the exception's own words."""
    import requests

    cause = exc.__cause__
    if isinstance(cause, requests.Timeout):
        return f"Ollama didn't answer in time at {host}."
    if isinstance(cause, requests.HTTPError):
        status = getattr(cause.response, "status_code", 0)
        return f"Ollama answered with an error ({status}) at {host}."
    if isinstance(cause, ValueError) or isinstance(exc, AttributeError):
        return f"Something other than Ollama answers at {host}."
    return f"Ollama isn't running at {host}."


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


def resolve(typed: str, cfg: dict, *, client: Any = None, shown: list[str] | None = None) -> Model:
    """The one model *typed* means. Raises `Unusable` when it means none, or several.

    *client* is an Ollama client that is already set up, and *shown* the specs of the list a number
    refers to; without one it is the list `/models` would show now.
    """
    typed = typed.strip()
    provider, name = parse_model(typed)
    if provider in CLOUD:
        return _cloud_model(provider, name, cfg)
    models, problem = local(cfg, client)
    number = typed.removeprefix("#")
    if number.isdecimal():
        specs = shown
        if specs is None:
            specs = [m.spec for m in [*models, *cloud(cfg)] if not m.cant]
        if not 1 <= int(number) <= len(specs):
            count = f"it has {len(specs)}" if specs else "it's empty"
            raise Unusable(f"There is no number {number} in the list: {count}.", in_chat=_LIST)
        spec = specs[int(number) - 1]
        if parse_model(spec)[0] in CLOUD:
            return _cloud_model(*parse_model(spec), cfg)
        typed = spec
    found = find(typed, models) or find(typed, cloud(cfg))
    if len(found) > 1:
        found = [m for m in found if not m.cant] or found[:1]
    if len(found) > 1:
        raise Unusable(f"'{typed}' fits more than one model.", choices=found)
    if not found:
        raise Unusable(problem or f"'{typed}' isn't installed.", in_chat=_LIST)
    if found[0].cant:
        raise Unusable(f"{found[0].name} can't be used here. {found[0].cant}", in_chat=_LIST)
    return found[0]


def _cloud_model(provider: str, name: str, cfg: dict) -> Model:
    label = CLOUD[provider]
    try:
        client = build_client(cfg, provider)
    except RuntimeError:
        raise Unusable(
            f"{name} runs at {label}, and there is no {label} key yet.",
            in_chat=f"add one with /login {provider}",
            outside=f"add one with: cagentic --login {provider}",
        ) from None
    listed = {spec.casefold(): spec for spec in client.list_models()}
    # A provider's newest models aren't always in its list, so an unknown name is taken as typed.
    spec = listed.get(f"{provider}:{name}".casefold(), f"{provider}:{name}")
    return Model(spec, parse_model(spec)[1], group=label)
