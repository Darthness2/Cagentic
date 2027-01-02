"""Run an Ollama model without the part of it that looks at pictures, until a chat has one.

A model that sees pictures comes as two files, the model and a smaller one that turns a picture into
something it can read. Ollama loads both, whatever is asked. For Muse Glimmer 1.5 30B the second is
3.9 GB beside a model of 10.7, and on a card of 16 GB that is the difference between all of it on the
card and some layers on the processor. Ollama has no switch for that (0.40.25). What it does have is
its create call: a second entry that names the first file only. Both share that file, so the entry
takes up no room on the disk, is there in a moment, and nothing is downloaded again.

With `ollama.pictures_on_demand` on, a request goes to that entry (the "copy" here) until a picture
is among its messages. The trades:

  * **Nobody else in Cagentic knows of it.** `OllamaClient` puts its name into a request at the very
    last moment, and back into the model's own name in everything Ollama lists. Two names for one
    model would have to be explained in the lists, for a delete, for what is in memory and for each
    saved chat. `ollama list` does show it, which is why its name says what it is.
  * **A picture means a load.** The chat's first one brings the model in again, whole. It stays so
    for as long as that chat goes on, and a message in a chat without any changes it back.
  * **The file stays for as long as the copy does,** so a copy goes with its model: when Cagentic
    deletes that, or finds that somebody else has.
  * **None for a model that Magnitude runs** (`local_models.take_over`). It lists a file once, and once
    there was a copy, by the copy's name and as a model that can't see pictures (0.3.60).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

_log = logging.getLogger(__name__)

NAME = "cagentic-without-pictures"  # never change it: copies made by older versions are found by it
_TRY_AGAIN = 60.0

_lock = threading.Lock()  # what is noted below
_making = threading.Lock()  # one copy at a time, or two requests make the same one
# By server: what it listed last, {beginning of the digest: row}, its models and the copies of them.
_MODELS: dict[str, dict[str, dict]] = {}
_COPIES: dict[str, dict[str, dict]] = {}
# Models that there can be no copy of, by server and digest: made in one file, or refused.
_WHOLE: set[tuple[str, str]] = set()
# The models whose chat has a picture.
_WANTED: set[tuple[str, str]] = set()
_cleaned: dict[str, float] = {}  # by server, when copies without a model were last deleted


def _nothing() -> set[str]:
    return set()


# The models of Ollama's that another engine runs, by `model_key`. `local_models` says which.
run_elsewhere: Callable[[], set[str]] = _nothing


def is_copy(name: Any) -> bool:
    return str(name).startswith(NAME)


def _mark(digest: Any) -> str:
    return str(digest or "").removeprefix("sha256:")[:16]


def _named(mark: str) -> str:
    return f"{NAME}:{mark}"


def sort_out(client: Any, host: str, rows: list[dict]) -> list[dict]:
    """What `/api/tags` lists, without the copies. With the setting on, each model that has one
    says in `loads_size` how much of it comes into memory, and who has none yet gets one."""
    models = {_mark(m.get("digest")): m for m in rows if not is_copy(m["name"])}
    copies = {str(m["name"]).partition(":")[2]: m for m in rows if is_copy(m["name"])}
    with _lock:
        _MODELS[host], _COPIES[host] = models, copies
    rows = [m for m in rows if not is_copy(m["name"])]
    lost = [m for m in copies if m not in models or _is_elsewhere(models[m])]
    missing: list[str] = []
    if client.pictures_on_demand:
        for m in rows:
            copy = copies.get(_mark(m.get("digest")))
            if copy:
                m["loads_size"] = copy.get("size") or 0
            elif _may_have_one(host, m):
                missing.append(str(m["name"]))
    if lost and time.monotonic() - _cleaned.get(host, float("-inf")) < _TRY_AGAIN:
        lost = []
    if lost:
        _cleaned[host] = time.monotonic()
    if lost or missing:
        threading.Thread(
            target=_look_after, args=(client, host, lost, missing), name="picture-part", daemon=True
        ).start()
    return rows


def loads_size(row: dict) -> int:
    """How many bytes of an installed model come into memory: all of its files, or `sort_out`'s."""
    return int(row.get("loads_size") or row.get("size") or 0)


def prepare(client: Any) -> None:
    """Have a copy of every model that can have one, for a setting that was just turned on."""
    from .ollama_client import OllamaError

    try:
        rows = client.list_models_detailed()
    except OllamaError:
        return  # each is made when it is first asked for
    for m in rows if client.pictures_on_demand else []:
        if _may_have_one(client.host, m):
            copy_of(client, str(m["name"]))


def _look_after(client: Any, host: str, lost: list[str], missing: list[str]) -> None:
    from .ollama_client import OllamaError

    for mark in lost:
        try:
            client.remove(_named(mark), host)
        except OllamaError as exc:
            _log.info("could not delete a copy whose model is gone: %s", exc)
    for name in missing:
        copy_of(client, name)


def _is_elsewhere(m: dict) -> bool:
    from .ollama_client import model_key

    return model_key(str(m["name"])) in run_elsewhere()


def _may_have_one(host: str, m: dict) -> bool:
    if _is_elsewhere(m):
        return False
    can = m.get("capabilities")
    sees = "vision" in can if isinstance(can, list) and can else True
    away = m.get("remote_host") or str(m["name"]).lower().endswith("cloud")
    return bool(sees and m.get("digest") and not away) and (host, _mark(m["digest"])) not in _WHOLE


def _row_of(client: Any, host: str, model: str) -> dict | None:
    """What was listed of *model* last; asked for where nothing was."""
    from .ollama_client import OllamaError, model_key

    for again in (False, True):
        with _lock:
            rows = list(_MODELS.get(host, {}).values())
            names = client.listed_digest(model)
        for m in rows:
            if _mark(m.get("digest")) == _mark(names) or model_key(m["name"]) == model_key(model):
                return m
        if not again:
            try:
                client.list_models_detailed()
            except OllamaError:
                return None
    return None


def copy_of(client: Any, model: str) -> str:
    """The name of *model* without its picture part, made if there is none yet. "" when it can't be
    had: then the model is used as it is, and nobody is told, since all still works."""
    host = client.host
    row = _row_of(client, host, model)
    if row is None or not _may_have_one(host, row):
        return ""
    mark = _mark(row["digest"])
    with _making:
        if mark in _COPIES.get(host, {}):
            return _named(mark)
        if (host, mark) in _WHOLE:
            return ""
        size = _make(client, host, str(row["name"]), _named(mark))
        if size:
            with _lock:
                _COPIES.setdefault(host, {})[mark] = {"name": _named(mark), "size": size}
            return _named(mark)
        if size == 0:
            _WHOLE.add((host, mark))
    return ""


_BLOB = re.compile(r"^FROM .*sha256[-:]([0-9a-f]{64})\"?\s*$", re.MULTILINE)
_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")


def _recipe(shown: dict) -> dict[str, Any] | None:
    """The create call for a model (from `/api/show`) without its picture part. None when it has
    none of its own, or something that wouldn't come along."""
    text = str(shown.get("modelfile") or "")
    files = _BLOB.findall(text)
    if not shown.get("projector_info") or len(files) < 2 or re.search("^ADAPTER ", text, re.M):
        return None
    parts = files[:-1]  # Ollama writes the picture part last; `_make` looks whether that was it
    names = (
        ["model.gguf"]
        if len(parts) == 1
        else [f"model-{n:05d}-of-{len(parts):05d}.gguf" for n in range(1, len(parts) + 1)]
    )
    recipe: dict[str, Any] = {"files": {n: f"sha256:{d}" for n, d in zip(names, parts)}}
    settings: dict[str, Any] = {}
    for line in str(shown.get("parameters") or "").splitlines():
        name, _, raw = line.strip().partition(" ")
        raw = raw.strip()
        value: Any = raw[1:-1] if len(raw) > 1 and raw[0] == raw[-1] == '"' else raw
        if value in ("true", "false"):
            value = value == "true"
        elif raw == value and _NUMBER.fullmatch(raw):
            value = float(raw) if re.search("[.eE]", raw) else int(raw)
        if name == "stop":
            settings.setdefault("stop", []).append(str(value))
        elif name:
            settings[name] = value
    if settings:
        recipe["parameters"] = settings
    # A template in the model's own file comes along with that.
    if shown.get("template") and shown.get("template_source") != "gguf_chat_template":
        recipe["template"] = shown["template"]
    for field in ("system", "messages", "renderer", "parser"):
        if shown.get(field):
            recipe[field] = shown[field]
    return recipe


def _make(client: Any, host: str, model: str, name: str) -> int | None:
    """Make the copy, and look at it. Its size; 0 when there can be none, None to try later."""
    from .ollama_client import OllamaError

    shown = client.show_at(host, model)
    if not shown:
        return None
    recipe = _recipe(shown)
    if recipe is None:
        return 0
    try:
        client.create_from(host, name, recipe)
        made = client.show_at(host, name)
        if not made:
            # Deleted again meanwhile, or no answer. That says nothing about the model, and taken for
            # "there can be no copy" it got none until Cagentic was started again.
            client.remove(name, host)
            return None
        if _is_the_same(shown, made):
            return client.size_at(host, name) or None
        _log.warning("%s without its picture part came out as another model", model)
        client.remove(name, host)
        return 0
    except OllamaError as exc:
        _log.info("%s can't do without its picture part: %s", model, exc)
        return None if getattr(exc, "code", "") == "not_running" else 0


def _is_the_same(shown: dict, made: dict) -> bool:
    """Is that the whole model, and nothing but the pictures gone?"""

    def facts(of: dict) -> tuple:
        info, details = of.get("model_info") or {}, of.get("details") or {}
        return (
            info.get("general.architecture"),
            info.get("general.parameter_count"),
            details.get("parameter_size"),
            of.get("template"),
            of.get("system") or "",
            sorted(str(of.get("parameters") or "").split("\n")),
            {*(of.get("capabilities") or [])} - {"vision"},
        )

    return not made.get("projector_info") and facts(shown) == facts(made)


# ------------------------------------------------------------- which one is asked --


def _key(client: Any, model: str) -> tuple[str, str]:
    from .ollama_client import memory_key

    return client.host, memory_key(client.host, model)


def expect(client: Any, model: str, pictures: bool) -> None:
    """A reply begins in a chat that has *pictures*, or none. What the model is asked besides, such
    as the chat's name, goes by that too: it has no picture, and would bring in the other one."""
    (_WANTED.add if pictures else _WANTED.discard)(_key(client, model))
    if client.pictures_on_demand and not pictures:
        copy_of(client, model)  # there before anybody asks `is_other`


def is_other(client: Any, model: str, without: bool) -> bool:
    """Is what is in memory, *without* its picture part or with it, not what we will ask for?"""
    host = client.host
    with _lock:
        has_copy = _mark(client.listed_digest(model)) in _COPIES.get(host, {})
    wanted = client.pictures_on_demand and has_copy and _key(client, model) not in _WANTED
    return wanted != without


def asked_as(client: Any, model: str, pictures: bool) -> str:
    """The name to ask Ollama for *model* by. It never has both in memory: one and the same file
    with and without another beside it is a model it loads again (tried with 0.40.25)."""
    key = _key(client, model)
    if pictures:
        _WANTED.add(key)
    if client.pictures_on_demand and key not in _WANTED:
        return copy_of(client, model) or model
    return model


def model_of(name: str) -> str:
    """The model that a copy was made of, for who finds the files by themselves. Any other name is
    its own answer."""
    if not is_copy(name):
        return name
    mark = name.partition(":")[2]
    with _lock:
        return next((str(rows[mark]["name"]) for rows in _MODELS.values() if mark in rows), name)


def drop(client: Any, model: str) -> None:
    """Delete the copy of *model*, if there is one. Raises OllamaError."""
    with _making:  # one that was just being made wasn't there yet, and stayed
        name = name_in_memory(client, model)
        if name:
            client.remove(name, client.host)
            with _lock:
                _COPIES.get(client.host, {}).pop(name.partition(":")[2], None)


def forget(host: str) -> None:
    """Something that was asked for isn't there: somebody deleted a copy. Look again next time."""
    with _lock:
        _COPIES.pop(host, None)
        _MODELS.pop(host, None)


def name_in_memory(client: Any, model: str) -> str:
    """The copy of *model*, if there is one, "" otherwise. Makes none."""
    mark = _mark(client.listed_digest(model))
    return _named(mark) if mark and mark in _COPIES.get(client.host, {}) else ""


def as_models(client: Any, host: str, rows: list[dict]) -> list[dict]:
    """What `/api/ps` lists, with a copy under its model's name, and `without_pictures` to tell."""
    if any(is_copy(m.get("name")) for m in rows) and host not in _MODELS:
        from .ollama_client import OllamaError

        try:
            client.list_models_detailed()
        except OllamaError:
            _log.debug("no list to tell a copy's model by", exc_info=True)
    with _lock:
        models, copies = dict(_MODELS.get(host, {})), dict(_COPIES.get(host, {}))
    out = []
    for m in rows:
        name = str(m.get("name") or m.get("model") or "")
        mark = name.partition(":")[2] if is_copy(name) else _mark(m.get("digest"))
        if is_copy(name) and mark in models:
            own = {k: models[mark][k] for k in ("name", "digest")}
            m = {**m, **own, "model": own["name"], "without_pictures": True}
        elif mark in copies:
            m = {**m, "without_pictures": False}
        out.append(m)
    return out
