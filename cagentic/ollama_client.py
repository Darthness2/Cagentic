"""Thin wrapper around the Ollama HTTP API."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import ipaddress
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple
from urllib.parse import urlparse

import requests

from . import hang_up, loopback, model_names, ollama_env, ollama_log, picture_part
from .hang_up import Call
from .reasoning import ENOUGH, answer_in, budget, split
from .tuning import BY_KEY, MEMORY_OPTIONS, frees_at_once, in_seconds, never_frees, problem

_log = logging.getLogger(__name__)
loopback.install()

# The memory options each model was last asked for with, by server and name. /api/ps tells only
# the context length, and any of them being different makes Ollama load the model again.
_LAST_ASKED: dict[tuple[str, str], dict[str, Any]] = {}
# Models that a part of landed on the processor for want of room, when we loaded them last.
_SPILLED: set[tuple[str, str]] = set()
# The batch with which a model fits on the graphics card, where Ollama's own is too big for that:
# (server, model, context) -> tokens, 0 for none.
_BATCHES: dict[tuple[str, str, int], int] = {}
_BATCHES_KEPT = "ollama_batches"
# The same for the context, where no batch is small enough: people shouldn't have to know of either
# to get a usable speed. Only until Cagentic is closed, since what was short of room may have been a
# game that was open.
_SHORTENED: dict[tuple[str, str, int], int] = {}
# How short it may get: a length that the person chose is a wish for long chats.
_SHORTEST, _SHORTEST_CHOSEN = 16_000, 32_000
# Settings with which the person decides that themselves.
_BY_HAND = frozenset({"num_batch", "num_gpu"})
# The stay of a load that only finds out whether a model can be loaded; see `load_check`.
_PASSING = "1s"
# What each model can do and the longest context it was made for, by server and name; see `facts`.
_FACTS: dict[tuple[str, str], dict[str, Any]] = {}
# Under "Unload right away" a model stays this long after each request, and `reply_over` frees
# it. Long enough for a slow tool or a question to the person between two of them.
BRIEF_STAY = "5m"
_BRIEFLY_USED: set[tuple[str, str]] = set()  # (server, model) still to be freed that way
_STAYING: set[tuple[str, str]] = set()  # those last asked for to stay until Ollama quits


@dataclass
class _Use:
    """Whose a model in memory is, as far as that can be told.

    Ollama doesn't say who uses it. It says when the model will be freed, though: so long after the
    last answer, whoever got that. A time that isn't the one our own last request led to means that
    another program (a terminal, `ollama run`) has used the model since.
    """

    running: int = 0  # requests of ours under way
    # The times that are no news: what our requests can have led to, or what was last read. Several
    # after a request that was hung up on, because Ollama takes a moment to notice. None: any time.
    times: tuple[float, ...] | None = ()
    theirs: bool = False  # another program was the last to use it
    seen: float = float("-inf")  # when another program's use was last noticed
    # How long our newest request said the model is to stay. It counts for older ones that end
    # after it as well, and None is as long as Ollama likes.
    stay: float | None = None


_USES: dict[tuple[str, str], _Use] = {}
# (server, model) that were asked for a short answer without thoughts and thought all the same.
_THINK_ANYWAY: set[tuple[str, str]] = set()
# How many tokens such a model may think before a short answer, whose own limit is for a few words.
# One of 1.2B took 1,500 for the name of a chat (LFM2.5 Thinking, Dec 2026).
SHORT_THOUGHTS = 2048
_uses = threading.Lock()
# Ollama's clock and ours, and the way of the answer between them.
_SAME_TIME = 5.0
# So long after another program's last use of a model that program may still be at it.
_STILL_USED = 30 * 60.0


def model_key(name: str) -> str:
    """One key per model: `/api/ps` says `qwen3:latest` where a person says `qwen3`."""
    name = (name or "").strip().lower().removeprefix("https://")
    name = name.removeprefix("registry.ollama.ai/").removeprefix("library/")
    return name.removesuffix(":latest")


# What each Ollama listed last: server -> {key: (name, digest)}.
_LISTED: dict[str, dict[str, tuple[str, str]]] = {}
# Which file that is, by server and digest, where the digest alone doesn't say: `_note_files`.
_FILES: dict[tuple[str, str], str] = {}


def names_of(host: str, model: str, digest: str = "") -> list[str]:
    """Every name the Ollama at *host* has *model* under, always in the same order.

    "gemma4" and "gemma4:12b" are one file, and so is what `ollama cp` made of a model. In memory
    that is one model. Ollama calls it there by the name it was first asked for by, also after
    that one was deleted, and frees it by any other. *digest* is what `/api/ps` says it is.
    """
    listed = _LISTED.get(host, {})
    digest = digest or listed.get(model_key(model), ("", ""))[1]
    file = _FILES.get((host, digest), digest)
    same = (name for name, its in listed.values() if file and _FILES.get((host, its), its) == file)
    return sorted(same) or [model]


def memory_key(host: str, model: str, digest: str = "") -> str:
    """One key per model in memory, whichever of its names is asked about."""
    return model_key(names_of(host, model, digest)[0])


def context_that_fits(host: str, model: str, asked: int) -> int:
    """The context *model* is loaded with when *asked* for is that much; see `_SHORTENED`."""
    if not _SHORTENED:
        return asked
    return _SHORTENED.get((host, memory_key(host, model), asked), asked)


def _note_under_new_names(host: str, before: dict[str, tuple[str, str]]) -> None:
    """Have what is noted of a model go on when its names have changed. *before*: `_LISTED` so far.

    It is noted under the first of them, and that one may be new, or gone. The model counted as
    another program's from then on, and stayed in memory when Cagentic quit.
    """

    def now(used: tuple[str, str]) -> tuple[str, str]:
        return host, memory_key(host, used[1], before.get(used[1], ("", ""))[1])

    def carry_over(noted: dict[tuple[str, str], Any]) -> None:
        for used in [used for used in noted if used[0] == host and now(used) != used]:
            noted.setdefault(now(used), noted.pop(used))

    with _uses:
        carry_over(_USES)
        carry_over(_LAST_ASKED)
        for used in [used for used in _STAYING if used[0] == host]:
            _STAYING.discard(used)
            _STAYING.add(now(used))


def models_asked_for() -> list[tuple[str, str]]:
    """(server, model) of every model this run had Ollama load and hasn't freed since.

    Quitting frees these and no others: whatever else is in memory, another program put there,
    or it is to stay "until Ollama quits".
    """
    return [used for used in list(_LAST_ASKED) if used not in _STAYING]


def _same_time(one: float, other: float) -> bool:
    return one == other or abs(one - other) <= _SAME_TIME


def _by_our_clock(rows: list[dict], date: str | None) -> None:
    """Have the times in *rows* mean here what they meant to the Ollama that answered at *date*.

    One on another computer, or in a Linux inside Windows that has slept with it, can be minutes
    ahead or behind. Every model we had used there then counted as another program's.
    """
    from .model_memory import _FOREVER, seconds_left

    now = datetime.now(timezone.utc)
    try:
        ahead = parsedate_to_datetime(str(date)) - now
    except (TypeError, ValueError):  # it doesn't say
        return
    for m in rows if abs(ahead) > timedelta(seconds=2) else []:  # it says whole seconds
        left = seconds_left(m.get("expires_at"))
        if left is not None and left < _FOREVER:
            m["expires_at"] = (now + timedelta(seconds=left) - ahead).isoformat()


def used_elsewhere(host: str, model: str) -> bool:
    """Whether another program uses *model* too, by the last look at what is in memory."""
    with _uses:
        use = _USES.get((host, memory_key(host, model)))
        return use is not None and (use.theirs or time.time() - use.seen < _STILL_USED)


def is_ours(host: str, model: str) -> bool:
    """Whether *model* is in memory for us alone: this run asked for it, and nobody else since."""
    return (host, memory_key(host, model)) in _LAST_ASKED and not used_elsewhere(host, model)


def asks(host: str, model: str) -> bool:
    """Whether a request of ours to *model* is under way."""
    with _uses:
        use = _USES.get((host, memory_key(host, model)))
        return use is not None and use.running > 0


def used_briefly(host: str) -> list[str]:
    """The models used under "Unload right away" since this was last asked."""
    used = [(where, model) for where, model in list(_BRIEFLY_USED) if where == host]
    _BRIEFLY_USED.difference_update(used)
    return [model for _, model in used]


# How a chat template ends that opens the thoughts whatever it was asked for: one of Ollama's, or one
# that came with the model. And how one of Ollama's writes the thoughts of an answer in front of it.
_OPENS_THOUGHTS = re.compile(
    r"<think>(?:\s|\\n)*(?:['\"]\s*-?\}\}\s*)?"
    r"(?:\{\{-?\s*end\s*-?\}\}\s*|\{%-?\s*endif\s*-?%\}\s*)*$"
)
# Unless it leaves the choice, and only names the thoughts last. Then an empty thought stands there too.
_LEAVES_THE_CHOICE = re.compile(r"\benable_thinking\b.*<think>(?:\s|\\n)*</think>", re.DOTALL)
_WRITES_THOUGHTS = re.compile(r"<think>\s*\{\{-?\s*\.Thinking\s*-?\}\}\s*</think>")
# Any chat template that knows thoughts, also where Ollama doesn't list "thinking" (Gemma 4).
_KNOWS_THOUGHTS = re.compile(r"think|thought|reasoning", re.IGNORECASE)
_NO_THOUGHTS = {"role": "assistant", "content": "", "thinking": "\n\n"}
# Muse Glimmer 1.5 can't be kept from thinking, and Ollama has no way to say how much: its template
# says "Reasoning strength: 512", the most there is, unless the instructions name one. A chat's name
# took it more than 240 tokens like that and 80 with this line, the least it knows (Dec 2026).
_STRENGTH = re.compile(r"""['"]reasoning strength:['"] not in""", re.IGNORECASE)
_FEW_THOUGHTS = "Reasoning strength: 8."
# What its own template makes of the three efforts. Nobody said it in a chat, so "how are you" was
# thought about with 512 (Jan 2027).
_STRENGTHS = {"low": 8, "medium": 32, "high": 256}
_LEVELS = re.compile(r"\.ThinkLevel|\breasoning_effort\b")
# A model without either is stopped when it has thought enough (`reasoning.BUDGETS`), and goes on from
# its own thoughts, handed back closed. That takes a template that leaves them in the last answer:
# those of DeepSeek R1 cut away all that stands before the closing tag.
_CUTS_THOUGHTS = re.compile(r"split\(\s*['\"]</think>['\"]\s*\)\s*\[-1\]")
_KEEPS_THOUGHTS = re.compile(r"\breasoning_content\b")
# What Ollama's own library has instead of a template for the newer models of Qwen.
_QWEN = re.compile(r"^RENDERER\s+qwen3", re.MULTILINE)
# For a model that says nothing about its temperature. Ollama would take 0.8, which is a lot for a
# small one that has to write a tool call. 0.6 is what Qwen and DeepSeek name for thinking models.
USUAL_TEMPERATURE = 0.6
# What that template makes of one question, with the answer begun.
_SPEAKS_AT_ONCE = (
    "<|start|>system<|message|>You are an open source large language model trained by Meta "
    f"Superintelligence Labs\n\n{_FEW_THOUGHTS}\n\n"
    '# Valid recipients: "self", "user".<|eot|>'
    "<|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>"
)
# What such a template does, and what it only says.
_TEMPLATE_CODE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_TEMPLATE_TEXT = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*\"""", re.DOTALL)


def _say_strength(payload: dict, strength: int) -> None:
    """Say in the instructions how much to think, unless they do already."""
    messages = payload["messages"]
    told, rest = "", messages
    if messages and messages[0].get("role") == "system":
        told, rest = str(messages[0].get("content") or ""), messages[1:]
    if "reasoning strength:" in told.lower():
        return
    told = f"{told}\n\n" if told else ""
    line = {"role": "system", "content": f"{told}Reasoning strength: {strength}."}
    payload["messages"] = [line, *rest]


class _Template(NamedTuple):
    """What a model's chat template makes of a request, which Ollama doesn't say."""

    skips_thoughts: bool | None
    shows_tools: bool
    goes_by_strength: bool = False  # see `_FEW_THOUGHTS`
    takes_levels: bool = False  # "think" may be "low", "medium" or "high" (gpt-oss)
    warmth: float | None = None  # the temperature it brings along itself
    can_be_cut: bool = False  # goes on from its own thoughts, see `_CUTS_THOUGHTS`
    stops: tuple[str, ...] | None = None  # in place of its own list, see `_mended_stops`


# By server and file.
_TEMPLATES: dict[tuple[str, str], _Template] = {}


def _can_be_cut(shown: dict) -> bool:
    """Whether the thoughts of a model (from `/api/show`) can be ended for it."""
    template = str(shown.get("template") or "")
    if _QWEN.search(str(shown.get("modelfile") or "")):
        return True
    if "<think>" not in template or "</think>" not in template:
        return False
    return not _CUTS_THOUGHTS.search(template) or bool(_KEEPS_THOUGHTS.search(template))


def _levels(shown: dict) -> bool:
    """Whether "think" may be a level. Newer versions of Ollama say so, also for cloud models."""
    told = shown.get("thinking")
    if isinstance(told, dict) and isinstance(told.get("values"), list):
        return set(_STRENGTHS) <= {v for v in told["values"] if isinstance(v, str)}
    return bool(_LEVELS.search(str(shown.get("template") or "")))


def _skips_thoughts(shown: dict) -> bool | None:
    """For a model (from `/api/show`) that thinks whatever it is asked: whether it goes on after
    `_NO_THOUGHTS`. None for all others.

    Marlin 9B's ends in "off: an empty thought, else: <think>". Taken for one without a choice, it
    was told to think when the person had switched that off (Dec 2026).
    """
    template = str(shown.get("template") or "")
    end = template[template.rfind("add_generation_prompt") :]
    if not _OPENS_THOUGHTS.search(template) or _LEAVES_THE_CHOICE.search(end):
        return None
    return bool(_WRITES_THOUGHTS.search(template))


# How a GGUF file names them (llama.cpp), and how Ollama does.
_SAMPLING = {
    "temp": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "penalty_repeat": "repeat_penalty",
    "penalty_last_n": "repeat_last_n",
}


def _own_sampling(shown: dict) -> dict[str, float]:
    """The sampling a model (from `/api/show`) brings along: in its file, where its makers put it,
    or in its Modelfile, which wins. Ollama goes by both, for whatever a request leaves out."""
    info = shown.get("model_info") or {}
    out = {}
    for theirs, ours in _SAMPLING.items():
        value = info.get(f"general.sampling.{theirs}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[ours] = round(value, 4)  # 0.95 is stored as 0.949999988079071
    for line in str(shown.get("parameters") or "").splitlines():
        name, _, raw = line.strip().partition(" ")
        if name in _SAMPLING.values():
            with contextlib.suppress(ValueError):
                out[name] = float(raw.strip().strip('"'))
    return out


# Marks with which a model begins its reply, or a part of it.
_BEGINS_WITH = re.compile(
    r"<\|(?:message_model|content_(?:text|thinking)|channel|message|start_(?:response|thinking|text))\|>"
    r"|<\|channel>|<think>|<\|?tool_calls?(?:_begin|_start)?\|?>|\[TOOL_CALLS\]",
    re.IGNORECASE,
)


def _mended_stops(shown: dict) -> tuple[str, ...] | None:
    """What a model (from `/api/show`) is to stop at, where its own list ends the reply at once.

    Hugging Face writes that list for the files it hands to Ollama, out of all the marks in the chat
    template. Inkling 2 begins every reply with one of them, so each was over after one token and
    empty (Mete, Jan 2027). Where a reply really ends stands in the file itself, and Ollama goes by
    that as well. What is left is what somebody wrote in themselves. None: the list is fine."""
    stops = []
    for line in str(shown.get("parameters") or "").splitlines():
        name, _, raw = line.strip().partition(" ")
        if name == "stop":
            stops.append(raw.strip().strip('"'))
    if not any(_BEGINS_WITH.fullmatch(stop) for stop in stops):
        return None
    return tuple(stop for stop in stops if not re.search(r"<\||\|>|^<.*>$|^\[.*\]$", stop))


def _shows_tools(shown: dict) -> bool:
    """Whether a model (from `/api/show`) gets to see the tools it is sent.

    Ollama lists "tools" for every template that knows a call. SmolLM3 and the small DeepSeek R1
    from Hugging Face have one, and nothing in it hands the tools on (the same prompt with and
    without, Dec 2026). So those said "I can't read files", or made up what was in one.
    """
    code = " ".join(_TEMPLATE_CODE.findall(str(shown.get("template") or "")))
    words = set(re.findall(r"\w+", _TEMPLATE_TEXT.sub("", code)))
    # One of Ollama's own says .Messages and .Tools, and there Ollama goes by the second. Without
    # either word something else writes the prompt.
    return "tools" in words or "messages" not in words


def known_to_hide_tools(host: str, model: str) -> bool:
    """`not OllamaClient.shows_tools` as far as it is known, for a caller that can't wait."""
    told = _TEMPLATES.get(_file_of(host, model))
    return told is not None and not told.shows_tools


def _file_of(host: str, model: str) -> tuple[str, str]:
    key = model_key(model)
    return host, _LISTED.get(host, {}).get(key, ("", ""))[1] or key


def known_facts(host: str, model: str) -> dict[str, Any]:
    """`OllamaClient.facts` as far as they are known already, for a caller that can't wait."""
    return _FACTS.get((host, model_key(model))) or {"can": None, "context": 0}


def passes_on(model: str) -> bool:
    """Whether Ollama only passes *model* on to its own servers ("gpt-oss:120b-cloud")."""
    return model.lower().endswith("cloud")


def has_answered(host: str) -> bool:
    """Whether the Ollama at *host* has listed a model in this run."""
    return any(at == host for at, _ in list(_FACTS))


def _is_apple_silicon() -> bool:
    """True on Apple Silicon Macs — they have unified memory, so 'size on
    CPU' from /api/ps doesn't mean a model is spilling off the GPU the way
    it does on a discrete-VRAM card. Used to tune the warning copy."""
    import platform

    return platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")


def _normalize_host(host: str) -> str:
    """The base URL to reach Ollama at, from what somebody typed, pasted or set OLLAMA_HOST to.

    A bare name or address gets a scheme and Ollama's port. An https one keeps https's own:
    Ollama serves none itself, so what answers there is a proxy. A path stays too, because a
    proxy may serve Ollama under one, except Ollama's own ("/api/tags", "/v1"), which stand for
    the server they are on.

    `0.0.0.0`, `::`, `0` and no host at all (`:11434`) mean "listen on every interface". They
    are for `ollama serve` to BIND to and the usual way to share Ollama on a network, but no
    client can CONNECT to them (it fails outright on macOS and Windows), so they become this
    computer's own address.

    Raises ValueError for what can't be an address, such as a port above 65535.
    """
    text = (host or "").strip().strip("\"'").strip()
    text = re.sub(r"^(https?):/*", r"\1://", text, flags=re.IGNORECASE)
    scheme, _, rest = text.partition("://") if "://" in text else ("http", "", text)
    address, slash, path = rest.partition("/")
    try:
        ipaddress.IPv6Address(address)
        address = f"[{address}]"  # "::1" is how it is written everywhere but in a URL
    except ValueError:
        pass
    p = urlparse(f"{scheme}://{address}{slash}{path}")
    if p.scheme not in ("http", "https") or re.search(r"\s", address):
        raise ValueError(f"{host!r} is not an http address")
    any_interface = {"": "localhost", "0": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}
    name = any_interface.get(p.hostname or "", p.hostname or "")
    path = re.sub(r"/(?:api|v1)(?:/.*)?$", "", p.path.rstrip("/"))
    port = p.port or (11434 if p.scheme == "http" and not path else None)
    login = p.netloc.rpartition("@")[0]
    netloc = (f"{login}@" if login else "") + (f"[{name}]" if ":" in name else name)
    return f"{p.scheme}://{netloc}{f':{port}' if port else ''}{path}"


# How every "this Ollama is too old for this model" message starts; `ollama_support` reads it.
CANT_RUN = "Ollama can't run this model yet"
# The throwaway model `ollama_support` tests an architecture with. Never listed.
PROBE_MODEL = "cagentic-architecture-check"
# Seconds the check after a download may take. A model that loads this slowly does load: it is
# the disk that is slow, and nobody should wait for the answer.
LOAD_CHECK_LIMIT = 60.0


def _is_listed(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and bool(entry.get("name"))
        and not str(entry["name"]).startswith(PROBE_MODEL)
    )


def can_chat(entry: dict) -> bool:
    """Whether a model of `/api/tags` can hold a conversation.

    An embedding model turns text into numbers for a search, and Ollama refuses a chat with it.
    Newer versions say what each model can do. For an older one the family tells ("bert",
    "nomic-bert"), and the name where such a model was built on a chat model ("qwen3-embedding").
    """
    told = entry.get("capabilities")
    if isinstance(told, list) and told:
        return "completion" in told
    details = entry.get("details")
    family = str(details.get("family") or "") if isinstance(details, dict) else ""
    return not (
        re.search(r"bert|t5", family, re.IGNORECASE)
        or re.search(r"embed(?!ded)|rerank", str(entry.get("name")), re.IGNORECASE)
    )


def sees_pictures(entry: dict) -> bool | None:
    """Whether a model of `/api/tags` can look at a picture. None for an Ollama that doesn't say."""
    told = entry.get("capabilities")
    return "vision" in told if isinstance(told, list) and told else None


def _shared_out(m: dict, host: str) -> dict:
    """A model in memory as `/api/ps` has it, with no more of it on the graphics card than that
    holds.

    Ollama counts weights that it rewrote for the processor among those on the card ("AMX model
    buffer", or CPU_REPACK). So on a computer without any card a model was 86% on the processor,
    "because the graphics card is too small" (Dec 2026).
    """
    from . import hardware
    from .desktop import _is_local_host

    size, there = int(m.get("size") or 0), int(m.get("size_vram") or 0)
    if not there or not _is_local_host(host):
        return m
    computer = hardware.detect()
    if computer.unified or computer.unread or not computer.vram and there >= size:
        return m  # the last: graphics that Ollama was told to use, and that nobody counts as a card
    return {**m, "size_vram": min(there, computer.vram)}


def _limit(shown: dict, name: str) -> int:
    """One of a model's own limits, from `/api/show`; 0 when it isn't there."""
    info = shown.get("model_info")
    if not isinstance(info, dict):
        return 0
    # Keys are prefixed by architecture ("qwen3.context_length"). Vision parts have
    # their own ("qwen3.vision.block_count"), so only the exact name counts.
    value = info.get(f"{info.get('general.architecture')}.{name}")
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _facts_of(can: Any, context: Any) -> dict[str, Any]:
    whole = isinstance(context, int) and not isinstance(context, bool) and context > 0
    return {
        "can": [str(c) for c in can] if isinstance(can, list) and can else None,
        "context": context if whole else 0,
    }


def _is_load_failure(body: str) -> bool:
    """Ollama couldn't start the model at all (as opposed to failing mid-reply)."""
    b = body.lower()
    return (
        "error loading model" in b
        or "read gguf metadata" in b
        or "wrong number of tensors" in b
        or "unknown model architecture" in b
        or "unknown projector type" in b
        or "llama-server process has terminated" in b
        or "llama runner process has terminated" in b
    )


def _is_out_of_memory(body: str) -> bool:
    """The model didn't fit, which says something about this moment and nothing about its file."""
    # A whole word: a bare "oom" also matched "boom" and "room".
    return bool(
        re.search(
            r"out of memory|(?<![\w/\\])oom\b|(?:unable|failed) to allocate|signal: killed|"
            r"(?:insufficient|not enough) memory|OutOfMemory|cudaMalloc failed|"
            r"requires more system memory|model requires .{1,20} but only|model is too large",
            body,
            re.IGNORECASE,
        )
    )


def _is_runtime_crash(body: str) -> bool:
    """The model loaded but its runner died while working on the reply.

    Mete, Windows, Dec 2026, a 30B model with a 128K context: "an error was
    encountered while running the model: CUDA error: an illegal memory access
    was encountered". It comes back as a 500 before the reply starts, or as an
    `{"error": …}` line in the middle of a stream that began fine.
    """
    b = body.lower()
    return (
        "error was encountered while running the model" in b
        or "cuda error" in b
        or "illegal memory access" in b
        or "ggml_cuda" in b
        or "rocm error" in b
        or "hip error" in b
        or "vulkan error" in b
        or "runner has unexpectedly stopped" in b
        or "runner process no longer running" in b
    )


def _explain_crash(body: str, num_ctx: int | None = None) -> str:
    """Plain words for a runner crash, with what to try. No raw JSON."""
    detail = _error_text(body)
    # Ollama prefixes the useful part with its own boilerplate; the CUDA line is what matters.
    detail = re.sub(
        r"^an error was encountered while running the model:\s*", "", detail, flags=re.IGNORECASE
    )
    # "CUDA error\nCUDA error: an illegal memory access…": the last line is the specific one.
    lines = [ln.strip() for ln in detail.replace("\\n", "\n").splitlines() if ln.strip()]
    detail = lines[-1] if lines else "no details"
    if len(detail) > 160:
        detail = detail[:157].rstrip() + "…"
    gpu = re.search(r"\b(cuda|rocm|hip|vulkan|metal)\b", body, re.IGNORECASE)
    where = "on your graphics card" if gpu else "in Ollama"
    text = f"The model crashed {where} while answering ({detail})."
    # A big context window is the usual cause: its cache has to fit beside the weights.
    if num_ctx and num_ctx >= 32768:
        text += (
            f" A large context size is the usual cause, and yours is {num_ctx // 1024}K tokens. "
            "Lower the context length in Settings > Tuning, or pick a smaller model."
        )
    else:
        text += " Try a smaller model, or update Ollama if it keeps happening."
    return text + " Then send your message again."


def _http_error(
    status: int,
    body: str,
    num_ctx: int | None = None,
    model: str = "",
    answering: bool = False,
    others: bool | None = None,
) -> OllamaError:
    """The exception for a load or a chat request that failed, typed by what the person can do
    about it.

    `answering`: the reply had begun, so the model did load, and a runner that "has terminated"
    crashed. It read as a file Ollama can't open. `others`: whether more models are in memory.
    """
    text = _explain_http_error(status, body)
    if status >= 500 and text.startswith(CANT_RUN):
        return ModelLoadError(text)
    # Before the crash and the load failure: a full graphics card announces itself as a
    # "CUDA error", and a runner killed for memory as one that "has terminated".
    if status >= 500 and _is_out_of_memory(body):
        return ModelMemoryError(_explain_no_memory(body, others))
    if status == 500 and _is_load_failure(body) and not answering:
        return ModelLoadError(text)
    if status >= 500 and (_is_runtime_crash(body) or _is_load_failure(body)):
        return ModelCrashError(_explain_crash(body, num_ctx))
    if status == 404 and "model" in body.lower():
        return ModelMissingError(_explain_missing(model))
    if status == 400 and _NOT_FOR_CHAT.search(body):
        return ModelLoadError(text)
    # Refused as it stands (4xx): the same request again is refused again.
    return OllamaError(text, retry=status >= 500)


# Ollama's list says what a model can do; this is how it refuses one that can't do what is asked.
_NOT_FOR_CHAT = re.compile(r"does not support (?:chat|generate|completion)", re.IGNORECASE)


def _explain_no_memory(body: str, others: bool | None = None) -> str:
    """What didn't fit, in Ollama's own numbers where it gives any, and what helps. *others*
    says whether more models are in memory; None when nobody could tell."""
    need = re.search(
        r"requires\D{0,30}?([\d.]+) GiB\D{1,30}?([\d.]+) GiB", _error_text(body), re.IGNORECASE
    )
    context = re.search(r"attempted to allocate ([\d.]+) MB.*kv cache", body, re.DOTALL)
    if need:
        needs, free = (float(gb) for gb in need.groups())
        short = f": it needs {needs:g} GB and {free:g} GB is free"
    elif context:
        size = float(context[1]) / 1024
        short = f": its context length alone needs {size:.1f} GB, and that much isn't free"
    else:
        short = ""
    lower = "ower the context length in Settings > Tuning, or use a smaller model."
    advice = f"L{lower}" if others is False else f"Unload other models, l{lower}"
    return f"This model ran out of memory{short}. {advice}"


def _explain_bad_file(body: str) -> str:
    """A file Ollama can't read. One that was cut short or damaged since is worth downloading
    again; one that this Ollama doesn't understand is the same every time."""
    if re.search(r"exceeds file size|\bEOF\b", body):
        why = "isn't complete"
    elif "unsupported file type" in body:
        why = "isn't a model"
    elif "GGUF item" in body:
        why = "is damaged"
    else:
        return (
            f"{CANT_RUN}: it can't read this file ({_reason(body)}). Another file of the same "
            "model may work."
        )
    return (
        f"Ollama can't open this model, because its file {why}. Delete the model and download it "
        "again, or pick another file of it."
    )


def _explain_missing(model: str = "") -> str:
    name = f'"{model}"' if model else "That model"
    return f"{name} isn't installed. Download it under Models, or pick another one."


def _explain_http_error(status: int, body: str) -> str:
    """What to tell the person about a request that Ollama answered with an error."""
    known = _explain_known_error(status, body)
    if known:
        return known
    if status < 500:
        return f"Ollama refused the request: {_reason(body)}. Try again, or pick another model."
    return (
        f"Ollama ran into a problem ({_reason(body)}). Try again; if it keeps happening, restart "
        "Ollama or pick another model."
    )


def _explain_known_error(status: int, body: str) -> str:
    """Translate raw Ollama HTTP errors into something actionable; "" for one we don't know.

    Some Ollama-internal failures (Go XML parser, template render errors)
    bubble up as ugly 500s. Recognize the common ones and give the user a
    concrete next step instead of dumping the raw payload.
    """
    b = body.lower()
    reason = _reason(body)
    # Common Ollama-internal parse failures — typically transient, retry works.
    if status == 500 and (
        "xml syntax error" in b or "template:" in b or "json: cannot unmarshal" in b
    ):
        return (
            f"Ollama tripped over this model's reply or chat template ({reason}). Send the "
            "message again (/retry). If it keeps happening, use another model or start a new chat."
        )
    # A vision projector (the mmproj file a Hugging Face upload carries beside the
    # model) of a type Ollama's llama.cpp doesn't know yet. Mete, Windows, Dec 2026:
    # meta-models/Muse-Glimmer-1.5-30B-GGUF on a day-old release, "load_hparams:
    # unknown projector type: muse-glimmer-1.5". The model weights were fine.
    projector = re.search(r"unknown projector type:?\s*([\w.\-]+)", body, re.IGNORECASE)
    if status == 500 and projector:
        return (
            f'{CANT_RUN}: its vision part ("{projector.group(1)}") is newer than your Ollama. '
            "Update Ollama from ollama.com/download. If you already have the newest one, support "
            "hasn't landed yet: use another model for now, or a build of this one without vision."
        )
    architecture = re.search(r"unknown model architecture:?\s*'?([\w.\-]+)", body, re.IGNORECASE)
    if status == 500 and architecture:
        return explain_unknown_architecture(architecture.group(1))
    # Before the other load failures: a runner killed for memory also "has terminated", and
    # was blamed on the file. "metal" alone is no sign of it, since every load log on a Mac
    # mentions Metal.
    if status == 500 and (_is_out_of_memory(body) or ("metal" in b and not _is_load_failure(b))):
        return _explain_no_memory(body)
    if status == 500 and "timed out waiting for llama" in b:
        # Its own limit: five minutes in which the load got no further.
        return (
            "Ollama gave up loading this model, because it got no further. The disk may be busy, or "
            "too little memory free. Close other programs, then try again."
        )
    if status == 503 and "server busy" in b:
        return "Ollama has too many requests waiting already. Wait a moment, then try again."
    if status == 500 and "llama-server binary not found" in b:
        # A virus scanner took it, or an update was cut short. The way out was "pick another model",
        # and then the list of folders it had looked in.
        return (
            "Ollama is missing the part of itself that runs models, so none of them can answer. "
            "Download Ollama again from ollama.com/download and install it over this one. Your "
            "models stay."
        )
    if status == 500 and "read gguf metadata" in b:
        return _explain_bad_file(body)
    # A GGUF that Ollama's bundled llama.cpp can't read, such as extra tensors (multi-token
    # prediction heads) it doesn't expect. Seen on a Mac in Dec 2026 with a qwen35 Hugging
    # Face upload: "error loading model: done_getting_tensors: wrong number of tensors".
    if status == 500 and _is_load_failure(b):
        return (
            f"Ollama couldn't load this model ({reason}). The file may be damaged, or made for a "
            "newer Ollama. Update Ollama, or try another download of this model."
        )
    if status == 404 and "model" in b:
        return _explain_missing()
    if status == 400 and _NOT_FOR_CHAT.search(body):
        return (
            "This model isn't made for chatting, only for things like searching text. Pick another "
            "model."
        )
    if status == 400 and "max_tokens" in b and ("positive" in b or "-1" in b):
        return (
            "This cloud model needs a limit on how long a reply can be. Set “Longest reply” in "
            "Settings > Tuning."
        )
    if status == 401:
        return (
            f"Ollama refused the request ({reason}). A model that runs in Ollama's cloud needs you "
            'to sign in first: run "ollama signin" in a terminal, then send your message again.'
        )
    return ""


def explain_unknown_architecture(architecture: str) -> str:
    # Another download used to be suggested here. Every build of a model shares its
    # architecture, so that only cost another 7.7 GB (Dory2.0, Dec 2026, whose support was
    # an unmerged llama.cpp change: the newest Ollama didn't have it either).
    return (
        f'{CANT_RUN}: it is built in a new way ("{architecture}") that your Ollama doesn\'t '
        "know. Other downloads of the same model won't work either. If Ollama is up to date, "
        "support hasn't landed yet, so use another model for now."
    )


def _explain_connection_error(host: str, exc: Exception) -> str:
    """Human-readable reason a request to Ollama never landed.

    requests wraps the OS error in several layers, so str(exc) is a wall of
    "HTTPConnectionPool(...): Max retries exceeded with url ... NewConnectionError
    ... WinError 10061 ...". Nobody needs the pool internals to learn that
    nothing is listening.
    """
    if isinstance(exc, requests.ConnectTimeout):
        return f"Ollama at {host} didn't answer in time — is it busy loading a model?"
    if isinstance(exc, requests.ReadTimeout):
        return f"Ollama at {host} stopped responding mid-request."
    if isinstance(exc, requests.exceptions.SSLError):  # before ConnectionError, which it is as well
        if "certificate" in str(exc).lower():
            return (
                f"This computer doesn't trust the certificate of Ollama at {host}. An address with "
                "http:// needs none."
            )
        return (
            f"Ollama at {host} takes no secure connection. Its address has to start with http://."
        )
    if isinstance(exc, requests.ConnectionError):
        return (
            f"nothing is listening at {host} — start Ollama with "
            f"`ollama serve`, or point Cagentic elsewhere with /host <url>."
        )
    return f"could not reach Ollama at {host}: {exc}"


def _no_connection(host: str, exc: Exception) -> OllamaError:
    """What to raise for a request that got no answer. Only where nothing listens is there an Ollama
    to start: one that is running behind a certificate of its own "isn't installed" otherwise."""
    refused = isinstance(exc, requests.exceptions.SSLError)
    off = isinstance(exc, requests.ConnectionError) and not refused
    return (OllamaUnreachableError if off else OllamaError)(_explain_connection_error(host, exc))


def _chat_connection_error(host: str, exc: Exception, began: bool = False) -> OllamaError:
    """A chat request that got no answer, or lost the connection while it was coming in.

    `_explain_connection_error` said "nothing is listening" for every one of these, so a reply
    cut off halfway through read as Ollama not running at all.
    """
    if isinstance(exc, requests.exceptions.SSLError):
        return OllamaError(
            f"{_explain_connection_error(host, exc)} Check the address in Settings > Models.",
            retry=False,
        )
    if isinstance(exc, requests.ReadTimeout) or "Read timed out" in str(exc):
        # Not tried again by itself: that is the same long wait once more.
        return OllamaError(
            "The model gave no sign of life for so long that Cagentic stopped waiting. Try again, "
            'use a smaller model, or raise "Give up after" in Settings > Tuning.',
            retry=False,
        )
    if began:
        return OllamaError(
            "The connection to Ollama was lost in the middle of the reply. Say "
            '"continue" to go on, or send your message again.'
        )
    if isinstance(exc, requests.ConnectionError):
        from urllib.parse import urlparse

        if urlparse(host).hostname in ("localhost", "127.0.0.1", "::1"):
            return OllamaUnreachableError(
                "Ollama isn't running, so the model can't answer. Start Ollama, then send your "
                "message again."
            )
        return OllamaUnreachableError(
            f"Nothing answers at {host}. Check that Ollama is running there, or change the "
            "address in Settings > Models."
        )
    return OllamaError(
        f"Ollama can't be reached at {host}. Check the address in Settings > Models.",
        retry=False,
    )


def _error_text(body: str) -> str:
    """The message inside an Ollama error body, or the body itself. Never raw JSON.

    Unwrapped more than once, because Ollama passes its runner's JSON on inside its own, and
    from a cut-off body too: callers keep only the first few hundred characters.
    """
    text = (body or "").strip()
    for _ in range(3):
        try:
            data = json.loads(text)
        except ValueError:
            cut = re.match(r'\{\s*"(?:error|message)"\s*:\s*"(.*)', text, re.DOTALL)
            if not cut:
                break
            text = re.sub(r'"\s*\}?\s*$', "", cut[1])
            text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")
            continue
        inner = data.get("error") or data.get("message") if isinstance(data, dict) else None
        if not inner:
            break
        text = (inner if isinstance(inner, str) else json.dumps(inner)).strip()
    if text.startswith("<"):
        # A proxy or a web server answered instead, with a page: its title is the message.
        title = re.search(r"<title>\s*(.*?)\s*</title>", text, re.IGNORECASE | re.DOTALL)
        text = title[1] if title else re.sub(r"<[^>]*>", " ", text).strip()
    return text[:500]


def _reason(body: str) -> str:
    """One short line of Ollama's own words, for the middle of a sentence.

    The runner's log comes along with everything said twice; its last line is the specific
    one, and what stands before the last known prefix is boilerplate. The model's file is named
    by its path, which ends in a checksum and left no room for what is wrong with it.
    """
    lines = [ln.strip() for ln in _error_text(body).splitlines() if ln.strip()]
    line = re.sub(
        r'^.*(?:exit status \d+|error loading model|error|"[^"]*sha256-[^"]*"|GGUF item \d+):\s*',
        "",
        lines[-1] if lines else "",
    ).rstrip(".")
    line = re.sub(r"[^\s\"']*sha256[-:][0-9a-f]{12,}", "the model's file", line)
    return (line[:117].rstrip() + "…" if len(line) > 118 else line) or "no reason given"


# Left to itself, Ollama cuts a request that is too long down to half of the window and answers
# what is left (12,026 tokens in, 4,098 read, on 0.40). Refused, it says how much too long it was,
# and the engine sends a shorter one. Versions that don't know the field ignore it.
_REFUSE_TOO_LONG = {"truncate": False}


def _name_tool_results(messages: list[dict]) -> list[dict]:
    """The messages as Ollama wants them: a tool result's name goes in `tool_name`.

    Ollama silently drops the `name` that Cagentic's own messages carry. Most chat
    templates never look, but a strict one (Muse-Glimmer-1.5-30B, Dec 2026) refuses a
    tool result with no name, so every chat died with a 500 right after its first tool
    call. Done here, on copies, so chats saved before this work too and the other
    providers' requests don't change.
    """
    return [
        {**m, "tool_name": m["name"]}
        if m.get("role") == "tool" and m.get("name") and not m.get("tool_name")
        else m
        for m in messages
    ]


class _ThinkingUnsupported(Exception):
    """This model has no reasoning to give. Internal: the caller retries without asking."""


def _chain(first, rest):
    """The first chunk, then the remainder — the stream has to be started early to learn
    whether the model accepts `think` at all, and a started iterator cannot be rewound."""
    yield first
    yield from rest


def _effort(options: dict | None) -> tuple[dict | None, str | None]:
    """The options for Ollama, and the effort a reply was asked for. Only a reply names one: what
    Cagentic asks for itself, such as a summary, has settings of its own."""
    if options and "effort" in options:
        return {k: v for k, v in options.items() if k != "effort"}, options["effort"]
    return options, None


def _thoughts(options: dict | None, usual: bool | None) -> tuple[dict | None, bool | None]:
    """The options for Ollama, and whether this request asks for thoughts: `think` among the options
    is for this one request, whatever the setting says."""
    if options and "think" in options:
        return {k: v for k, v in options.items() if k != "think"}, options["think"]
    return options, usual


def _looks_like_think_error(body: str) -> bool:
    lowered = (body or "").lower()
    return "think" in lowered and ("support" in lowered or "does not" in lowered)


def _looks_like_tools_error(body: str) -> bool:
    b = body.lower()
    return (
        "does not support tools" in b
        or "tool" in b
        and ("not support" in b or "unsupported" in b or "no tool" in b)
    )


# What went wrong, for the button a screen can put under the sentence. Every `error` event of a
# chat carries one of these and nothing else; the exception that knows the cause names it.
ERROR_CODES = ("no_memory", "not_running", "not_installed", "cant_run", "crashed", "other")


class OllamaError(RuntimeError):
    """A model could not answer. The text is shown to the person as it is."""

    code = "other"
    # Whether the same request could go better a moment later. The engine asks once more by
    # itself only then.
    retry = True

    def __init__(self, *args: object, retry: bool | None = None) -> None:
        super().__init__(*args)
        if retry is not None:
            self.retry = retry


class OllamaUnreachableError(OllamaError):
    """Nothing answered at the Ollama address: it isn't running, or is restarting.

    Its own type because a download can do something about it (start Ollama and
    try again), where a refused model name or a full disk can't be retried away.
    """

    code = "not_running"
    retry = False


class ModelMissingError(OllamaError):
    """Ollama doesn't have the model: it was removed, or never downloaded."""

    code = "not_installed"
    retry = False


class ModelMemoryError(OllamaError):
    """The model didn't fit, when it was loaded or while it answered.

    Trying again by itself loaded a model that doesn't fit a second time, minutes for a
    large one, to say the same thing.
    """

    code = "no_memory"
    retry = False


class ModelLoadError(OllamaError):
    """Ollama couldn't start the model: a file its llama.cpp can't read.

    Its own type so the engine doesn't answer it with a non-streaming retry,
    which loads the same file and fails the same way (and used to show
    "streaming connection broke … retrying without streaming" for it).
    """

    code = "cant_run"
    retry = False


class ModelCrashError(OllamaError):
    """The model loaded, then its runner crashed mid-reply (a CUDA fault, say).

    Its own type so the engine doesn't follow it with a non-streaming retry:
    that reloads the same model with the same context size and usually crashes
    the same way, after another minute of "Thinking", and then said only
    "non-streaming retry also failed".
    """

    code = "crashed"
    retry = False


class ToolsUnsupportedError(OllamaError):
    """Raised when the chosen model rejects tool calls (e.g. deepseek-coder)."""


class _Signs:
    """When Ollama last said something in a request, and whether it was given up on."""

    def __init__(self) -> None:
        self.last = time.monotonic()
        self.frozen = False


class OllamaClient:
    # Ollama reads a model's tool calls for us and hands on each as a whole. While one is written,
    # for a file that is a minute or more, nothing arrives. The other services say what is coming.
    silent_calls = True
    passes_effort = True  # "effort" among the options of a request, see `_as_asked`

    def __init__(
        self,
        host: str = "http://localhost:11434",
        timeout: int = 600,
        connect_timeout: float = 15.0,
        read_timeout: float = 1800.0,
        nonstream_read_timeout: float = 1800.0,
        keep_alive: str | int | None = "30m",
        num_ctx: int | None = 8192,
        num_predict: int | None = -1,
        load_options: dict[str, Any] | None = None,
        think: bool | None = None,
        pictures_on_demand: bool = False,
    ):
        """Timeouts split by transport because they mean different things:

        - connect_timeout: seconds to establish the TCP connection.
        - read_timeout (STREAMING only): max gap BETWEEN streamed chunks.
          A 30-minute generation is fine as long as tokens keep arriving.
        - nonstream_read_timeout (NON-STREAMING only): whole-response
          wall-clock budget. Defaults to 30 min because non-streaming
          can't observe progress — if a request really is slow, we don't
          want a fast 'read_timeout' tuned for streaming to kill it.
        - keep_alive: how long Ollama keeps the model resident in VRAM
          ('30m', '1h', 0 to unload immediately, -1 to keep forever).
        - num_ctx: caps the context window Ollama allocates; protects
          VRAM from KV-cache balloon on big prompts.
        - load_options: the other options fixed when a model is loaded
          (num_gpu, num_thread, num_batch, use_mmap). Sent with every request:
          Ollama reloads the model whenever one differs from the last request.
        - think: False tells reasoning models to answer straight away. None
          and True both ask for reasoning, which is the default.
        - pictures_on_demand: leave the part of a model that looks at pictures out of
          memory until a chat has one (`picture_part`).

        `timeout` is kept for back-compat: if you pass it and leave both
        read timeouts at their defaults, it overrides them both.
        """
        self.host = host  # property setter runs _normalize_host
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        legacy_override = timeout != 600
        self.read_timeout = (
            float(timeout) if legacy_override and read_timeout == 1800.0 else read_timeout
        )
        self.nonstream_read_timeout = (
            float(timeout)
            if legacy_override and nonstream_read_timeout == 1800.0
            else nonstream_read_timeout
        )
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.load_options = dict(load_options or {})
        self.think = think
        self.pictures_on_demand = pictures_on_demand
        self._alone = False  # see for_one_request
        # Models that answered this `think` with a 400. Asking again every turn would be a wasted
        # round trip, so a refusal is remembered for the life of the client.
        self._refused_think: set[tuple[str, bool]] = set()

    @property
    def host(self) -> str:
        return self._host

    @host.setter
    def host(self, value: str) -> None:
        # Normalize on EVERY assignment — env var, saved config, and the
        # interactive /host command all funnel through here, so an
        # unroutable 0.0.0.0 can never reach the request layer.
        self._host = _normalize_host(value)

    def _apply_keep_alive(self, payload: dict) -> None:
        """Everything a request needs beside its words. Every one of them comes through here."""
        model = str(payload.get("model"))
        if "messages" in payload:
            self._fit_to_model(payload)
        if self.keep_alive is not None and "keep_alive" not in payload:
            payload["keep_alive"] = self._stay(model)
        opts = (
            payload.setdefault("options", {})
            if (self.num_ctx or self.num_predict is not None or self.load_options)
            else None
        )
        if opts is not None and (batch := self._batch_that_fits(model)):
            opts.setdefault("num_batch", batch)
        if self.num_ctx and opts is not None:
            opts.setdefault("num_ctx", self.context_of(model))
        for key, value in self.load_options.items():
            if opts is not None:
                opts.setdefault(key, value)
        # num_predict: only ever send a POSITIVE cap.
        #
        # Ollama uses -1 ("generate until stop") and -2 ("fill context") as
        # sentinels. Cloud models that are routed THROUGH Ollama forward it as
        # the provider's `max_tokens`, which must be positive (a -1 is rejected
        # with HTTP 400), so without a limit of the person's they get none, and
        # the provider applies its own.
        #
        # A model that runs here gets its context. Ollama doesn't end a reply that fills it: it
        # throws away the older half of what the model has read, the question with it, and has
        # it write on. One that had lost its way never came to an end ("Hello, Hello, Hello", Dec
        # 2026: `cagentic -p` was at it for 400 s). A reply longer than the whole context can't
        # know its question any more. One that only goes over the edge may: thoughts often do, and
        # the answer behind them is a good one, so Ollama isn't told to end it right there.
        if isinstance(self.num_predict, int) and self.num_predict > 0 and opts is not None:
            opts.setdefault("num_predict", self.num_predict)
        elif opts and opts.get("num_ctx") and "messages" in payload and not passes_on(model):
            whole = known_facts(self.host, model)["context"] or opts["num_ctx"]
            opts.setdefault("num_predict", min(whole, opts["num_ctx"]))
        if payload.get("keep_alive") == _PASSING:
            return
        asked, used = (
            payload.get("options") or {},
            (self.host, memory_key(self.host, model)),
        )
        _LAST_ASKED[used] = {name: asked[name] for name in MEMORY_OPTIONS if name in asked}
        if "keep_alive" in payload:  # else it stays as long as it would have (see `read_ahead`)
            (_STAYING.add if never_frees(payload["keep_alive"]) else _STAYING.discard)(used)

    @contextlib.contextmanager
    def _noted(self, payload: dict) -> Iterator[Callable[[], None]]:
        """Around a request that keeps its model in memory. Call what this gives once it is
        answered: from then on the time runs after which Ollama frees the model (see `_Use`)."""
        used = (self.host, memory_key(self.host, str(payload.get("model"))))
        stay = in_seconds(payload.get("keep_alive"))
        with _uses:
            use = _USES.setdefault(used, _Use())
            use.running += 1
            use.stay = stay
        over = False

        def answered() -> None:
            nonlocal over
            over = True
            with _uses:
                use.times = None if use.stay is None else (time.time() + use.stay,)
                use.theirs = False

        try:
            yield answered
        finally:
            with _uses:
                use.running -= 1
                if not over:  # refused, which changes nothing, or hung up on, which does
                    stays = {stay, use.stay}
                    if use.times is None or None in stays:
                        use.times = None
                    else:
                        use.times += tuple(time.time() + s for s in stays if s is not None)

    @staticmethod
    def _look_for_others(host: str, rows: list[dict], before: dict[tuple[str, str], _Use]) -> None:
        """Note which of *rows*, the models in memory at *host*, another program has used since we
        did. *before* is what was known when Ollama was asked for them."""
        from .model_memory import _FOREVER, seconds_left

        now = time.time()
        inside = {
            memory_key(
                host, str(m.get("name") or m.get("model") or ""), str(m.get("digest") or "")
            ): (seconds_left(m.get("expires_at")))
            for m in rows
        }
        with _uses:
            for used, use in _USES.items():
                gone = used[0] == host and used[1] not in inside
                if gone and not use.running and use == before.get(used):
                    use.times = ()  # whoever brings it back, it isn't something we did before
            for model, left in inside.items():
                used = (host, model)
                known = _USES.get(used)
                if left is None or known != before.get(used) or known and known.running:
                    continue  # ours is or was under way meanwhile, so the time can be from either
                until = now + left if left < _FOREVER else float("inf")
                use = known or _USES.setdefault(used, _Use())
                times = (until,) if use.times is None else use.times
                same = [n for n, when in enumerate(times) if _same_time(when, until)]
                if not same:
                    use.theirs, use.seen = True, now
                use.times = (until, *times[same[0] + 1 :]) if same else (until,)

    def _as_loaded(self, payload: dict) -> dict:
        """*payload* as it goes out: to the model without its picture part, where that will do."""
        model = str(payload.get("model"))
        if passes_on(model):
            return payload
        pictures = any(m.get("images") for m in payload.get("messages") or ())
        name = picture_part.asked_as(self, model, pictures)
        return payload if name == model else {**payload, "model": name}

    def expect_pictures(self, model: str, pictures: bool) -> None:
        """Call this before a model is loaded for a reply: whether its chat has *pictures*."""
        picture_part.expect(self, model, pictures)

    def listed_digest(self, model: str) -> str:
        """What Ollama called the files of *model* in its last list, "" if it isn't in there."""
        return _LISTED.get(self.host, {}).get(model_key(model), ("", ""))[1]

    def _fit_to_model(self, payload: dict) -> None:
        """Leave out what the model can't take: Ollama refuses the whole message over it."""
        facts = known_facts(self.host, str(payload.get("model")))
        if (
            min(self.context_of(str(payload.get("model"))) or 4096, facts["context"] or 4096)
            >= 4096
        ):
            # A chat longer than the context is refused as well now, and the engine shortens it.
            # Ollama's own way is to cut the start off, instructions first, and to say nothing.
            # That is left to it where the instructions alone hardly fit.
            payload.setdefault("truncate", False)
        # It refuses only the yes. Gemma 4 from Hugging Face isn't listed as thinking and thinks
        # unless it is told not to: with thinking off it went on, and its chats got no name.
        if payload.get("think") and facts["can"] is not None and "thinking" not in facts["can"]:
            del payload["think"]
        if payload.get("think") is False:
            self._without_thoughts(payload)
        model = str(payload.get("model"))
        template = None if passes_on(model) else self._template(model)
        if template is not None and template.stops is not None:
            payload.setdefault("options", {}).setdefault("stop", list(template.stops))

    def _without_thoughts(self, payload: dict) -> None:
        """Have a model answer without thoughts that thinks whatever it is asked.

        Hugging Face gives Qwen3, for one, a template that always opens them. `think: false`
        changes nothing there, except that Ollama no longer sorts them out: with thinking switched
        off, half a minute of thoughts stood there as the answer, and chats got no name. After an
        empty thought such a model answers at once.
        """
        template, messages = self._template(str(payload.get("model"))), payload["messages"]
        if template is None:
            return
        if template.skips_thoughts is False:
            payload["think"] = True  # so that Ollama keeps them out of the answer at least
        elif template.skips_thoughts and messages and messages[-1].get("role") != "assistant":
            payload["messages"] = [*messages, _NO_THOUGHTS]
        if template.goes_by_strength:
            _say_strength(payload, _STRENGTHS["low"])

    def _as_asked(self, payload: dict, effort: str | None) -> None:
        """What a reply goes by besides the chat: how much to think, and the temperature."""
        template = self._template(str(payload.get("model")))
        if passes_on(str(payload.get("model"))):
            # The other side knows its models better, except for what the person chose.
            if template and template.takes_levels and payload.get("think") is True:
                payload["think"] = effort if effort in _STRENGTHS else True
            return
        options = payload.get("options") or {}
        if "temperature" not in options and (template is None or template.warmth is None):
            payload["options"] = {**options, "temperature": USUAL_TEMPERATURE}
        if template is None or effort not in _STRENGTHS or payload.get("think") is False:
            return
        if template.goes_by_strength:
            _say_strength(payload, _STRENGTHS[effort])
        elif template.takes_levels and payload.get("think") is True:
            payload["think"] = effort

    def _template(self, model: str) -> _Template | None:
        """Asked for once. None while Ollama says nothing about the model."""
        file = _file_of(self.host, model)
        if file not in _TEMPLATES:
            if not (shown := self._show(model)):
                return None
            _TEMPLATES[file] = _Template(
                _skips_thoughts(shown),
                _shows_tools(shown),
                bool(_STRENGTH.search(str(shown.get("template") or ""))),
                _levels(shown),
                _own_sampling(shown).get("temperature"),
                _can_be_cut(shown),
                _mended_stops(shown),
            )
        return _TEMPLATES[file]

    def _may_think(self, model: str, options: dict | None) -> int:
        """After how many tokens the thoughts of this reply are ended for the model. 0 is never."""
        most = budget(str((options or {}).get("effort")), self.context_of(model) or 4096)
        if not most or passes_on(model):
            return 0
        template = self._template(model)
        if template is None or template.goes_by_strength or template.takes_levels:
            return 0
        return most if template.can_be_cut else 0

    def shows_tools(self, model: str) -> bool:
        """Whether *model* sees the tools that go with a request. Yes where that isn't known."""
        template = self._template(model)
        return template is None or template.shows_tools

    def _stay(self, model: str) -> Any:
        """How long Ollama is told to keep *model* after this request."""
        dial = BY_KEY["ollama.keep_alive"]
        if self.keep_alive != "0" and problem(dial, self.keep_alive):
            return dial.default  # Ollama refuses the whole request over one it can't read
        if not frees_at_once(self.keep_alive):
            return self.keep_alive
        if self._alone:
            return 0
        # Freed after each request, the model would be loaded again for the next one, and one
        # reply is several: the chat's name, every step with a tool.
        self.use_briefly(model)
        return BRIEF_STAY

    def use_briefly(self, model: str) -> None:
        """A reply uses *model*, or has had it loaded: with "Unload right away" it goes after."""
        if frees_at_once(self.keep_alive):
            _BRIEFLY_USED.add((self.host, model))

    def keep(self, m: dict) -> None:
        """Have a model that is in memory (*m*, from `loaded_models`) stay as long as the setting
        says now, if it is one of ours. Ollama takes that at once, also in the middle of a reply."""
        from .model_memory import seconds_left

        name = names_of(self.host, str(m.get("name") or ""), str(m.get("digest") or ""))[0]
        used = (self.host, model_key(name))
        left = seconds_left(m.get("expires_at"))
        with _uses:
            busy = used in _USES and _USES[used].running > 0
        # The same request for one that has just left would bring it back.
        going = not busy and left is not None and left < 5
        if going or not is_ours(*used):
            return
        # With the options it was loaded with: others that have been set since would load it anew.
        inside = picture_part.name_in_memory(self, name) if m.get("without_pictures") else ""
        payload = {
            "model": name,
            "stream": False,
            "options": dict(_LAST_ASKED[used]),
            "keep_alive": self._stay(name),
        }
        try:
            with self._noted(payload) as answered:
                asked = {**payload, "model": inside or name}
                r = requests.post(f"{used[0]}/api/generate", json=asked, timeout=10)
                if r.status_code == 200:
                    answered()
                    (_STAYING.add if never_frees(self.keep_alive) else _STAYING.discard)(used)
        except requests.RequestException:
            _log.debug("could not change how long %s stays", name, exc_info=True)

    def for_one_request(self) -> OllamaClient:
        """This client for a request that isn't part of a reply, such as a chat's name later on:
        nothing follows it, so "Unload right away" can be left to Ollama."""
        client = copy.copy(self)
        client._alone = True
        return client

    def reply_over(self) -> None:
        """Call this after every reply: with "Unload right away", now is when that is."""
        for model in used_briefly(self.host):
            self.unload(model)

    def memory_options(self, model: str) -> dict[str, Any]:
        """What this client has *model* loaded with. With others Ollama loads it again."""
        batch = self._batch_that_fits(model)
        return {
            **({"num_ctx": self.context_of(model)} if self.num_ctx else {}),
            **({"num_batch": batch} if batch else {}),
            **self.load_options,
        }

    def context_of(self, model: str) -> int | None:
        """The context length that *model* gets: the one from the settings, or what has room."""
        if not self.num_ctx or self.load_options.keys() & _BY_HAND:
            return self.num_ctx
        return context_that_fits(self.host, model, self.num_ctx)

    def _batch_that_fits(self, model: str) -> int:
        """What `_fits_now` has found out about *model* with this context, in this run or before."""
        if not self.num_ctx or self.load_options.keys() & _BY_HAND:
            return 0
        key = (self.host, memory_key(self.host, model), self.num_ctx)
        if key not in _BATCHES:
            from . import storage

            try:
                kept = storage.get(_BATCHES_KEPT, json.dumps(key))
            except Exception:
                _log.debug("could not read the batch of %s", model, exc_info=True)
                kept = None
            _BATCHES[key] = kept if isinstance(kept, int) else 0
        return _BATCHES[key]

    def _fits_now(self, model: str, since: int) -> bool:
        """After a load: False when a part of the model is on the processor and another load, with
        a smaller batch or a shorter context, puts it on the graphics card. *since* is where the log ended before it."""
        placed = ollama_log.placement(self.host, since)
        if placed is None:
            return True  # it was there already, or nobody says
        used = (self.host, memory_key(self.host, model))
        (_SPILLED.add if placed.spilled else _SPILLED.discard)(used)
        if not self.num_ctx or self.load_options.keys() & _BY_HAND:
            return True  # how much goes where is the person's own choice
        from . import tuning

        by_hand = self.num_ctx != tuning.AUTO_CONTEXT
        fits = placed.what_fits(_SHORTEST_CHOSEN if by_hand else _SHORTEST)
        if fits is None:
            return True
        context, batch = fits
        had, before = self.context_of(model) or 0, self._batch_that_fits(model) or placed.batch
        # Always less than the last time, or this would never end.
        if not (context < min(had, placed.context) or batch < before):
            return True
        _log.info(
            "%s fits with %d context and a batch of %d, not %s", model, context, batch, placed
        )
        key = (*used, self.num_ctx)
        _BATCHES[key] = batch
        if context < min(had, placed.context):
            _SHORTENED[key] = context
        if key in _SHORTENED:
            return False  # the batch goes with that context, and is as little worth keeping
        from . import storage

        try:
            storage.put(_BATCHES_KEPT, json.dumps(key), batch)
        except Exception:
            _log.debug("could not keep the batch of %s", model, exc_info=True)
        return False

    def spilled(self, model: str) -> bool:
        """Whether a part of *model* runs on the processor for want of room, as far as we saw it
        being loaded. Ollama's own answer has nothing about that on a Mac."""
        return (self.host, memory_key(self.host, model)) in _SPILLED

    def loads_again(self, m: dict) -> bool:
        """Whether our next message makes Ollama load a model again that is in memory (*m*, from
        `loaded_models`), because it has other memory options. False when that can't be told."""
        name = names_of(self.host, str(m.get("name") or ""), str(m.get("digest") or ""))[0]
        if "without_pictures" in m and picture_part.is_other(self, name, m["without_pictures"]):
            return True
        wanted, asked = self.memory_options(name), self.context_of(name)
        if _LAST_ASKED.get((self.host, model_key(name)), wanted) != wanted:
            return True
        loaded = int(m.get("context_length") or 0)
        if not loaded or not asked or loaded == asked:
            return False
        if loaded > asked:
            return True
        # Ollama doesn't go beyond what the model was made for, so a shorter one can be right.
        facts = self.facts(name)
        if not facts["context"] and (self.host, model_key(name)) in _LAST_ASKED:
            facts["context"] = loaded  # we asked for more, and this is what there was to have
        longest = facts["context"]
        return bool(longest) and loaded != min(asked, longest)

    def facts(self, model: str) -> dict[str, Any]:
        """What *model* can do ("tools", "thinking", "vision", …; None when Ollama doesn't say)
        and the longest context it was made for (0 when that isn't known): `{can, context}`.

        Ollama refuses a whole message over a request the model can't take, and cuts the start of
        a chat that is longer than the model's context, so both have to be known before. Its list
        of models has them; an older one is asked about the model itself, once.
        """
        key = (self.host, model_key(model))
        known = _FACTS.get(key)
        if known is None or not known["asked"] and (known["can"] is None or not known["context"]):
            shown = self._show(model)
            told = _facts_of(shown.get("capabilities"), _limit(shown, "context_length"))
            if known is not None:
                told = {**told, **{k: v for k, v in known.items() if v}}
            known = {**told, "asked": bool(shown)}
            if shown:
                _FACTS[key] = known
        return known

    def list_models(self) -> list[str]:
        """The names of the models that can chat, as the other clients list theirs."""
        return [m["name"] for m in self.list_models_detailed() if can_chat(m)]

    def list_models_detailed(self) -> list[dict]:
        """`/api/tags` as Ollama returns it: name, size, modified_at and `details`.

        Every one of them, embedding models too. The model browser needs sizes and
        quantization, which `list_models()` throws away. Raises OllamaError when the
        server can't be reached, so the caller can tell "nothing installed" from
        "Ollama isn't running".
        """
        host = self.host  # which can change in the settings meanwhile, see `loaded_models`
        try:
            r = requests.get(f"{host}/api/tags", timeout=10)
        except requests.ReadTimeout as e:
            raise OllamaError(f"Ollama at {host} is taking too long to answer.") from e
        except requests.RequestException as e:
            raise _no_connection(host, e) from e
        said = self._said(r)
        if r.status_code != 200 and said.get("error"):
            raise OllamaError(f"Ollama at {host} couldn't list its models: {_reason(r.text)}")
        models = said.get("models", "")
        if r.status_code != 200 or not isinstance(models, (list, type(None))):
            raise self._not_ollama()
        # Some proxies and custom builds omit "name"; an entry that can't be identified
        # is skipped rather than crashing the whole listing.
        rows = picture_part.sort_out(self, host, [m for m in models or [] if _is_listed(m)])
        self._note_files(host, rows)
        for m in rows:
            key, details = (host, model_key(str(m["name"]))), m.get("details")
            told = _facts_of(
                m.get("capabilities"),
                details.get("context_length") if isinstance(details, dict) else 0,
            )
            # The same name can stand for another file since the last look.
            if key not in _FACTS or told["can"] is not None or told["context"]:
                _FACTS[key] = {**told, "asked": False}
        return rows

    def _note_files(self, host: str, rows: list[dict]) -> None:
        """Note which file each of *rows* is, for `names_of`.

        A copy has the digest of its original. What `ollama create` made of a model has one of its
        own, and only `/api/show` tells that it runs the same file. So both are asked about, once,
        and nobody waits for that.
        """
        listed = {
            model_key(str(m["name"])): (str(m["name"]), str(m.get("digest") or "")) for m in rows
        }
        before, _LISTED[host] = _LISTED.get(host, {}), listed
        if before != listed:
            _note_under_new_names(host, before)
        parents = {
            model_key(str(m["name"])): model_key(str(details.get("parent_model") or ""))
            for m in rows
            if isinstance(details := m.get("details"), dict)
        }
        family = {key for key, parent in parents.items() if parent} | {*parents.values()}
        new = {digest: name for key, (name, digest) in listed.items() if key in family}
        new = {digest: name for digest, name in new.items() if (host, digest) not in _FILES}
        _FILES.update({(host, digest): digest for digest in new})

        def ask() -> None:
            for digest, name in new.items():
                shown = self._show(name)
                lines = str(shown.get("modelfile") or "").splitlines()
                file = [line for line in lines if line.startswith(("FROM ", "ADAPTER "))]
                # One that wants the memory shared out in another way is loaded anew for that. How
                # long a context it wants doesn't count, because we always say that ourselves.
                own = [line.split() for line in str(shown.get("parameters") or "").splitlines()]
                own = [p for p in own if p and p[0] in MEMORY_OPTIONS and p[0] != "num_ctx"]
                if file:
                    _FILES[host, digest] = f"{file} {own}"
            _note_under_new_names(host, listed)

        if new:
            threading.Thread(target=ask, name="cagentic-model-files", daemon=True).start()

    def _said(self, r: requests.Response) -> dict:
        """The JSON object in an answer; whatever answers with anything else isn't Ollama."""
        try:
            said = r.json()
        except ValueError:
            said = None
        if not isinstance(said, dict):
            raise self._not_ollama()
        return said

    def _not_ollama(self) -> OllamaError:
        return OllamaError(
            f"Something answers at {self.host}, but it isn't Ollama. Another program may be using "
            "its port."
        )

    def pull_stream(self, model: str) -> Iterator[dict]:
        """Stream `/api/pull` progress events for *model*.

        Each event is Ollama's own JSON line (`status`, and `digest`/`total`/
        `completed` while a layer downloads). Closing the generator closes the
        connection, which is how Ollama is told to stop; the layers it already
        has stay in its blob store, so pulling again resumes, until `pull_cleanup` removes them.
        The read timeout is a gap between lines, not a cap on the download.
        """
        try:
            r = hang_up.post(
                f"{self.host}/api/pull",
                json={"model": model, "stream": True},
                stream=True,
                timeout=(self.connect_timeout, max(self.read_timeout, 600.0)),
            )
        except requests.RequestException as e:
            raise _no_connection(self.host, e) from e
        try:
            if r.status_code != 200:
                # Ollama's own words ({"error": "..."}), not the chat-side advice
                # in _explain_http_error: a 404 here means the registry has no such
                # model, and "run ollama pull" is exactly what just failed.
                raise OllamaError(f"HTTP {r.status_code}: {_error_text(r.text)}")
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event
        except requests.RequestException as e:
            # Mid-download. requests reports a silent Ollama and one that went away with
            # the same exception types it uses for a refused connection, so the usual
            # explanation ("nothing is listening") would be wrong here.
            if "timed out" in str(e).lower():
                raise OllamaError("Ollama stopped responding during the download") from e
            raise OllamaError(f"Ollama closed the download before it finished ({e})") from e
        finally:
            r.close()

    def has_blob(self, digest: str) -> bool:
        """Whether Ollama already has this file (`sha256:…`) in its store."""
        return self._blob("HEAD", digest, timeout=30).status_code == 200

    def put_blob(self, digest: str, data: bytes) -> None:
        """Add one file to Ollama's store; Ollama checks it against *digest*."""
        r = self._blob("POST", digest, data=data, timeout=60)
        if r.status_code not in (200, 201):
            raise OllamaError(f"HTTP {r.status_code}: {_error_text(r.text)}")

    def _blob(self, method: str, digest: str, **kwargs: Any) -> requests.Response:
        # Raised as they come, requests' own errors read like the internet's.
        try:
            return requests.request(method, f"{self.host}/api/blobs/{digest}", **kwargs)
        except requests.RequestException as e:
            raise _no_connection(self.host, e) from e

    def put_blob_file(self, digest: str, path: Path, cancel: threading.Event) -> None:
        """Add one large file to Ollama's store, read from disk as it is sent.

        Ollama copies it and checks it against *digest*. Setting *cancel* breaks the copy
        off, and Ollama then discards what it had.
        """

        def chunks() -> Iterator[bytes]:
            with open(path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    if cancel.is_set():
                        raise OllamaError("The copy to Ollama was cancelled")
                    yield chunk

        try:
            r = hang_up.post(
                f"{self.host}/api/blobs/{digest}",
                data=chunks(),
                timeout=(self.connect_timeout, 600.0),
            )
        except requests.RequestException as e:
            raise OllamaError(f"Ollama closed the download before it finished ({e})") from e
        if r.status_code not in (200, 201):
            raise OllamaError(f"HTTP {r.status_code}: {_error_text(r.text)}")

    def version(self) -> tuple[int, ...]:
        """Ollama's version as numbers; (0,) when it doesn't say, as in a home-made build."""
        try:
            r = requests.get(f"{self.host}/api/version", timeout=(self.connect_timeout, 30.0))
            text = str(r.json().get("version") or "")
        except requests.ConnectionError as e:
            raise _no_connection(self.host, e) from e
        except (requests.RequestException, ValueError, AttributeError):
            return (0,)
        match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
        return tuple(int(n or 0) for n in match.groups()) if match else (0,)

    def models_folder(self) -> Path | None:
        """The folder this Ollama keeps its models in, read off an installed one.

        With none installed yet, off a test model of some fifty bytes: on Windows it is often a
        folder chosen in Ollama's own settings, and no variable tells which.
        """
        try:
            here = [m["name"] for m in self.list_models_detailed() if not m.get("remote_host")]
            for name in here[:5]:
                if folder := self._folder_of(name):
                    return folder
            return self._folder_of_a_test_model()
        except (OllamaError, requests.RequestException, ValueError, AttributeError):
            return None

    def _folder_of(self, model: str) -> Path | None:
        r = requests.post(f"{self.host}/api/show", json={"model": model}, timeout=30)
        text = str(r.json().get("modelfile") or "")
        match = re.search(r"^FROM (.+)[\\/]blobs[\\/]sha256-", text, re.MULTILINE)
        return Path(match[1].strip('"')) if match else None

    def _folder_of_a_test_model(self) -> Path | None:
        from . import ollama_support  # imports this module, and has such a model already

        data = ollama_support._header("llama")
        digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        with ollama_support._lock:  # both use the one name that is never listed
            self.put_blob(digest, data)
            try:
                for _event in self.create_stream(PROBE_MODEL, {"model.gguf": digest}):
                    pass
                return self._folder_of(PROBE_MODEL)
            finally:
                try:
                    self.delete_model(PROBE_MODEL)
                except OllamaError:
                    _log.debug("the test model could not be deleted", exc_info=True)

    def create_stream(self, model: str, files: dict[str, str]) -> Iterator[dict]:
        """Register files already in Ollama's store (name -> digest) as *model*."""
        try:
            with hang_up.post(
                f"{self.host}/api/create",
                json={"model": model, "files": files, "stream": True},
                stream=True,
                timeout=(self.connect_timeout, 600.0),
            ) as r:
                if r.status_code != 200:
                    raise OllamaError(f"HTTP {r.status_code}: {_error_text(r.text)}")
                for line in r.iter_lines():
                    event = json.loads(line) if line else None
                    if isinstance(event, dict):
                        yield event
        except (requests.RequestException, ValueError) as e:
            raise OllamaError(f"Ollama closed the download before it finished ({e})") from e

    def architecture(self, model: str) -> str:
        """The kind of model an installed one is ("llama"), as its file says; "" if unknown."""
        info = self._show(model, timeout=30).get("model_info")
        return str(info.get("general.architecture") or "") if isinstance(info, dict) else ""

    def load_check(self, model: str, cancel: threading.Event | None = None) -> str | None:
        """Load *model* once and unload it: why Ollama can't run it, "" if it can.

        A download can succeed for a model Ollama can't start (a vision part or
        architecture newer than its llama.cpp, a file kind it can't read), and the person
        used to find out only when their first message failed. None means that it can't be told:
        whatever went wrong isn't the file's fault (Ollama busy, too little memory, no answer in
        time), or *cancel* was set.

        An empty prompt with `keep_alive: 0` is Ollama's "unload this", answered at once
        without loading anything, so for a while this check passed every model. One
        second is the shortest stay that is still a load. It stays off the graphics card
        and asks for next to no context: the question is whether the file can be read, and
        a chat's own options cost ten times the memory and pushed other models out. A
        refusal is asked again with those options, so only what a chat would meet counts.
        """
        light = {"num_gpu": 0, "num_ctx": 2048, "use_mmap": True}
        body = ""
        for options in (light, {}):
            payload: dict[str, Any] = {
                "model": model,
                "prompt": "",
                "keep_alive": "1s",
                "stream": False,
                "options": dict(options),
            }
            self._apply_keep_alive(payload)
            with self._noted(payload) as answered:
                r = self._post_until(f"{self.host}/api/generate", payload, cancel, LOAD_CHECK_LIMIT)
                if r is not None and r.status_code == 200:
                    answered()
            body = r.text[:800] if r is not None else ""
            if r is not None and r.status_code == 200:
                return ""
            if r is None or r.status_code != 500 or _is_out_of_memory(body):
                return None
        _log.warning("%s was downloaded but doesn't load: %s", model, body)
        if known := _explain_known_error(500, body):
            return known
        # Ollama's words name the file by its path before they say what is wrong with it.
        reason = re.sub(r'^.*"[^"]*sha256-[^"]*":\s*', "", " ".join(_error_text(body).split()))
        return (
            f"{CANT_RUN}: it can't read this file ({reason[:160] or 'no reason given'}). "
            "Another file of the same model may work."
        )

    def _post_until(
        self, url: str, payload: dict, cancel: threading.Event | None, limit: float
    ) -> requests.Response | None:
        """POST, but give up after *limit* seconds or once *cancel* is set; None then, or when
        nothing answers. Hanging up is what makes Ollama stop what it was asked to do."""
        call, over = Call(), threading.Event()

        def watch() -> None:
            end = time.monotonic() + limit
            while not over.wait(0.1):
                if time.monotonic() > end or cancel is not None and cancel.is_set():
                    call.hang_up()
                    return

        threading.Thread(target=watch, name="cagentic-give-up", daemon=True).start()
        try:
            return call.post(url, json=payload, timeout=(self.connect_timeout, limit + 5))
        except requests.RequestException:
            return None
        finally:
            over.set()

    def load_error(self, model: str, options: dict) -> str:
        """What Ollama says when asked to load *model*; "" when it loads."""
        try:
            r = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": model,
                    "prompt": "",
                    "keep_alive": "1s",
                    "stream": False,
                    "options": options,
                },
                timeout=(self.connect_timeout, 30.0),
            )
        except requests.RequestException as e:
            raise OllamaError(_explain_connection_error(self.host, e)) from e
        return "" if r.status_code == 200 else _error_text(r.text)

    # How long an Ollama has to say something before what is asked of it is left to later.
    ANSWERS_WITHIN = 5.0

    # After this long without a word from it, Ollama is asked whether it is still there, this often,
    # and given up on after so many times without an answer: four minutes together.
    QUIET_FOR = 60.0
    LOOKS_EVERY = 30.0
    LOOKS = 5

    @contextlib.contextmanager
    def _unless_frozen(self) -> Iterator[_Signs]:
        """End the request made in here once Ollama has frozen. A slow model is waited for.

        A model may take half an hour for its first word, so that is how long a request waits. An
        Ollama that hung in the middle of a reply was waited for as long, and nothing said so.
        """
        signs, call, over = _Signs(), hang_up.current(), threading.Event()

        def look() -> None:
            looks = 0
            while not over.wait(self.LOOKS_EVERY):
                quiet = time.monotonic() - signs.last >= self.QUIET_FOR
                looks = looks + 1 if quiet and self.is_frozen() else 0
                if looks >= self.LOOKS and call is not None and not over.is_set():
                    signs.frozen = True
                    call.cut()
                    return

        if call is not None:
            threading.Thread(target=look, name="ollama-signs", daemon=True).start()
        try:
            yield signs
        finally:
            over.set()

    def is_frozen(self) -> bool:
        """Is something there that says nothing at all? Its version it tells at once, whatever it
        is busy with. Nobody being there isn't frozen: that is known at once as well."""
        try:
            requests.get(f"{self.host}/api/version", timeout=self.ANSWERS_WITHIN)
        except requests.Timeout:
            return True
        except requests.RequestException:
            pass
        return False

    def delete_model(self, model: str) -> None:
        """Remove *model* from Ollama's store. Raises OllamaError when it couldn't.

        One that isn't there any more is no failure: gone is what was asked for.
        """
        copy, digest = picture_part.name_in_memory(self, model), self.listed_digest(model)
        self.remove(model, self.host)
        others = [
            d for key, (_, d) in _LISTED.get(self.host, {}).items() if key != model_key(model)
        ]
        if copy and digest not in others:
            # It names the same file, which would stay on the disk for it.
            self.remove(copy, self.host)

    def remove(self, model: str, host: str) -> None:
        """One delete call, for one name."""
        try:
            r = requests.delete(f"{host}/api/delete", json={"model": model}, timeout=30)
        except requests.RequestException as e:
            raise _no_connection(host, e) from e
        if r.status_code == 200:
            return
        said = self._said(r)
        if r.status_code == 404:
            return
        # "remove C:\\…\\sha256-ab…: Access is denied." The path in front helps nobody.
        why = str(said.get("error") or "no reason given").rsplit(": ", 1)[-1].rstrip(".")
        if "used by another process" in why or "user-mapped section" in why:
            why = "its file is still in use"
        raise OllamaError(f"Ollama couldn't delete {model_names.title(model)}: {why}.")

    def load(self, model: str, call: Call | None = None) -> None:
        """Load *model* into memory and leave it there. Returns once it is ready.

        A request with no prompt is how Ollama is asked to load without replying.
        It carries the same options a chat does, because Ollama reloads a model
        whose options differ from the last request, which would undo the point.
        Hanging up *call* is how a load is cancelled; Ollama has no other way.
        Raises OllamaError with a plain reason when the model can't be loaded.
        """
        call = call or Call()
        # Each time with a smaller batch than before, so this ends.
        while True:
            since = ollama_log.mark(self.host)
            self._load(model, call)
            if call.ended or self._fits_now(model, since):
                return

    def _load(self, model: str, call: Call) -> None:
        payload: dict[str, Any] = {"model": model, "stream": False}
        # "Unload right away" is about after a reply; loading on purpose has to stick.
        if self.keep_alive is not None and frees_at_once(self.keep_alive):
            payload["keep_alive"] = "30m"
        self._apply_keep_alive(payload)
        # "Give up after" in the settings is for a model that has stopped talking. Shorter than
        # this it would end every load of a big one, which says nothing until it is over.
        limit = max(self.read_timeout, self.nonstream_read_timeout)
        try:
            with self._noted(payload) as answered:
                r = call.post(
                    f"{self.host}/api/generate",
                    json=self._as_loaded(payload),
                    timeout=(self.connect_timeout, limit),
                )
                if r.status_code == 200:
                    answered()
        except requests.RequestException as e:
            if call.ended:
                raise OllamaError("Loading was cancelled.") from e
            if isinstance(e, requests.ReadTimeout):
                minutes = round(limit / 60)
                raise OllamaError(
                    f"Ollama was still loading this model after {minutes} minutes, so Cagentic "
                    "stopped waiting. Restart Ollama, then try again.",
                    retry=False,
                ) from e
            raise _no_connection(self.host, e) from e
        if r.status_code != 200:
            raise self._failed(r.status_code, r.text, model)

    def _failed(
        self, status: int, body: str, model: str = "", answering: bool = False
    ) -> OllamaError:
        """Why Ollama refused a load or a message. The same words and `code` for both."""
        if status == 404:
            picture_part.forget(self.host)
        body = body[:3000]  # a model that doesn't fit is explained in five lines of a runner's log
        others: bool | None = None
        if status >= 500 and _is_out_of_memory(body):
            # "Unload other models" is no advice where there are none. Ollama frees those that
            # nobody uses by itself, so what is left now is in use.
            with contextlib.suppress(OllamaError):
                mine = memory_key(self.host, model)
                others = any(
                    memory_key(self.host, str(m.get("name")), str(m.get("digest") or "")) != mine
                    for m in self.loaded_models(strict=True)
                )
        error = _http_error(status, body, self.num_ctx, model, answering, others)
        if status == 400 and _NOT_FOR_CHAT.search(body):
            if "embedding" in (self.facts(model)["can"] or []):
                return ModelLoadError(
                    "This model only makes embeddings, for searching text, so it can't chat. "
                    "Pick another model."
                )
        return error

    def loaded_models(self, strict: bool = False, timeout: float = 5) -> list[dict]:
        """List currently-resident models (calls Ollama's /api/ps).

        Each entry has at least: name, size (total bytes), size_vram (bytes
        actually in GPU memory). When size_vram < size, the difference is
        being held in CPU/system RAM and the model is partially offloaded.
        Best-effort: returns [] if the endpoint is unreachable, unless *strict*,
        for a caller that has to tell "nothing loaded" from "Ollama isn't running"
        (OllamaUnreachableError) and from "it is there but doesn't answer".
        """
        # The address can change in the settings while this one answers. Its models then counted as
        # the next Ollama's, used there by somebody else, and stayed in memory when Cagentic quit.
        host = self.host
        with _uses:
            before = {used: replace(use) for used, use in _USES.items()}
        try:
            r = requests.get(f"{host}/api/ps", timeout=timeout)
            r.raise_for_status()
            rows = picture_part.as_models(self, host, r.json().get("models", []) or [])
            _by_our_clock(rows, r.headers.get("Date"))
            self._look_for_others(host, rows, before)
            return [_shared_out(m, host) for m in rows]
        except (requests.RequestException, ValueError, AttributeError) as e:
            if not strict:
                return []
            if isinstance(e, requests.Timeout):  # there, and busy
                raise OllamaError(_explain_connection_error(host, e)) from e
            raise _no_connection(host, e) from e

    # What `picture_part` asks of Ollama, at the address it began with.

    def show_at(self, host: str, model: str) -> dict:
        try:
            r = requests.post(f"{host}/api/show", json={"model": model}, timeout=30)
            shown = r.json() if r.status_code == 200 else {}
        except (requests.RequestException, ValueError):
            return {}
        return shown if isinstance(shown, dict) else {}

    def create_from(self, host: str, model: str, recipe: dict[str, Any]) -> None:
        """Make *model* of files that Ollama has, and wait for it."""
        try:
            r = requests.post(
                f"{host}/api/create", json={**recipe, "model": model, "stream": False}, timeout=120
            )
        except requests.RequestException as e:
            raise _no_connection(host, e) from e
        if r.status_code != 200 or '"error"' in r.text:
            raise OllamaError(f"HTTP {r.status_code}: {_error_text(r.text)}")

    def size_at(self, host: str, model: str) -> int:
        try:
            listed = requests.get(f"{host}/api/tags", timeout=10).json().get("models") or []
        except (requests.RequestException, ValueError, AttributeError):
            return 0
        same = (m for m in listed if model_key(str(m.get("name"))) == model_key(model))
        return int((next(same, None) or {}).get("size") or 0)

    def _show(self, model: str, timeout: float = 5) -> dict:
        """What `/api/show` says about one model; {} when it says nothing."""
        try:
            r = hang_up.post(f"{self.host}/api/show", json={"model": model}, timeout=timeout)
            data = r.json() if r.status_code == 200 else {}
        except (requests.RequestException, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def model_limits(self, model: str) -> dict:
        """What the model itself allows: `{context, layers, parameters}` from /api/show.

        `context` is the longest window it was trained for, `layers` how many can
        go on the graphics card, `parameters` the defaults its Modelfile sets.
        `vision` says whether it can look at a picture, and is absent when Ollama doesn't say.
        `thinks` is "never" or "always" for a model that leaves no choice whether it thinks first.
        Best-effort: anything that can't be read is 0 or empty, never guessed.
        """
        data = self._show(model)
        out: dict[str, Any] = {
            "context": _limit(data, "context_length"),
            "layers": _limit(data, "block_count"),
            "parameters": {},
        }
        if isinstance(data.get("capabilities"), list):
            out["vision"] = "vision" in data["capabilities"]
            if _skips_thoughts(data) is False:
                out["thinks"] = "always"
            elif not _KNOWS_THOUGHTS.search(f"{data['capabilities']} {data.get('template')}"):
                out["thinks"] = "never"
        if takes := ollama_env.cost(data.get("model_info")):
            out["context_cost"] = takes
        out["parameters"] = {name: f"{value:g}" for name, value in _own_sampling(data).items()}
        for line in str(data.get("parameters") or "").splitlines():
            name, _, raw = line.strip().partition(" ")
            if name and name != "stop":
                out["parameters"][name] = raw.strip().strip('"')
        return out

    def model_vram_status(self, name: str) -> dict | None:
        """Return {loaded, size, size_vram, cpu_bytes, cpu_percent, fully_gpu}
        for the given model name, or None if the model isn't currently loaded.
        """
        target = memory_key(self.host, name)
        for m in self.loaded_models():
            its = str(m.get("name") or m.get("model") or "")
            if memory_key(self.host, its, str(m.get("digest") or "")) == target:
                size = int(m.get("size") or 0)
                size_vram = int(m.get("size_vram") or 0)
                cpu = max(0, size - size_vram)
                pct = (cpu / size * 100) if size > 0 else 0
                return {
                    "loaded": True,
                    "size": size,
                    "size_vram": size_vram,
                    "cpu_bytes": cpu,
                    "cpu_percent": pct,
                    "fully_gpu": cpu == 0,
                    # Newer Ollama versions report the window it was loaded with.
                    "context": int(m.get("context_length") or 0),
                }
        return None

    def unload(self, model: str, timeout: float = 5) -> bool:
        """Tell Ollama to evict `model` from VRAM immediately.

        Ollama unloads a model when a request specifies keep_alive=0. We POST
        a no-op generate request with that flag. Best-effort: returns True on
        success, False otherwise. Used on shutdown so closing the
        window doesn't leave a 14B model resident in your GPU, hence the short
        *timeout*.
        """
        host = self.host
        try:
            r = requests.post(
                f"{host}/api/generate",
                json={"model": model, "keep_alive": 0},
                timeout=timeout,
            )
        except requests.RequestException:
            return False
        if r.status_code == 200:
            used = (host, memory_key(host, model))
            _LAST_ASKED.pop(used, None)
            with _uses:  # it is listed for as long as it takes to leave, as one that is overdue
                use = _USES.setdefault(used, _Use())
                use.times, use.theirs, use.seen = (time.time(),), False, float("-inf")
        return r.status_code == 200

    def let_go(self, model: str, patience: float) -> None:
        """For the end of this run: free *model*, unless another program uses it as well. That
        one's next message would have to wait until all of it is loaded again."""
        self.loaded_models(timeout=patience / 4)
        if used_elsewhere(self.host, model):
            _log.info("%s stays in memory, another program uses it", model)
        else:
            self.unload(model, timeout=patience / 2)

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
        think: bool | None = None,
    ) -> dict:
        """Non-streaming chat call. Returns the raw 'message' object.

        `think=False` asks a reasoning model to answer straight away (the chat
        title uses it); None leaves the model's own default."""
        options, effort = _effort(options)
        options, think = _thoughts(options, think)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _name_tool_results(messages),
            "stream": False,
            **_REFUSE_TOO_LONG,
        }
        if tools:
            payload["tools"] = tools
        if options:
            payload["options"] = options
        if think is None and self.think is False and (model, False) not in self._refused_think:
            think = False
        if think is not None:
            payload["think"] = think
        self._apply_keep_alive(payload)
        if effort:
            self._as_asked(payload, effort)
        try:
            with self._noted(payload) as answered:
                r = hang_up.post(
                    f"{self.host}/api/chat",
                    json=self._as_loaded(payload),
                    # Non-streaming: the read timeout is the whole-response
                    # budget, so it has to be generous on slow models / big
                    # contexts. Streaming has its own per-chunk timeout below.
                    timeout=(self.connect_timeout, self.nonstream_read_timeout),
                )
                if r.status_code == 200:
                    answered()
        except requests.RequestException as e:
            raise _chat_connection_error(self.host, e) from e
        if r.status_code != 200:
            body = r.text[:3000]
            if r.status_code == 400 and tools and _looks_like_tools_error(body):
                raise ToolsUnsupportedError(body)
            if r.status_code == 400 and think is not None and _looks_like_think_error(body):
                # A model with no reasoning switch can refuse the field itself.
                # Remembered, or a saved "thinking off" would be added right back.
                self._refused_think.add((model, think))
                again = {**(options or {}), "effort": effort} if effort else options
                return self.chat(model, messages, tools, again)
            raise self._failed(r.status_code, body, model)
        try:
            data = r.json()
        except ValueError:
            data = None
        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise OllamaError(
                f"What answered at {self.host} doesn't seem to be Ollama. Check the address in "
                "Settings > Models."
            )
        message = data["message"]
        message["usage"] = {
            "input": int(data.get("prompt_eval_count") or 0),
            "output": int(data.get("eval_count") or 0),
            "ms": int(data.get("total_duration") or 0) // 1_000_000,
        }
        if data.get("done_reason") == "length":
            message["stop_reason"] = "length"
        return message

    def short_answer(self, model: str, prompt: str, limit: int = 32) -> str:
        """A few words for the app itself, such as a chat's name; "" when there are none to have.

        With the options of a chat, because Ollama loads the model again for any others, and
        without reasoning, which would come first. Unlike `chat` it can be hung up on.

        Some models reason all the same (DeepSeek R1, LFM2.5 Thinking, Dec 2026). A few words were
        used up by that, the answer was empty, and no chat with them ever got a name. They get room
        to think first.
        """
        template = self._template(model)
        if template is not None and template.goes_by_strength:
            return self._without_a_thought(model, prompt, limit)
        thinks = (self.host, model) in _THINK_ANYWAY
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": limit + SHORT_THOUGHTS * thinks},
        }
        self._apply_keep_alive(payload)
        while True:
            with self._noted(payload) as answered:
                r = hang_up.post(
                    f"{self.host}/api/chat",
                    json=self._as_loaded(payload),
                    timeout=(self.connect_timeout, self.nonstream_read_timeout),
                )
                if r.status_code == 200:
                    answered()
            refused = r.status_code == 400 and _looks_like_think_error(r.text)
            if not refused or "think" not in payload:
                break
            del payload["think"]  # a model with no reasoning switch can refuse the field itself
        if r.status_code != 200:
            raise self._failed(r.status_code, r.text, model)
        data = r.json()
        message = data.get("message") or {}
        text = str(message.get("content") or "")
        thoughts, answer = split(text, str(message.get("thinking") or ""))
        if answer or not thoughts:
            return text
        if data.get("done_reason") != "length":
            return answer_in(thoughts)
        if thinks:
            return ""
        _THINK_ANYWAY.add((self.host, model))
        return self.short_answer(model, prompt, limit)

    def _without_a_thought(self, model: str, prompt: str, limit: int) -> str:
        """`short_answer` of a model that `_STRENGTH` fits, which picks who it speaks to first: itself,
        in thoughts, or the person. With that already written it has its answer in 6 tokens instead of
        80, so a chat has its name before the reply and not after it (Mete, Dec 2026)."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": _SPEAKS_AT_ONCE.format(re.sub(r"<\|\w+\|>", "", prompt)),
            "raw": True,
            "stream": False,
            # Now and then it goes on after its answer, with the next message.
            "options": {"temperature": 0.2, "num_predict": limit, "stop": ["<|"]},
        }
        self._apply_keep_alive(payload)
        with self._noted(payload) as answered:
            r = hang_up.post(
                f"{self.host}/api/generate",
                json=self._as_loaded(payload),
                timeout=(self.connect_timeout, self.nonstream_read_timeout),
            )
            if r.status_code == 200:
                answered()
        if r.status_code != 200:
            raise self._failed(r.status_code, r.text, model)
        return str(r.json().get("response") or "")

    def chat_stream(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
        think: bool | None = None,
    ) -> Iterator[dict]:
        """Streaming chat. Yields raw chunks (each has a 'message' delta)."""
        options, effort = _effort(options)
        options, wanted = _thoughts(options, self.think)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _name_tool_results(messages),
            "stream": True,
            **_REFUSE_TOO_LONG,
        }
        if tools:
            payload["tools"] = tools
        if options:
            payload["options"] = options
        # Reasoning is asked for by default and withdrawn per model once one refuses. Ollama
        # rejects `think` outright for a model that has no reasoning to give, so asking is the
        # only way to find out — and asking twice per session would be a wasted round trip on
        # every turn.
        #
        # "Thinking off" has to be said out loud: a reasoning model reasons when the field is
        # merely left out. An explicit think=False from the caller is the retry after a refusal,
        # and that one does leave it out.
        wanted = wanted is not False
        asks = think is not False and (model, wanted) not in self._refused_think
        if asks:
            payload["think"] = wanted
        self._apply_keep_alive(payload)
        if effort:
            self._as_asked(payload, effort)
        began = answering = False
        signs = _Signs()
        try:
            with (
                self._unless_frozen() as signs,
                self._noted(payload) as answered,
                hang_up.post(
                    f"{self.host}/api/chat",
                    json=self._as_loaded(payload),
                    # (connect, read): the read timeout is the max gap BETWEEN
                    # streamed chunks — not the whole-response budget. As long as
                    # tokens keep flowing, a long generation never times out.
                    timeout=(self.connect_timeout, self.read_timeout),
                    stream=True,
                ) as r,
            ):
                if r.status_code != 200:
                    body = r.text[:3000]
                    if r.status_code == 400 and tools and _looks_like_tools_error(body):
                        raise ToolsUnsupportedError(body)
                    if r.status_code == 400 and asks and _looks_like_think_error(body):
                        # Remember, then let the caller retry without it.
                        self._refused_think.add((model, wanted))
                        raise _ThinkingUnsupported(body)
                    raise self._failed(r.status_code, body, model)
                began = True
                for raw in r.iter_lines():
                    signs.last = time.monotonic()
                    # Ollama's stream names no charset, so requests hands over bytes whatever it
                    # is asked. The error below was cut out of the line as text: a model that
                    # crashed in the middle of a reply was reported as "TypeError: a bytes-like
                    # object is required, not 'str'".
                    line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    # A runner that dies after the reply started can't change the status
                    # code any more, so Ollama sends the error as a line of the stream. It
                    # used to be skipped, and the reply ended as if it had merely been cut.
                    if chunk.get("error") and not chunk.get("message"):
                        raise self._failed(500, line, model, answering)
                    answering = True
                    if chunk.get("done"):
                        answered()
                    yield chunk
        except requests.RequestException as e:
            if hang_up.stopped():
                return  # Stop: nothing broke, the reply just ends here
            if signs.frozen:
                raise OllamaError(
                    "Ollama is open but has stopped responding. Quit Ollama and start it again, "
                    "then send your message again.",
                    retry=False,
                ) from e
            raise _chat_connection_error(self.host, e, began) from e

    def read_ahead(
        self, model: str, messages: list[dict], tools: list[dict] | None, options: dict | None
    ) -> None:
        """Have a model that is in memory read a request, for one that begins the same way.

        It is asked the way it will be then, except that it ends after one word and that nothing is
        said about how long the model stays: Ollama leaves that as it is.
        """
        client = copy.copy(self)
        client.keep_alive = None
        for _ in client.chat_stream_assembled(
            model, messages, tools, {**(options or {}), "num_predict": 1}
        ):
            pass

    def chat_stream_assembled(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
        think: bool | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Higher-level streaming: yields ('delta', text) events as content
        arrives and ('thinking', text) events as reasoning does, then a single
        ('done', payload) with the fully assembled message and usage counters.

            payload = {
                'message': {'role','content','thinking','tool_calls'},
                'eval_count': int,
                'prompt_eval_count': int,
                'total_duration_ns': int,
                'load_duration_ns': int,   # putting the model into memory first
                'eval_duration_ns': int,   # writing, which is what "tokens per second" is about
                'stop_reason': 'length' when the reply was cut at a limit,
                'truncated': True when the connection closed before the reply was finished,
            }
        """
        full = thinking = ""
        # Tool calls can arrive in ANY chunk — not necessarily the final
        # `done` one. Accumulate them across the whole stream; reading only
        # the done chunk silently drops calls and the turn renders nothing.
        tool_calls: list[dict] = []
        role = "assistant"
        # Ollama returns reasoning in its own `thinking` field, and it stays apart from the answer.
        # It used to be wrapped in <think> tags inside the answer, which broke as soon as a model
        # mentioned those tags while thinking (see `reasoning`).
        try:
            stream = self.chat_stream(model, messages, tools, options, think=think)
            first = next(stream, None)
        except _ThinkingUnsupported:
            stream = self.chat_stream(model, messages, tools, options, think=False)
            first = next(stream, None)
        chunks: Any = iter(()) if first is None else _chain(first, stream)
        most, thoughts, began = -1, 0, time.monotonic_ns()
        writing = began
        handed_back = 0  # how many of its thoughts the model went on from
        before = wrote = 0  # nanoseconds until its thoughts were ended, and of writing them
        while True:
            chunk = next(chunks, None)
            if chunk is None:
                break
            msg = chunk.get("message") or {}
            if most < 0 and msg.get("thinking"):
                most = self._may_think(model, options)
            if most > 0 and msg.get("thinking"):
                writing = writing if thoughts else time.monotonic_ns()
                thoughts += 1  # one piece is one token
                if thoughts > most:
                    # Ollama can't limit it, and told only in words a model thinks as long as ever.
                    # It has still read all of this, so going on costs next to nothing.
                    most, handed_back = 0, thoughts
                    chunks.close()
                    before, wrote = (time.monotonic_ns() - t for t in (began, writing))
                    thinking += ENOUGH
                    yield ("thinking", ENOUGH)
                    so_far = f"<think>\n{thinking.strip()}\n</think>\n\n"
                    left = dict(options or {})
                    if int(left.get("num_predict") or 0) > 0:
                        left["num_predict"] = max(1, left["num_predict"] - thoughts)
                    chunks = self.chat_stream(
                        model,
                        [*messages, {"role": "assistant", "content": so_far}],
                        tools,
                        left,
                        think=think,
                    )
                    continue
            if msg.get("role"):
                role = msg["role"]
            thought = msg.get("thinking") or ""
            if thought:
                thinking += thought
                yield ("thinking", thought)
            delta = msg.get("content") or ""
            if delta:
                full += delta
                yield ("delta", delta)
            tc = msg.get("tool_calls")
            if tc:
                tool_calls.extend(tc)
            if chunk.get("done"):
                yield (
                    "done",
                    {
                        "message": {
                            "role": role,
                            "content": full,
                            "thinking": thinking,
                            "tool_calls": tool_calls,
                        },
                        "eval_count": int(chunk.get("eval_count") or 0) + handed_back,
                        # The thoughts it was handed back are counted above.
                        "prompt_eval_count": max(
                            0,
                            int(chunk.get("prompt_eval_count") or 0) - handed_back,
                        ),
                        "total_duration_ns": int(chunk.get("total_duration") or 0) + before,
                        "load_duration_ns": int(chunk.get("load_duration") or 0),
                        "eval_duration_ns": int(chunk.get("eval_duration") or 0) + wrote,
                        # "stop", or "length" when the reply ran into a limit
                        "stop_reason": chunk.get("done_reason"),
                    },
                )
                return

        # Stream ended without ever seeing a 'done' chunk — usually means the
        # Ollama worker died mid-response (Metal/OOM crash, kill, network
        # proxy closed the socket). Don't throw the partial response away;
        # synthesize a 'done' from what we accumulated so the caller can
        # still act on the content received so far.
        yield (
            "done",
            {
                "message": {
                    "role": role,
                    "content": full,
                    "thinking": thinking,
                    "tool_calls": tool_calls,
                },
                "eval_count": 0,
                "prompt_eval_count": 0,
                "total_duration_ns": 0,
                "truncated": True,
            },
        )
