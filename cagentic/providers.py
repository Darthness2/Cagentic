"""Client factory — resolves 'provider:model' strings to the right API client.

Used by both the CLI (cli.py) and the web gateway (gateway.py) so the same
provider-switching logic isn't duplicated.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import math
import os
import re
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple
from urllib.parse import urlparse

import requests

from . import config as _config
from . import hang_up
from .model_memory import Latest

_log = logging.getLogger(__name__)


def _positive_float(cfg: dict, key: str, default: float) -> float:
    raw = _config.get_value(cfg, key, default)
    try:
        value = float(raw) if not isinstance(raw, bool) else 0.0
    except (TypeError, ValueError):
        value = 0.0
    if value > 0 and math.isfinite(value):
        return value
    _log.warning("ignoring invalid %s=%r; using %s", key, raw, default)
    return default


def _integer(cfg: dict, key: str, default: int, *, positive: bool = False) -> int:
    raw = _config.get_value(cfg, key, default)
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = int(raw)
    except (TypeError, ValueError):
        _log.warning("ignoring invalid %s=%r; using %s", key, raw, default)
        return default
    if positive and value <= 0:
        _log.warning("ignoring invalid %s=%r; using %s", key, raw, default)
        return default
    return value


def parse_model(model_str: str) -> tuple[str, str]:
    """Split 'provider:model' into (provider, model_name).

    Plain model names (no colon, or starting with http) are treated as Ollama.
    Ollama model tags like 'llama3:8b' are also handled — only known provider
    prefixes (ollama, magnitude, openai, anthropic) are split off; everything else is
    treated as an Ollama model name.
    """
    _KNOWN_PROVIDERS = {"ollama", "magnitude", "openai", "anthropic"}
    if ":" in model_str and not model_str.startswith("http"):
        provider, _, name = model_str.partition(":")
        if provider.lower() in _KNOWN_PROVIDERS:
            return provider.lower(), name
    return "ollama", model_str


# Context windows by model-name prefix, longest prefix wins. Only the input
# window matters here — this drives compaction thresholds and the /context
# readout, not max_tokens.
#
# Before this table the window came from `ollama.num_ctx` (default 8192) for
# EVERY provider, so a 200k Claude model was told it had 8k and compacted away
# context it never needed to lose, while the compaction threshold itself was a
# flat 32000 that an 8k local model could never reach before overflowing.
#
# A service that says how much its models read at once is believed first (`_window_in`). OpenAI
# doesn't. As documented on 26 December 2026.
_CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    # Anthropic: a million since 4.6, and for whatever comes next.
    ("claude", 1_000_000),
    ("claude-3", 200_000),
    ("claude-opus-4-5", 200_000),
    ("claude-sonnet-4-5", 200_000),
    ("claude-haiku-4", 200_000),
    # OpenAI
    ("gpt-6", 1_050_000),
    ("gpt-5", 400_000),
    ("gpt-5.4", 1_050_000),
    ("gpt-5.4-mini", 400_000),
    ("gpt-5.4-nano", 400_000),
    ("gpt-5.5", 1_050_000),
    ("gpt-5.6", 1_050_000),
    ("chat-latest", 400_000),
    ("gpt-4.1", 1_047_576),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4", 8_192),
    ("gpt-3.5", 16_385),
    ("o1", 200_000),
    ("o3", 200_000),
    ("o4", 200_000),
)

# Used when a cloud model isn't in the table — better to assume a modern
# window than to inherit Ollama's 8k and silently over-compact.
_PROVIDER_FALLBACK_WINDOW = {"anthropic": 1_000_000, "openai": 128_000}


def context_window_for(model_spec: str, cfg: dict, default: int = 8192) -> int:
    """Input context window, in tokens, for a 'provider:model' spec.

    Resolution order: explicit per-model config override → what its service lists →
    known-model table → provider fallback → for Ollama tags, `ollama.num_ctx` (the only place
    the number is genuinely a local runtime setting rather than a model property).
    """
    if not isinstance(model_spec, str) or not model_spec.strip():
        return default

    if by_hand := window_by_hand(model_spec, cfg):
        return by_hand

    provider, name = parse_model(model_spec)

    if provider == "ollama":
        from . import tuning
        from .ollama_client import context_that_fits, known_facts

        # A local model's usable window is whatever Ollama was told to allocate, and Ollama goes
        # no further than what the model was made for. The meter used to say "22% of 32K" about
        # an 8K model whose chat no longer fitted (Dec 2026).
        longest = known_facts(ollama_host(cfg), name)["context"]
        asked = tuning.context_length(cfg)
        if tuning.read(cfg, "num_batch") is None and tuning.read(cfg, "num_gpu") is None:
            asked = context_that_fits(ollama_host(cfg), name, asked)
        return min(asked, longest) if longest else asked

    if provider == "magnitude":
        from .magnitude_client import known_context

        return known_context(name)

    if listed := cloud_status(cfg, provider).windows.get(name):
        return listed
    lowered = name.lower()
    best: tuple[int, int] | None = None  # (prefix length, window)
    for prefix, window in _CONTEXT_WINDOWS:
        if lowered.startswith(prefix) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), window)
    if best is not None:
        return best[1]
    return _PROVIDER_FALLBACK_WINDOW.get(provider, default)


def window_by_hand(model_spec: str, cfg: dict) -> int:
    """How much this model is to read as somebody wrote it in the settings, 0 when nobody did."""
    override = _config.get_model_capability(cfg, model_spec, "context_window")
    try:
        if override is not None and not isinstance(override, bool):
            return max(0, int(override))
    except (TypeError, ValueError):
        _log.warning("ignoring invalid context_window override for %s: %r", model_spec, override)
    return 0


class _Price(NamedTuple):
    """USD per million tokens."""

    input: float
    output: float
    cached: float  # what is read once more from the service's cache
    # A request longer than this costs more, all of it: how many times as much, read and written.
    long: int = 0
    long_input: float = 1.0
    long_output: float = 1.0


# What is read from the cache costs a tenth of the input rate, unless the table says otherwise. A
# write is 1.25x for the 5-minute TTL. Cagentic's cache_control blocks use the default (5-minute)
# TTL — see anthropic_client._build_body — so 1.25 is the right multiplier here; a 1h TTL would be
# 2.0. OpenAI's models since GPT-5.6 cost the same for one, and the earlier ones report none.
CACHE_READ_RATE = 0.10
CACHE_WRITE_RATE = 1.25

_LONG_AT_OPENAI = (272_000, 2.0, 1.5)

# From the two services' price lists, on 26 December 2026. By the whole name, never by how it
# begins: Opus 5.6 was priced like Opus 5, a quarter too high, and the next one would be, too. A
# confidently wrong price is worse than no price, so a model that isn't here reports its token
# counts with no dollar figure and points the user at the config override. Add rates with:
#     /set models.openai:gpt-4o.pricing 2.50,10.00
_PRICES: dict[str, _Price] = {
    "claude-fable-5-2": _Price(8.00, 40.00, 0.20),
    "claude-mythos-5-2": _Price(8.00, 40.00, 0.20),
    "claude-fable-5-1": _Price(10.00, 50.00, 0.25),
    "claude-mythos-5-1": _Price(10.00, 50.00, 0.25),
    "claude-fable-5": _Price(10.00, 50.00, 1.00),
    "claude-mythos-5": _Price(10.00, 50.00, 1.00),
    "claude-opus-5-6": _Price(4.00, 20.00, 0.20),
    "claude-opus-5-5": _Price(4.00, 20.00, 0.20),
    "claude-opus-5": _Price(5.00, 25.00, 0.50),
    "claude-opus-4-8": _Price(5.00, 25.00, 0.50),
    "claude-opus-4-7": _Price(5.00, 25.00, 0.50),
    "claude-opus-4-6": _Price(5.00, 25.00, 0.50),
    "claude-opus-4-5": _Price(5.00, 25.00, 0.50),
    "claude-sonnet-5-6": _Price(2.00, 10.00, 0.10),
    "claude-sonnet-5-5": _Price(2.00, 10.00, 0.10),
    "claude-sonnet-5": _Price(2.00, 10.00, 0.20),
    "claude-sonnet-4-6": _Price(3.00, 15.00, 0.30),
    "claude-haiku-5-5": _Price(0.10, 0.50, 0.01, 100_000, 5.0, 5.0),
    "claude-haiku-4-5": _Price(1.00, 5.00, 0.10),
    "gpt-6.3-astra": _Price(8.00, 40.00, 0.40, *_LONG_AT_OPENAI),
    "gpt-6.2-astra": _Price(8.00, 40.00, 0.40, *_LONG_AT_OPENAI),
    "gpt-6-astra": _Price(10.00, 50.00, 1.00, *_LONG_AT_OPENAI),
    "gpt-6.2-sol": _Price(2.00, 10.00, 0.10, *_LONG_AT_OPENAI),
    "gpt-6.1-sol": _Price(2.00, 10.00, 0.10, *_LONG_AT_OPENAI),
    "gpt-6-sol": _Price(2.00, 10.00, 0.20, *_LONG_AT_OPENAI),
    "gpt-6.1-terra": _Price(1.00, 5.00, 0.05, *_LONG_AT_OPENAI),
    "gpt-6-luna": _Price(0.10, 0.50, 0.01, *_LONG_AT_OPENAI),
    "gpt-5.6": _Price(5.00, 30.00, 0.50, *_LONG_AT_OPENAI),
    "gpt-5.6-sol": _Price(5.00, 30.00, 0.50, *_LONG_AT_OPENAI),
    "gpt-5.6-terra": _Price(2.00, 12.00, 0.20, *_LONG_AT_OPENAI),
    "gpt-5.6-luna": _Price(0.20, 1.20, 0.02, *_LONG_AT_OPENAI),
    "gpt-5.5": _Price(5.00, 30.00, 0.50, *_LONG_AT_OPENAI),
    "gpt-5.4": _Price(2.50, 15.00, 0.25, *_LONG_AT_OPENAI),
    "gpt-5.4-mini": _Price(0.75, 4.50, 0.075),
    "gpt-5.4-nano": _Price(0.20, 1.25, 0.02),
    "gpt-5.2": _Price(1.75, 14.00, 0.175),
    "gpt-5.1": _Price(1.25, 10.00, 0.125),
    "chat-latest": _Price(5.00, 30.00, 0.50),
    "gpt-4.1": _Price(2.00, 8.00, 0.50),
    "gpt-4.1-mini": _Price(0.40, 1.60, 0.10),
    "gpt-4o": _Price(2.50, 10.00, 1.25),
    "gpt-4o-mini": _Price(0.15, 0.60, 0.075),
}
# "claude-haiku-4-5-20251001", "gpt-5.4-2026-03-05": the same model at the same price.
_SNAPSHOT = re.compile(r"-(?:\d{8}|\d{4}-\d\d-\d\d)$")


def is_paid(model_spec: str, cfg: dict) -> bool:
    """Whether each message to this model costs money, by its length."""
    provider = parse_model(model_spec)[0]
    own = own_service(cfg) if provider == "openai" else ""
    return provider in CLOUD and (not own or is_public(own))


def price_for(model_spec: str, cfg: dict) -> tuple[float, float] | None:
    """USD per million (input, output) tokens, or None when unknown.

    Ollama and Magnitude are local and therefore free — an explicit (0, 0) rather than None,
    so `/cost` can say "$0.00" instead of "unknown" for a local model.
    """
    price = _price(model_spec, cfg)
    return None if price is None else (price.input, price.output)


def _price(model_spec: str, cfg: dict) -> _Price | None:
    if not isinstance(model_spec, str) or not model_spec.strip():
        return None

    override = _config.get_model_capability(cfg, model_spec, "pricing")
    # `/set` writes a string, config.json may hold a list — accept both rather
    # than silently ignoring a rate the user believes they configured.
    if isinstance(override, str):
        override = [p.strip() for p in override.replace(" ", ",").split(",") if p.strip()]
    if isinstance(override, (list, tuple)) and len(override) == 2:
        try:
            rates = (float(override[0]), float(override[1]))
        except (TypeError, ValueError):
            _log.warning("ignoring invalid pricing override for %s: %r", model_spec, override)
        else:
            if rates[0] >= 0 and rates[1] >= 0:
                return _Price(*rates, rates[0] * CACHE_READ_RATE)
            _log.warning("ignoring negative pricing override for %s: %r", model_spec, override)
    elif override is not None:
        _log.warning("ignoring malformed pricing override for %s: %r", model_spec, override)

    provider, name = parse_model(model_spec)
    if provider in ("ollama", "magnitude") or not is_paid(model_spec, cfg):
        return _Price(0.0, 0.0, 0.0)
    if provider == "openai" and own_service(cfg):
        return None  # another service, which has prices of its own
    return _PRICES.get(_SNAPSHOT.sub("", name.lower()))


def ask_briefly(
    client: Any,
    model: str,
    prompt: str,
    *,
    limit: int = 0,
    count: Callable[[dict], None] | None = None,
) -> str:
    """Something short for the app itself, such as a chat's name, without paying for thoughts about
    it. *limit* is for the engines on this computer, which have a way of their own: with a cloud
    model what little it does think would count towards it. *count* hears what that used."""
    if hasattr(client, "short_answer"):
        longest = {"limit": limit} if limit else {}
        return str(client.short_answer(model, prompt, **longest) or "")
    ask = [{"role": "user", "content": prompt}]
    options = {"temperature": 0.2, "effort": "low", "think": False}
    reply = client.chat(model, ask, options=options) or {}
    if count is not None:
        count(reply.get("usage") or {})
    return str(reply.get("content") or "")


def estimate_cost(usage: dict, model_spec: str, cfg: dict) -> float | None:
    """USD for one request, or None when the model has no known rate.

    `input` from the providers is the *uncached* remainder, so cached tokens are
    billed separately rather than double-counted — that separation is the whole
    point of the Phase-1a caching work being measurable.

    A service that says what it charged is believed: OpenRouter does, in dollars.
    """
    charged = usage.get("charged")
    if isinstance(charged, (int, float)) and not isinstance(charged, bool):
        return float(charged)
    return _cost(usage, _price(model_spec, cfg), cached=True)


def cost_without_cache(usage: dict, model_spec: str, cfg: dict) -> float | None:
    """What the same request would have cost with no prompt caching — the
    counterfactual that makes the caching saving a number rather than a claim."""
    return _cost(usage, _price(model_spec, cfg), cached=False)


def _cost(usage: dict, price: _Price | None, *, cached: bool) -> float | None:
    if price is None:
        return None
    new, again, kept, written = (
        int(usage.get(key, 0) or 0) for key in ("input", "cache_read", "cache_write", "output")
    )
    dear = bool(price.long) and new + again + kept > price.long
    if cached:
        read = new * price.input + again * price.cached + kept * price.input * CACHE_WRITE_RATE
    else:
        read = (new + again + kept) * price.input
    return (
        read * (price.long_input if dear else 1.0)
        + written * price.output * (price.long_output if dear else 1.0)
    ) / 1_000_000.0


def abilities(model_spec: str, cfg: dict, *, ask: bool = True) -> list[str] | None:
    """What Ollama says one of its models can do ("tools", "vision", …); None when nobody knows.

    It is only asked, and waited for, when *ask*.
    """
    from .ollama_client import known_facts

    provider, name = parse_model(model_spec)
    if provider != "ollama" or not name:
        return None
    if ask:
        return build_client(cfg, "ollama").facts(name)["can"]
    return known_facts(ollama_host(cfg), name)["can"]


def takes_tools(model_spec: str, cfg: dict, *, ask: bool = True) -> bool:
    """Whether a model takes tool definitions as such, rather than described in its prompt.

    One that doesn't take them refuses the whole message, and it used to be asked all the same
    (Dec 2026). Some take them and never get to see them, see `_shows_tools` there. `tools_supported`
    in the config, noted after such a refusal, counts where nobody says beforehand.
    """
    from .ollama_client import known_to_hide_tools

    can = abilities(model_spec, cfg, ask=ask)
    if can is not None:
        if "tools" not in can:
            return False
        name = parse_model(model_spec)[1]
        if ask:
            return build_client(cfg, "ollama").shows_tools(name)
        return not known_to_hide_tools(ollama_host(cfg), name)
    return _config.get_model_capability(cfg, model_spec, "tools_supported", True) is not False


class MissingKeyError(RuntimeError):
    """No API key for this provider. The message is for a terminal; the app words its own."""


def ollama_host(cfg: dict) -> str:
    from .ollama_client import _normalize_host

    raw_host = os.environ.get("OLLAMA_HOST") or cfg.get("host", "http://localhost:11434")
    try:
        if not isinstance(raw_host, str):
            raise ValueError("not text")
        return _normalize_host(raw_host)
    except ValueError as exc:
        # One wrong digit in a saved port and the app didn't start any more, so nothing in it
        # could put the setting right. Ollama itself falls back on its own port, too.
        _log.warning("ignoring invalid host=%r (%s); using localhost", raw_host, exc)
        return "http://localhost:11434"


def most_threads(cfg: dict) -> int:
    """How many threads a model can use in the chosen Ollama; 0 when that is another computer.

    With one more than the processor runs at once, loading a model never ends (seen with 5 on 4
    cores, Ollama 0.40.25), and the settings took any number up to 512 until Dec 2026.
    """
    from .desktop import _is_local_host

    return (os.cpu_count() or 0) if _is_local_host(ollama_host(cfg)) else 0


def build_client(cfg: dict, provider: str = "ollama") -> Any:
    """Return an instantiated client for *provider*.

    Raises RuntimeError with a user-readable message if credentials are
    missing or the provider name is unknown.
    """
    if provider == "openai":
        from .openai_client import OpenAIClient  # noqa: F401

        api_key = cloud_key(cfg, provider)
        if not connected(cfg, provider):
            raise MissingKeyError(
                f"{service_name(cfg, provider)} API key not set.\n"
                "  Option 1: export OPENAI_API_KEY=sk-...\n"
                "  Option 2: run cagentic --login openai"
            )
        base_url = _config.get_value(cfg, "providers.openai.base_url", "https://api.openai.com/v1")
        if not isinstance(base_url, str) or not base_url.strip():
            _log.warning("ignoring invalid providers.openai.base_url=%r", base_url)
            base_url = OPENAI_URL
        client = OpenAIClient(api_key=api_key, base_url=base_url)
        if not api_key:
            del client._session.headers["Authorization"]
        heard = _hear_reply(_cloud_mark(cfg, provider), client._service)
        client._session.hooks["response"].append(heard)
        return client

    if provider == "anthropic":
        from .anthropic_client import AnthropicClient  # noqa: F401

        api_key = os.environ.get("ANTHROPIC_API_KEY") or _config.get_value(
            cfg, "providers.anthropic.api_key"
        )
        if not isinstance(api_key, str) or not api_key.strip():
            raise MissingKeyError(
                "Anthropic API key not set.\n"
                "  Option 1: export ANTHROPIC_API_KEY=sk-ant-...\n"
                "  Option 2: run cagentic --login anthropic"
            )
        cache = _config.get_value(cfg, "providers.anthropic.prompt_cache", True)
        claude = AnthropicClient(api_key=api_key, prompt_cache=cache is not False)
        heard = _hear_reply(_cloud_mark(cfg, provider), "Anthropic")
        claude._session.hooks["response"].append(heard)
        return claude

    if provider == "ollama":
        from . import tuning
        from .ollama_client import OllamaClient

        keep_alive = _config.get_value(cfg, "ollama.keep_alive", "30m")
        if isinstance(keep_alive, bool) or not isinstance(
            keep_alive, (str, int, float, type(None))
        ):
            _log.warning("ignoring invalid ollama.keep_alive=%r; using 30m", keep_alive)
            keep_alive = "30m"
        load_options = tuning.load_options(cfg)
        if 0 < most_threads(cfg) < load_options.get("num_thread", 0):
            del load_options["num_thread"]
        return OllamaClient(
            host=ollama_host(cfg),
            connect_timeout=_positive_float(cfg, "ollama.connect_timeout", 15.0),
            read_timeout=_positive_float(cfg, "ollama.read_timeout", 1800.0),
            nonstream_read_timeout=_positive_float(cfg, "ollama.nonstream_read_timeout", 1800.0),
            keep_alive=keep_alive,
            num_ctx=tuning.context_length(cfg),
            num_predict=_integer(cfg, "ollama.num_predict", -1),
            load_options=load_options,
            think=tuning.read(cfg, "think"),
            pictures_on_demand=tuning.read(cfg, "pictures_on_demand"),
        )

    if provider == "magnitude":
        from . import magnitude, tuning
        from .magnitude_client import MagnitudeClient

        return MagnitudeClient(
            magnitude.base_url(),
            read_timeout=_positive_float(cfg, "ollama.read_timeout", 1800.0),
            num_predict=_integer(cfg, "ollama.num_predict", -1),
            think=tuning.read(cfg, "think"),
            ensure=magnitude.engine.ensure,
            prepare=magnitude.engine.limit_context,
        )

    raise RuntimeError(
        f"Unknown provider '{provider}'. Supported: ollama, magnitude, openai, anthropic."
    )


_MODEL_CACHE: dict[str, list[str]] = {}
_MODEL_CACHE_AT = -math.inf
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_WARMING = False
# How long a list on the screen waits for an Ollama that is slow to answer.
PATIENCE = 1.0
# The Ollama whose models are asked for, by its address: what it said says nothing of another.
_OLLAMA_LIST: tuple[str, Latest | None] = ("", None)


class OnThisComputer(NamedTuple):
    ollama: list[dict]  # as `/api/tags` has them, and `unsupported`: why one can't be run, or ""
    magnitude: list[dict]
    problem: str  # why `ollama` is only what it said earlier, if anything; "" when it said so now
    running: bool  # whether Ollama is there, however slow
    asked: float  # when `ollama` was asked for (`time.monotonic`), which can be a while ago


def on_this_computer(cfg: dict, *, hurry: bool = False, patience: float = 12.0) -> OnThisComputer:
    """The models here, as the two engines list them.

    Without an answer, what this Ollama last said stands in: its models are still on the disk.
    In a *hurry* that happens after a second, unless it never said anything yet, and a question
    that is still open is not asked twice; otherwise the answer is to a question put just now, so
    it knows of a delete before it, or there is none within *patience* seconds.

    Each call also renews the names `list_all_models` keeps. Those were asked for at start and
    after a download only, so a model deleted in a terminal stayed on offer until a restart.
    """
    global _MODEL_CACHE, _OLLAMA_LIST
    from . import desktop, local_models
    from .ollama_client import can_chat

    client = build_client(cfg, "ollama")
    with _MODEL_CACHE_LOCK:
        host, asked = _OLLAMA_LIST
        if asked is None or host != client.host:
            asked = Latest(lambda: _listed(client))
            _OLLAMA_LIST = (client.host, asked)
    if hurry:
        answer = asked.look(PATIENCE if asked.last().number else patience)
    else:
        answer = asked.look(patience, after=asked.mark())
    rows: list[dict] = list(answer.value or [])
    slow = answer.error is None or isinstance(answer.error.__cause__, requests.ReadTimeout)
    names = {str(m["name"]) for m in rows}
    known = answer.value is not None or desktop.ollama_is_missing(client.host)
    big = local_models.installed(names if known else None, PATIENCE if hurry else patience)
    moved = {
        name for m in big for name in m.get("shared") or ()
    }  # Magnitude runs these: not there twice
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE = {
            **_MODEL_CACHE,
            "ollama": [str(m["name"]) for m in rows if can_chat(m) and m["name"] not in moved],
            "magnitude": [m["name"] for m in big],
        }
    return OnThisComputer(
        ollama=rows,
        magnitude=big,
        problem=_list_problem(client.host, answer.error, answer.late),
        running=slow and answer.value is not None,
        asked=answer.asked,
    )


def _listed(client: Any) -> list[dict]:
    from . import ollama_support

    models = client.list_models_detailed()
    problems = ollama_support.known_problems(client, models)
    return [{**m, "unsupported": why} for m, why in zip(models, problems)]


def _list_problem(host: str, error: Exception | None, late: bool) -> str:
    from .desktop import _is_local_host
    from .ollama_client import OllamaError, OllamaUnreachableError

    if error is None:
        return "Ollama is taking long to answer." if late else ""
    if isinstance(error, OllamaUnreachableError):
        return (
            "Ollama isn't running."
            if _is_local_host(host)
            else f"Ollama can't be reached at {host}."
        )
    return str(error) if isinstance(error, OllamaError) else "Ollama didn't answer."


def sent_to(model_spec: str) -> str:
    """The provider that reads what this model is told; "" when it stays on this computer.

    A cloud model in Ollama's list ("gpt-oss:120b-cloud") counts: Ollama only passes it on.
    """
    from .ollama_client import passes_on

    provider, name = parse_model(model_spec)
    if provider == "magnitude":
        return ""
    if provider == "ollama":
        asked = _OLLAMA_LIST[1]
        rows = asked.last().value if asked else None
        listed = next((m for m in rows or [] if m["name"] == name), None)
        away = listed.get("remote_host") if listed else passes_on(name)
        return provider if away else ""
    return provider


# What OpenAI lists beside its chat models: search, speech, pictures, the old completions, and
# those that only its Responses API answers with (under these names; a service that passes them on
# as "openai/gpt-5-codex" has a way of its own).
_NOT_FOR_CHAT = re.compile(
    r"embed|rerank|whisper|\btts\b|transcribe|realtime|gpt-(?:[\w.]+-)?(?:audio|image|live)|dall-e"
    r"|^sora|moderation|^(?:babbage|davinci)-|^gpt-3\.5-turbo-instruct|^chatgpt-image"
    r"|^(?:o\d|gpt-\d[\d.]*)-pro\b|^gpt-\d[\d.]*-codex|^codex-|^o\d[\w-]*-deep-research|^computer-use",
    re.IGNORECASE,
)
# "gpt-5.6-2026-09-01" and "gpt-4-0613": a model as it was on that day.
_DATED = re.compile(r"-(?:\d{4}-\d\d-\d\d|\d{4})$")


# The providers that need a key, with their name and the variable that can hold one.
CLOUD = {"openai": ("OpenAI", "OPENAI_API_KEY"), "anthropic": ("Anthropic", "ANTHROPIC_API_KEY")}
OPENAI_URL = "https://api.openai.com/v1"
# The settings that say who is asked, and with which key: `save_cloud` writes them, never one
# without the other.
ACCESS = ("providers.openai.base_url", "providers.openai.api_key", "providers.anthropic.api_key")


class Cloud(NamedTuple):
    """What is known about a provider's key and address, for Settings and the lists."""

    # works; refused; no_credit; listed (it names its models to anybody, so that proves no key);
    # unreachable; unsuitable (something else answers there); empty (it has no model); unchecked
    status: str = "unchecked"
    problem: str = ""  # what is wrong and what to do about it, in a sentence or two
    field: str = ""  # which box in Settings that is about: "key", "address" or neither
    models: tuple[str, ...] = ()  # what the provider listed itself, as far as one can chat with it
    address: str = ""  # where the list really was, when "/v1" was left out
    windows: Mapping[str, int] = MappingProxyType({})  # how much a model reads, where it says so


# By provider, key and address, so that what one key came to is never said of another.
_CLOUDS: dict[tuple[str, str, str], Cloud] = {}


# What every key of OpenAI's own has in it: "OpenAI", in base64.
_FROM_OPENAI = "T3BlbkFJ"


def env_key(cfg: dict, provider: str) -> str:
    """The key in this computer's environment, as far as it is for the service in use."""
    key = (os.environ.get(CLOUD[provider][1]) or "").strip()
    return "" if provider == "openai" and own_service(cfg) and _FROM_OPENAI in key else key


def cloud_key(cfg: dict, provider: str) -> str:
    """The key in use for *provider*, "" without one.

    A key goes to the service it was given for and to nobody else. With OpenRouter's address saved
    beside it, the one for OpenAI was sent there, and back with OpenAI's address, OpenRouter's was
    sent to OpenAI (Dec 2026).
    """
    if key := env_key(cfg, provider):
        return key
    saved = _config.get_value(cfg, f"providers.{provider}.api_key")
    key = saved.strip() if isinstance(saved, str) else ""
    meant = _given_for(cfg, key) if provider == "openai" else ""
    return "" if meant and meant != _who(cfg) else key


def service_name(cfg: dict, provider: str) -> str:
    """Who answers under *provider*: the company, or the address of what stands in its place."""
    return provider == "openai" and _at(own_service(cfg)) or CLOUD[provider][0]


def _who(cfg: dict) -> str:
    return _at(own_service(cfg)) or "openai.com"


def _given_for(cfg: dict, key: str) -> str:
    """Whom the saved key was given for, "" when nobody noted it: the terminal saves keys, too."""
    noted = _config.get_value(cfg, "providers.openai.key_for")
    who, _, mark = noted.partition("#") if isinstance(noted, str) else ("", "", "")
    return who if key and mark == _mark_of(key) else ""


def _mark_of(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class WrongKeyError(ValueError):
    """What was pasted can't be the key it was pasted as. *goes_to* is the provider whose key it
    is, where that can be told."""

    def __init__(self, problem: str, goes_to: str = "") -> None:
        super().__init__(problem)
        self.goes_to = goes_to


_KEY_WRAPPER = re.compile(
    r"^(?:export\s+|setx?\s+|\$env:)?[A-Z][A-Z0-9_]*(?:KEY|TOKEN)(?:\s*[=:]\s*|\s+)(?=[^=\s])"
    r"|^(?:Authorization:\s*)?Bearer\s+|^x-api-key:\s*",
)


def pasted_key(text: str) -> str:
    """The key itself, out of what people paste.

    A line of a .env file, quotes from a chat or an invisible character from a web page were
    stored along with the key, and all the person got was a provider that refused it.
    """
    seen = "".join(ch for ch in text if ch not in "\u200b\u200c\u200d\u2060\ufeff").strip()
    return _KEY_WRAPPER.sub("", seen, count=1).strip(" \t\r\n;,\"'`\u201c\u201d\u2018\u2019")


def looks_like_a_key(key: str) -> bool:
    return len(key) <= 512 and key.isascii() and not any(ch.isspace() for ch in key)


# Whose key it is, by how it begins, and where that company's models answer.
_KEYS_OF = (
    ("sk-ant-", "Anthropic", ""),
    ("sk-proj-", "OpenAI", OPENAI_URL),
    ("sk-or-", "OpenRouter", "https://openrouter.ai/api/v1"),
    ("gsk_", "Groq", "https://api.groq.com/openai/v1"),
    ("hf_", "Hugging Face", "https://router.huggingface.co/v1"),
)


def new_key(
    cfg: dict, provider: str, pasted: str, address: str | None = None
) -> dict[str, str | None]:
    """What `save_cloud` is to save for a key as somebody pasted it. *address* is a new one that
    is saved with it. Raises WrongKeyError when the key can't be *provider*'s: finding out by
    asking would hand the key of one company to another.

    The address comes along for a service that can be told by its key. Pasted in the only place
    there is for it, a key from OpenRouter went to OpenAI, which said to copy it again (Dec 2026).
    """
    key = pasted_key(pasted)
    if not key:
        return {f"{provider}.api_key": None}
    if not looks_like_a_key(key):
        raise WrongKeyError(
            "That doesn't look like an API key. Copy it again and paste only the key."
        )
    _, whose, home = next((one for one in _KEYS_OF if key.startswith(one[0])), ("", "", ""))
    if provider == "anthropic":
        if whose and whose != "Anthropic":
            raise WrongKeyError(f"This is a key from {whose}.", "openai")
        if key.startswith("sk-") and not whose:
            raise WrongKeyError(
                "Anthropic's keys begin with sk-ant-, so this one is from another service."
            )
        return {"anthropic.api_key": key}
    there = address or own_service(cfg) or OPENAI_URL
    if there not in [url for _, _, url in _KEYS_OF]:
        return {"openai.api_key": key}  # a service in between can take the keys of others
    if whose == "Anthropic":
        raise WrongKeyError("This is a key from Anthropic.", "anthropic")
    moves = {"openai.base_url": home} if home and address is None and there != home else {}
    return {**moves, "openai.api_key": key}


def cloud_address(typed: str) -> str:
    """The address of OpenAI, or of a service that speaks its language, from what somebody typed.

    Raises ValueError for one nothing can connect to, with a sentence about it. A page of the
    service, copied from its documentation (".../v1/chat/completions"), stands for the service.
    """
    text = typed.strip().strip("\"'").strip()
    if not text:
        return OPENAI_URL
    try:
        if "://" not in text:
            text = f"{'https' if is_public(f'https://{text}') else 'http'}://{text}"
        parts = urlparse(text)
        _ = parts.port  # which raises for one above 65535
        usable = parts.scheme in ("http", "https") and parts.hostname and not re.search(r"\s", text)
    except ValueError:
        usable = False
    if not usable or not parts.hostname:
        raise ValueError(f"That address can't be used. It should look like {OPENAI_URL}")
    path = re.sub(
        r"/(?:chat/completions|completions|responses|models|embeddings)$",
        "",
        parts.path.rstrip("/"),
    )
    if parts.hostname.endswith("openai.com"):  # whose key must never travel unencrypted
        return f"https://{parts.netloc}{path or '/v1'}"
    return f"{parts.scheme}://{parts.netloc}{path}"


def save_cloud(cfg: dict, new: dict[str, str | None]) -> None:
    """Put keys and addresses in the settings: ``{"openai.base_url": …, "openai.api_key": …}``."""
    before = _config.get_value(cfg, "providers.openai.api_key")
    if isinstance(before, str) and before.strip() and not _given_for(cfg, before.strip()):
        _note_owner(cfg, before.strip())
    for place, value in new.items():
        _config.set_value(cfg, f"providers.{place}", value)
    if key := new.get("openai.api_key"):
        _note_owner(cfg, key)


def _note_owner(cfg: dict, key: str) -> None:
    _config.set_value(cfg, "providers.openai.key_for", f"{_who(cfg)}#{_mark_of(key)}")


def own_service(cfg: dict) -> str:
    """The address that stands in for OpenAI's, "" without one: LM Studio, llama.cpp's server or
    vLLM on this computer or another one in the house, or a service such as OpenRouter."""
    url = _config.get_value(cfg, "providers.openai.base_url")
    url = url.strip().rstrip("/") if isinstance(url, str) else ""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return "" if not host or f".{host}".endswith(".openai.com") else url


def connected(cfg: dict, provider: str) -> bool:
    """Whether there is somebody to ask: a provider there is a key for, or a program of one's own
    on this computer or in the house.

    Most of those take no key. Until Dec 2026 they were asked nothing without one: an LM Studio
    whose address had been saved stayed "Not connected", without a word about why.
    """
    if cloud_key(cfg, provider):
        return True
    own = own_service(cfg) if provider == "openai" else ""
    return bool(own) and not is_public(own)


def _cloud_mark(cfg: dict, provider: str) -> tuple[str, str, str]:
    url = _config.get_value(cfg, "providers.openai.base_url") if provider == "openai" else ""
    url = url.strip().rstrip("/") if isinstance(url, str) else ""
    return provider, cloud_key(cfg, provider), url or OPENAI_URL


def cloud_status(cfg: dict, provider: str) -> Cloud:
    """What is known about the key there is now. Asks nobody."""
    if not connected(cfg, provider):
        own = own_service(cfg) if provider == "openai" else ""
        wants = f"To use {_at(own)}, paste its key above. If it takes none, any word will do."
        return Cloud("", wants if own else "")
    return _CLOUDS.get(_cloud_mark(cfg, provider)) or Cloud()


def _at(base: str) -> str:
    """An address as a person says it: "localhost:1234"."""
    where = urlparse(base)
    return f"{where.hostname}:{where.port}" if where.port else where.hostname or base


def check_cloud(cfg: dict, provider: str) -> Cloud:
    """Ask *provider* what its key can use, and remember what that came to.

    The clients answer with a few names they know when they can't get a list, so a mistyped key
    looked connected, and so did any key without internet: "Connected, 7 models" (Dec 2026).
    Raises MissingKeyError without a key, where one is needed.
    """
    global _MODEL_CACHE
    if not connected(cfg, provider):
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE = {name: rows for name, rows in _MODEL_CACHE.items() if name != provider}
    client = build_client(cfg, provider)
    mark = _cloud_mark(cfg, provider)
    _LOOKED_AT[provider] = time.monotonic()  # whoever asked, `look_again` needn't right after
    found = _ask_cloud(client, provider, mark[2])
    known = _CLOUDS.get(mark) or Cloud()
    if found.status in ("works", "listed") and known.status == "no_credit":
        # Without credit the list still comes. Only an answer to a message shows that there is some.
        found = _no_credit(_service(client, provider), found.models)
    elif found.status == "unreachable":
        found = found._replace(models=known.models, windows=known.windows)
    _CLOUDS[mark] = found
    if found.address:
        _CLOUDS[(provider, mark[1], found.address)] = found._replace(address="")
    with _MODEL_CACHE_LOCK:
        if mark == _cloud_mark(cfg, provider):  # the key wasn't changed meanwhile
            _MODEL_CACHE = {**_MODEL_CACHE, provider: list(found.models)}
    return found


def _ask_cloud(client: Any, provider: str, base: str) -> Cloud:
    service = _service(client, provider)
    if provider == "anthropic":
        return _read_list(client, service, provider, "https://api.anthropic.com/v1", "?limit=1000")
    found = _read_list(client, service, provider, base)
    if found.status in ("unsuitable", "empty") and not re.search(r"/v\d\w*$", base):
        # Most of these services have their address end in /v1, and it is easily left out.
        better = _read_list(client, service, provider, f"{base}/v1")
        if better.status not in ("unsuitable", found.status):
            found = better._replace(address=f"{base}/v1")
            base = f"{base}/v1"
    if found.status == "works" and is_public(base) and base != OPENAI_URL:
        try:
            anybody = hang_up.get(f"{base}/models", timeout=(5.0, 10.0)).ok
        except requests.RequestException:
            anybody = False
        if anybody:
            found = found._replace(status="listed")
        if base.startswith("http://"):
            found = found._replace(
                problem="This address isn't encrypted, so your key and your messages can be read "
                "on their way. Use one that starts with https:// if there is one.",
                field="address",
            )
    return found


def _read_list(client: Any, service: str, provider: str, base: str, more: str = "") -> Cloud:
    try:
        r = client._session.get(f"{base}/models{more}", timeout=(5.0, 10.0))
        body = "" if r.ok else r.text[:2000]
    except requests.RequestException as exc:
        return _not_reached(service, base, exc)
    except (ValueError, AttributeError):  # an address or a key that makes no request
        _log.debug("%s can't be asked", service, exc_info=True)
        return Cloud("unsuitable", *_wrong_address(service))
    if r.status_code in (401, 403) and re.search(r"scope|permission", body):
        return Cloud(
            "refused",
            f"This key isn't allowed to see which models there are. Allow it that on {service}'s "
            "website, or make a key without restrictions.",
            "key",
        )
    if r.status_code == 403 and re.search(r"country|region|territory", body, re.IGNORECASE):
        return Cloud("refused", f"{service} doesn't offer its models where you are.")
    if r.status_code in (401, 403):
        return _refused(service, provider, client.api_key)
    if _is_unpaid(r.status_code, body):
        return _no_credit(service)
    if r.status_code == 429 or r.status_code >= 500:
        why = "is limiting requests" if r.status_code == 429 else "has a problem on its side"
        return Cloud(
            "unreachable", f"{service} {why} right now, so this key hasn't been checked yet."
        )
    try:
        listed = r.json() if r.ok else None
        if isinstance(listed, dict):  # a few services send the bare list
            listed = listed["data"]
        rows = [m for m in listed or [] if isinstance(m, dict) and m.get("id")]
    except (ValueError, KeyError, TypeError):
        listed, rows = None, []
    names = [str(m["id"]) for m in rows]
    if not isinstance(listed, list):
        return Cloud("unsuitable", *_wrong_address(service))
    if provider == "openai":
        names.sort()  # in no order of its own, where Anthropic's has the newest first
        # Three of four are the same models as they were on some day in the past.
        names = [n for n in names if not (_DATED.search(n) and _DATED.sub("", n) in names)]
    able = tuple(f"{provider}:{name}" for name in names if not _NOT_FOR_CHAT.search(name))
    if not able:
        # The address of LM Studio was called wrong until it had its first model.
        return Cloud(
            "empty",
            f"{service} lists no model that can chat."
            if is_public(base)
            else f"{service} has no model to chat with. Load or download one there, then check again.",
        )
    windows = {str(m["id"]): window for m in rows if (window := _window_in(m))}
    return Cloud("works", models=able, windows=windows)


# How a list of models says how much one reads at once: Anthropic; OpenRouter and Together; Groq;
# Mistral; vLLM.
_WINDOW_FIELDS = (
    "max_input_tokens",
    "context_length",
    "context_window",
    "max_context_length",
    "max_model_len",
)


def _window_in(listed: dict) -> int:
    for field in _WINDOW_FIELDS:
        window = listed.get(field)
        if isinstance(window, int) and window > 0:
            return window
    return 0


def _service(client: Any, provider: str) -> str:
    return client._service if provider == "openai" else CLOUD[provider][0]


def _refused(service: str, provider: str, key: str) -> Cloud:
    if not key:
        return Cloud("refused", f"{service} needs a key, and none is saved.", "key")
    variable = CLOUD[provider][1]
    if key == (os.environ.get(variable) or "").strip():
        return Cloud(
            "refused",
            f"{service} refused this key. It comes from {variable}, an environment variable of "
            "this computer, so it has to be changed there.",
            "key",
        )
    # Many services have theirs begin like OpenAI's, or like nobody's.
    other = " If it is from another service, save the address of that one, too."
    return Cloud(
        "refused",
        f"{service} refused this key. Copy it again, all of it, or make a new one there."
        + (other if service == "OpenAI" else ""),
        "key",
    )


def _no_credit(service: str, models: tuple[str, ...] = ()) -> Cloud:
    return Cloud(
        "no_credit",
        f"Your {service} account had no credit left at your last message. Add some on its "
        "website. Your next message shows whether it has arrived.",
        models=models,
    )


def _is_unpaid(status: int, body: str) -> bool:
    return status == 402 or status in (400, 429) and bool(re.search("quota|credit|billing", body))


def _wrong_address(service: str) -> tuple[str, str]:
    return (
        f"What answers at {service} has no list of models, so it isn't a service Cagentic can "
        "use. Check the address: most of them end in /v1.",
        "address",
    )


def is_public(base: str) -> bool:
    """Whether an address leads out of this computer and the network around it."""
    host = (urlparse(base).hostname or "").lower()
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return "." in host and not host.endswith(_IN_THE_HOUSE)


# Names that routers, Tailscale and the computers themselves give inside one's own network.
_IN_THE_HOUSE = (
    *(".local", ".lan", ".internal", ".localhost", ".localdomain"),
    *(".home", ".home.arpa", ".fritz.box", ".ts.net"),
)


def _not_reached(service: str, base: str, exc: Exception) -> Cloud:
    if base in (OPENAI_URL, "https://api.anthropic.com/v1"):
        return Cloud(
            "unreachable",
            f"{service} can't be reached right now, so this key hasn't been checked yet. Check "
            "your internet connection.",
        )
    if isinstance(exc, requests.exceptions.SSLError) and not isinstance(exc, requests.Timeout):
        return Cloud(
            "unreachable",
            f"There is no secure connection to {service}. If it is a program of your own, its "
            "address may have to start with http:// instead of https://.",
            "address",
        )
    if is_public(base):
        return Cloud(
            "unreachable",
            f"{service} can't be reached. Check its address and your internet connection.",
            "address",
        )
    return Cloud(
        "unreachable",
        f"Nothing answers at {service}. Start the program that runs there, or change the address.",
        "address",
    )


def _hear_reply(mark: tuple[str, str, str], service: str) -> Callable[..., None]:
    """What an answer to a message proves about the key it was sent with.

    A key that had been withdrawn since the last look still said "Connected" in Settings, right
    after a message was refused over it.
    """

    def hear(r: requests.Response, **_kw: Any) -> None:
        if r.request.method != "POST":
            return
        known = _CLOUDS.get(mark) or Cloud()
        if r.ok:
            if known.status in ("listed", "no_credit", "refused"):
                _CLOUDS[mark] = known._replace(status="works", problem="", field="")
            return
        if r.status_code == 401:
            _CLOUDS[mark] = _refused(service, *mark[:2])._replace(models=known.models)
        elif _is_unpaid(r.status_code, r.text[:2000]):
            _CLOUDS[mark] = _no_credit(service, known.models)

    return hear


def look_again(cfg: dict) -> None:
    """Check the keys that couldn't be checked yet, without keeping anybody waiting: a computer
    often starts Cagentic before its network is up, and then no cloud model was on offer."""

    def ask(provider: str) -> None:
        try:
            check_cloud(cfg, provider)
        except Exception:
            _log.debug("%s could not be checked", provider, exc_info=True)

    for provider in CLOUD:
        waited = time.monotonic() - _LOOKED_AT.get(provider, -math.inf)
        if waited < 10 or not connected(cfg, provider):
            continue
        if cloud_status(cfg, provider).status in ("unchecked", "unreachable", "empty"):
            _LOOKED_AT[provider] = time.monotonic()
            threading.Thread(target=ask, args=(provider,), daemon=True).start()


_LOOKED_AT: dict[str, float] = {}


def _cloud_models(cfg: dict, provider: str) -> list[str]:
    """The models this key can chat with at OpenAI or Anthropic, as far as they are known."""
    return list(check_cloud(cfg, provider).models)


def list_all_models(
    cfg: dict, *, cached_only: bool = False, max_age: float = 60.0
) -> dict[str, list[str]]:
    """Return a dict of provider → [model, …] for every configured provider.

    Ollama models are always included (if Ollama is reachable).
    Cloud providers are included when they are `connected`.
    """
    global _MODEL_CACHE, _MODEL_CACHE_AT
    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE and (cached_only or time.monotonic() - _MODEL_CACHE_AT < max_age):
            return {key: list(value) for key, value in _MODEL_CACHE.items()}
    if cached_only:
        return {"ollama": []}
    # What is on this computer goes into the cache by itself, as it may be renewed again while
    # the providers below, on the internet, are still being asked.
    on_this_computer(cfg)
    for provider in CLOUD:
        if connected(cfg, provider):
            try:
                check_cloud(cfg, provider)
            except Exception:
                _log.debug("%s could not be checked", provider, exc_info=True)

    with _MODEL_CACHE_LOCK:
        local = {key: _MODEL_CACHE[key] for key in ("ollama", "magnitude")}
        # Of the key there is now: another one may have been saved while the old one was asked.
        cloud = {p: list(cloud_status(cfg, p).models) for p in CLOUD if connected(cfg, p)}
        _MODEL_CACHE = {**local, **cloud}
        _MODEL_CACHE_AT = time.monotonic()
        return {key: list(value) for key, value in _MODEL_CACHE.items()}


def warm_model_cache(cfg: dict) -> threading.Thread:
    """Refresh provider model discovery without delaying CLI/gateway startup."""
    global _MODEL_WARMING
    with _MODEL_CACHE_LOCK:
        if _MODEL_WARMING or (_MODEL_CACHE and time.monotonic() - _MODEL_CACHE_AT < 60):
            return threading.Thread(name="cagentic-model-cache-noop")
        _MODEL_WARMING = True

    def refresh() -> None:
        global _MODEL_WARMING
        try:
            list_all_models(cfg, max_age=0)
        finally:
            with _MODEL_CACHE_LOCK:
                _MODEL_WARMING = False

    thread = threading.Thread(
        target=refresh,
        name="cagentic-model-discovery",
        daemon=True,
    )
    thread.start()
    return thread
