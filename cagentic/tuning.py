"""The local-model dials: one table that every layer reads.

Ollama takes a dozen and a half options, and Cagentic only ever sent four of
them (`num_ctx`, `num_predict`, `keep_alive`, `temperature`); the rest needed a
Modelfile, and even those four needed the config file. This table is what
Settings > Tuning, `/set`, the Ollama client and the engine all agree on, so a
dial can't be accepted in one place and ignored in another.

Three kinds, because they act at different moments:

- ``load``   how Ollama puts the model in memory. These must go out with *every*
  request, the chat title included: Ollama reloads the model whenever they
  differ from the last request, so sending them only with replies would reload
  a 20 GB model twice per turn.
- ``sample`` how the next word is picked. Sent with replies only; titles,
  summaries and the learning pass choose their own settings on purpose.
- ``chat``   how Cagentic itself manages the conversation.

``None`` means automatic: nothing is sent, and the model's own Modelfile (or
Ollama) decides. That is the default for everything Cagentic didn't already
set, so an untouched install sends exactly what it always has. The one
exception is the context length, where Ollama's own choice doesn't work for
Cagentic; see `AUTO_CONTEXT`.

A leaf module: it imports nothing from the package but config's dotted lookups.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .config import get_value, set_value


@dataclass(frozen=True)
class Dial:
    key: str  # dotted config key
    kind: str  # "load" | "sample" | "chat"
    type: type  # int, float, bool, or object for keep_alive
    default: Any = None
    low: float = 0
    high: float = 0

    @property
    def name(self) -> str:
        return self.key.rsplit(".", 1)[-1]


DIALS: tuple[Dial, ...] = (
    # Anything shorter can't hold a question and its answer; 1 token was accepted until Dec 2026.
    Dial("ollama.num_ctx", "load", int, None, 1024, 10_485_760),
    Dial("ollama.keep_alive", "load", object, "30m"),
    Dial("ollama.num_gpu", "load", int, None, 0, 999),
    Dial("ollama.num_thread", "load", int, None, 1, 512),
    Dial("ollama.num_batch", "load", int, None, 2, 16384),  # with 1 Ollama crashes
    Dial("ollama.use_mmap", "load", bool),
    Dial("ollama.pictures_on_demand", "load", bool, False),
    Dial("ollama.read_timeout", "load", float, 1800.0, 0.1, 86_400),
    Dial("ollama.think", "sample", bool),
    Dial("ollama.num_predict", "sample", int, -1, -2, 1_048_576),
    Dial("ollama.seed", "sample", int, None, 0, 2_147_483_647),
    Dial("ollama.top_k", "sample", int, None, 0, 1000),
    Dial("ollama.top_p", "sample", float, None, 0, 1),
    Dial("ollama.min_p", "sample", float, None, 0, 1),
    Dial("ollama.repeat_penalty", "sample", float, None, 0.1, 2),
    Dial("ollama.repeat_last_n", "sample", int, None, -1, 1_048_576),
    Dial("ollama.presence_penalty", "sample", float, None, -2, 2),
    Dial("ollama.frequency_penalty", "sample", float, None, -2, 2),
    Dial("context.compact_at", "chat", int, 75, 20, 95),
    Dial("context.keep_recent", "chat", int, 24, 4, 200),
    Dial("context.max_steps", "chat", int, 1000, 1, 1000),
    Dial("ollama.llm_summarize", "chat", bool, False),
)
BY_KEY = {dial.key: dial for dial in DIALS}
BY_NAME = {dial.name: dial for dial in DIALS}

# The context length when none is chosen. Ollama's own choice is 4,096 tokens on most computers,
# and the tool schemas plus the system prompt are a fixed ~10k that every request carries and no
# amount of compaction can shrink. 32k clears that with room to work and is well within what
# current local models handle; a model made for less gets what it was made for.
AUTO_CONTEXT = 32768

# Passed straight through as Ollama `options`. The others have a client
# attribute (or an engine setting) of their own.
_LOAD_OPTIONS = ("num_gpu", "num_thread", "num_batch", "use_mmap")
# What Ollama loads a model with. When one of these changes, the next request loads it again.
MEMORY_OPTIONS = ("num_ctx", *_LOAD_OPTIONS)
# The dials that do that: one more, which is no option of Ollama's (`picture_part`).
LOADS_AGAIN = (*MEMORY_OPTIONS, "pictures_on_demand")
_SAMPLE_OPTIONS = (
    "seed",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
)


_DURATION = re.compile(r"-?(\d+(\.\d+)?(ms|s|m|h))+")


def frees_at_once(keep_alive: Any) -> bool:
    """Whether *keep_alive* is "unload right away", however it is written (0, "0m", "0.0s")."""
    if isinstance(keep_alive, str):
        text = keep_alive.strip()
        return text == "0" or bool(_DURATION.fullmatch(text) and not re.search("[1-9]", text))
    return not isinstance(keep_alive, bool) and keep_alive == 0


def never_frees(keep_alive: Any) -> bool:
    """Whether *keep_alive* is "until Ollama quits": anything below zero."""
    if isinstance(keep_alive, str):
        return keep_alive.strip().startswith("-") and not frees_at_once(keep_alive)
    return isinstance(keep_alive, (int, float)) and keep_alive < 0


def in_seconds(keep_alive: Any) -> float | None:
    """How long *keep_alive* is; infinity for "until Ollama quits", None when it says nothing."""
    if never_frees(keep_alive):
        return float("inf")
    if isinstance(keep_alive, str):
        units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", keep_alive)
        return sum(float(n) * units[unit] for n, unit in parts) if parts else None
    return None if keep_alive is None else float(keep_alive)


def problem(dial: Dial, value: Any) -> str | None:
    """Why *value* can't be used for *dial*, or None when it can."""
    if value is None and dial.default is None:
        return None
    if dial.type is object:  # keep_alive: "30m", or a number of seconds (-1 = forever)
        # Ollama refuses the whole request over a duration it can't read, so a typo here
        # would fail every message. So would infinity, which JSON has no word for.
        if value is None:
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= 1e9:
            return None
        if isinstance(value, str) and _DURATION.fullmatch(value):
            return None
        return f"{dial.key} must be a duration like 30m or 1h, a number of seconds, or null"
    if dial.type is bool:
        return None if isinstance(value, bool) else f"{dial.key} must be true or false"
    wanted = "a whole number" if dial.type is int else "a number"
    message = f"{dial.key} must be {wanted} from {dial.low:g} to {dial.high:g}"
    if dial.high >= 1_000_000:
        message = f"{dial.key} must be {wanted}, {dial.low:g} or more"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return message
    if not dial.low <= value <= dial.high:
        return message
    if dial.type is int and int(value) != value:
        return message
    return None


def read(cfg: dict | None, name: str) -> Any:
    """The dial's value in *cfg*; a missing or hand-broken one reads as the default."""
    dial = BY_NAME[name]
    value = get_value(cfg or {}, dial.key, dial.default)
    if problem(dial, value):
        return dial.default
    if name == "num_ctx" and value == AUTO_CONTEXT:
        return None  # up to 0.7.0 automatic was saved as this number, so it is in most files
    if value is not None and dial.type is int:
        return int(value)
    return value


def _present(cfg: dict | None, names: tuple[str, ...]) -> dict[str, Any]:
    return {name: value for name in names if (value := read(cfg, name)) is not None}


def load_options(cfg: dict | None) -> dict[str, Any]:
    return _present(cfg, _LOAD_OPTIONS)


def context_length(cfg: dict | None) -> int:
    """What Ollama is asked for. It goes out with every request, chosen or automatic."""
    return read(cfg, "num_ctx") or AUTO_CONTEXT


def sample_options(cfg: dict | None) -> dict[str, Any]:
    return _present(cfg, _SAMPLE_OPTIONS)


def values(cfg: dict | None) -> dict[str, Any]:
    return {dial.name: read(cfg, dial.name) for dial in DIALS}


def defaults() -> dict[str, Any]:
    return {dial.name: dial.default for dial in DIALS}


def store(cfg: dict, name: str, value: Any) -> None:
    dial = BY_NAME[name]
    set_value(cfg, dial.key, int(value) if dial.type is int and value is not None else value)
