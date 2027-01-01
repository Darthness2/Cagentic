"""Shared parsing and validation for terminal and gateway commands."""

from __future__ import annotations

import difflib
import json
from typing import Any

from . import config, search_services, tuning

_NONE = object()  # no standard value: not a setting of a new installation
_BOOLEAN_SETTINGS = {
    "browser.enabled",
    "gateway.auto_port",
    "gateway.auto_start",
    "gateway.lan",
    "gateway.tailscale",
    "insecure_ssl",
    "ollama.stream",
    "proactive.desktop_notifications",
    "proactive.enabled",
    "yolo",
}
_PORT_SETTINGS = {"browser.port", "gateway.port"}


def boolean_value(value: Any, default: bool) -> bool:
    """Return only genuine booleans; config strings such as ``"false"`` are invalid."""
    return value if isinstance(value, bool) else default


def full_argument(arg1: str, arg2: str) -> str:
    """Reassemble the text after a slash command without losing spaces."""
    return (arg1 + (" " + arg2 if arg2 else "")).strip()


def parse_config_value(text: str) -> Any:
    """Parse JSON scalars/containers while leaving ordinary text as text.

    This gives both command surfaces the same behavior for values such as
    ``false``, ``8192``, ``null``, and ``["files", "web"]``. Unquoted model
    names, URLs, and durations remain strings.
    """
    value = text.strip()

    def reject_constant(constant: str) -> None:
        raise ValueError(f"non-finite JSON value: {constant}")

    try:
        return json.loads(value, parse_constant=reject_constant)
    except (json.JSONDecodeError, TypeError, ValueError):
        return value


def validate_config_key(key: str) -> str | None:
    """Return an actionable error for malformed dotted config keys."""
    parts = key.split(".")
    if not key or any(not part or any(ch.isspace() for ch in part) for part in parts):
        return "config key must use non-empty dot-separated names without spaces"
    return None


def _known_keys(settings: dict, within: str = "") -> set[str]:
    keys = set()
    for name, value in settings.items():
        keys.add(within + name)
        if isinstance(value, dict):
            keys |= _known_keys(value, f"{within}{name}.")
    return keys


def meant_key(key: str) -> str:
    """The setting that *key* is a slip for, or "". `num_ctx` was saved beside `ollama.num_ctx`,
    where nothing ever read it, and the answer was that it had been set."""
    known = _known_keys(config.defaults()) | {*tuning.BY_KEY, *_BOOLEAN_SETTINGS, *_PORT_SETTINGS}
    if key in known:
        return ""
    whole = [k for k in known if "." not in key and k.endswith(f".{key}")]
    near = whole if len(whole) == 1 else difflib.get_close_matches(key, sorted(known), 1, 0.9)
    return near[0] if near else ""


def validate_config_value(key: str, value: Any, cfg: dict | None = None) -> str | None:
    """Validate settings whose runtime contract Cagentic knows. Some limits depend on the others
    in *cfg*."""
    if key in _BOOLEAN_SETTINGS and not isinstance(value, bool):
        return f"{key} must be true or false"
    if key == "temperature" and value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
            return "temperature must be a number between 0 and 2, or null for the model's own"
    if key in _PORT_SETTINGS:
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
            return f"{key} must be an integer between 1 and 65535"
    if key in {
        "ollama.connect_timeout",
        "ollama.read_timeout",
        "ollama.nonstream_read_timeout",
    }:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < value <= 1e9  # a socket refuses a timeout much longer than that
        ):
            return f"{key} must be a positive number"
    if key == "ollama.num_predict" and (isinstance(value, bool) or not isinstance(value, int)):
        return "ollama.num_predict must be an integer"
    if key in tuning.BY_KEY and (wrong := tuning.problem(tuning.BY_KEY[key], value)):
        return wrong
    if key == "ollama.num_thread" and value and cfg is not None:
        from .providers import most_threads

        if 0 < (most := most_threads(cfg)) < value:
            return (
                f"This computer runs {most} threads at once. "
                "With more than that, a model never finishes loading."
            )
    if key == "proactive.interval":
        if isinstance(value, bool) or not isinstance(value, int) or not 30 <= value <= 3600:
            return "proactive.interval must be an integer between 30 and 3600 seconds"
    if key == "effort" and value not in ("low", "medium", "high"):
        return "effort must be low, medium, or high"
    if key == "shell.sandbox" and value not in ("auto", "off"):
        return "shell.sandbox must be auto or off"
    if key == "shell.network" and value not in ("deny", "allow"):
        return "shell.network must be deny or allow"
    if key == "shell.windows_sandbox" and value not in ("appcontainer", "off"):
        return "shell.windows_sandbox must be appcontainer or off"
    if key == "shell.session" and value not in ("auto", "off"):
        return "shell.session must be auto or off"
    if key == "tool_groups" and not (
        value is None
        or (
            isinstance(value, list)
            and all(isinstance(item, str) and item.strip() for item in value)
        )
    ):
        return "tool_groups must be null or a JSON list of group names"
    if key == "search.service" and value not in ("", None, *search_services.BY_ID):
        names = ", ".join(search_services.BY_ID)
        return f'search.service must be {names}, or "" for DuckDuckGo and Bing'
    if key == "search.searxng_url" and value:
        try:
            search_services.server_address(str(value))
        except ValueError as exc:
            return str(exc)
    texts = {"gateway.workspace", "host", "model", "providers.openai.base_url", "user_name"}
    if key in texts and not (value is None or isinstance(value, str)):
        return f"{key} must be text or null"
    return None


def put_right(cfg: dict) -> list[str]:
    """Give the settings Cagentic can't use their standard values. Returns the names of those.

    For a file somebody edited by hand. Every reader of a setting copes with some wrong values
    and trips over others, so the app starts from ones that all of them can use. A number or a
    true/false in quotes is only written differently, and is taken as meant.
    """
    standard = config.defaults()
    wrong: list[str] = []

    def usable(key: str, value: Any, shipped: Any) -> bool:
        if isinstance(shipped, (dict, list)):
            return isinstance(value, type(shipped))
        return validate_config_value(key, value) is None

    def visit(values: dict, prefix: str) -> None:
        for name, value in list(values.items()):
            key = prefix + str(name)
            shipped = config.get_value(standard, key, _NONE)
            if not usable(key, value, shipped) and isinstance(value, str):
                value = parse_config_value(value)
            if usable(key, value, shipped):
                values[name] = value
                if isinstance(value, dict):
                    visit(value, key + ".")
                continue
            if value is not None:  # null is how "nothing" is written
                wrong.append(key)
            if shipped is _NONE:
                del values[name]
            else:
                values[name] = shipped

    visit(cfg, "")
    return wrong


def apply_runtime_setting(state: Any, engine: Any, key: str, value: Any) -> bool:
    """Apply a validated setting to one live engine when possible."""
    if key == "temperature":
        engine.temperature = None if value is None else float(value)
        return True
    if key == "ollama.num_ctx" and hasattr(engine.client, "num_ctx"):
        engine.client.num_ctx = int(value or tuning.AUTO_CONTEXT)
        return True
    timeout_attributes = {
        "ollama.connect_timeout": "connect_timeout",
        "ollama.read_timeout": "read_timeout",
        "ollama.nonstream_read_timeout": "nonstream_read_timeout",
    }
    if key in timeout_attributes and hasattr(engine.client, timeout_attributes[key]):
        setattr(engine.client, timeout_attributes[key], float(value))
        return True
    if key == "ollama.num_predict" and hasattr(engine.client, "num_predict"):
        engine.client.num_predict = value
        return True
    if key == "ollama.stream":
        engine.stream = value
        return True
    if key == "ollama.keep_alive" and hasattr(engine.client, "keep_alive"):
        engine.client.keep_alive = value
        return True
    if key == "ollama.think" and hasattr(engine.client, "think"):
        engine.client.think = value
        return True
    if key == "ollama.pictures_on_demand" and hasattr(engine.client, "pictures_on_demand"):
        engine.client.pictures_on_demand = value
        return True
    dial = tuning.BY_KEY.get(key)
    if dial is not None and dial.kind == "load" and dial.name != "pictures_on_demand":
        options = getattr(engine.client, "load_options", None)
        if options is None:
            return False  # a cloud model is active; the next Ollama client reads the config
        # Replaced, not edited: a reply on another thread may be reading the old one.
        merged = {**options, dial.name: value}
        engine.client.load_options = {k: v for k, v in merged.items() if v is not None}
        return True
    if dial is not None and dial.name not in ("think", "num_predict"):
        # Sampling and conversation dials are read from the config on every turn.
        return True
    if key == "yolo":
        state.update(yolo=value)
        return True
    if key == "insecure_ssl":
        state.update(insecure_ssl=value)
        return True
    if key == "user_name":
        state.update(user_name=value.strip() if isinstance(value, str) and value.strip() else None)
        engine.refresh_system_prompt()
        return True
    if key == "effort":
        state.update(effort=value)
        engine.refresh_system_prompt()
        return True
    if key == "tool_groups":
        state.update(tool_groups=None if value is None else set(value))
        engine.refresh_system_prompt()
        return True
    if key == "github.token":
        state.update(github_token=value)
        return True
    return False


def switch_value(raw: str, current: bool) -> bool | None:
    """Parse a friendly on/off value; an omitted value toggles."""
    value = raw.strip().lower()
    if not value:
        return not current
    if value in {"on", "true", "1", "yes"}:
        return True
    if value in {"off", "false", "0", "no"}:
        return False
    return None


def context_window(config: dict, default: int = 8192, model_spec: str | None = None) -> int:
    """Context window for *model_spec*, or for the configured active model.

    Callers that don't track a model still get the right answer, because the
    persisted `model` is the one the session is running. Previously this read
    `ollama.num_ctx` unconditionally, so `/context` reported 8192 while talking
    to a 200k Claude model.
    """
    spec = model_spec or config.get("model")
    if isinstance(spec, str) and spec.strip():
        from .providers import context_window_for

        return context_window_for(spec, config, default=default)

    return tuning.context_length(config) if isinstance(config.get("ollama"), dict) else default
