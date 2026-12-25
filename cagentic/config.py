"""Persistent JSON config for Cagentic.

Stored at $XDG_CONFIG_HOME/cagentic/config.json (default ~/.config/cagentic/config.json).
File is chmod 600 since it can hold API tokens (GitHub PAT, MCP secrets, etc.), and on
Windows those values are also sealed with DPAPI on disk (see secret_store.py).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# The one package import config may have: secret_store is a leaf (it imports
# nothing from cagentic), so this can't close a cycle back to storage.
from . import secret_store

logger = logging.getLogger(__name__)

# config is the bottom of the import graph: storage.py (the SQLite store) imports
# config_dir from here, so this module must not import storage back — that cycle
# made `import cagentic` fail outright.
_SAVE_LOCK = threading.Lock()


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "cagentic"


def config_path() -> Path:
    return config_dir() / "config.json"


# Beside it, what couldn't be read any more when something was to be saved.
BROKEN = "config.broken.json"


_DEFAULTS: dict[str, Any] = {
    "model": None,
    "host": "http://localhost:11434",
    "temperature": 0.4,  # personal-assistant chat reads better with a little warmth
    "yolo": False,
    "user_name": None,  # how the assistant addresses you
    "tool_groups": None,  # None = cagentic.tools.DEFAULT_GROUPS
    "ollama": {
        # Was 8192, which was wired for 2024-era models and is no longer a
        # workable default: the tool schemas plus the system prompt are a fixed
        # ~10k tokens that every request carries and no amount of compaction can
        # shrink, so an 8k window left *negative* room for the conversation and
        # tripped the engine's own "little fits in this context" warning on the
        # very first turn. 32k clears the floor with room to work and is well
        # within what current local coding models handle.
        "num_ctx": 32768,
        "keep_alive": "30m",
        "stream": True,
    },
    # Cloud provider API keys and settings.
    # Models are addressed as "openai:<model>" or "anthropic:<model>".
    # Keys can also be set via OPENAI_API_KEY / ANTHROPIC_API_KEY env vars.
    "providers": {
        "openai": {
            "api_key": None,
            "base_url": "https://api.openai.com/v1",
        },
        "anthropic": {
            "api_key": None,
            # Cache the stable request prefix (tools + system + history tail).
            # Cache writes cost 1.25x and reads 0.1x, so for an agent loop that
            # re-sends the same prefix every step this is a large net win. Turn
            # it off only to debug a caching-related API error.
            "prompt_cache": True,
        },
    },
    "shell": {
        # "auto" confines run_bash/bash_async with the platform sandbox
        # (macOS sandbox-exec, Linux bubblewrap): reads are unrestricted,
        # writes are limited to the workspace. "off" runs unconfined.
        "sandbox": "auto",
        # "deny" cuts network access unless the individual call passes
        # network=true (which the user sees at the approval prompt).
        "network": "deny",
        # "auto" keeps one long-lived shell per workspace so `cd` and exported
        # variables survive between run_bash calls. "off" runs every command in
        # a fresh process (slower, but no shell lingers).
        "session": "auto",
    },
    # Pattern permission rules — "tool" or "tool(glob)", e.g.
    #   "allow": ["run_bash(git status*)", "run_bash(git diff*)"]
    #   "deny":  ["run_bash(rm -rf*)"]
    # Deny beats everything, including yolo. A workspace can add its own in
    # .cagentic/settings.json (shared) and .cagentic/settings.local.json
    # (personal, gitignore it).
    "permissions": {"allow": [], "deny": []},
    "github": {"token": None},
    "mcp": {"servers": {}},  # {name: {"command": [...], "env": {...}, "enabled": bool}}
    # Companion Chrome extension bridge. `sites` is a per-site permission
    # list of host globs — deny always wins, and a non-empty allow turns it
    # into an allow-list. Empty means "any site".
    "browser": {
        "enabled": True,
        "port": 8765,
        "sites": {"allow": [], "deny": []},
    },
    "gateway": {
        "port": 8700,
        "auto_port": True,  # try the next 20 ports when the preferred one is occupied
        "workspace_roots": None,
    },  # the gateway, which runs inside the desktop app
    "proactive": {
        "enabled": True,
        "interval": 60,
        "desktop_notifications": True,
    },
    # Lifecycle hooks: {event: [{"command": "...", "timeout": 10}, ...]}.
    # Declared here so `/config` shows the key exists rather than leaving it
    # an undocumented thing you had to read the source to discover.
    "hooks": {},
}


def _merge(base: dict, override: dict) -> dict:
    # A copy all the way down. Sections the file doesn't have were the defaults' own dicts, so a
    # key saved in Settings was a default from then on, and there again after it was removed.
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict:
    return read()[0]


def read() -> tuple[dict, str]:
    """The settings, and what is wrong with the file they are in, as a sentence, or "".

    There are always settings to go on with. The sentence is for a caller with somebody to tell.
    """
    p = config_path()
    try:
        raw = _read_bytes(p)
    except FileNotFoundError:
        return copy.deepcopy(_DEFAULTS), ""
    except OSError:
        logger.warning("could not open %s", p, exc_info=True)
        wrong = "couldn't be opened"
    else:
        data = _parse(raw)
        if data is not None:
            return _merge(_DEFAULTS, _map_secrets(data, secret_store.unprotect)), ""
        logger.warning("%s is damaged", p)
        wrong = "is damaged" if _worth_keeping(raw) else "was empty"
    return copy.deepcopy(_DEFAULTS), (
        f"Your settings file {wrong}, so Cagentic started with the standard settings."
        + (f" It is kept as {BROKEN} in the data folder." if wrong == "is damaged" else "")
    )


def _read_bytes(path: Path) -> bytes:
    """The file's content, tried again for a moment when it can't be opened.

    Windows refuses that while another program puts a new file in its place, as `save` does. The
    settings were the standard ones then, and the next save made them so for good.
    """
    for wait in (0.02, 0.05, 0.1, 0.2):
        try:
            return path.read_bytes()
        except FileNotFoundError:
            raise
        except OSError:
            time.sleep(wait)
    return path.read_bytes()


def _parse(raw: bytes) -> dict | None:
    """The settings in a file's bytes, or None if there are none to be read.

    json.loads finds out the encoding by itself. Windows editors like to save as UTF-16, or put
    a mark in front of UTF-8, and either made every setting the standard one.
    """
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _worth_keeping(raw: bytes) -> bool:
    """Whether there is anything in the file. A power cut on Windows leaves zeros."""
    return bool(raw.strip(b"\0\t\r\n "))


def _map_secrets(value: Any, fn: Any) -> Any:
    """A copy of `value` with every secret-named string passed through `fn`.

    Secrets are sealed on disk and plain in memory (secret_store.py), so the
    rest of the program never sees a sealed value; only load and save do.
    """
    if isinstance(value, dict):
        return {
            key: (
                fn(item)
                if is_secret_key(str(key)) and isinstance(item, str)
                else _map_secrets(item, fn)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_map_secrets(item, fn) for item in value]
    return value


def save(cfg: dict) -> None:
    """Persist the config atomically and privately.

    The file can hold API tokens, so the temp file is created 0600 BEFORE any
    bytes are written and fsynced before the replace.

    A file that can't be read is moved aside, not written over: with one comma missing it may
    still hold API keys and everything else somebody set.
    """
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = config_path()
    data = json.dumps(_map_secrets(cfg, secret_store.protect), indent=2)
    with _SAVE_LOCK:
        fd, tmp_name = tempfile.mkstemp(dir=str(d), prefix=".config.", suffix=".tmp")
        try:
            # fchmod is POSIX-only; on Windows the file inherits the user's own
            # config-directory ACL, which is already user-private.
            if hasattr(os, "fchmod"):
                os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if p.exists():
                raw = _read_bytes(p)
                if _parse(raw) is None and _worth_keeping(raw):
                    os.replace(p, p.with_name(BROKEN))
            os.replace(tmp_name, p)
        except OSError:
            logger.warning("config save failed for %s", p, exc_info=True)
            try:
                os.unlink(tmp_name)
            except OSError:
                logger.warning("could not clean up temp file %s", tmp_name, exc_info=True)
            raise


def default(key: str) -> Any:
    """The shipped value of a top-level setting."""
    return _DEFAULTS[key]


def defaults() -> dict:
    """The settings of a new installation."""
    return copy.deepcopy(_DEFAULTS)


def set_value(cfg: dict, dotted_key: str, value: Any) -> dict:
    parts = dotted_key.split(".")
    cur = cfg
    for k in parts[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value
    return cfg


def get_value(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in dotted_key.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def get_model_capability(cfg: dict, model_spec: str, capability: str, default: Any = None) -> Any:
    """Read model metadata without splitting dots that belong to model names."""
    models = cfg.get("models")
    if isinstance(models, dict):
        entry = models.get(model_spec)
        if isinstance(entry, dict) and capability in entry:
            return entry[capability]

    # Compatibility with older configs written through dotted set_value calls.
    provider, sep, model_name = model_spec.partition(":")
    providers = {"ollama", "magnitude", "openai", "anthropic"}
    legacy_name = model_name if sep and provider in providers else model_spec
    return get_value(cfg, f"models.{legacy_name}.{capability}", default)


def set_model_capability(cfg: dict, model_spec: str, capability: str, value: Any) -> None:
    """Store model metadata under the full, literal provider/model identifier."""
    models = cfg.setdefault("models", {})
    if not isinstance(models, dict):
        models = {}
        cfg["models"] = models
    entry = models.setdefault(model_spec, {})
    if not isinstance(entry, dict):
        entry = {}
        models[model_spec] = entry
    entry[capability] = value


def _mask(value: Any) -> str:
    """Mask a secret value for display, keeping a short hint of its shape."""
    s = str(value)
    if len(s) > 8:
        return s[:4] + "…" + s[-4:]
    return "••••"


_SECRET_KEY_NAMES = {
    "api_key",
    "authorization",
    "client_secret",
    "credential",
    "credentials",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "token",
}


def is_secret_key(key: str) -> bool:
    """Return whether a config key's final component conventionally holds a secret."""
    name = str(key).rsplit(".", 1)[-1].strip().lower().replace("-", "_")
    return name in _SECRET_KEY_NAMES or name.endswith(
        ("_api_key", "_password", "_private_key", "_secret", "_token")
    )


def redact_secrets(cfg: dict) -> dict:
    """Return a deep copy of `cfg` with every secret-bearing value masked.

    Masks: github.token, providers.<name>.api_key, SMTP/email password,
    and MCP server env secrets. Safe to print (e.g. /config) or expose to
    the gateway. Never mutates the input.
    """

    def visit(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    _mask(item)
                    if is_secret_key(str(key)) and item not in (None, "")
                    else visit(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [visit(item) for item in value]
        return copy.deepcopy(value)

    return visit(cfg)
