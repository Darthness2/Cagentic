"""Persistent JSON config for Cagentic.

Stored at $XDG_CONFIG_HOME/cagentic/config.json (default ~/.config/cagentic/config.json).
File is chmod 600 since it can hold API tokens (GitHub PAT, MCP secrets, etc.), and on
Windows those values are also sealed with DPAPI on disk (see secret_store.py).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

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


def backup_path() -> Path:
    """The same content as config.json, for the day that file can't be read."""
    return config_dir() / "config.backup.json"


_DEFAULTS: dict[str, Any] = {
    "model": None,
    "host": "http://localhost:11434",
    "temperature": None,  # automatic: the model's own, see OllamaClient._as_asked
    "yolo": False,
    "user_name": None,  # how the assistant addresses you
    "tool_groups": None,  # None = cagentic.tools.DEFAULT_GROUPS
    "ollama": {
        "num_ctx": None,  # automatic: tuning.AUTO_CONTEXT, or less if the model can't do that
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
    "mcp": {"servers": {}},  # {name: {"command": "npx", "args": [...], "env": {...}}}
    # Which search service web_search and deep research ask: "ollama", "tavily", "brave" or
    # "searxng". Empty reads DuckDuckGo and Bing (search_services.py).
    "search": {
        "service": "",
        "tavily_api_key": None,
        "brave_api_key": None,
        "searxng_url": "",
    },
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
        "workspace": None,  # the folder the app works in; None is the home folder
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


class Config(dict):
    """The settings in memory, with a copy of what they were when last read or saved.

    `save` needs that copy to write only what changed here. It used to write everything this
    process had in memory, so an open terminal and the app undid each other's changes, a hand
    edit made while the app was running disappeared, and the app's next save wiped the site
    rules set in the browser extension.
    """

    def __init__(self, values: dict) -> None:
        super().__init__(values)
        self.base: dict[str, Any] = copy.deepcopy(values)
        self.stamps: dict[tuple[str, ...], int] = {}  # of the file, when `reread` last looked
        self.mistake = ""  # what it said about the file then


# What every model got up to 0.7.1.2, whatever its makers say. It was saved into most files without
# anybody having chosen it, so it only counts where `save` noted that somebody did.
_OLD_TEMPERATURE = 0.4

_problem = ""


def file_problem() -> str:
    """What was wrong with the settings file this time, in words for the person, or ""."""
    return _problem


def _usable(stored: dict, shape: dict, ignored: list[str], within: str = "") -> dict:
    """`stored` without values where a group of settings belongs, such as "github": "ghp_…".

    One of those made every `cfg["github"].get(…)` fail later, somewhere else. The line stays in
    the file; it just isn't used.
    """
    out = {}
    for key, value in stored.items():
        inner = shape.get(key)
        if isinstance(inner, dict):
            if not isinstance(value, dict):
                if value:
                    ignored.append(f'"{within}{key}"')
                continue
            value = _usable(value, inner, ignored, f"{within}{key}.")
        out[key] = value
    return out


def _parse(raw: bytes) -> dict:
    """The settings in `raw`. Raises ValueError saying what is wrong, for a person to read."""
    if not raw.strip(b"\0 \t\r\n"):
        raise ValueError("is empty")
    try:
        # Bytes, not text: json works out the encoding, so a file saved from Notepad or
        # PowerShell (a byte order mark, or UTF-16) is read like any other.
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"has a mistake near line {exc.lineno}") from None
    except (UnicodeDecodeError, RecursionError):
        raise ValueError("is damaged") from None
    if not isinstance(data, dict):
        raise ValueError("doesn't hold settings")
    return data


def _keep_aside(raw: bytes) -> str:
    """Copy a file that can't be read next to the real one, and say so. It may be a hand edit
    with one comma missing, and the next save replaces config.json."""
    if not raw.strip(b"\0 \t\r\n"):
        return ""
    # Named by content, so starting ten times with the same mistake keeps one copy.
    aside = config_dir() / f"config.damaged-{hashlib.sha256(raw).hexdigest()[:8]}.json"
    try:
        if not aside.exists():
            shutil.copyfile(config_path(), aside)
            os.chmod(aside, stat.S_IRUSR | stat.S_IWUSR)  # it can hold keys
    except OSError:
        logger.warning("could not keep a copy of the damaged config", exc_info=True)
        return ""
    return f" That file is kept as {aside}."


def _recover(raw: bytes | None, why: str) -> dict:
    """What to run with when config.json is there but can't be used."""
    global _problem
    try:
        stored = _parse(backup_path().read_bytes())
        instead = "went back to the last settings it saved"
    except (OSError, ValueError):
        stored = {}
        instead = "started with the standard settings"
    kept = _keep_aside(raw) if raw is not None else ""
    _problem = f"Your settings file {why}, so Cagentic {instead}.{kept}"
    logger.warning("%s", _problem)
    return stored


def load() -> Config:
    global _problem
    stored: dict = {}
    try:
        raw = _patiently(config_path().read_bytes)
    except FileNotFoundError:
        pass
    except OSError as exc:
        stored = _recover(None, f"can't be opened ({exc.strerror or exc})")
    else:
        try:
            stored = _parse(raw)
        except ValueError as exc:
            stored = _recover(raw, str(exc))
    if stored.get("temperature") == _OLD_TEMPERATURE and not stored.get("temperature_chosen"):
        stored["temperature"] = None
    ignored: list[str] = []
    usable = _usable(stored, _DEFAULTS, ignored)
    if ignored:
        _problem = (
            f"Part of your settings file can't be used, so Cagentic skips it: "
            f"{', '.join(ignored)} should be a group of settings in {{ }}."
        )
        logger.warning("%s", _problem)
    return Config(_merge(copy.deepcopy(_DEFAULTS), _map_secrets(usable, secret_store.unprotect)))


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


_T = TypeVar("_T")


def _patiently(step: Callable[[], _T]) -> _T:
    """Run a file operation, waiting out another program that has the file open.

    Windows refuses to replace a file someone is reading, and to read one being replaced, so the
    app and a terminal (or a virus scanner) meeting at the wrong moment was a failed save.
    """
    for wait in (0.02, 0.05, 0.1, 0.2, 0.4):
        try:
            return step()
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(wait)
    return step()


def _lock_file(fh: Any, take: bool) -> None:
    """Take or let go of the lock on an open file. Raises OSError while another process has it."""
    if sys.platform == "win32":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK if take else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh, (fcntl.LOCK_EX | fcntl.LOCK_NB) if take else fcntl.LOCK_UN)


_let_go = 0.0  # when this process last gave the lock back


@contextlib.contextmanager
def _one_process_at_a_time() -> Iterator[None]:
    """Hold off the other Cagentic (app or terminal) between reading the file and replacing it.

    Best effort: where a folder can't be locked, or the lock stays taken, the save goes ahead. It
    lasts milliseconds, and not saving at all would be worse. On a slow disk it lasts a good part of
    a second, and with two seconds of patience a setting of the other process was lost (Jan 2027).

    One that saves again and again leaves a gap between two saves that is longer than the others'
    pause between two tries, or it has the lock again before any of them gets a turn.
    """
    global _let_go
    if time.monotonic() - _let_go < 0.03:
        time.sleep(0.03)
    try:
        fh = open(config_dir() / "config.lock", "a+b")
    except OSError:
        yield
        return
    with fh:
        locked = False
        deadline = time.monotonic() + 10
        while not locked:
            try:
                _lock_file(fh, True)
                locked = True
            except (BlockingIOError, PermissionError):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)
            except OSError:
                break
        try:
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    _lock_file(fh, False)
                _let_go = time.monotonic()


def _with_changes(stored: dict, before: dict, now: dict) -> dict:
    """`stored`, with what differs between `before` and `now` applied to it. Lists are one value."""
    out = dict(stored)
    for key, value in now.items():
        old, theirs = before.get(key), out.get(key)
        if isinstance(value, dict) and isinstance(theirs, dict):
            out[key] = _with_changes(theirs, old if isinstance(old, dict) else {}, value)
        elif key not in before or type(old) is not type(value) or old != value:
            out[key] = value
    for key in before:
        if key not in now:
            out.pop(key, None)
    return out


def _to_store(cfg: dict, now: dict) -> dict:
    """What config.json should say: the file as it is on disk, plus the changes made here."""
    global _problem
    try:
        raw = _patiently(config_path().read_bytes)
    except FileNotFoundError:
        # Reset in another window (`cagentic --reset-config`): only what changed since comes back.
        stored: dict = {}
    else:
        try:
            stored = _parse(raw)
        except ValueError as exc:
            kept = _keep_aside(raw)
            if not _problem or kept not in _problem:  # else `load` has said it already
                _problem = (
                    f"Your settings file {exc}, so Cagentic replaced it with the settings it was "
                    f"using.{kept}"
                )
                logger.warning("%s", _problem)
            return now
    if not isinstance(cfg, Config):
        return now
    return _merge(copy.deepcopy(_DEFAULTS), _with_changes(stored, cfg.base, now))


def _write(path: Path, data: str) -> None:
    """Replace `path` atomically and privately."""
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".config.", suffix=".tmp")
    try:
        # fchmod is POSIX-only; on Windows the file inherits the user's own
        # config-directory ACL, which is already user-private.
        if hasattr(os, "fchmod"):
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _patiently(lambda: os.replace(tmp_name, path))
    except OSError:
        logger.warning("config save failed for %s", path, exc_info=True)
        try:
            os.unlink(tmp_name)
        except OSError:
            logger.warning("could not clean up temp file %s", tmp_name, exc_info=True)
        raise


def save(cfg: dict) -> None:
    """Persist the config atomically and privately.

    Settings from `load` are merged into the file as it is now, so only what changed here is
    written (see Config). A plain dict is written as it stands.

    The file can hold API tokens, so the temp file is created 0600 BEFORE any
    bytes are written and fsynced before the replace.

    A file that can't be read is moved aside, not written over: with one comma missing it may
    still hold API keys and everything else somebody set.
    """
    config_dir().mkdir(parents=True, exist_ok=True)
    with _SAVE_LOCK, _one_process_at_a_time():
        # A copy, because another thread can change a setting while this one is being written:
        # that change must still count as unsaved afterwards.
        now = copy.deepcopy(dict(cfg))
        stored = _map_secrets(_to_store(cfg, now), secret_store.protect)
        if stored.get("temperature") == _OLD_TEMPERATURE == now.get("temperature"):
            stored["temperature_chosen"] = True
        data = json.dumps(stored, indent=2)
        _write(config_path(), data)
        if isinstance(cfg, Config):
            cfg.base = now
        with contextlib.suppress(OSError):
            # Always the same content, so a key removed in Settings is gone from here too.
            _write(backup_path(), data)


def reread(cfg: dict, *keys: str) -> str:
    """Take over what config.json says now about these settings. "", or what is wrong with it.

    For the ones that people write there by hand, going by a server's own instructions, and for what
    a terminal sets. The app only read them when it started, and closing its window doesn't end it.
    """
    if not isinstance(cfg, Config):
        return ""
    try:
        stamp = config_path().stat().st_mtime_ns
        if stamp == cfg.stamps.get(keys):
            return cfg.mistake
        raw = _patiently(config_path().read_bytes)
    except OSError:
        return cfg.mistake
    with _SAVE_LOCK:
        cfg.stamps[keys], cfg.mistake = stamp, ""
        try:
            stored = _parse(raw)
        except ValueError as exc:
            cfg.mistake = (
                f"Your settings file {exc}. What you change in it counts once that is corrected."
            )
            return cfg.mistake
        stored = {key: stored[key] for key in keys if key in stored}
        fresh = _map_secrets(_usable(stored, _DEFAULTS, []), secret_store.unprotect)
        for key in keys:
            if cfg.get(key) != cfg.base.get(key):
                continue  # changed here, and not saved yet
            value = fresh.get(key, copy.deepcopy(_DEFAULTS.get(key)))
            for settings in (cfg, cfg.base):
                if value is None:
                    settings.pop(key, None)
                else:
                    settings[key] = copy.deepcopy(value)
    return ""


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


def set_for_this_run(cfg: dict, dotted_key: str, value: Any) -> None:
    """Change a setting in memory only: a later save of something else doesn't write it."""
    set_value(cfg, dotted_key, value)
    if isinstance(cfg, Config):
        set_value(cfg.base, dotted_key, copy.deepcopy(value))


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
    s = str(value) if isinstance(value, (str, int, float)) else ""
    # Of a password with nine characters, this used to show eight.
    return s[:4] + "…" + s[-4:] if len(s) >= 16 else "••••"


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


_SIGN_IN = re.compile(r"://[^/\s@]+@")


def looks_like_key(word: str) -> bool:
    """Whether a word is probably a key, whatever it is called: long, with letters and digits."""
    return bool(re.fullmatch(r"(?=.*\d)(?=.*[A-Za-z])[\w+=~.-]{16,}", word))


def redact_secrets(cfg: dict) -> dict:
    """A copy of `cfg` to show to somebody (/config) or to the model, without what gives access.

    That isn't only what is called a token. The key of an MCP server or a hook can have any name,
    and stand in the command line or in the address: there, only the program and the host are left.
    """

    def visit(value: Any, key: str) -> Any:
        if value in (None, "", [], {}):
            return copy.deepcopy(value)
        if is_secret_key(key):
            return _mask(value)
        if isinstance(value, dict):
            hidden = key in ("env", "headers")
            return {
                k: "••••" if hidden and not is_secret_key(str(k)) else visit(v, str(k))
                for k, v in value.items()
            }
        if key in ("command", "args"):
            words = value if isinstance(value, list) else str(value).split()
            first = [] if key == "args" else [str(words[0])]
            more = [f"({len(words) - len(first)} more, not shown: there can be a key in it)"]
            return " ".join(first + more * (len(words) > len(first)))
        if key in ("url", "serverUrl", "httpUrl"):
            at = re.match(r"(\w+://)(?:[^/\s@]*@)?([^/?#\s]+)(.*)", str(value))
            return at[1] + at[2] + "/…" * (len(at[3]) > 1) if at else "••••"
        if isinstance(value, list):
            return [visit(item, key) for item in value]
        if isinstance(value, str):
            value = _SIGN_IN.sub("://", value)
            if key in ("allow", "deny", "ask"):  # a rule for a command that has a key in it
                value = re.sub(r"[\w+=~.-]+", lambda m: _shown(m[0]), value)
        return value

    return visit(cfg, "")


def _shown(word: str) -> str:
    return "••••" if looks_like_key(word) else word
