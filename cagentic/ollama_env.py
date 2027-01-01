"""How much memory Ollama keeps the context in, and restarting it so that a change counts.

Ollama can keep what a model has read of the chat in about half or a quarter of the memory. It takes
that from its environment when it starts, for every model, and not with a request like the dials in
`tuning.py`. So this used to mean PowerShell, two variables and a restart by hand (Mete, Jan 2027).

The system's own place for such a variable is the only record, and nothing goes into our config: an
Ollama that comes up at sign-in, before Cagentic, has to get the same, and what somebody set there by
hand has to show on the page as it is. On Windows that is the user's environment in the registry
(what `setx` writes). On a Mac it is launchd's, which forgets at every restart, so a small launch
agent says it again. On Linux, Ollama is a service of its own and only an administrator can change
it; there, and for an Ollama that isn't the desktop app, `why_not` says so and nothing is offered.

How much it frees was measured with Ollama 0.40.26 (Jan 2027): half takes 53 % and a quarter 28 %, on
top of which nothing else gets smaller. Qwen3 0.6B goes from 3.5 to 1.9 GB at 32K, Muse Glimmer 1.5
only from 0.5 to 0.3 GB, because most of its layers look back 2,048 tokens and no further. That
differs so much that the page names the number for the chosen model (`cost`) and promises nothing.
"""

from __future__ import annotations

import logging
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

KIND = "OLLAMA_KV_CACHE_TYPE"
# What the smaller kinds need. Ollama turns it on by itself for most cards, and a model doesn't load
# with a smaller context memory on one where it doesn't.
FLASH = "OLLAMA_FLASH_ATTENTION"
# What each kind takes, next to the full size: 8 and 4 bits for each of 16, and a scale for every 32.
SHARES = {"q8_0": 8.5 / 16, "q4_0": 4.5 / 16}
FULL = "f16"

_AGENT = "com.cagentic.ollama-context-memory"
# How long a stopped Ollama may take to be gone.
PATIENCE = 10.0


# ------------------------------------------------------------------ the system's own record ------


def _run(*command: str) -> subprocess.CompletedProcess[str] | None:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run(  # noqa: S603 - the system's own programs, with fixed arguments
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        _log.warning("could not run %s", command[0], exc_info=True)
        return None


_MACHINE = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"


def _registry(name: str, machine: bool = False) -> str:
    import winreg  # type: ignore[import-not-found,unused-ignore]

    root = winreg.HKEY_LOCAL_MACHINE if machine else winreg.HKEY_CURRENT_USER  # type: ignore[attr-defined,unused-ignore]
    try:
        with winreg.OpenKey(root, _MACHINE if machine else "Environment") as key:  # type: ignore[attr-defined,unused-ignore]
            return str(winreg.QueryValueEx(key, name)[0]).strip()  # type: ignore[attr-defined,unused-ignore]
    except OSError:
        return ""


def _read(name: str) -> str:
    """What an Ollama that starts now is given for *name*, or ""."""
    if sys.platform == "win32":
        return _registry(name) or _registry(name, machine=True)
    if sys.platform == "darwin":
        told = _run("launchctl", "getenv", name)
        return told.stdout.strip() if told and not told.returncode else ""
    return ""


def _write_windows(wanted: dict[str, str]) -> None:
    import ctypes
    import winreg  # type: ignore[import-not-found,unused-ignore]

    with winreg.CreateKeyEx(  # type: ignore[attr-defined,unused-ignore]
        winreg.HKEY_CURRENT_USER,  # type: ignore[attr-defined,unused-ignore]
        "Environment",
        0,
        winreg.KEY_SET_VALUE,  # type: ignore[attr-defined,unused-ignore]
    ) as key:
        for name, value in wanted.items():
            if value:
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)  # type: ignore[attr-defined,unused-ignore]
                continue
            try:
                winreg.DeleteValue(key, name)  # type: ignore[attr-defined,unused-ignore]
            except FileNotFoundError:
                pass
    # Without this the Start menu hands on the old ones until the next sign-in. To every window
    # (0xFFFF), "a setting changed" (0x1A), and not waiting for one that hangs (2).
    user32 = ctypes.windll.user32  # type: ignore[attr-defined,unused-ignore]
    user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 1000, None)


def _agent_file() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{_AGENT}.plist"


def _write_mac(wanted: dict[str, str]) -> None:
    for name, value in wanted.items():
        done = _run("launchctl", *(("setenv", name, value) if value else ("unsetenv", name)))
        if done is None or done.returncode:
            raise OSError("launchctl refused")
    path, kept = _agent_file(), {name: value for name, value in wanted.items() if value}
    if not kept:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    says = "; ".join(f"/bin/launchctl setenv {name} {value}" for name, value in kept.items())
    job = {"Label": _AGENT, "ProgramArguments": ["/bin/sh", "-c", says], "RunAtLoad": True}
    path.write_bytes(plistlib.dumps(job))


# ------------------------------------------------------------------------------- the choice ------


def chosen() -> str:
    """ "" for the full size, otherwise the kind as Ollama calls it (`SHARES` has the usual ones)."""
    kind = _read(KIND).lower()
    return "" if kind == FULL else kind


def choose(kind: str) -> None:
    """Have every Ollama that starts from now on use *kind*. Raises OSError when it can't be saved."""
    wanted = {KIND: kind, FLASH: "1" if kind else ""}
    if sys.platform == "win32":
        if not kind and _registry(KIND, machine=True):
            wanted[KIND] = FULL  # an administrator's, which only one of the user's own can undo
        _write_windows(wanted)
    elif sys.platform == "darwin":
        _write_mac(wanted)
    else:
        raise OSError("not on this system")
    # An Ollama that we start gets our own environment, which is from before the change.
    for name, value in wanted.items():
        if value:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)


def hand_on(env: dict[str, str]) -> None:
    """Put what the system has now into *env*, for an Ollama that is started with it."""
    for name in (KIND, FLASH):
        if value := _read(name):
            env[name] = value


def why_not(host: str) -> str:
    """Why this can't be changed for the Ollama at *host*, as a sentence, or ""."""
    from . import desktop

    if not desktop._is_local_host(host):
        return "Ollama runs on another computer, so this is set there."
    if sys.platform not in ("win32", "darwin"):
        return f"On Linux, set {KIND} where Ollama is started, then restart it."
    command = desktop.ollama_launch_command() or [""]
    app = command[0] == "open" or command[0].lower().endswith("ollama app.exe")
    if not app or not desktop._can_start(host):
        return "This needs Ollama's own app on this computer."
    return ""


def stop() -> None:
    """End Ollama's app and its server, as Ollama's own installer does before an update."""
    if sys.platform == "win32":
        # The app first: it starts a server that has gone again.
        for name in ("ollama app.exe", "ollama.exe"):
            _run("taskkill", "/F", "/T", "/IM", name)
    elif sys.platform == "darwin":
        for name in ("Ollama", "ollama"):
            _run("pkill", "-U", str(os.getuid()), "-x", name)


def restart(client: Any) -> str:
    """Restart a running Ollama. Returns "" once it answers again, else what is left to do."""
    from . import desktop

    if desktop.ollama_state(client) == "stopped":
        return ""  # its next start is soon enough
    stop()
    deadline = time.monotonic() + PATIENCE
    while desktop.ollama_state(client) != "stopped":
        if time.monotonic() > deadline:
            return "Saved, but Ollama couldn't be restarted. Quit it and open it again to use this."
        time.sleep(0.25)
    problem = desktop.wake_ollama(client)
    return f"Saved. {problem}" if problem else ""


# ----------------------------------------------------------------------------- what it frees ------

# Models that keep something else than an ordinary context, or share it between layers. Those are not
# reckoned: no number is better than a wrong one.
_UNUSUAL = re.compile(
    r"\.(?:ssm|rwkv|wkv|mamba|shortconv|compress|hybrid|nextn)|recurrent|linear|interval|shared|"
    r"mla|latent|indexer|_swa$"
)


def cost(info: Any) -> dict[str, int] | None:
    """What the context of a model takes at its full size, from `model_info` of Ollama's /api/show:
    bytes for each token, and those that don't grow with the length. None where that isn't plain."""
    if not isinstance(info, dict):
        return None
    kind = str(info.get("general.architecture") or "")
    its = {k[len(kind) + 1 :]: v for k, v in info.items() if kind and k.startswith(f"{kind}.")}
    if any(_UNUSUAL.search(f".{key}") for key in its):
        return None
    try:
        layers, heads = int(its["block_count"]), its["attention.head_count"]
        pairs = its.get("attention.head_count_kv", heads)
        each = pairs if isinstance(pairs, list) else [int(pairs)] * layers
        usual = int(its.get("embedding_length") or 0) // int(heads) if heads else 0
        width = int(its.get("attention.key_length") or usual)
        width += int(its.get("attention.value_length") or usual)
        window = int(its.get("attention.sliding_window") or 0)
        short = its.get("attention.sliding_window_pattern") if window else [False] * layers
        if not isinstance(short, list) or not len(each) == len(short) == layers:
            return None
        sizes = [int(n) * width * 2 for n in each]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not sum(sizes):
        return None
    whole = sum(size for size, is_short in zip(sizes, short, strict=True) if not is_short)
    # The others keep their window and the part being read, 1,024 to 2,048 tokens.
    return {"token": whole, "fixed": (sum(sizes) - whole) * (window + 1024)}


def longer(room: dict[str, int | None], most: int, kind: str) -> dict[str, int | None]:
    """`hardware.longest_context` for a context that is kept in less memory."""
    share = SHARES.get(kind, 1.0)
    return {
        name: tokens if tokens is None else min(most, int(tokens / share) // 1024 * 1024 or tokens)
        for name, tokens in room.items()
    }
