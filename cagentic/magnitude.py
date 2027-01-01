"""Magnitude, the engine for models bigger than the graphics card: install, start, manage.

Ollama stays the engine for everything that fits, and `local_models` decides which one a model
gets, so that a person only ever sees models. Magnitude (https://magnitude.dev, Apache 2.0) is
offered beside it because it does one thing Ollama can't: it reads a mixture-of-experts model's
idle parts from the SSD as they are needed, so a 44 GB model answers on a 16 GB card. Writing that
engine ourselves would mean GPU code for every vendor and every new model family, forever.

The trades made here:

  * **Its own command line is the interface.** Chat goes over its documented HTTP API
    (`magnitude_client`), but that API can't download or load. The app Magnitude serves has
    private routes that could; the CLI's `--json` output is the documented one, so every button
    runs `magnitude models …`. A process per action is slower than a request and won't break
    when they reorganise.
  * **A pinned version.** Magnitude is 0.3.x and releases almost daily. Cagentic installs the one
    it was tested with, by Magnitude's own installer, which checks the publisher's signature, and
    pinning also stops it from replacing itself. A copy the person installed is used as it is.
  * **Only installed when asked.** Nothing is installed or started until the person agrees to it
    with the first download that needs it, or picks a model it runs.
  * **We stop what we started.** `magnitude serve` holds tens of gigabytes, so the copy this
    process launched ends with it. One that was already running is never touched.
  * **No half a model stays behind.** Left alone, Magnitude keeps a stopped download's files and
    carries on by itself the next time it runs. Mete asked for the opposite (Dec 2026): a download
    that is cancelled, fails or is cut off by quitting is deleted (`magnitude_files` says what
    Magnitude leaves). The ones Cagentic asked for are written down until they are over, so one cut
    off by a power loss is deleted at the next start. Downloads started in Magnitude's own app are
    not ours to delete.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

import requests

from . import magnitude_builds, magnitude_files, processes, storage
from .fmt import fmt_bytes
from .magnitude_client import MIN_CONTEXT, NOT_RUNNING, explain, note_model
from .model_hub import DAMAGED, IN_THE_WAY, PERHAPS, STAYS, WAIT, PullProblem
from .model_memory import Answer, Latest
from .ollama_client import OllamaError

_log = logging.getLogger(__name__)

# Nothing older opens the files that Magnitude's makers put out in their own format.
TESTED_VERSION = "0.3.60"
DEFAULT_PORT = 10100
WEBSITE = "https://magnitude.dev"

# A first start measures the graphics card before it answers. Past this it is the startup hang
# reported on Windows for 0.3.19 and 0.3.20 (one core at 100%, no port), which never ends.
START_TIMEOUT = 90.0
IDLE_MINUTES = 60  # what it says of a model nobody uses, unless its config.json says otherwise
INSTALL_TIMEOUT = 1800.0
# Seconds for calling downloads off when the app quits. The program ends after ten, done or not.
GOODBYE = 4.0
# The kinds of model (GGUF architectures) the tested version runs whose parts are used a few at a
# time, which is what lets one bigger than the graphics card stay quick. From `models families`.
MIXTURES = frozenset(
    {
        *("qwen35moe", "qwen4exp", "lfm2moe", "nemotron_h_moe"),
        *("inkling2", "inkling2_loop", "deepseek41", "glm5-next"),
    }
)
# Families that come both ways; the name says which ("26B-A4B": 26 billion, 4 active).
_SOMETIMES = frozenset({"gemma4", "lfm3", "mistral5", "nemochonk", "ergo"})
_ACTIVE = re.compile(r"\d+(?:\.\d+)?B-A\d+(?:\.\d+)?B", re.IGNORECASE)
# Left alone, Magnitude serves a model with the largest context that fits anywhere, SSD included:
# 768K tokens for Qwen4 35B A3B on a 16 GB card, whose room pushes the model itself off the card.
# Measured there with a 6,000-token prompt: 15 s to the first word and 31 tokens/s, against 1.3 s
# and 58 with this. Changing it later costs a two-minute reload, so it is set before the first use.
MAX_CONTEXT = 131072
_NAMESPACE = "magnitude"
_RESIDENT = ("loading", "loaded", "unloading")
HAVE = ("installed", *_RESIDENT)
_GB = 1024**3  # as the Models dialog counts

_MODEL_ID = re.compile(r"(hf|local):[^\s\x00-\x1f]{3,400}")


class MagnitudeError(OllamaError):
    """A failure in words the page can show, and what it means for a download (`problem`)."""

    def __init__(self, text: str, passes: str = PERHAPS, can_retry: bool = True) -> None:
        super().__init__(text)
        self.problem = PullProblem(text, passes, can_retry)


class MagnitudeRefused(MagnitudeError):
    """It can't run this model on this computer, so asking again won't help."""

    code = "cant_run"

    def __init__(self, text: str) -> None:
        super().__init__(text, STAYS, can_retry=False)


def valid_model(model: str) -> bool:
    """An id as Magnitude's list spells them. Never an option (`--force`), nor a name it knows a
    model by otherwise (`owner/repo:QUANT`): what goes by two names can't be followed."""
    return bool(_MODEL_ID.fullmatch(model))


def suits(architecture: str, name: str) -> bool:
    """Whether this is a kind of model Magnitude is worth using for when it doesn't fit."""
    return architecture in MIXTURES or (architecture in _SOMETIMES and bool(_ACTIVE.search(name)))


def _home() -> Path:
    return Path.home() / ".magnitude"


def idle_minutes() -> int | None:
    """After how many minutes without use Magnitude frees a model; None when it never does."""
    try:
        told = json.loads((_home() / "config.json").read_text(encoding="utf-8"))
        minutes = told.get("modelIdleTimeoutMinutes", IDLE_MINUTES)
    except (OSError, ValueError, AttributeError):
        minutes = IDLE_MINUTES
    return minutes if isinstance(minutes, int) and minutes > 0 else None


def missing() -> bool:
    """Does Magnitude have to be installed before it can run, for the first time or again?"""
    return executable() is None or (engine.broken and not alive(base_url()))


def _numbers(text: str) -> tuple[int, ...]:
    """(0, 3, 60) of "0.3.60" or "magnitude v0.3.60-rc.1"; () where there is no version."""
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(part) for part in found.groups()) if found else ()


def _version(command: str) -> tuple[int, ...]:
    """What the installed one says. Asked each time: nothing about its file tells of an update. All
    versions carry the same date, and on Windows a launcher that never changes stands before them.
    """
    try:
        said = subprocess.run(  # noqa: S603 - a located binary, fixed arguments
            [command, "--version"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=20,
            **_quiet(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ()
    return _numbers(said.stdout.decode("utf-8", "replace"))


def outdated() -> bool:
    """Is the installed Magnitude older than the version Cagentic installs? No where it can't say:
    then the engine itself refuses what it can't run."""
    command = executable()
    version = _version(command) if command else ()
    return bool(version) and version < _numbers(TESTED_VERSION)


def needs(model: str) -> str:
    """What has to be done before Magnitude can take *model*: "install", "update" or nothing.

    Only a file in its own format is worth an update. An older one runs all the rest.
    """
    if missing():
        return "install"
    return "update" if magnitude_builds.elastic_bits(model) and outdated() else ""


def known_sizes(model: str) -> list[int]:
    """The context lengths Magnitude last offered for *model*, shortest first. It only says so while
    it runs, and Settings show them also when it doesn't."""
    sizes = storage.get(f"{_NAMESPACE}_sizes", model)
    return [n for n in sizes if isinstance(n, int)] if isinstance(sizes, list) else []


def usual_size(sizes: list[int]) -> int:
    """The one a model gets that nobody chose a size for; see MAX_CONTEXT."""
    return max((n for n in sizes if n <= MAX_CONTEXT), default=min(sizes, default=0))


def _hub() -> Path:
    """Its folder of models from Hugging Face. There is no setting for another one."""
    return _home() / "models" / "hub"


def base_url() -> str:
    """Where Magnitude answers, read the way Magnitude itself decides its port."""
    port: Any = os.environ.get("MAGNITUDE_PORT")
    if not port:
        try:
            network = json.loads((_home() / "config.json").read_text("utf-8")).get("network")
            port = network.get("port") if isinstance(network, dict) else None
        except (OSError, ValueError, AttributeError):
            port = None
    try:
        number = int(port or DEFAULT_PORT)
    except (TypeError, ValueError):
        number = DEFAULT_PORT
    return f"http://127.0.0.1:{number if 0 < number < 65536 else DEFAULT_PORT}"


def executable() -> str | None:
    """The `magnitude` command, or None when it isn't installed.

    The installer's own folders come after PATH, because a program that was already running when
    Magnitude was installed (this one) still has the old PATH.
    """
    found = shutil.which("magnitude")
    if found and os.path.isabs(found):  # Windows finds one in the project first, at the terminal
        return found
    places: list[Path] = []
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            places.append(Path(local) / "Programs" / "Magnitude CLI" / "magnitude.exe")
    else:
        places.append(_home() / "bin" / "magnitude")
        if sys.platform == "darwin":
            places.append(Path("/Applications/Magnitude.app/Contents/Resources/magnitude"))
    return next((str(p) for p in places if p.is_file()), None)


def _quiet() -> dict[str, Any]:
    """Popen options that keep a console window from flashing over the app on Windows."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _unheard() -> dict[str, Any]:
    """The same for a program whose output nobody reads."""
    nowhere = subprocess.DEVNULL
    return {"stdin": nowhere, "stdout": nowhere, "stderr": nowhere, **_quiet()}


def alive(url: str) -> bool:
    """Whether Magnitude answers at *url*, and not some other program."""
    health = _health(url)
    return health is not None and health.ok and b"magnitude" in health.content.lower()


def _health(url: str) -> requests.Response | None:
    session = requests.Session()
    session.trust_env = False
    try:
        with session, session.get(f"{url}/health", timeout=2.0) as r:
            return r if len(r.content) < 100_000 else None
    except requests.RequestException:
        return None


def _taken(url: str) -> bool:
    """Whether any program has the port of *url*, also one that never heard of HTTP."""
    try:
        with socket.create_connection(("127.0.0.1", int(url.rpartition(":")[2])), timeout=2.0):
            return True
    except OSError:
        return False


def _finish(
    line: list[str], timeout: float, wanted: Callable[[], bool]
) -> subprocess.CompletedProcess[bytes]:
    """`subprocess.run`, for as long as the outcome is *wanted*."""
    pipe, deadline = subprocess.PIPE, time.monotonic() + timeout
    process = subprocess.Popen(  # noqa: S603 - as in `Engine._run`
        line, stdin=subprocess.DEVNULL, stdout=pipe, stderr=pipe, **_quiet()
    )
    while True:
        try:
            out, err = process.communicate(timeout=0.25)
            return subprocess.CompletedProcess(line, process.returncode, out, err)
        except subprocess.TimeoutExpired:
            if not wanted() or time.monotonic() > deadline:
                process.kill()
                process.communicate()
                raise


def install_command(script: str = "") -> list[str]:
    """Magnitude's documented installer for this system, pinned to the tested version.

    No administrator rights: it writes to the user's own folders. On Windows PowerShell fetches
    the script itself; elsewhere *script* is the copy `Engine` downloaded.
    """
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        shell = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return [
            str(shell),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; "
            f"& ([scriptblock]::Create((irm {WEBSITE}/install.ps1))) -Version {TESTED_VERSION}",
        ]
    return ["sh", script, "--version", TESTED_VERSION]


def _install_env(scratch: str = "") -> dict[str, str]:
    """The environment without PSModulePath, which only means something to one PowerShell.

    Started from a PowerShell 7 terminal, Cagentic passed version 7's folders on to the Windows
    PowerShell that runs the installer. It then couldn't find Get-FileHash and every install
    failed (seen on Mete's PC, Dec 2026). Without the variable it uses its own.

    With *scratch* its temporary files go there: one that is ended can't clear them itself.
    """
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
    return {**env, **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), scratch)} if scratch else env


_NO_WEBSITE = (
    "Magnitude, which runs this model, has to be installed first, and magnitude.dev can't be "
    "reached. Check your internet connection, and any firewall or VPN."
)
_ROOM = 2 * 10**9  # what installing it takes: its archives, and 750 MB of programs


def _why_not_installed() -> MagnitudeError:
    """Why its installer gave up. That says so in words for programmers and, on Windows, in the
    language of the computer, so the usual reasons are looked for here."""
    try:
        requests.head(WEBSITE, timeout=10)
    except requests.RequestException:
        return MagnitudeError(_NO_WEBSITE, WAIT)
    with contextlib.suppress(OSError):
        free = shutil.disk_usage(Path.home()).free
        if free < _ROOM:
            return MagnitudeError(
                f"Magnitude, which runs this model, needs about {fmt_bytes(_ROOM)} to install, and "
                f"the drive has {fmt_bytes(free)} free. Free some space, then try again.",
                IN_THE_WAY,
            )
    return MagnitudeError(
        "Magnitude's installer didn't finish. Try again, or install it yourself from "
        "magnitude.dev and then start this download again."
    )


# ------------------------------------------------------------- its JSON, made flat ----


# Why it doesn't start, where another try in a minute changes nothing. Half installed, as after a
# full disk or a quit in the middle, the real one ends by itself within a second.
_CLOSES = (
    "Magnitude, which runs this model, closes right after it starts. Try once more. If that "
    "doesn't help, install it again from magnitude.dev; your models stay."
)
_REFUSED = (
    "Magnitude runs this model, and this computer didn't let it start: security software blocks "
    "it, or a file of it is damaged. Install it again from magnitude.dev; your models stay."
)
_GONE = (
    "Magnitude, which runs this model, isn't on this computer any more. Install it again from "
    "magnitude.dev (your models stay), or pick another model."
)
_UNKNOWN = "Magnitude gave a reason that Cagentic doesn't know. It is in Cagentic's log."
_NO_ANSWER = (
    "Hugging Face can't be reached. Check your internet connection, and any firewall or VPN."
)
_LOCKED = (
    "Hugging Face won't hand over this model: it is gated, private or no longer there. If its page "
    "asks you to accept a licence, accept it, run “magnitude hf login” in a terminal, then try again."
)


def _plain(message: str) -> str:
    """What it said, if that is a sentence for people. Never a command, an address or code."""
    words = message.strip()
    if words.endswith(".") and len(words) < 300 and not re.search(r"[{}`_<>]|://|::|--", words):
        return words
    _log.warning("Magnitude said: %s", message[:1000])
    return ""


def _error(message: str, code: str = "") -> MagnitudeError:
    """Its command line's errors, for somebody who never sees that command line."""
    said = MagnitudeError
    short = re.search(r"needs ([\d.]+ [KMGT]B) more memory than this computer", message)
    if short:
        return MagnitudeRefused(
            f"This model needs {short[1]} more memory than this computer has. Try a smaller one."
        )
    if "No kernels for" in message:
        return MagnitudeRefused("Magnitude can't run this kind of model yet.")
    answer = re.search(r"HTTP (\d{3})", message)
    status = int(answer[1]) if answer else 0
    if status == 429 or "limiting requests" in message:
        return said("Hugging Face is limiting downloads right now.", WAIT)
    if status >= 500:
        return said("Hugging Face is having problems.", WAIT)
    if status == 451:
        return said("This model isn't available where you are.", IN_THE_WAY, can_retry=False)
    if status in (401, 403) or code in (
        "model_repository_not_found",
        "hugging_face_access_required",
    ):
        return said(_LOCKED, IN_THE_WAY)
    if "no such version" in message:
        return said("That model or size wasn't found. Pick one from the list.", STAYS, False)
    if "no GGUF files" in message:
        return said("This repository has no GGUF file Magnitude can use.", STAYS, False)
    if "upstream model service failed" in message:
        _log.warning("Magnitude said: %s", message[:1000])
        return said(_NO_ANSWER, WAIT)
    if code in ("no_service_running", "service_unavailable"):
        # The second in the eight seconds or so in which its engine, having crashed, starts again.
        gone = said("Magnitude closed or restarted.")
        gone.code = "not_running"
        return gone
    known, kind = explain({"code": code, "message": message})
    if known:
        _log.warning("Magnitude said %s: %s", code, message[:1000])
        failure = said(known)
        failure.code = kind
        return failure
    return said(_plain(message) or _UNKNOWN)


def no_room(need: int, free: int, whole: int = 0) -> PullProblem:
    """A full drive. Half way through a download Magnitude names the rest at that moment. What has
    arrived goes with the download, though, so the next try needs the *whole* of it, and finds so
    much more room."""
    if 0 < need < whole:
        need, free = whole, free + whole - need
    return PullProblem(
        f"This download needs {fmt_bytes(need)} of disk space, and the drive Magnitude saves "
        f"models on has {fmt_bytes(free)} free. Free some space or delete a model you no "
        "longer use, then try again."
    )


def _short_of(raw: Any) -> tuple[int, int] | None:
    """(bytes needed, bytes free) when that is what a download failed for."""
    if not isinstance(raw, dict) or raw.get("_tag") != "InsufficientDiskSpace":
        return None
    return _count(raw.get("requiredBytes")), _count(raw.get("availableBytes"))


def _failure(raw: Any) -> PullProblem:
    """Why a download or load failed. Downloads only carry a tag, so those are worded here."""
    said = PullProblem
    raw = raw if isinstance(raw, dict) else {}
    tag = str(raw.get("_tag") or "")
    if room := _short_of(raw):
        return no_room(*room)
    known = {
        # Its word for no internet, and for a server that is busy or broken as well.
        "NetworkUnavailable": said(_NO_ANSWER, WAIT),
        "Interrupted": said("The connection to Hugging Face dropped.", WAIT),
        "CorruptDownload": said("A downloaded piece was damaged.", DAMAGED),
        "SourceUnavailable": said(
            "Hugging Face doesn't have this file any more. Pick another size or model.",
            can_retry=False,
        ),
        "HuggingFaceAccessRequired": said(_LOCKED, IN_THE_WAY),
        "SourceAccessRefused": said(_LOCKED, IN_THE_WAY),
        "ProxyAuthenticationRequired": said(
            "Your network's proxy is asking for a sign-in.", IN_THE_WAY
        ),
        "LocalStorageFailure": said(
            f"Magnitude couldn't write to its folder of models ({_home() / 'models'}). Check that "
            "the drive has room, and that you may write there."
        ),
    }
    if tag in known:
        return known[tag]
    return said(explain(raw)[0] or _plain(str(raw.get("message") or "")) or _UNKNOWN, PERHAPS)


def _part(record: dict, key: str) -> dict:
    """A record within a record, or nothing where that is of another kind than it was."""
    found = record.get(key)
    return found if isinstance(found, dict) else {}


def _count(raw: Any) -> int:
    return int(raw) if isinstance(raw, int | float) else 0


def _records(answer: dict, key: str = "models") -> list[dict]:
    found = answer.get(key)
    return [m for m in found if isinstance(m, dict)] if isinstance(found, list) else []


def simplify(model: dict) -> dict:
    """One row for the page out of Magnitude's nested model record.

    Tolerant on purpose: a field that a newer version moved, or gave another kind of value, costs
    that fact, not the list.
    """
    shown = _part(model, "presentation")
    explore = _part(model, "explore")
    serving = _part(model, "servingState")
    assessment = _part(serving, "assessment")
    metadata = _part(serving, "metadata")
    fits = judgement(assessment)
    capabilities = _part(serving, "capabilities")
    held = _part(model, "acquisitionState")
    params = _part(explore, "parameterization")
    progress = _part(held, "progress")
    tag = held.get("_tag") or "NotInstalled"
    memory = _part(held, "residencyState")
    loaded = memory.get("_tag") or ""
    fraction = memory.get("fraction")
    allocation = _part(memory, "allocation")
    held_in = _records(allocation, "memoryDomains")
    thoughts = _part(capabilities, "reasoning").get("efforts")
    sees = capabilities.get("vision")

    source = _part(_part(model, "origin"), "source")

    state, problem = "available", None
    if tag == "Installing":
        state = "downloading"
    elif tag == "InstallFailed":
        state, problem = "failed", _failure(held.get("failure"))
    elif tag == "Unavailable":
        state, problem = "broken", _failure(held.get("failure"))
    elif tag == "Removing":
        state = "removing"
    elif tag != "NotInstalled":
        state = {
            "Ready": "loaded",
            "Requested": "loading",
            "Loading": "loading",
            "Stopping": "unloading",
        }.get(str(loaded), "installed")
        if loaded == "Failed":
            problem = _failure(memory.get("failure"))

    return {
        "id": str(model.get("modelId") or ""),
        "name": str(shown.get("displayName") or model.get("modelId") or ""),
        "quant": str(shown.get("variantLabel") or metadata.get("quantizationName") or ""),
        "size": _count(model.get("storageBytes") or metadata.get("storageBytes")),
        "desc": str(shown.get("description") or explore.get("description") or ""),
        "architecture": str(metadata.get("architecture") or ""),
        "license": str(shown.get("license") or ""),
        "params": _count(params.get("totalParameters")),
        "active_params": _count(params.get("activeParameters")),
        # The longest chat it takes: as it is loaded, or would be now. 0 while that isn't known.
        # What was chosen comes before what it reckons with: for some seconds after a change that is
        # still the old size.
        "context": _count(
            allocation.get("contextWindowTokens")
            or _part(model, "contextChoice").get("tokens")
            or _part(assessment, "served").get("contextLength")
        ),
        "tools": bool(capabilities.get("tools")),
        "vision": sees if isinstance(sees, bool) else None,  # None while it doesn't say
        "always_thinks": isinstance(thoughts, list) and bool(thoughts) and "none" not in thoughts,
        "state": state,
        # Trying out what makes a new model quickest here. Nothing can use the model before that.
        "tuning": tag in ("Optimizing", "OptimizationPending"),
        "error": problem.text if problem else "",
        "code": explain(memory.get("failure"))[1] if problem else "",
        "said": str(_part(memory, "failure").get("message") or "")[:1000],  # for the log
        "problem": problem,
        "short_of": _short_of(held.get("failure")),
        # Of a download: queued, resolving, checking_space, downloading, verifying, publishing.
        "stage": str(progress.get("stage") or ""),
        "completed": _count(progress.get("completedBytes")),
        "total": _count(progress.get("totalBytes")),
        "fraction": fraction if isinstance(fraction, int | float) else 0,
        # A model found in another program's folder is run in place and never deleted by us.
        "external": tag == "External",
        # Whose folder that is ("Ollama", "LMStudio"…); there `name` is that program's name for it.
        "found_in": str(source.get("_tag") or "") if tag == "External" else "",
        **fits,
        # What a loaded model really takes, where the three around this are the plan for it.
        "memory": sum(
            v for d in held_in for k, v in d.items() if k.endswith("Bytes") and isinstance(v, int)
        ),
    }


def judgement(assessment: dict) -> dict:
    """What Magnitude says of one file on this computer: whether it fits, and where it would be."""
    placement = _part(assessment, "placement")
    return {
        "fit": {"Fits": "yes", "DoesNotFit": "no", "Unsupported": "unsupported"}.get(
            str(assessment.get("_tag")), "checking"
        ),
        "streamed": _part(assessment, "residency").get("_tag") == "Streamed",
        "gpu": _count(placement.get("deviceBytes")),
        "ram": _count(placement.get("hostBytes")),
        "disk": _count(placement.get("diskBytes")),
        "short_by": _count(assessment.get("deficitBytes")),
    }


def _place(row: dict, own_memory: bool) -> dict:
    """Magnitude's "device" is whatever computes: the processor, or a Mac's shared memory, too."""
    if own_memory:
        return row
    return {**row, "gpu": 0, "ram": row["gpu"] + row["ram"]}


def _fetching(states: dict[str, str]) -> set[str]:
    """The repositories whose files are still wanted by a download, also one that has failed."""
    wanted = ("downloading", "failed")
    return {magnitude_files.repository(m) for m, state in states.items() if state in wanted}


class Engine:
    """The one Magnitude on this computer, as this process sees it."""

    # Each look at its models is a process: a second of work on a slow computer. The page asks
    # each second while something loads, and a download more often than that. So one look answers
    # everybody for this long, and for longer where looks are slow.
    FRESH = 1.5
    # Its service starts its engine again when that has crashed. That took 3 to 5 seconds.
    COMES_BACK = 20.0
    # For two of them nothing answered at all.
    SIGN_OF_LIFE = 5.0
    # The time between two looks at whether the copy we started is needed; two that say no end it.
    REST = 120.0

    def __init__(self) -> None:
        self._models = Latest(self._look)
        self._outdated = 0  # looks up to this number were made before something was changed
        self._took = 0.0  # seconds the last look took
        self.looked = 0.0  # and when it was over
        self._start_lock = threading.Lock()
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self.trouble = NOT_RUNNING  # why it didn't start the last time that was tried
        self.broken = False  # and whether installing it again is what helps
        self._install_lock = threading.Lock()
        self._awaited: list[Callable[[], bool]] = []  # whether each who waits for it still does
        self._live: set[str] = set()  # what this process is downloading right now
        self._ours: set[str] = set()  # what is in memory because this process asked for it
        self._over = False  # the app quits, and nobody would end a Magnitude started now
        self._used = 0.0  # when it was last asked for something, other than what it has
        self._orders: list[float] = []  # what it hasn't answered yet of that, and since when
        self._leaving = False  # ours is perhaps being ended just now, so an answer of it is no news
        self._own_memory: bool | None = None
        self._known: list[dict] | None = None
        self._sized: set[str] = set()

    # -- running it -----------------------------------------------------------

    def ensure(self) -> bool:
        """Make sure Magnitude answers, starting it if it is installed. Can take a minute. When it
        doesn't, `trouble` says why."""
        self._used = time.monotonic()
        url = base_url()
        if not self._leaving and alive(url):
            return True
        command = executable()
        if not command:
            self.trouble = _GONE
            return False
        with self._start_lock:
            if alive(url) or self._answers(url, self.COMES_BACK):
                return True
            self._end_process()
            if self._over:
                return False
            _log.info("starting Magnitude")
            try:
                process = subprocess.Popen(  # noqa: S603 - a located binary, fixed arguments
                    [command, "serve"], **_unheard()
                )
            except OSError:
                _log.warning("could not start Magnitude", exc_info=True)
                self.trouble, self.broken = _REFUSED, True
                return False
            self._process = process  # before the look at `_over`: `stop` does it in reverse
            if self._answers(url, START_TIMEOUT):
                self.broken = False
                threading.Thread(
                    target=self._rest, args=(process,), name="cagentic-magnitude", daemon=True
                ).start()
                self._discard_cut_off()
                return True
            code = process.poll()
            if not self._over:
                _log.warning("Magnitude did not start (exit code %s)", code)
            self._end_process()
            if code is not None and self._other_comes_back(url):
                self.broken = False
                return True
            self.trouble = NOT_RUNNING if code is None else _CLOSES
            self.broken = code is not None
            if _taken(url) and not alive(url):
                self.broken = False
                self.trouble = (
                    f"Another program is using port {url.rpartition(':')[2]}, which Magnitude needs "
                    "to run this model. Close that program, or pick another model."
                )
            return False

    def _answers(self, url: str, within: float) -> bool:
        """Wait for the copy this process started, while it runs."""
        process = self._process
        deadline = time.monotonic() + within
        while process is not None and process.poll() is None and time.monotonic() < deadline:
            if self._over:
                break
            if alive(url):
                return True
            time.sleep(0.25)
        return False

    def _other_comes_back(self, url: str) -> bool:
        """Ours ended at once. It does so too when there is one that somebody else started, and that
        one doesn't answer for a moment because its engine is just starting again."""
        began = time.monotonic()
        until = began + self.SIGN_OF_LIFE
        while time.monotonic() < until and not self._over:
            if alive(url):
                return True
            health = _health(url)
            if health is not None and health.status_code == 503:
                until = began + self.COMES_BACK
            time.sleep(0.25)
        return False

    def _rest(self, process: subprocess.Popen) -> None:
        """End the copy this process started once nothing has needed it for a while.

        It keeps some 600 MB without any model (0.3.51), and graphics memory where there is some.
        Somebody who presses Unload before a game wants that, too. The next message starts it again:
        a few seconds, before a load that takes longer.
        """
        idle = False
        while self._process is process and process.poll() is None and not self._over:
            began = time.monotonic()
            time.sleep(self.REST)
            before, idle = idle, not self._needed()
            if not (before and idle):
                continue
            with self._start_lock:
                self._leaving = True  # before the look at `_used`: `ensure` does it in reverse
                try:
                    if self._process is process and self._used < began and not self._orders:
                        _log.info("ending Magnitude, which had nothing to do for a while")
                        self._end_process()
                        self._ours.clear()
                        self.changed()
                finally:
                    self._leaving = False

    @contextlib.contextmanager
    def at_work(self) -> Iterator[None]:
        """While it does something for us it is needed, whatever its list says. A load stands there
        only once Magnitude has taken the order, which took 20 s and more before a first one."""
        self._used = began = time.monotonic()
        self._orders.append(began)
        try:
            yield
        finally:
            self._orders.remove(began)

    def _needed(self) -> bool:
        """Is anything in memory or under way, whoever asked for it? Yes where it doesn't say."""
        if self._orders:
            return True
        try:
            rows = self.rows()
            if not rows:  # as while it is too busy to answer; asked outright, that is an error
                rows = [simplify(m) for m in _records(self._run("models", "list"))]
        except MagnitudeError:
            return True
        under_way = (*_RESIDENT, "downloading", "removing")
        return bool(self._live) or any(m["state"] in under_way or m["tuning"] for m in rows)

    def stop(self) -> None:
        """The app quits: end its downloads, and the copy of Magnitude it started. One that isn't
        ours, such as its own app, goes on, without the models that this process put in memory.

        Within about eight seconds, whatever hangs: the program ends soon after, and a Magnitude
        that is still there then keeps the memory of its model until the computer restarts.
        """
        self._over = True
        with self._lock:
            downloads = set(self._live)
        deadline = time.monotonic() + GOODBYE
        called_off, busy = set(), set()
        asked = [("cancel", model) for model in downloads]
        if self._process is None or self._process.poll() is not None:
            asked += [("stop", model) for model in self._ours]
        if asked and alive(base_url()):
            called_off = self._all_at_once(asked, deadline)
        if not self._end_process() and called_off & downloads:
            # One that isn't ours goes on, maybe with somebody else's download from there.
            try:
                left = max(0.5, deadline - time.monotonic())
                rows = map(simplify, _records(self._run("models", "list", timeout=left)))
            except MagnitudeError:
                return  # they stay noted
            busy = _fetching({m["id"]: m["state"] for m in rows if m["id"] not in downloads})
        for model in downloads:
            if self._clear(model, busy) and model in called_off:
                self.forget(model)

    def _all_at_once(self, asked: list[tuple[str, str]], deadline: float) -> set[str]:
        """Ask Magnitude several things side by side; the models it said yes for in time.

        Without a thread for each, because none can start once the interpreter is ending.
        """
        command = executable()
        running, taken = [], set()
        for action, model in asked if command else ():
            with contextlib.suppress(OSError):
                line = [str(command), "models", action, model, "--json"]
                process = subprocess.Popen(line, **_unheard())  # noqa: S603 - ids are its own
                running.append((model, process))
        for model, process in running:
            try:
                if process.wait(timeout=max(0.0, deadline - time.monotonic())) == 0:
                    taken.add(model)
            except subprocess.TimeoutExpired:
                process.kill()
        return taken

    def _end_process(self) -> bool:
        """End the copy this process started, freeing its memory; False if there is none."""
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return False
        if sys.platform == "win32":
            # `magnitude.exe` runs the engine as a child, and ending a process on Windows leaves
            # its children running with the model's memory still taken. Its output isn't read:
            # that takes threads on Windows, and at the end of the program none can start.
            ending = processes.program("taskkill") or "taskkill"
            command = [ending, "/PID", str(process.pid), "/T", "/F"]
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(command, timeout=5, **_unheard())
        else:
            process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
        return True

    # -- its command line -----------------------------------------------------

    def _run(
        self, *args: str, timeout: float = 60.0, wanted: Callable[[], bool] | None = None
    ) -> dict:
        command = executable()
        if not command:
            raise MagnitudeError("Magnitude isn't installed.")
        line = [command, *args, "--json"]
        try:
            if wanted is not None:
                done = _finish(line, timeout, wanted)
            else:
                done = subprocess.run(  # noqa: S603 - a located binary; ids pass valid_model
                    line,
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=timeout,
                    **_quiet(),
                )
        except subprocess.TimeoutExpired as exc:
            raise MagnitudeError("Magnitude took too long to answer. Try again.") from exc
        except OSError as exc:
            raise MagnitudeError("Magnitude couldn't be run.") from exc
        text = (done.stdout if done.returncode == 0 else done.stderr).decode("utf-8", "replace")
        try:
            data = json.loads(text)
        except ValueError:
            data = {}
        if done.returncode != 0:
            error = data.get("error") if isinstance(data, dict) else None
            message = error.get("message") if isinstance(error, dict) else ""
            if not message:
                _log.warning("magnitude %s failed: %s", args[:2], text[-500:])
            raise _error(str(message or ""), str(error.get("code") or "") if error else "")
        return data if isinstance(data, dict) else {}

    def act(self, action: str, model: str, wanted: Callable[[], bool] | None = None) -> None:
        """Pull, cancel, load, stop or rm, on one model. A load is over when it isn't *wanted* any
        more: Magnitude answers it only once the model before has finished what it is writing."""
        if action not in ("pull", "cancel", "load", "stop", "rm"):
            raise ValueError(action)
        if not valid_model(model):
            raise MagnitudeError("That isn't a model Magnitude can use.")
        with self.at_work():
            if action == "load":
                self.limit_context(model)
            elif action in ("stop", "rm"):
                self._ours.discard(model)
            try:
                # A pull answers once it is queued, but looks the files up on Hugging Face first.
                limit = {"pull": 180.0, "load": 3600.0 if wanted else 60.0}.get(action, 60.0)
                self._run("models", action, model, timeout=limit, wanted=wanted)
            finally:
                self.changed()

    def delete(self, model: str) -> None:
        """Remove a model, freeing its memory first: Windows keeps a file that is still open."""
        self.let_go(model)
        self.act("rm", model)

    def let_go(self, model: str) -> None:
        """Have *model* out of memory, or nearly: this waits for twenty seconds at most."""
        if valid_model(model) and self._in_memory(model):
            with contextlib.suppress(MagnitudeError):
                self._run("models", "stop", model)
            deadline = time.monotonic() + 20
            while self._in_memory(model) and time.monotonic() < deadline:
                time.sleep(0.5)

    def _in_memory(self, model: str) -> bool:
        try:
            return any(m["id"] == model and m["state"] in _RESIDENT for m in self.rows())
        except MagnitudeError:
            return False

    def limit_context(self, model: str) -> None:
        """Before a model's first use here, keep its context to MAX_CONTEXT if that was left open.

        A size somebody chose in Magnitude is theirs and stays. Best-effort: without this the
        model still answers, only slower.
        """
        listed = {m["id"]: m["state"] for m in self._models.last().value or []}
        if listed.get(model) not in _RESIDENT:
            self._ours.add(model)
        if model in self._sized or not valid_model(model) or not alive(base_url()):
            return
        try:
            sizes = self._run("models", "context", model)
            self._note_sizes(model, sizes)
            chosen = _part(sizes, "current").get("_tag")
            if chosen == "Auto" and int(sizes.get("autoRung") or 0) > MAX_CONTEXT:
                self._run("models", "context", model, str(MAX_CONTEXT))
                self.changed()
                note_model(model, MAX_CONTEXT)
        except (MagnitudeError, TypeError, ValueError):
            _log.warning("could not limit the context of %s", model, exc_info=True)
            return
        self._sized.add(model)

    def _note_sizes(self, model: str, answer: dict) -> list[int]:
        """The sizes in Magnitude's *answer* that this computer has room for. None below the least
        it serves a model with, unless the model was made for less."""
        rungs = [r for r in _records(answer, "rungs") if r.get("fits") is True]
        every = sorted({_count(r.get("tokens")) for r in rungs} - {0})
        sizes = [n for n in every if n >= MIN_CONTEXT] or every[-1:]
        if sizes and sizes != known_sizes(model):
            storage.put(f"{_NAMESPACE}_sizes", model, sizes)
        return sizes

    def context_sizes(self, model: str) -> list[int]:
        """The context lengths to choose from, shortest first. Never starts Magnitude: what it said
        last stands in, and nothing where it hasn't said."""
        if valid_model(model) and executable() and alive(base_url()):
            try:
                return self._note_sizes(model, self._run("models", "context", model))
            except MagnitudeError:
                _log.warning("could not read the context sizes of %s", model, exc_info=True)
        return known_sizes(model)

    def set_context(self, model: str, tokens: int) -> None:
        """Have *model* loaded with this many tokens from now on, starting Magnitude if need be: only
        it can write that down. A loaded model leaves the memory for it, after its answer, and the
        next message brings it back."""
        if not valid_model(model):
            raise MagnitudeError("That isn't a model Magnitude can use.")
        if not self.ensure():
            raise MagnitudeError(self.trouble)
        with self.at_work():
            # It takes its own sizes and no others, and which these are goes by the memory.
            if tokens not in self.context_sizes(model):
                raise MagnitudeError("Magnitude can't give this model that context length here.")
            try:
                self._run("models", "context", model, str(tokens))
            finally:
                self.changed()
            self._sized.add(model)
            note_model(model, tokens)

    # -- stopped downloads ----------------------------------------------------

    def unfinished(self) -> dict[str, float]:
        """The downloads of ours that aren't known to be over, and when each began."""
        saved = storage.get(_NAMESPACE, "unfinished") or {}
        return saved if isinstance(saved, dict) else {str(m): 0.0 for m in saved}

    def note(self, model: str) -> None:
        """A download of ours begins. Written down until it is over, however it ends."""
        with self._lock:
            self._live.add(model)
            noted = self.unfinished()
            if model not in noted:
                storage.put(_NAMESPACE, "unfinished", {**noted, model: time.time()})

    def forget(self, model: str) -> None:
        """It is over: installed, or deleted without a trace."""
        with self._lock:
            self._live.discard(model)
            noted = self.unfinished()
            if noted.pop(model, None) is not None:
                storage.put(_NAMESPACE, "unfinished", noted)

    def finished(self, model: str) -> None:
        """A download of ours is installed."""
        self.forget(model)
        self._discard_cut_off()

    def discard(self, model: str) -> bool:
        """End a download of ours and delete what it brought in. False if some of that is still
        there: it stays noted then, for another try or the next start. Raises MagnitudeError."""
        gone = self._discard(model)
        self._discard_cut_off(but=model)  # what had to wait for this one to be over
        return gone

    def _discard(self, model: str) -> bool:
        """What Magnitude itself deletes is only the file that is on its way, and nothing at all of
        a download that failed, though it reports success both times (0.3.51)."""
        with self._lock:
            self._live.discard(model)
            others = set(self._live)
        running = alive(base_url())
        states: dict[str, str] = {}
        state = ""
        if running:
            states = {m["id"]: m["state"] for m in self._settled()}
            state = states.pop(model, "")
            if state in HAVE:  # it was done before anybody could stop it
                self.forget(model)
                return True
            if state == "downloading":
                self.act("cancel", model)
            elif state == "available":
                # Still on its list from before this start: it stands there like this for a second
                # and then begins, from zero. A "cancel" in that second says that it went well and
                # ends nothing (0.3.51); "rm" ends it, also when it has begun meanwhile.
                self.act("rm", model)
        busy = _fetching(states) | {magnitude_files.repository(m) for m in others}
        gone = self._clear(model, busy)
        if state == "failed":
            # Or it stays on Magnitude's list, and goes on at every start.
            self.act("rm", model)
        if gone and running:
            self.forget(model)
        return gone

    def _clear(self, model: str, busy: Collection[str]) -> bool:
        return magnitude_files.clear(_hub(), model, busy, self.unfinished().get(model) or 0.0)

    def _settled(self) -> list[dict]:
        """Its models, once it has read what it was downloading: that takes a moment at a start."""
        for _ in range(40):
            listed = self._run("models", "list")
            if listed.get("initializing") is not True:
                break
            time.sleep(0.5)
        return [simplify(m) for m in _records(listed)]

    def _discard_cut_off(self, but: str = "") -> list[str]:
        """Downloads that a quit, a crash or a power loss cut off: Magnitude, which has just
        started, is going on with them now. Those of this process are none of them. Returns those
        that are gone."""
        gone = []
        for model in self.unfinished():
            if model not in self._live and model != but:
                try:
                    if self._discard(model) and not magnitude_files.is_here(_hub(), model):
                        gone.append(model)
                except MagnitudeError:
                    _log.warning("could not clean up the download of %s", model, exc_info=True)
        return gone

    def clean_up(self) -> list[str]:
        """When the app opens: delete what downloads cut off by a crash or a power loss left.
        Returns those that are gone.

        Magnitude isn't started for it. It keeps a list of what it was asked for, so they stay
        noted until it runs again (`_discard_cut_off`).
        """
        if alive(base_url()):
            return self._discard_cut_off()
        gone = []
        busy = {magnitude_files.repository(m) for m in self._live}
        for model in set(self.unfinished()) - self._live:
            if magnitude_files.is_here(_hub(), model):
                self.forget(model)  # it was through, and only that wasn't written down any more
            elif self._clear(model, busy):
                gone.append(model)
        return gone

    def follow(self, model: str) -> dict | None:
        """One look at a download of ours; None once Magnitude no longer lists it.

        A failed one is the caller's: it is asked for again, or given up with `discard`.
        """
        return next((m for m in self.rows() if m["id"] == model), None)

    # -- what the page shows --------------------------------------------------

    def _card_has_memory(self) -> bool:
        """Whether there is a graphics card with memory of its own. Asked once: it won't change."""
        if self._own_memory is None:
            domains = _records(_part(self._run("hardware"), "hardware"), "memoryDomains")
            self._own_memory = any(d.get("kind") == "PhysicalDevice" for d in domains)
        return self._own_memory

    def known_models(self) -> list[dict]:
        """The downloaded models as last seen, so the model menu can offer them while Magnitude is
        not running: choosing one is what starts it. Empty once it has been uninstalled."""
        if executable() is None:
            return []
        if self._known is None:
            saved = storage.get(_NAMESPACE, "models") or []
            self._known = [m for m in saved if isinstance(m, dict) and m.get("id")]
        return list(self._known)

    def _remember(self, rows: list[dict]) -> None:
        keep = ("id", "name", "quant", "size", "params", "external", "found_in", "architecture")
        before = {m["id"]: m for m in self.known_models()}
        known = []
        for m in rows:
            if m["state"] not in HAVE:
                continue
            # It says how long a chat a model takes, and whether it can see, only once it has tried
            # it out here, and starts over with that whenever something changed.
            last = before.get(m["id"]) or {}
            sees = last.get("vision") if m["vision"] is None else m["vision"]
            context = m["context"] or last.get("context") or 0
            fits = last if m["fit"] == "checking" else m
            known.append(
                {
                    **{key: m[key] for key in keep},
                    "context": context,
                    "vision": sees,
                    "fit": fits.get("fit") or "checking",
                    "streamed": bool(fits.get("streamed")),
                    **{key: int(fits.get(key) or 0) for key in ("gpu", "ram", "disk")},
                }
            )
        if known != self.known_models():
            self._known = known
            storage.put(_NAMESPACE, "models", known)

    def changed(self) -> None:
        """Something happened that the last look can't know of, such as a crash."""
        self._outdated = self._models.mark()

    def look(self, patience: float) -> Answer:
        """Every model Magnitude knows of here (`simplify`), without waiting long for it.

        An answer from a moment ago will do, unless something was changed since. None are listed
        when it isn't running: this never starts it.
        """
        last = self._models.last()
        age = time.monotonic() - self.looked
        if last.number <= self._outdated or age >= max(self.FRESH, 1.5 * self._took):
            return self._models.look(patience, after=self._outdated)
        return last

    def rows(self) -> list[dict]:
        """The same for who can wait. Raises MagnitudeError."""
        answer = self.look(60.0)
        if answer.error is not None:
            raise answer.error
        if answer.late:
            raise MagnitudeError("Magnitude stopped answering.")
        return [dict(m) for m in answer.value or []]

    def _look(self) -> list[dict]:
        began = time.monotonic()
        try:
            if executable() is None or not alive(base_url()):
                return []
            listed = self._run("models", "list")
        finally:
            self.looked, self._took = time.monotonic(), time.monotonic() - began
        own_memory = self._card_has_memory()
        rows = [_place(simplify(m), own_memory) for m in _records(listed)]
        for m in rows:
            note_model(m["id"], m["context"], m["always_thinks"])
        # A list read before its folders were looked through is short, not empty.
        if listed.get("initializing") is not True:
            self._remember(rows)
        # A finished download is no longer one to clean up, whoever was watching it.
        for model in {m["id"] for m in rows if m["state"] in HAVE}.intersection(self.unfinished()):
            self.forget(model)
        return rows

    def inspect(self, repo: str) -> dict[str, dict]:
        """What it says of each file of a Hugging Face repository that isn't here, by its id. It
        reads their first bytes for that: a second or three, and minutes when it is busy or Hugging
        Face is. Raises MagnitudeError."""
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or repo.startswith("-"):
            raise MagnitudeError("That isn't a repository on Hugging Face.")
        with self.at_work():
            told = _part(self._run("models", "show", repo, timeout=90), "inspection")
            own_memory = self._card_has_memory()
        return {
            str(v["modelId"]): _place(judgement(_part(v, "assessment")), own_memory)
            for v in _records(told, "versions")
            if v.get("modelId")
        }

    def forget_found(self, models: Collection[str]) -> None:
        """Their files have been deleted by the program they belong to. Magnitude sees that for
        itself once it runs, and what it had last stands in until then."""
        kept = [m for m in self.known_models() if m["id"] not in models]
        if len(kept) < len(self.known_models()):
            self._known = kept
            storage.put(_NAMESPACE, "models", kept)
        self.changed()

    def picks(self) -> list[dict]:
        """What Magnitude suggests for this computer, as last heard when it isn't running."""
        if executable() is None:
            return []
        saved = [m for m in storage.get(_NAMESPACE, "picks") or [] if isinstance(m, dict)]
        if not alive(base_url()):
            return saved
        try:
            told = self._run("models", "recommend", "--limit", "10")
        except MagnitudeError:
            return saved
        rows = [simplify(_part(pick, "model")) for pick in _records(told)]
        keep = ("id", "name", "quant", "size", "desc", "tools")
        picks = [{key: m[key] for key in keep} for m in rows if m["id"]]
        # Empty while it is still measuring the computer, which is no reason to forget.
        if not picks:
            return saved
        if picks != saved:
            storage.put(_NAMESPACE, "picks", picks)
        return picks

    # -- installing -----------------------------------------------------------

    def install(self, wanted: Callable[[], bool] = lambda: True, update: bool = False) -> None:
        """Run Magnitude's installer and start it. Takes minutes; raises MagnitudeError.

        With *update* also over one that is too old, and once that isn't in use.

        The installer is ended once nobody who asked for it *wanted* it any more. If that leaves
        Magnitude half installed, the next download installs it again (`missing`).
        """
        self._awaited.append(wanted)
        try:
            with self._install_lock:
                if wanted() and missing():
                    self._install()
                elif wanted() and update and outdated():
                    self._update(wanted)
        finally:
            self._awaited.remove(wanted)
        if not wanted():
            raise MagnitudeError("Magnitude isn't needed any more.")
        if not self.ensure():
            raise MagnitudeError(self.trouble)

    def _update(self, wanted: Callable[[], bool]) -> None:
        """Install the tested version over an older one. Windows can't replace a program that runs,
        so ours is ended first, when no reply or download needs it."""
        while wanted() and not self._over and self._in_use():
            time.sleep(0.5)
        with self._start_lock:  # a message sent meanwhile waits, and starts the new one
            self._end_process()
            self._ours.clear()
            if alive(base_url()):
                raise MagnitudeError(
                    "This model needs a newer Magnitude, and the one that is open was started by "
                    "you or another program. Update it in its own window, or close it and try "
                    "again.",
                    IN_THE_WAY,
                )
            if wanted():
                self._install()
        self.changed()
        from . import magnitude_verdicts  # not at the top, because it imports this file

        magnitude_verdicts.forget()  # the new one may run what the old one couldn't
        if wanted() and outdated():
            raise MagnitudeError(
                "This model needs a newer Magnitude, and updating it changed nothing. Install the "
                "newest one from magnitude.dev, then try again. Your models stay.",
                IN_THE_WAY,
            )

    def _in_use(self) -> bool:
        """Whether the copy we started is answering, loading or downloading something."""
        if self._process is None or self._process.poll() is not None:
            return False
        try:
            busy = any(m["state"] in ("downloading", "loading") for m in self.rows())
        except MagnitudeError:
            busy = False
        return busy or bool(self._orders)

    def _unwanted(self) -> bool:
        return self._over or not any(wanted() for wanted in list(self._awaited))

    def _install(self) -> None:
        try:
            with tempfile.TemporaryDirectory(
                prefix="cagentic-magnitude-", ignore_cleanup_errors=True
            ) as scratch:
                script = Path(scratch) / "install.sh"
                if sys.platform != "win32":
                    reply = requests.get(f"{WEBSITE}/install.sh", timeout=30)
                    reply.raise_for_status()
                    script.write_bytes(reply.content)
                installer = processes.Command(
                    install_command(str(script)), cwd=scratch, env=_install_env(scratch)
                )
                done = installer.wait(INSTALL_TIMEOUT, stop=self._unwanted)
        except requests.RequestException as exc:
            raise MagnitudeError(_NO_WEBSITE, WAIT) from exc
        except subprocess.TimeoutExpired as exc:
            raise MagnitudeError("The installer took too long and was stopped. Try again.") from exc
        except processes.Stopped as exc:
            _log.info("Magnitude's installer was ended: nobody wants it any more")
            raise MagnitudeError("Magnitude's installer was stopped.") from exc
        except OSError as exc:
            _log.warning("Magnitude could not be installed", exc_info=True)
            raise MagnitudeError("Magnitude couldn't be installed on this computer.") from exc
        if done.returncode != 0 or executable() is None:
            tail = done.stderr.strip()[-800:]
            _log.warning("Magnitude's installer failed (%s): %s", done.returncode, tail)
            raise _why_not_installed()


# One per process, like the engine itself: the chat client, the page and exit must agree on
# whether this process started it.
engine = Engine()
atexit.register(engine.stop)
