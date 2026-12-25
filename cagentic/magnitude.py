"""Magnitude, the engine for models bigger than the graphics card: install, start, manage.

Ollama stays the engine for everything that fits. Magnitude (https://magnitude.dev, Apache 2.0) is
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
  * **Only installed when asked.** Nothing is downloaded or started until the person presses
    Install, or picks a Magnitude model.
  * **We stop what we started.** `magnitude serve` holds tens of gigabytes, so the copy this
    process launched ends with it. One that was already running is never touched.
  * **No half a model stays behind.** Left alone, Magnitude keeps a stopped download's files and
    carries on by itself the next time it runs. Mete asked for the opposite (Dec 2026): a download
    that is cancelled, fails or is cut off by quitting is deleted. The ones Cagentic asked for are
    written down until they finish, so one cut off by a power loss is deleted at the next start.
    Downloads started in Magnitude's own app are not ours to delete.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from . import storage
from .magnitude_client import forget_context
from .ollama_client import OllamaError

_log = logging.getLogger(__name__)

TESTED_VERSION = "0.3.51"
DEFAULT_PORT = 10100
WEBSITE = "https://magnitude.dev"

# A first start measures the graphics card before it answers. Past this it is the startup hang
# reported on Windows for 0.3.19 and 0.3.20 (one core at 100%, no port), which never ends.
START_TIMEOUT = 90.0
INSTALL_TIMEOUT = 1800.0
# Left alone, Magnitude serves a model with the largest context that fits anywhere, SSD included:
# 768K tokens for Qwen4 35B A3B on a 16 GB card, whose room pushes the model itself off the card.
# Measured there with a 6,000-token prompt: 15 s to the first word and 31 tokens/s, against 1.3 s
# and 58 with this. Changing it later costs a two-minute reload, so it is set before the first use.
MAX_CONTEXT = 131072
_NAMESPACE = "magnitude"
_RESIDENT = ("loading", "loaded", "unloading")
_HAVE = ("installed", *_RESIDENT)
_GB = 1024**3  # as the Models dialog counts

_MODEL_ID = re.compile(r"(hf|local):[^\s\x00-\x1f]{3,400}")
_REFERENCE = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+(:[\w.-]+)?")


class MagnitudeError(OllamaError):
    """A failure in words the page can show."""


def valid_model(model: str) -> bool:
    """An id as Magnitude spells them, or `owner/repo[:QUANT]`. Never an option (`--force`)."""
    return bool(_MODEL_ID.fullmatch(model) or _REFERENCE.fullmatch(model))


def _home() -> Path:
    return Path.home() / ".magnitude"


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
    if found:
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


def alive(url: str) -> bool:
    session = requests.Session()
    session.trust_env = False
    try:
        with session, session.get(f"{url}/health", timeout=2.0) as r:
            return r.status_code == 200
    except requests.RequestException:
        return False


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


def _install_env() -> dict[str, str]:
    """The environment without PSModulePath, which only means something to one PowerShell.

    Started from a PowerShell 7 terminal, Cagentic passed version 7's folders on to the Windows
    PowerShell that runs the installer. It then couldn't find Get-FileHash and every install
    failed (seen on Mete's PC, Dec 2026). Without the variable it uses its own.
    """
    return {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}


# ------------------------------------------------------------- its JSON, made flat ----


def _speed(performance: Any) -> float | None:
    """Estimated tokens a second at the longest conversation up to 50K, as Magnitude's app shows."""
    if not isinstance(performance, dict) or performance.get("_tag") != "Estimated":
        return None
    samples = [s for s in performance.get("samples") or [] if isinstance(s, dict)]
    if not samples:
        return None
    nearest = min(samples, key=lambda s: abs(int(s.get("contextTokens") or 0) - 50_000))
    speed = nearest.get("estimatedTokensPerSecond")
    return round(float(speed), 1) if isinstance(speed, (int, float)) else None


def _failure(raw: Any) -> str:
    """Why a download or load failed. Downloads only carry a tag, so those are worded here."""
    raw = raw if isinstance(raw, dict) else {}
    if raw.get("message"):
        return str(raw["message"])
    tag = raw.get("_tag")
    if tag == "InsufficientDiskSpace":
        need, free = int(raw.get("requiredBytes") or 0), int(raw.get("availableBytes") or 0)
        return (
            f"Not enough disk space: it needs {need / _GB:.0f} GB and {free / _GB:.0f} GB is free."
        )
    return {
        "Interrupted": "The download was interrupted. Try again.",
        "SourceUnavailable": "Hugging Face doesn't have this file any more.",
        "HuggingFaceAccessRequired": "This model needs you to accept its terms on Hugging Face first.",
        "NetworkUnavailable": "No connection to Hugging Face. Check your internet, then try again.",
        "ProxyAuthenticationRequired": "Your network's proxy is asking for a sign-in.",
        "LocalStorageFailure": "The file couldn't be written to the disk.",
        "CorruptDownload": "The download arrived damaged. Try again.",
    }.get(str(tag), "Something went wrong in Magnitude. Try again.")


def simplify(model: dict) -> dict:
    """One row for the page out of Magnitude's nested model record.

    Tolerant on purpose: a field that moved in a newer version costs that fact, not the list.
    """
    shown = model.get("presentation") or {}
    explore = model.get("explore") or {}
    serving = model.get("servingState") or {}
    assessment = serving.get("assessment") or {}
    metadata = serving.get("metadata") or {}
    capabilities = serving.get("capabilities") or {}
    placement = assessment.get("placement") or {}
    residency = assessment.get("residency") or {}
    held = model.get("acquisitionState") or {}
    params = explore.get("parameterization") or {}
    progress = held.get("progress") or {}
    tag = held.get("_tag") or "NotInstalled"
    memory = held.get("residencyState") or {}
    loaded = memory.get("_tag") or ""

    state, error = "available", ""
    if tag in ("Installing", "Updating"):
        state = "downloading"
    elif tag == "InstallFailed":
        state, error = "failed", _failure(held.get("failure"))
    elif tag == "Unavailable":
        state, error = "broken", _failure(held.get("failure"))
    elif tag == "Removing":
        state = "removing"
    elif tag != "NotInstalled":
        state = {
            "Ready": "loaded",
            "Requested": "loading",
            "Loading": "loading",
            "Stopping": "unloading",
        }.get(loaded, "installed")
        if loaded == "Failed":
            error = _failure(memory.get("failure"))

    fit = {"Fits": "yes", "DoesNotFit": "no", "Unsupported": "unsupported"}.get(
        str(assessment.get("_tag")), "checking"
    )
    disk = int(placement.get("diskBytes") or 0)
    return {
        "id": str(model.get("modelId") or ""),
        "name": str(shown.get("displayName") or model.get("modelId") or ""),
        "quant": str(shown.get("variantLabel") or metadata.get("quantizationName") or ""),
        "size": int(model.get("storageBytes") or metadata.get("storageBytes") or 0),
        "desc": str(shown.get("description") or explore.get("description") or ""),
        "license": str(shown.get("license") or ""),
        "params": int(params.get("totalParameters") or 0),
        "active_params": int(params.get("activeParameters") or 0),
        "context": int((assessment.get("served") or {}).get("contextLength") or 0),
        "tools": bool(capabilities.get("tools")),
        "state": state,
        "tuning": tag == "Optimizing",
        "error": error,
        "completed": int(progress.get("completedBytes") or 0),
        "total": int(progress.get("totalBytes") or 0),
        "fraction": float(memory.get("fraction") or 0),
        # A model found in another program's folder is run in place and never deleted by us.
        "external": tag == "External",
        "fit": fit,
        "speed": _speed(residency.get("performance")),
        "streamed": residency.get("_tag") == "Streamed",
        "gpu": int(placement.get("deviceBytes") or 0),
        "ram": int(placement.get("hostBytes") or 0),
        "disk": disk,
    }


def _place(row: dict, own_memory: bool) -> dict:
    """Magnitude's "device" is whatever computes: the processor, or a Mac's shared memory, too."""
    if own_memory:
        return row
    return {**row, "gpu": 0, "ram": row["gpu"] + row["ram"]}


class Engine:
    """The one Magnitude on this computer, as this process sees it."""

    def __init__(self) -> None:
        self._start_lock = threading.Lock()
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._install: dict = {"state": "idle", "error": ""}
        self._busy = False
        self._looked = 0.0
        self._own_memory: bool | None = None
        self._known: list[dict] | None = None
        self._uses = 0
        self._sized: set[str] = set()
        # Downloads whose files are gone but whose reason the person hasn't seen dismissed yet.
        self._failed: dict[str, dict] = {}

    # -- running it -----------------------------------------------------------

    def ensure(self) -> bool:
        """Make sure Magnitude answers, starting it if it is installed. Can take a minute."""
        self._uses += 1
        url = base_url()
        if alive(url):
            return True
        command = executable()
        if not command:
            return False
        with self._start_lock:
            if alive(url):
                return True
            self.stop()
            _log.info("starting Magnitude")
            try:
                process = subprocess.Popen(  # noqa: S603 - a located binary, fixed arguments
                    [command, "serve"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    **_quiet(),
                )
            except OSError:
                _log.warning("could not start Magnitude", exc_info=True)
                return False
            self._process = process
            deadline = time.monotonic() + START_TIMEOUT
            while time.monotonic() < deadline and process.poll() is None:
                if alive(url):
                    self._discard_cut_off()
                    return True
                time.sleep(0.5)
            _log.warning("Magnitude did not start (exit code %s)", process.poll())
            self.stop()
            return False

    def stop(self) -> None:
        """End the copy this process started, freeing its memory."""
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        # RuntimeError: at interpreter exit no thread can start, and the next start cleans up.
        with contextlib.suppress(MagnitudeError, RuntimeError):
            if self._unfinished() and alive(base_url()):
                for model in self._unfinished():
                    self._discard(model, timeout=10.0)
        if sys.platform == "win32":
            # `magnitude.exe` runs the engine as a child, and ending a process on Windows leaves
            # its children running with the model's memory still taken.
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, **_quiet()
            )
        else:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    # -- its command line -----------------------------------------------------

    def _run(self, *args: str, timeout: float = 60.0) -> dict:
        command = executable()
        if not command:
            raise MagnitudeError("Magnitude isn't installed.")
        try:
            done = subprocess.run(  # noqa: S603 - a located binary; ids pass valid_model
                [command, *args, "--json"],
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
            raise MagnitudeError(str(message or "Magnitude couldn't do that. Try again."))
        return data if isinstance(data, dict) else {}

    def act(self, action: str, model: str) -> None:
        """One of the page's buttons: pull, cancel, load, stop or rm, on one model."""
        if action not in ("pull", "cancel", "load", "stop", "rm"):
            raise ValueError(action)
        if not valid_model(model):
            raise MagnitudeError("That isn't a model Magnitude can use.")
        # A pull answers once it is queued, but looks the files up on Hugging Face first.
        if action == "rm" and model in self._failed:
            del self._failed[model]
            return  # its files went when it failed; this only puts the message away
        if action == "pull":
            self._failed.pop(model, None)
            self._note(model, unfinished=True)
            try:
                self._run("models", action, model, timeout=180.0)
            except MagnitudeError:
                self._discard(model)
                raise
            self._busy, self._looked = True, time.monotonic()
            return
        if action == "load":
            self.limit_context(model)
        self._run("models", action, model)
        if action in ("cancel", "rm"):
            self._note(model, unfinished=False)

    def delete(self, model: str) -> None:
        """Remove a model, freeing its memory first: Windows keeps a file that is still open."""
        if valid_model(model) and model not in self._failed and self._in_memory(model):
            with contextlib.suppress(MagnitudeError):
                self._run("models", "stop", model)
            deadline = time.monotonic() + 20
            while self._in_memory(model) and time.monotonic() < deadline:
                time.sleep(0.5)
        self.act("rm", model)

    def _in_memory(self, model: str) -> bool:
        try:
            rows = [simplify(m) for m in self._run("models", "list").get("models") or []]
        except MagnitudeError:
            return False
        return any(m["id"] == model and m["state"] in _RESIDENT for m in rows)

    def limit_context(self, model: str) -> None:
        """Before a model's first use here, keep its context to MAX_CONTEXT if that was left open.

        A size somebody chose in Magnitude is theirs and stays. Best-effort: without this the
        model still answers, only slower.
        """
        if model in self._sized or not valid_model(model) or not alive(base_url()):
            return
        try:
            sizes = self._run("models", "context", model)
            chosen = (sizes.get("current") or {}).get("_tag")
            if chosen == "Auto" and int(sizes.get("autoRung") or 0) > MAX_CONTEXT:
                self._run("models", "context", model, str(MAX_CONTEXT))
                forget_context(model)
        except (MagnitudeError, TypeError, ValueError):
            _log.warning("could not limit the context of %s", model, exc_info=True)
            return
        self._sized.add(model)

    # -- stopped downloads ----------------------------------------------------

    def _unfinished(self) -> list[str]:
        return [str(m) for m in storage.get(_NAMESPACE, "unfinished") or []]

    def _note(self, model: str, *, unfinished: bool) -> None:
        with self._lock:
            before = self._unfinished()
            after = [m for m in before if m != model] + ([model] if unfinished else [])
            if after != before:
                storage.put(_NAMESPACE, "unfinished", after)

    def _discard(self, model: str, *, ended: bool = False, timeout: float = 60.0) -> None:
        """Delete what a download of ours left. If that fails it stays noted, for the next start.

        Magnitude deletes the files of a download only when it is cancelled while running: "rm"
        and "cancel" both report success on one that has *ended* and leave them there (0.3.51).
        So that one is asked for again first, which it accepts without a connection too.
        """
        try:
            if ended:
                self._run("models", "pull", model, timeout=timeout)
            self._run("models", "cancel", model, timeout=timeout)
        except MagnitudeError:
            _log.warning("could not clean up the download of %s", model, exc_info=True)
            return
        self._note(model, unfinished=False)

    def _discard_cut_off(self) -> None:
        """Right after a start: whatever was still unfinished was cut off, so delete it.

        Magnitude would otherwise pick it up again now, which is why this waits for its list: a
        model that did finish has to be told from half of one.
        """
        waiting = self._unfinished()
        if not waiting:
            return
        try:
            for _ in range(40):
                listed = self._run("models", "list")
                if listed.get("initializing") is not True:
                    break
                time.sleep(0.5)
        except MagnitudeError:
            return
        states = {m["id"]: m["state"] for m in map(simplify, listed.get("models") or [])}
        for model in waiting:
            if states.get(model) in _HAVE:
                self._note(model, unfinished=False)
            else:
                self._discard(model, ended=True)

    def clean_up(self) -> None:
        """When the app opens: delete a download that a crash or power loss cut off."""
        if not self._unfinished() or executable() is None or alive(base_url()):
            return
        self.ensure()
        if self._uses == 1:
            self.stop()  # started only for this, and nobody has used it since

    def downloading(self) -> bool:
        """Whether the last look at the list saw a download, for what would restart the app."""
        if self._busy and time.monotonic() - self._looked > 30:
            self.status()  # nobody has the page open, so nothing else would notice it end
        return self._busy

    # -- what the page shows --------------------------------------------------

    def _card_has_memory(self) -> bool:
        """Whether there is a graphics card with memory of its own. Asked once: it won't change."""
        if self._own_memory is None:
            hardware = self._run("hardware").get("hardware") or {}
            domains = hardware.get("memoryDomains") or []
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
        known = [
            {key: m[key] for key in ("id", "name", "quant", "size", "params")}
            for m in rows
            if m["state"] in _HAVE
        ]
        if known != self.known_models():
            self._known = known
            storage.put(_NAMESPACE, "models", known)

    def status(self) -> dict:
        """Everything the Big models tab draws. Never starts Magnitude and never raises."""
        with self._lock:
            install = dict(self._install)
        self._looked = time.monotonic()
        installed = executable() is not None
        running = alive(base_url())
        result: dict[str, Any] = {
            "installed": installed,
            "running": running,
            "starting": self._start_lock.locked(),
            "install": install,
            "version": TESTED_VERSION,
            "models": [],
            "picks": [],
            "measuring": False,
            "error": "",
        }
        if not (installed and running):
            self._busy = False
            return result
        try:
            listed = self._run("models", "list")
            picks = self._run("models", "recommend", "--limit", "6")
        except MagnitudeError as exc:
            result["error"] = str(exc)
            return result
        own_memory = self._card_has_memory()
        result["models"] = [_place(simplify(m), own_memory) for m in listed.get("models") or []]
        # A list read before its folders were looked through is short, not empty.
        if listed.get("initializing") is not True:
            self._remember(result["models"])
        self._settle(result["models"])
        here = {m["id"] for m in result["models"]}
        for pick in picks.get("models") or []:
            row = _place(simplify(pick.get("model") or {}), own_memory)
            if row["id"] and row["id"] not in here:
                result["picks"].append(row)
        preparation = listed.get("preparation") or {}
        measured = (preparation.get("measurement") or {}).get("_tag") in ("Measured", "Failed")
        assessed = (preparation.get("assessment") or {}).get("complete") is True
        result["measuring"] = not (measured and assessed)
        self._busy = any(m["state"] == "downloading" for m in result["models"])
        return result

    def _settle(self, rows: list[dict]) -> None:
        """Follow our downloads to their end: finished ones are forgotten, failed ones deleted."""
        by_id = {m["id"]: m for m in rows}
        for model in self._unfinished():
            row = by_id.get(model)
            if row is None or row["state"] == "downloading" or model in self._failed:
                continue
            if row["state"] == "failed":
                self._failed[model] = row
                self._discard(model, ended=True)
            elif row["state"] in _HAVE:
                self._note(model, unfinished=False)
        for model, row in self._failed.items():
            if model not in by_id:
                rows.append(row)
            elif by_id[model]["state"] == "available":
                by_id[model].update(state="failed", error=row["error"])

    # -- installing -----------------------------------------------------------

    def install(self, on_done: Callable[[], None] | None = None) -> None:
        """Run Magnitude's installer in the background, then start it."""
        with self._lock:
            if self._install["state"] == "running":
                return
            self._install = {"state": "running", "error": ""}
        threading.Thread(
            target=self._install_now, args=(on_done,), name="cagentic-magnitude", daemon=True
        ).start()

    def _install_now(self, on_done: Callable[[], None] | None) -> None:
        error = ""
        try:
            with tempfile.TemporaryDirectory(prefix="cagentic-magnitude-") as scratch:
                script = Path(scratch) / "install.sh"
                if sys.platform != "win32":
                    reply = requests.get(f"{WEBSITE}/install.sh", timeout=30)
                    reply.raise_for_status()
                    script.write_bytes(reply.content)
                done = subprocess.run(  # noqa: S603 - the publisher's installer, asked for
                    install_command(str(script)),
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=INSTALL_TIMEOUT,
                    cwd=scratch,
                    env=_install_env(),
                    **_quiet(),
                )
            if done.returncode != 0 or executable() is None:
                tail = done.stderr.decode("utf-8", "replace").strip()[-800:]
                _log.warning("Magnitude's installer failed (%s): %s", done.returncode, tail)
                error = "Magnitude's installer didn't finish. The reason is in Cagentic's log."
            elif not self.ensure():
                error = "Magnitude is installed but didn't start. Try Start again in a minute."
        except requests.RequestException:
            error = "magnitude.dev couldn't be reached. Check your internet, then try again."
        except subprocess.TimeoutExpired:
            error = "The installer took too long and was stopped. Try again."
        except OSError:
            _log.warning("Magnitude could not be installed", exc_info=True)
            error = "Magnitude couldn't be installed on this computer."
        with self._lock:
            self._install = {"state": "failed" if error else "idle", "error": error}
        if on_done is not None and not error:
            on_done()


# One per process, like the engine itself: the chat client, the page and exit must agree on
# whether this process started it.
engine = Engine()
atexit.register(engine.stop)
