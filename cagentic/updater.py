"""Desktop updates: notice a new release, download it, check it was signed, install, restart.

Modelled on AnyGear's (Tauri's updater): every release publishes a small `latest.json` next to
its installer, and the app checks it when it opens and every six hours. When there is a newer
version the app offers "Update and restart"; the installer runs with only its progress bar, and
the new version opens where the old one closed.

The trust question is the whole design. The installer isn't code-signed, so Windows can't vouch
for it, and HTTPS only proves the bytes came from wherever the manifest pointed. So the manifest
carries an Ed25519 signature, made at release time with a key that lives in a GitHub Actions
secret and nowhere in this repository, over the version, the download URL, its SHA-256 and its
size. The app holds only the public half. A manifest that doesn't verify is ignored; a download
whose hash doesn't match what was signed is deleted, never run. The URL must also be one of this
project's own release downloads, so even a validly signed manifest can't send the app elsewhere.

Only the frozen Windows build installs updates: a source checkout updates with `git pull`, and
the check there just says a release exists.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Callable

from . import __version__, ed25519

_log = logging.getLogger("cagentic.updater")

REPO = "Darthness2/Cagentic"
MANIFEST_URL = f"https://github.com/{REPO}/releases/latest/download/latest.json"
RELEASE_DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
CHECK_EVERY_SECONDS = 6 * 60 * 60


class UpdateError(Exception):
    """A check or install that failed in a way worth showing the person."""


@dataclass(frozen=True)
class Update:
    version: str
    url: str
    sha256: str
    size: int
    notes: str

    @property
    def release_page(self) -> str:
        return f"https://github.com/{REPO}/releases/tag/v{self.version}"


# ------------------------------------------------------------------------------ versions ----


def parse_version(text: str) -> tuple[int, ...]:
    """'0.10.2' -> (0, 10, 2). Anything after the numbers (a pre-release tag) is ignored."""
    match = re.match(r"v?(\d+(?:\.\d+)*)", text.strip())
    if not match:
        raise ValueError(f"not a version: {text!r}")
    parts = tuple(int(p) for p in match.group(1).split("."))
    return parts + (0,) * (3 - len(parts)) if len(parts) < 3 else parts


def is_newer(candidate: str, current: str = __version__) -> bool:
    try:
        return parse_version(candidate) > parse_version(current)
    except ValueError:
        return False


# ------------------------------------------------------------------------------ signing -----


def signed_message(version: str, url: str, sha256: str, size: int) -> bytes:
    """Exactly what the release key signs. Changing this breaks every app already installed."""
    return f"cagentic-update\n{version}\n{url}\n{sha256.lower()}\n{size}\n".encode()


def public_key() -> bytes | None:
    """The release key's public half, shipped with the app; None until one is set up."""
    try:
        text = files("cagentic").joinpath("update_key.pub").read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return None
    try:
        key = base64.b64decode(text, validate=True)
    except ValueError:
        return None
    return key if len(key) == 32 else None


def parse_manifest(data: dict, key: bytes | None) -> Update:
    """A verified Update from a manifest, or UpdateError saying why it can't be trusted."""
    if key is None:
        raise UpdateError("this build has no update key, so it can't verify updates")
    try:
        version = str(data["version"])
        platform = data["windows"]
        url = str(platform["url"])
        sha256 = str(platform["sha256"]).lower()
        size = int(platform["size"])
        signature = base64.b64decode(str(data["signature"]), validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise UpdateError("the update information is malformed") from exc
    if not url.startswith(RELEASE_DOWNLOAD_PREFIX):
        raise UpdateError("the update points somewhere other than Cagentic's releases")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256) or size <= 0:
        raise UpdateError("the update information is malformed")
    if not ed25519.verify(key, signed_message(version, url, sha256, size), signature):
        raise UpdateError("the update's signature doesn't match Cagentic's release key")
    notes = data.get("notes")
    return Update(version, url, sha256, size, notes if isinstance(notes, str) else "")


# ------------------------------------------------------------------------------ checking ----


def can_install() -> bool:
    """Only an installed Windows build replaces itself; a checkout updates with git."""
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


def check(manifest_url: str = MANIFEST_URL, key: bytes | None = None) -> Update | None:
    """The newer verified release, or None when this is current or nothing is published yet."""
    import requests

    try:
        response = requests.get(manifest_url, timeout=15)
    except requests.RequestException as exc:
        raise UpdateError("couldn't reach GitHub to check for updates") from exc
    if response.status_code == 404:
        return None  # no release yet, or the latest has no manifest
    if response.status_code != 200:
        raise UpdateError(f"the update check failed (HTTP {response.status_code})")
    try:
        data = response.json()
    except ValueError as exc:
        raise UpdateError("the update information is malformed") from exc
    if not isinstance(data, dict):
        raise UpdateError("the update information is malformed")
    update = parse_manifest(data, key if key is not None else public_key())
    return update if is_newer(update.version) else None


FAKE_ENV = "CAGENTIC_FAKE_UPDATE"


def fake_update() -> Update | None:
    """A made-up newer release when CAGENTIC_FAKE_UPDATE is set, to try the card without a release.

    AnyGear's ?update=1 mock, for the same reason: the prompt is otherwise only visible once a
    real newer version exists. Installing it is refused (see UpdateManager.install).
    """
    if not os.environ.get(FAKE_ENV):
        return None
    major, minor, *_ = parse_version(__version__) + (0, 0)
    return Update(
        version=f"{major}.{minor + 1}.0",
        url=f"{RELEASE_DOWNLOAD_PREFIX}v{major}.{minor + 1}.0/Cagentic-Setup.exe",
        sha256="0" * 64,
        size=1,
        notes="A pretend update, shown because CAGENTIC_FAKE_UPDATE is set.",
    )


def default_check() -> Update | None:
    return fake_update() if os.environ.get(FAKE_ENV) else check()


# ------------------------------------------------------------------------------ installing --


def download(
    update: Update,
    on_progress: Callable[[int, int], None],
    cancelled: threading.Event | None = None,
) -> Path:
    """Fetch the installer and prove it is the signed one. Returns its path."""
    import requests

    folder = Path(tempfile.gettempdir()) / "cagentic-update"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"Cagentic-Setup-{update.version}.exe"
    partial = target.with_suffix(".part")
    digest = hashlib.sha256()
    done = 0
    try:
        with requests.get(update.url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with open(partial, "wb") as out:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    if cancelled is not None and cancelled.is_set():
                        raise UpdateError("the update was cancelled")
                    if not chunk:
                        continue
                    done += len(chunk)
                    if done > update.size:
                        raise UpdateError("the download is larger than the signed update")
                    digest.update(chunk)
                    out.write(chunk)
                    on_progress(done, update.size)
    except requests.RequestException as exc:
        partial.unlink(missing_ok=True)
        raise UpdateError("the download failed; check your connection and try again") from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if done != update.size or digest.hexdigest() != update.sha256:
        partial.unlink(missing_ok=True)
        raise UpdateError("the download doesn't match the signed update, so it was discarded")
    os.replace(partial, target)
    return target


def launch_installer(installer: Path) -> None:
    """Start the installer detached, showing only its progress, and have it reopen Cagentic.

    /RELAUNCH=1 is ours (installer.iss reads it): a silent install normally skips the "launch
    Cagentic" step, and an update that leaves the app closed would feel like a crash.
    """
    args = [
        str(installer),
        "/SILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CLOSEAPPLICATIONS",
        "/RELAUNCH=1",
    ]
    flags = 0
    for name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP"):
        flags |= getattr(subprocess, name, 0)
    subprocess.Popen(args, close_fds=True, creationflags=flags)  # noqa: S603 - verified above


# ------------------------------------------------------------------------------ the loop ----


class UpdateManager:
    """Owns the update state the window shows, and the background check every six hours.

    `on_change` is called with a plain dict whenever the state changes — the desktop shell
    forwards it to the page, which draws the "Update and restart" card from it.
    """

    def __init__(
        self,
        on_change: Callable[[dict], None],
        on_restart: Callable[[], None],
        checker: Callable[[], Update | None] = default_check,
    ) -> None:
        self._on_change = on_change
        self._on_restart = on_restart
        self._checker = checker
        self._lock = threading.Lock()
        self._state: dict = {"step": "idle", "current": __version__}
        self._update: Update | None = None
        self._dismissed: str | None = None
        self._stop = threading.Event()
        self._busy = False

    @property
    def state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _set(self, **state: object) -> None:
        with self._lock:
            self._state = {"current": __version__, "can_install": can_install(), **state}
            snapshot = dict(self._state)
        try:
            self._on_change(snapshot)
        except Exception:
            _log.debug("update state listener failed", exc_info=True)

    def start(self, first_delay: float = 20.0) -> None:
        """Check soon after launch (once the window has settled), then every six hours."""

        def loop() -> None:
            if self._stop.wait(first_delay):
                return
            while not self._stop.is_set():
                self.check_now(quiet=True)
                if self._stop.wait(CHECK_EVERY_SECONDS):
                    return

        threading.Thread(target=loop, name="cagentic-updates", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def check_now(self, quiet: bool = False) -> None:
        """Look for an update. A quiet (background) check that fails stays silent: offline isn't news."""
        with self._lock:
            if self._busy:
                return
            self._busy = True
        try:
            if not quiet:
                self._set(step="checking")
            try:
                update = self._checker()
            except UpdateError as exc:
                _log.info("update check failed: %s", exc)
                self._set(step="idle") if quiet else self._set(step="error", message=str(exc))
                return
            except Exception:
                _log.warning("update check crashed", exc_info=True)
                self._set(step="idle") if quiet else self._set(
                    step="error", message="the update check failed"
                )
                return
            self._update = update
            if update is None:
                self._set(step="idle") if quiet else self._set(step="current")
            elif quiet and self._dismissed == update.version:
                self._set(step="idle")  # "Later" holds until the next version, or a manual check
            else:
                self._set(
                    step="available",
                    version=update.version,
                    notes=update.notes,
                    release_page=update.release_page,
                )
        finally:
            with self._lock:
                self._busy = False

    def dismiss(self) -> None:
        if self._update is not None:
            self._dismissed = self._update.version
        self._set(step="idle")

    def install(self) -> None:
        """Download, verify and run the installer, then quit so it can replace the app."""
        update = self._update
        if update is None or not can_install():
            return
        if os.environ.get(FAKE_ENV):
            self._set(step="error", message=f"that was a pretend update ({FAKE_ENV} is set)")
            return
        with self._lock:
            if self._busy:
                return
            self._busy = True

        def run() -> None:
            last = [-1]

            def progress(done: int, total: int) -> None:
                pct = int(done * 100 / total) if total else 0
                if pct != last[0]:
                    last[0] = pct
                    self._set(step="downloading", version=update.version, done=done, total=total)

            try:
                self._set(step="downloading", version=update.version, done=0, total=update.size)
                installer = download(update, progress)
                self._set(step="restarting", version=update.version)
                launch_installer(installer)
            except UpdateError as exc:
                self._set(step="error", message=str(exc))
                return
            except Exception:
                _log.warning("update install failed", exc_info=True)
                self._set(step="error", message="the update couldn't be installed")
                return
            finally:
                with self._lock:
                    self._busy = False
            _log.info(
                "installer for %s launched; quitting so it can replace the app", update.version
            )
            self._on_restart()

        threading.Thread(target=run, name="cagentic-update-install", daemon=True).start()


def manifest_for(installer: Path, version: str, url: str, secret: bytes, notes: str = "") -> dict:
    """The signed latest.json for a release. Used by packaging/release/sign_update.py."""
    data = installer.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    signature = ed25519.sign(secret, signed_message(version, url, sha256, len(data)))
    return {
        "version": version,
        "notes": notes,
        "windows": {"url": url, "sha256": sha256, "size": len(data)},
        "signature": base64.b64encode(signature).decode(),
    }


if __name__ == "__main__":  # pragma: no cover - a manual check from a terminal
    found = check()
    print(json.dumps(found.__dict__ if found else {"up_to_date": __version__}, indent=2))
