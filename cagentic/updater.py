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

Only the frozen builds install updates: a source checkout updates with `git pull`, and the
check there just says a release exists. The frozen build carries the terminal CLI as well
(cagentic.com on Windows, cagentic-cli inside the Mac app), so the same update moves both.

The Mac app (0.6) reads the same manifest. Its entries sit beside the Windows one, one per kind
of Mac, each with its own signature over the same signed_message(); the Windows block and its
top-level signature are untouched, so every Windows app already installed reads the manifest
exactly as before and ignores keys it doesn't know. A Mac update is a zip of the new
Cagentic.app: verified like the installer, unpacked next to the old bundle, then swapped in by a
small shell helper once the app has quit, and reopened.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import platform as _platform
import plistlib
import re
import shlex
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


class NotForThisPlatform(UpdateError):
    """The release has no build for this kind of computer (yet): not an error to show."""


def platform_key(system: str | None = None, machine: str | None = None) -> str:
    """Which manifest entry this app installs from. Anything but a Mac reads the Windows one,
    as it always has (a Linux source checkout only uses it to say a release exists)."""
    system = system or sys.platform
    if system != "darwin":
        return "windows"
    machine = (machine or _platform.machine()).lower()
    # The same names as the Mac downloads (packaging/macos/build.py arch_label). An Intel build
    # running under Rosetta reports x86_64 and so keeps updating to the Intel build.
    return "macos-apple-silicon" if machine in ("arm64", "aarch64") else "macos-intel"


def parse_manifest(data: dict, key: bytes | None, platform: str = "windows") -> Update:
    """A verified Update from a manifest, or UpdateError saying why it can't be trusted."""
    if key is None:
        raise UpdateError("this build has no update key, so it can't verify updates")
    if platform != "windows" and isinstance(data, dict) and platform not in data:
        raise NotForThisPlatform(f"this release has no {platform} build")
    try:
        version = str(data["version"])
        entry = data[platform]
        url = str(entry["url"])
        sha256 = str(entry["sha256"]).lower()
        size = int(entry["size"])
        # Windows' signature is top-level (the first manifest format, which installed apps
        # read); every later platform carries its own inside its entry.
        raw_signature = data["signature"] if platform == "windows" else entry["signature"]
        signature = base64.b64decode(str(raw_signature), validate=True)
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


def installed_by_setup(executable: str | Path) -> bool:
    """Whether the Windows installer put this app where it is: its uninstaller is beside it.

    The portable folder has none. "Update and restart" there ran the installer all the same, which
    installed a second Cagentic, had it start at sign-in, and left the folder as old as it was.
    """
    return any(Path(executable).parent.glob("unins*.exe"))


def can_install() -> bool:
    """Only an installed build replaces itself; a checkout updates with git."""
    if not getattr(sys, "frozen", False):
        return False
    if sys.platform == "win32":
        return installed_by_setup(sys.executable)
    if sys.platform == "darwin":
        return mac_bundle_replaceable()
    return False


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
    try:
        update = parse_manifest(data, key if key is not None else public_key(), platform_key())
    except NotForThisPlatform:
        return None  # e.g. the Mac build failed for this release; Windows still shipped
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
    # The release's own file name (the installer, or the Mac zip), reduced to safe characters.
    name = re.sub(r"[^A-Za-z0-9._-]", "_", update.url.rsplit("/", 1)[-1]) or "update"
    target = folder / name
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


def installer_command(installer: Path) -> list[str]:
    """The installer showing only its progress, and reopening Cagentic when it is done.

    /RELAUNCH=1 is ours (installer.iss reads it): a silent install normally skips the "launch
    Cagentic" step, and an update that leaves the app closed would feel like a crash. /NOCANCEL
    because the old version is half gone by the time its Cancel button could be pressed.
    """
    return [
        str(installer),
        "/SILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CLOSEAPPLICATIONS",
        "/NOCANCEL",
        "/RELAUNCH=1",
    ]


# It waits for Cagentic to quit before it does anything, so one that is gone after so many seconds
# was stopped, by a virus scanner for one.
INSTALLER_LOOK = 1.5


def launch_installer(installer: Path) -> None:
    """Start the installer detached, and see that it stays: the app quits for it next."""
    flags = 0
    for name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP"):
        flags |= getattr(subprocess, name, 0)
    started = subprocess.Popen(  # noqa: S603 - verified above
        installer_command(installer), close_fds=True, creationflags=flags
    )
    try:
        code = started.wait(INSTALLER_LOOK)
    except subprocess.TimeoutExpired:
        return
    raise UpdateError(f"the installer ended right after it started (code {code})")


def launch_install(downloaded: Path, update: Update) -> None:
    """Hand the verified download to whatever replaces the app on this platform."""
    if platform_key().startswith("macos"):
        launch_mac_swap(prepare_mac_bundle(downloaded, update))
    else:
        launch_installer(downloaded)


# ------------------------------------------------------------------------ the Mac bundle ----
#
# The update replaces Cagentic.app in place. A drag-to-Applications install has no installer to
# do it, and the running app can't overwrite itself safely, so: unpack the new bundle beside the
# old one (same folder, so the swap is a rename, never a half-copied app), then a shell helper
# waits for this process to exit, renames the old bundle aside, renames the new one into its
# place, and reopens it. If the second rename fails the old bundle is put back. The download
# arrives through requests, not a browser, so it carries no quarantine flag and macOS doesn't
# ask again on reopen.


def mac_bundle(executable: str | None = None) -> Path | None:
    exe = Path(executable or sys.executable).resolve()
    for parent in exe.parents:
        if parent.suffix == ".app":
            return parent
    return None


def mac_bundle_replaceable(executable: str | None = None) -> bool:
    """Whether this app can swap its own bundle: installed (not run from the disk image or
    Downloads, which macOS runs from a random read-only copy) and its folder writable by this
    user. A standard account under /Applications isn't, and gets "Get the update" instead."""
    bundle = mac_bundle(executable)
    where = bundle.as_posix() if bundle is not None else ""
    if bundle is None or "/AppTranslocation/" in where or where.startswith("/Volumes/"):
        return False
    return os.access(bundle.parent, os.W_OK) and os.access(bundle, os.W_OK)


def bundle_version(app: Path) -> str | None:
    try:
        with open(app / "Contents" / "Info.plist", "rb") as fh:
            return str(plistlib.load(fh).get("CFBundleShortVersionString") or "") or None
    except (OSError, plistlib.InvalidFileException, ValueError):
        return None


def prepare_mac_bundle(archive: Path, update: Update, executable: str | None = None) -> Path:
    """Unpack the verified zip beside the running app and check it is the version signed for.
    Returns the new Cagentic.app, ready to swap in."""
    bundle = mac_bundle(executable)
    if bundle is None:
        raise UpdateError("this isn't an installed Mac app, so it can't update itself")
    staging = bundle.parent / f".Cagentic-update-{update.version}"
    subprocess.run(["rm", "-rf", str(staging)], check=False)
    try:
        subprocess.run(
            ["ditto", "-x", "-k", str(archive), str(staging)],
            check=True,
            capture_output=True,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        subprocess.run(["rm", "-rf", str(staging)], check=False)
        raise UpdateError("the update couldn't be unpacked") from exc
    new_app = staging / "Cagentic.app"
    if (
        bundle_version(new_app) != update.version
        or not (new_app / "Contents" / "MacOS" / "Cagentic").is_file()
    ):
        subprocess.run(["rm", "-rf", str(staging)], check=False)
        raise UpdateError("the update isn't the version that was signed, so it was discarded")
    archive.unlink(missing_ok=True)
    return new_app


MAC_SWAP_SCRIPT = r"""
pid="$1"; old="$2"; new="$3"
aside="$old.previous"
# Wait for the app to quit (at most a minute); if it doesn't, leave everything as it was.
i=0
while kill -0 "$pid" 2>/dev/null; do
  i=$((i + 1)); [ "$i" -gt 300 ] && { rm -rf "$(dirname "$new")"; exit 1; }
  sleep 0.2
done
rm -rf "$aside"
mv "$old" "$aside" || { rm -rf "$(dirname "$new")"; open "$old"; exit 1; }
if mv "$new" "$old"; then
  rm -rf "$aside"
else
  mv "$aside" "$old"
fi
rm -rf "$(dirname "$new")"
open "$old"
"""


def mac_swap_command(new_app: Path, pid: int | None = None) -> list[str]:
    old = new_app.parent.parent / "Cagentic.app"
    return [
        "/bin/sh",
        "-c",
        MAC_SWAP_SCRIPT,
        "cagentic-update",
        str(pid or os.getpid()),
        str(old),
        str(new_app),
    ]


def launch_mac_swap(new_app: Path) -> None:
    """Start the helper in its own session, so it outlives the app it is waiting for."""
    command = mac_swap_command(new_app)
    _log.info("swapping in the update: %s", shlex.join(command[3:]))
    subprocess.Popen(  # noqa: S603 - fixed script, paths as arguments
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )


# ------------------------------------------------------------------------ terminal sessions ----
#
# The installed app ships the terminal CLI in the same folder (cagentic.com beside Cagentic.exe,
# see packaging/windows/build.py), so one update replaces both and they can never drift apart.
# The cost is that an update rewrites files a running `cagentic` session is executing from.
# Windows won't let the installer overwrite them, and its fallback (Restart Manager closing the
# "application") would kill the session mid-conversation. So a CLI session holds a named mutex
# for as long as it runs, and the app waits for every one to end before starting the installer.
# The names must match installer.iss.

CLI_MUTEX = "CagenticCliRunning"
SETUP_MUTEX = "CagenticSetupRunning"
WAIT_FOR_CLI_SECONDS = 2.0
_cli_mutex: object = None


def _mutex_exists(name: str) -> bool:
    """Whether any process holds a mutex by this name — what Inno's CheckForMutexes asks."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        kernel32 = getattr(ctypes, "windll").kernel32  # windll only exists on Windows
        handle = kernel32.OpenMutexW(0x00100000, False, name)  # SYNCHRONIZE
        if handle:
            kernel32.CloseHandle(handle)
            return True
    except Exception:
        _log.debug("couldn't look for mutex %s", name, exc_info=True)
    return False


def _cli_lock_path() -> Path:
    from .config import config_dir

    return config_dir() / "cli-sessions.lock"


def _mac_cli_sessions_running() -> bool:
    """macOS has no named mutex: each CLI session holds a shared lock on one file, and an
    exclusive try fails while any of them does. The OS drops a lock when its process exits."""
    try:
        import fcntl

        path = _cli_lock_path()
        if not path.exists():
            return False
        with open(path, "a+b") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fh, fcntl.LOCK_UN)
    except (OSError, ImportError):
        _log.debug("couldn't check for terminal sessions", exc_info=True)
    return False


def cli_sessions_running() -> bool:
    """True while a `cagentic` terminal session from the installed app is open.

    On macOS too: replacing the bundle under a running session would leave it importing a mix
    of old and new code the next time it loads a module lazily.
    """
    if sys.platform == "darwin":
        return _mac_cli_sessions_running()
    return _mutex_exists(CLI_MUTEX)


def enter_cli_session(
    wait_seconds: float = 60.0, sleep: Callable[[float], None] | None = None
) -> None:
    """Called first thing by the frozen CLI: wait out an install in progress, then hold the mutex.

    Windows releases the mutex when the process exits, however it exits, so a crashed session
    can't block updates forever.
    """
    global _cli_mutex
    if sys.platform == "darwin":
        try:
            import fcntl

            path = _cli_lock_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(path, "a+b")  # held open, and locked, for the life of the session
            fcntl.flock(fh, fcntl.LOCK_SH)
            _cli_mutex = fh
        except (OSError, ImportError):
            _log.debug("couldn't take the CLI session lock", exc_info=True)
        return
    if sys.platform != "win32":
        return
    import time

    pause = sleep or time.sleep
    if _mutex_exists(SETUP_MUTEX):
        print("Cagentic is installing an update; starting as soon as it finishes…", file=sys.stderr)
        waited = 0.0
        while _mutex_exists(SETUP_MUTEX) and waited < wait_seconds:
            pause(0.5)
            waited += 0.5
    try:
        import ctypes

        _cli_mutex = getattr(ctypes, "windll").kernel32.CreateMutexW(None, False, CLI_MUTEX)
    except Exception:
        _log.debug("couldn't create the CLI mutex", exc_info=True)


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
        cli_running: Callable[[], bool] = cli_sessions_running,
        at_work: Callable[[], str] = lambda: "",
    ) -> None:
        self._on_change = on_change
        self._on_restart = on_restart
        self._checker = checker
        self._cli_running = cli_running
        self._at_work = at_work  # what a restart would cut off: "download", "reply" or nothing
        self._now = threading.Event()  # the person doesn't want to wait for that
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
        self._now.set()  # an update that waits looks at this one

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

    def _waits_for(self) -> str:
        """What holds the installer off right now: "terminal", "download", "reply" or nothing."""
        if self._cli_running():
            return "terminal"
        return "" if self._now.is_set() else self._at_work()

    def do_not_wait(self) -> None:
        """Restart although that throws a download away. A terminal session it still waits for."""
        self._now.set()

    def install(self) -> None:
        """Download, verify and run the installer, then quit so it can replace the app.

        The installer replaces the terminal CLI too, so it only starts once no `cagentic`
        session is open (see enter_cli_session); until then the state is "waiting". It waits for a
        model that is being downloaded and for a reply as well: the click on "Update and restart"
        is minutes old by then, and nobody would connect it with a download that is suddenly gone.
        """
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
            self._now.clear()

            def progress(done: int, total: int) -> None:
                pct = int(done * 100 / total) if total else 0
                if pct != last[0]:
                    last[0] = pct
                    self._set(step="downloading", version=update.version, done=done, total=total)

            try:
                self._set(step="downloading", version=update.version, done=0, total=update.size)
                installer = download(update, progress)
                # The verified installer waits here, not the download: the person sees the
                # update is ready, and it goes in the moment their last terminal session ends.
                waiting = ""
                while reason := self._waits_for():
                    if reason != waiting:
                        waiting = reason
                        self._set(step="waiting", version=update.version, reason=reason)
                    (self._stop if self._now.is_set() else self._now).wait(WAIT_FOR_CLI_SECONDS)
                    if self._stop.is_set():
                        return
                self._set(step="restarting", version=update.version)
                launch_install(installer, update)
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
            _log.info("update %s handed off; quitting so it can replace the app", update.version)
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


def platform_entry(artifact: Path, version: str, url: str, secret: bytes) -> dict:
    """One non-Windows manifest entry, carrying its own signature. Used by sign_update.py."""
    data = artifact.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    signature = ed25519.sign(secret, signed_message(version, url, sha256, len(data)))
    return {
        "url": url,
        "sha256": sha256,
        "size": len(data),
        "signature": base64.b64encode(signature).decode(),
    }


if __name__ == "__main__":  # pragma: no cover - a manual check from a terminal
    found = check()
    print(json.dumps(found.__dict__ if found else {"up_to_date": __version__}, indent=2))
