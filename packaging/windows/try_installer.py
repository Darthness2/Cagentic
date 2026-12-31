#!/usr/bin/env python3
"""Install Cagentic with the installer that was just built, update it the way the app does, and
uninstall it while it runs.

    python packaging/windows/try_installer.py

Runs in CI after build.py (.github/workflows/desktop.yml), as nothing else ever ran the installer:
that Inno Setup accepts the script says nothing about what it does. It installs for whoever runs
it, over a Cagentic that is there, and takes it off again: not for a computer somebody uses.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import winreg
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cagentic import updater  # noqa: E402
from cagentic.desktop import RUNNING_MUTEX  # noqa: E402
from cagentic.desktop_background import _APPROVED_KEY as APPROVED_KEY  # noqa: E402
from cagentic.desktop_background import _RUN_KEY as RUN_KEY  # noqa: E402

APP = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Cagentic"
EXE = APP / "Cagentic.exe"
DESKTOP_ICON = Path(os.environ["USERPROFILE"]) / "Desktop" / "Cagentic.lnk"
START_ICON = Path(os.environ["APPDATA"], "Microsoft/Windows/Start Menu/Programs/Cagentic.lnk")
QUIET = ["/SUPPRESSMSGBOXES", "/NORESTART"]


def value(key_name: str, name: str) -> Any:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_name) as key:
            return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def running() -> bool:
    return updater._mutex_exists(RUNNING_MUTEX)


def wait_until(what: str, true: Callable[[], bool], seconds: float = 90) -> None:
    deadline = time.monotonic() + seconds
    while not true():
        if time.monotonic() > deadline:
            raise SystemExit(f"FAILED: {what} (after {seconds:.0f} s)")
        time.sleep(0.25)
    print(f"  ok: {what}", flush=True)


def check(what: str, true: bool) -> None:
    if not true:
        raise SystemExit(f"FAILED: {what}")
    print(f"  ok: {what}", flush=True)


def run(program: Path, *args: str) -> None:
    done = subprocess.run([str(program), *args], timeout=600)
    check(f"{program.name} {args[0]} ends without an error", done.returncode == 0)


def nothing_left() -> bool:
    try:
        return not any(APP.iterdir())
    except FileNotFoundError:
        # Gone. Asked for first and listed after that, it went in between, and the publish run of
        # 0.7.1.1 failed for it.
        return True


def main() -> int:
    setup = max((ROOT / "dist").glob("Cagentic-Setup-*.exe"), key=lambda p: p.stat().st_mtime)

    print(f"Installing with {setup.name}", flush=True)
    run(setup, "/VERYSILENT", *QUIET, "/TASKS=desktopicon,autostart,addtopath")
    check("the app is there", EXE.is_file() and (APP / "cagentic.com").is_file())
    check("it knows that it was installed", updater.installed_by_setup(EXE))
    check("both icons are there", START_ICON.is_file() and DESKTOP_ICON.is_file())
    check("it starts at sign-in", "--background" in str(value(RUN_KEY, "Cagentic")))
    check("the cagentic command is on PATH", str(APP) in str(value("Environment", "Path")))

    print("Updating from within the app, which quits for it", flush=True)
    DESKTOP_ICON.unlink()
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        winreg.DeleteValue(key, "Cagentic")
    subprocess.Popen([str(EXE), "--background"])
    wait_until("the app runs", running)
    time.sleep(5)  # past its start
    update = subprocess.Popen(updater.installer_command(setup))
    run(EXE, "--quit")
    check("the update goes in", update.wait(600) == 0)
    wait_until("the app opens again", running)
    check("start at sign-in stays off", value(RUN_KEY, "Cagentic") is None)
    check("the deleted desktop icon stays deleted", not DESKTOP_ICON.exists())

    print("Uninstalling it while it runs", flush=True)
    time.sleep(5)
    # As if start at sign-in had been turned off in Task Manager.
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, APPROVED_KEY) as key:
        winreg.SetValueEx(key, "Cagentic", 0, winreg.REG_BINARY, b"\x03" + bytes(11))
    subprocess.run([str(APP / "unins000.exe"), "/VERYSILENT", *QUIET], timeout=600)
    wait_until("the files are gone", lambda: not EXE.exists())
    check("the app has quit", not running())
    wait_until("nothing is left in its folder", nothing_left)
    check("the Start menu icon is gone", not START_ICON.exists())
    check("no note about sign-in is left", value(APPROVED_KEY, "Cagentic") is None)
    check("the cagentic command is off PATH", str(APP) not in str(value("Environment", "Path")))
    check("the chats and settings are kept", (Path.home() / ".config" / "cagentic").is_dir())
    return 0


if __name__ == "__main__":
    sys.exit(main())
