#!/usr/bin/env python3
"""Build the Mac desktop app: Cagentic.app, a disk image to install it from, and a zip.

    python -m pip install -c packaging/windows/requirements-build.txt -e ".[desktop]" pyinstaller
    python packaging/macos/build.py

Writes to dist/:
    dist/Cagentic.app                              the app: the window and the terminal CLI
    dist/Cagentic-<version>-mac-<arch>.dmg         what people download: drag to Applications
    dist/Cagentic-<version>-mac-<arch>.zip         the same app, for in-app updates

<arch> is apple-silicon or intel, whichever Mac ran the build; CI builds both. Only macOS's own
tools are used (hdiutil, ditto), so there is nothing to install beyond PyInstaller.

The app is ad-hoc signed, not signed with an Apple Developer ID, so on first open macOS asks
the person to allow it in System Settings > Privacy & Security (the README says how). Signing
and notarizing later changes nothing here but the identity passed to PyInstaller.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"

# The oldest macOS the bundle claims. pywebview's WKWebView features and the python.org
# interpreter CI builds with both reach back this far; older Macs get a clear "needs a newer
# macOS" from Finder instead of a crash.
MINIMUM_MACOS = "11.0"


def version() -> str:
    sys.path.insert(0, str(ROOT))
    import cagentic

    return cagentic.__version__


def arch_label(machine: str | None = None) -> str:
    """The name people know their Mac by, for the download's file name."""
    machine = (machine or platform.machine()).lower()
    return "apple-silicon" if machine in ("arm64", "aarch64") else "intel"


def artifact_name(ver: str, suffix: str, machine: str | None = None) -> str:
    return f"Cagentic-{ver}-mac-{arch_label(machine)}.{suffix}"


def info_plist(ver: str) -> dict:
    """What the bundle's Info.plist adds to PyInstaller's minimal one."""
    return {
        "CFBundleDisplayName": "Cagentic",
        "CFBundleName": "Cagentic",
        "CFBundleShortVersionString": ver,
        "CFBundleVersion": ver,
        "LSMinimumSystemVersion": MINIMUM_MACOS,
        "LSApplicationCategoryType": "public.app-category.productivity",
        "NSHumanReadableCopyright": "MIT License",
        "NSHighResolutionCapable": True,
        # PyInstaller marks a bundle background-only when any of its executables is a console
        # one (cagentic-cli is), which would give the app no Dock icon and no menus.
        "LSBackgroundOnly": False,
        "LSUIElement": False,
        # Voice input in the chat. Without these WKWebView's microphone request is refused
        # without ever asking the person.
        "NSMicrophoneUsageDescription": "Cagentic listens when you use voice input in chat.",
        "NSSpeechRecognitionUsageDescription": "Cagentic turns your voice input into text.",
        # "Put milk on my shopping list" is a command that talks to Reminders. Without this macOS
        # refuses it to everything the app starts (-1743), and asks nobody.
        "NSAppleEventsUsageDescription": "Cagentic uses other apps when you ask it to, like "
        "adding something to your reminders.",
        # The chat links out to the web; nothing here is served over plain HTTP but the app's
        # own gateway on 127.0.0.1, which App Transport Security already exempts.
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
    }


def make_dmg(app: Path, out: Path) -> None:
    """A compressed disk image showing the app beside a link to Applications."""
    with tempfile.TemporaryDirectory(prefix="cagentic-dmg-") as tmp:
        stage = Path(tmp) / "Cagentic"
        stage.mkdir()
        # ditto keeps the bundle's symlinks and signatures, which shutil.copytree can break.
        subprocess.check_call(["ditto", str(app), str(stage / app.name)])
        (stage / "Applications").symlink_to("/Applications")
        out.unlink(missing_ok=True)
        command = ["hdiutil", "create", "-volname", "Cagentic", "-srcfolder", str(stage)]
        command += ["-fs", "HFS+", "-format", "UDZO", "-ov", str(out)]
        # hdiutil mounts the image to fill it. Now and then macOS still has something in it open
        # when it should be put away, "create failed - Resource busy", and a moment later it works.
        for pause in (10, 30, 60):
            if subprocess.call(command) == 0:
                return
            print(f"  hdiutil failed; trying again in {pause} seconds", file=sys.stderr)
            time.sleep(pause)
        subprocess.check_call(command)


def make_zip(app: Path, out: Path) -> None:
    """The app zipped the way Finder would, symlinks and extended attributes intact."""
    out.unlink(missing_ok=True)
    subprocess.check_call(["ditto", "-c", "-k", "--keepParent", str(app), str(out)])


def main() -> int:
    if sys.platform != "darwin":
        print("The Mac app builds on a Mac (it needs hdiutil and ditto).", file=sys.stderr)
        return 2
    ver = version()
    print(f"Building Cagentic {ver} for {arch_label()} Macs")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(DIST),
            "--workpath",
            str(BUILD / "pyinstaller-macos"),
            str(HERE / "cagentic.spec"),
        ],
        cwd=ROOT,
    )
    app = DIST / "Cagentic.app"
    for exe in ("Cagentic", "cagentic-cli"):
        if not (app / "Contents" / "MacOS" / exe).is_file():
            print(f"PyInstaller finished but Contents/MacOS/{exe} is missing", file=sys.stderr)
            return 1
    # The bare folder COLLECT leaves beside the bundle is the same files again.
    shutil.rmtree(DIST / "Cagentic", ignore_errors=True)

    dmg = DIST / artifact_name(ver, "dmg")
    make_dmg(app, dmg)
    print(f"  {dmg.relative_to(ROOT)}")
    archive = DIST / artifact_name(ver, "zip")
    make_zip(app, archive)
    print(f"  {archive.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
