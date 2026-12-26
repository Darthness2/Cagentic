#!/usr/bin/env python3
"""Build the Windows desktop app: Cagentic.exe, a portable zip, and the installer.

    python -m pip install -c packaging/windows/requirements-build.txt -e ".[desktop]" pyinstaller
    python packaging/windows/build.py

Writes to dist/:
    dist/Cagentic/                       the app folder: Cagentic.exe (the window), cagentic.com
                                         (the terminal CLI) and the runtime they share
    dist/Cagentic-<version>-portable.zip that folder, zipped, for running without installing
    dist/Cagentic-Setup-<version>.exe    the installer, when Inno Setup (iscc) is available

The same script runs in CI (.github/workflows/desktop.yml), so a local build and a release
build are the same build.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"

# .NET doesn't load a library that Windows marks as downloaded (error 0x80131515), and Explorer
# marks every file it unpacks from a downloaded zip: the portable app couldn't open its window
# until its files were unblocked one by one. The exe's own settings file says that they are fine.
NET_CONFIG = """<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <runtime>
    <loadFromRemoteSources enabled="true"/>
  </runtime>
</configuration>
"""


def version() -> str:
    sys.path.insert(0, str(ROOT))
    import cagentic

    return cagentic.__version__


def write_version_info(ver: str) -> Path:
    """The Details tab of the exe's Properties, and what SmartScreen and Task Manager show."""
    parts = [int(p) if p.isdigit() else 0 for p in ver.split(".")[:3]]
    while len(parts) < 4:
        parts.append(0)
    numbers = tuple(parts[:4])
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=0x3f, flags=0x0, OS=0x40004,
                    fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'Cagentic'),
      StringStruct('FileDescription', 'Cagentic'),
      StringStruct('FileVersion', '{ver}'),
      StringStruct('InternalName', 'Cagentic'),
      StringStruct('LegalCopyright', 'MIT License'),
      StringStruct('OriginalFilename', 'Cagentic.exe'),
      StringStruct('ProductName', 'Cagentic'),
      StringStruct('ProductVersion', '{ver}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    BUILD.mkdir(exist_ok=True)
    path = BUILD / "version_info.txt"
    path.write_text(text, encoding="utf-8")
    return path


def let_net_load(app_dir: Path) -> None:
    """It has to lie beside the exe under this name; PyInstaller puts data files elsewhere."""
    (app_dir / "Cagentic.exe.config").write_text(NET_CONFIG, encoding="utf-8")


def find_iscc() -> str | None:
    found = shutil.which("iscc")
    if found:
        return found
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            candidate = Path(base) / "Inno Setup 6" / "ISCC.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def main() -> int:
    ver = version()
    print(f"Building Cagentic {ver}")
    write_version_info(ver)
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
            str(BUILD / "pyinstaller"),
            str(HERE / "cagentic.spec"),
        ],
        cwd=ROOT,
    )
    app_dir = DIST / "Cagentic"
    if not (app_dir / "Cagentic.exe").is_file() and sys.platform == "win32":
        print("PyInstaller finished but Cagentic.exe is missing", file=sys.stderr)
        return 1

    # The terminal CLI. PyInstaller can't write it as cagentic.com itself (it would share
    # Cagentic.exe's build files on a case-insensitive disk), so it is built as cagentic-cli.exe
    # and renamed here: `cagentic` in a terminal then finds it before the windowed Cagentic.exe.
    built_cli = app_dir / "cagentic-cli.exe"
    if built_cli.is_file():
        os.replace(built_cli, app_dir / "cagentic.com")
    elif sys.platform == "win32":
        print("PyInstaller finished but cagentic-cli.exe is missing", file=sys.stderr)
        return 1

    let_net_load(app_dir)
    archive = shutil.make_archive(
        str(DIST / f"Cagentic-{ver}-portable"), "zip", root_dir=DIST, base_dir="Cagentic"
    )
    print(f"  {Path(archive).relative_to(ROOT)}")

    iscc = find_iscc()
    if iscc is None:
        print("  Inno Setup not found; skipping the installer (https://jrsoftware.org/isdl.php)")
        return 0
    subprocess.check_call([iscc, f"/DAppVersion={ver}", str(HERE / "installer.iss")], cwd=HERE)
    print(f"  dist/Cagentic-Setup-{ver}.exe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
