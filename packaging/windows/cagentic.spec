# PyInstaller spec for the Windows desktop build. Run through build.py, not by hand:
#     python packaging/windows/build.py
#
# One folder, not one file: a one-file exe unpacks itself to %TEMP% on every launch, which
# costs seconds of blank screen at each start and is exactly what antivirus heuristics flag.
# The installer (installer.iss) is what turns the folder into one download.
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]  # noqa: F821 - provided by PyInstaller
ICON = ROOT / "cagentic" / "desktop_assets" / "cagentic.ico"
VERSION_FILE = ROOT / "build" / "version_info.txt"

# The UI and the shell's own files, at the same package-relative paths importlib.resources
# looks for them under in a normal install.
datas = [
    (str(ROOT / "cagentic" / "gateway_assets"), "cagentic/gateway_assets"),
    (str(ROOT / "cagentic" / "desktop_assets"), "cagentic/desktop_assets"),
    # The Chrome extension, for Settings > Tools > Browser: Chrome loads it from this folder.
    (str(ROOT / "extension"), "extension"),
]
# The update key's public half, once one exists (packaging/release/make_update_key.py).
if (ROOT / "cagentic" / "update_key.pub").is_file():
    datas.append((str(ROOT / "cagentic" / "update_key.pub"), "cagentic"))

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "windows" / "entry.py")],
    pathex=[str(ROOT)],
    datas=datas,
    # The runtime imports a good part of itself lazily (tool groups, providers, services), so
    # static analysis alone misses modules that only load once a chat asks for them.
    # pystray picks its platform backend by name at import time, out of PyInstaller's sight.
    hiddenimports=collect_submodules("cagentic") + collect_submodules("pystray"),
    # The window is WebView2 through pythonnet; none of the other GUI toolkits pywebview can
    # drive are needed, and each would add tens of megabytes.
    # ImageMath is the part of Pillow with CVE-2026-137940; nothing here uses it (see ci.yml).
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "cefpython3"]
    + ["PIL.ImageMath", "PIL._imagingmath"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Cagentic",
    icon=str(ICON),
    version=str(VERSION_FILE) if VERSION_FILE.is_file() else None,
    console=False,
    # UPX-packed binaries are a reliable antivirus false positive and save little here.
    upx=False,
)
# The terminal CLI: the same script and archive as a console executable, in the same folder, so
# it shares the runtime above and every update moves the desktop app and the CLI together.
# Named cagentic-cli here because Cagentic.exe and cagentic.exe are one file on Windows;
# build.py renames it cagentic.com afterwards (see entry.py for why .com).
cli_exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="cagentic-cli",
    icon=str(ICON),
    version=str(VERSION_FILE) if VERSION_FILE.is_file() else None,
    console=True,
    upx=False,
)
coll = COLLECT(exe, cli_exe, a.binaries, a.datas, name="Cagentic", upx=False)  # noqa: F821
