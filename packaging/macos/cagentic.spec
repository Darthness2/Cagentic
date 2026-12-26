# PyInstaller spec for the Mac desktop app. Run through build.py, not by hand:
#     python packaging/macos/build.py
#
# The same shape as the Windows build (packaging/windows/cagentic.spec), wrapped in an app
# bundle: Contents/MacOS holds two executables built from the one entry script and sharing one
# runtime — Cagentic (the window, what Finder opens) and cagentic-cli (the terminal command,
# which the menu bar's "Install terminal command" links into /usr/local/bin). One bundle, one
# version, so an update can never leave the window and the CLI on different releases.
import importlib.util
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]  # noqa: F821 - provided by PyInstaller
# build.py by path: a plain `import build` could find PyPA's build package instead.
_spec = importlib.util.spec_from_file_location("cagentic_mac_build", SPECPATH + "/build.py")  # noqa: F821
_build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build)
info_plist, version = _build.info_plist, _build.version

# A PNG is fine: PyInstaller converts it to the .icns a bundle wants (it uses Pillow, which the
# desktop extra already brings for the tray).
ICON = ROOT / "cagentic" / "desktop_assets" / "cagentic.png"

datas = [
    (str(ROOT / "cagentic" / "gateway_assets"), "cagentic/gateway_assets"),
    (str(ROOT / "cagentic" / "desktop_assets"), "cagentic/desktop_assets"),
    # The Chrome extension, for Settings > Tools > Browser: Chrome loads it from this folder.
    (str(ROOT / "extension"), "extension"),
]
if (ROOT / "cagentic" / "update_key.pub").is_file():
    datas.append((str(ROOT / "cagentic" / "update_key.pub"), "cagentic"))

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "windows" / "entry.py")],
    pathex=[str(ROOT)],
    datas=datas,
    # Lazily imported tool groups and providers, pystray's backend picked by name, and
    # pywebview's Cocoa backend, chosen at webview.start() rather than imported.
    hiddenimports=collect_submodules("cagentic")
    + collect_submodules("pystray")
    + ["webview.platforms.cocoa"],
    # WKWebView through PyObjC is the window; Windows' .NET bridge and the other toolkits
    # pywebview can drive would only add weight.
    excludes=[
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "gi",
        "cefpython3",
        "clr",
        "pythonnet",
        # The part of Pillow with CVE-2026-137940; nothing here uses it (see ci.yml).
        "PIL.ImageMath",
        "PIL._imagingmath",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Cagentic",
    console=False,
    # Ad-hoc signing (identity None): Apple Silicon refuses to run unsigned code at all. There is
    # no Developer ID yet, so Gatekeeper still asks on first open (see the README).
    codesign_identity=None,
    upx=False,
)
cli_exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="cagentic-cli",
    console=True,
    codesign_identity=None,
    upx=False,
)
# Cagentic first: the bundle's CFBundleExecutable is the first executable in the collection.
coll = COLLECT(exe, cli_exe, a.binaries, a.datas, name="Cagentic", upx=False)  # noqa: F821
app = BUNDLE(  # noqa: F821
    coll,
    name="Cagentic.app",
    icon=str(ICON),
    bundle_identifier="app.cagentic.desktop",
    version=version(),
    info_plist=info_plist(version()),
)
