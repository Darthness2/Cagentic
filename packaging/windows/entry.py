"""What the frozen Cagentic.exe and cagentic.com run. Kept outside the package so PyInstaller has
a script to start from; everything real is in cagentic/desktop.py and cagentic/cli.py.

Both executables are built from this one script and share one _internal folder, so the desktop
app and the terminal CLI are always the same version and one update replaces both. Which one
this is follows from the file's own name: cagentic.com is the console build (build.py names
it), and because Windows tries .COM before .EXE, typing `cagentic` in a terminal starts it
rather than the window — the same trick Visual Studio uses for devenv.com and devenv.exe.

The Mac app (packaging/macos/) is built from this script too. There the CLI is
Contents/MacOS/cagentic-cli, reached through a /usr/local/bin/cagentic link, so the link is
resolved before the name is looked at: by its own name the link would start the window.
"""

import os
import sys
from pathlib import Path


def is_cli(executable: str) -> bool:
    for candidate in (executable, os.path.realpath(executable)):
        path = Path(candidate)
        if path.suffix.lower() == ".com" or path.stem.lower() == "cagentic-cli":
            return True
    return False


def keep_our_libraries() -> None:
    """Don't hand the app's own libraries to the programs it starts.

    PyInstaller's launcher has Windows look for libraries in _internal before its own folder, and
    a program started from here inherits that. A Python of the person's own can end up with our
    OpenSSL, and Ollama, which stays when Cagentic closes, with our C++ runtime: a file that an
    update has to replace. For this process alone the folder is named in another way.
    """
    folder = getattr(sys, "_MEIPASS", "")
    if sys.platform == "win32" and folder:
        import ctypes

        os.add_dll_directory(folder)
        ctypes.windll.kernel32.SetDllDirectoryW(None)


if __name__ == "__main__":
    keep_our_libraries()
    if sys.argv[1:2] == ["--voice-worker"]:  # the app starts itself again to hear and to speak
        from cagentic import voice_worker

        sys.exit(voice_worker.main(sys.argv[2:]))
    if is_cli(sys.executable):
        from cagentic import cli, updater

        updater.enter_cli_session()
        sys.exit(cli.main())

    from cagentic.desktop import main

    sys.exit(main())
