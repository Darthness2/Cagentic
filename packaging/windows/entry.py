"""What the frozen Cagentic.exe and cagentic.com run. Kept outside the package so PyInstaller has
a script to start from; everything real is in cagentic/desktop.py and cagentic/cli.py.

Both executables are built from this one script and share one _internal folder, so the desktop
app and the terminal CLI are always the same version and one update replaces both. Which one
this is follows from the file's own name: cagentic.com is the console build (build.py names
it), and because Windows tries .COM before .EXE, typing `cagentic` in a terminal starts it
rather than the window — the same trick Visual Studio uses for devenv.com and devenv.exe.
"""

import sys
from pathlib import Path


def is_cli(executable: str) -> bool:
    path = Path(executable)
    return path.suffix.lower() == ".com" or path.stem.lower() == "cagentic-cli"


if __name__ == "__main__":
    if is_cli(sys.executable):
        from cagentic import cli, updater

        updater.enter_cli_session()
        sys.exit(cli.main())

    from cagentic.desktop import main

    sys.exit(main())
