"""Open a file on this computer's screen, or show it in its folder.

"I've saved it as index.html" left the person to go and look for it. The page offers both for a file
that a reply wrote, and asks for them here, because a page can't start a program by itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# What "Open" may hand to the program the system uses for it: something to read, look at or listen
# to. Nothing that runs, because the file is one a model wrote: opening a script starts it.
OPENS = frozenset(
    ".txt .md .rtf .log .csv .tsv .json .xml .yaml .yml .toml .html .htm .pdf .docx .xlsx .pptx "
    ".odt .ods .odp .ics .svg .png .jpg .jpeg .gif .webp .bmp .mp3 .wav .m4a .mp4 .webm".split()
)


def opens(path: str | Path) -> bool:
    """Whether a click may open this file. "x.exe:notes.txt" is a stream of x.exe on Windows."""
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    return ":" not in name and Path(name).suffix.lower() in OPENS


def open_file(path: Path) -> None:
    """Open *path* with the program the system uses for such files."""
    if not opens(path):
        raise ValueError(f"{path.name} is not a kind of file that is opened from here")
    _start(path)


def show_in_folder(path: Path) -> None:
    """Show the folder *path* is in, with the file selected where the system can do that."""
    if path.is_dir():
        _start(path)
    elif sys.platform == "win32":
        # Explorer reads its own command line. A list would quote "/select," together with a path
        # that has spaces, and then it opens Documents instead.
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        _start(path.parent)


def _start(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
