r"""Where the person's Desktop, Documents, Pictures and Downloads really are on Windows.

On most Windows 11 computers OneDrive has the first three, and calls them what the person's
language calls them: ``C:\Users\Ada\OneDrive\Masaüstü``. "Put the list on my desktop" became
``Desktop\list.txt`` in the home folder. A second folder of that name was made for it, the answer
was "it's on your desktop", and there was nothing there.

So the model is told where they are, and a path that names one of them by its usual name goes to
the real one. The trade: a folder that is left over at the old place can only be looked at by going
there first (set_workspace), but a file in it is still found by its path.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

# What Windows calls them in the registry.
_NAMES = {
    "Desktop": "Desktop",
    "Documents": "Personal",
    "Pictures": "My Pictures",
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
}


def _registered() -> dict[str, str]:
    if sys.platform != "win32" or os.name != "nt":  # tests pretend to be there with the first
        return {}
    import winreg

    found = {}
    where = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
    with contextlib.suppress(OSError), winreg.OpenKey(winreg.HKEY_CURRENT_USER, where) as key:
        for name, called in _NAMES.items():
            with contextlib.suppress(OSError):
                found[name] = str(winreg.QueryValueEx(key, called)[0])
    return found


def moved() -> dict[str, Path]:
    """The ones that aren't in the home folder under their usual name."""
    home = Path.home()
    places = {name: Path(os.path.expandvars(at)) for name, at in _registered().items()}
    return {name: at for name, at in places.items() if at.is_absolute() and at != home / name}


def really(path: Path, root: Path) -> Path:
    """`path`, or the same thing on the person's real Desktop, if that is what it names.

    Not while Cagentic works in the folder at the usual place: somebody chose that one.
    """
    for name, at in moved().items():
        usual = Path.home() / name
        if path.is_relative_to(usual) and not root.is_relative_to(usual) and not path.is_file():
            return at / path.relative_to(usual)
    return path


def usual(path: Path) -> Path:
    """The other way round: `path` by the name everybody knows. Who forbids ``~/Documents/*`` means
    the documents, wherever OneDrive has put them."""
    for name, at in moved().items():
        for there in (at, at.resolve()):
            if path.is_relative_to(there):
                return Path.home() / name / path.relative_to(there)
    return path


def for_the_prompt() -> str:
    """A line for the system prompt, or "" where the folders are where a model expects them."""
    told = ", ".join(f"{name} is {at}" for name, at in moved().items())
    return f"- Their folders:  {told}\n" if told else ""
