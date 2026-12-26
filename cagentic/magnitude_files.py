"""What stopped downloads leave in Magnitude's folder, and deleting it.

Mete's rule is that a stopped download leaves nothing on the disk, and Magnitude doesn't keep it.
Measured with 0.3.51 (Dec 2026): `models cancel` deletes the file that is on its way and nothing
else. A big model is stored in several files, so cancelling one at 90% left most of it for good,
under names nobody recognises. A download that failed keeps everything, whatever command follows.
And with a full disk the half model stayed that had filled it.

So Cagentic deletes those files itself. Magnitude keeps models the way Hugging Face's own cache
does: `blobs` holds the contents, named by their checksum, and `snapshots` the names of installed
models, each pointing at its content. What no installed model points at is a leftover.

The trades made here:

  * **When in doubt it stays.** Nothing is deleted from a repository that something is still being
    downloaded from, nor where the names are of a kind this file doesn't know.
  * **Leftovers of the model's own repository go whatever their age**, so a download that is
    stopped also clears what earlier ones left there. Anywhere else (a model's drafter can come
    from another repository) only what arrived since the download began, and only while nothing
    else is being downloaded: the rest may be somebody else's.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection
from pathlib import Path

_log = logging.getLogger(__name__)

# A disk's clock is coarser than Python's: a file written just after a moment can carry a time just
# before it (15 ms on Windows, up to two seconds on a FAT drive), and stayed for good.
_CLOCK_SLACK = 2.0

# `lfs-sha256-…`, with `.incomplete` while it is on its way and `.integrity` beside it.
_BLOB = re.compile(r"([a-z0-9]+-[0-9A-Za-z-]+)(\.incomplete|\.integrity)?")


def repository(model: str) -> str:
    """`owner/repo` of Magnitude's id for a model from Hugging Face, or ""."""
    match = re.fullmatch(r"hf:([^/]+/[^/]+)/.+", model)
    return match[1] if match else ""


def _folder(repo: str) -> str:
    return f"models--{repo.replace('/', '--')}".lower()


def is_here(hub: Path, model: str) -> bool:
    """Whether *model* is installed. It gets its name in `snapshots` once every file is here."""
    repo = repository(model)
    name = model.removeprefix(f"hf:{repo}/")
    folders = [f for f in hub.glob("models--*") if f.name.lower() == _folder(repo)]
    return bool(repo) and any((s / name).is_file() for f in folders for s in f.glob("snapshots/*"))


def _leftovers(folder: Path, since: float) -> list[Path]:
    """The files of a repository that no installed model is made of."""
    blobs = [b for b in (folder / "blobs").glob("*") if _BLOB.fullmatch(b.name)]
    since -= _CLOCK_SLACK
    names, sizes = set(), set()
    for entry in (folder / "snapshots").rglob("*"):
        if entry.is_symlink():
            names.add(entry.readlink().name)
        elif entry.is_file():  # a hard link or a copy, where links need special rights (Windows)
            sizes.add(entry.stat().st_size)
    if not sizes <= {b.stat().st_size for b in blobs} | {s for s in sizes if s > 1_000_000}:
        # Too small for a model and no content of that size: it may say in words where that is.
        _log.warning("can't tell what is left over in %s", folder)
        return []
    found = []
    for blob in blobs:
        about = blob.stat()
        name = _BLOB.fullmatch(blob.name)[1]  # type: ignore[index]
        if name not in names and about.st_size not in sizes and about.st_mtime >= since:
            found.append(blob)
    return found


def clear(hub: Path, model: str, busy: Collection[str] = (), since: float = 0.0) -> bool:
    """Delete what a stopped download of *model*, begun at *since*, left; whether that is all gone.

    *hub* is Magnitude's folder of models, and *busy* the repositories that something else is being
    downloaded from.
    """
    own = _folder(repository(model))
    waiting = {_folder(repo) for repo in busy}
    gone = True
    try:
        for folder in hub.glob("models--*"):
            name = folder.name.lower()
            mine = name == own
            if not mine and (not since or name in waiting):
                continue
            left = _leftovers(folder, 0.0 if mine else since)
            if left and (own in waiting if mine else waiting):
                gone = False
                continue
            for file in left:
                try:
                    file.unlink(missing_ok=True)
                except OSError:  # Windows: somebody has it open, often the antivirus
                    _log.warning("can't delete %s yet", file, exc_info=True)
                    gone = False
    except OSError:
        _log.warning("can't look through Magnitude's models", exc_info=True)
        return False
    return gone
