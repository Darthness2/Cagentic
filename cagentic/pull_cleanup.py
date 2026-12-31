"""Leave nothing behind when a model download is stopped.

Ollama keeps the pieces of a stopped download so that a later one can continue, and says
nothing about it: a cancelled 40 GB model went on taking up to 40 GB (Mete, Dec 2026:
"make sure … the half model doesnt stay on the pc"). So once a download is cancelled or has
failed for good, Cagentic deletes what that download brought in. The trade: downloading the
model again starts from the beginning. Retries inside a running download still continue.

Ollama has no call for this, so the files are deleted from its folder directly, carefully:

  * **Only files this download was seen fetching.** They are written down while it runs, so
    a download cut off by quitting or a power cut is cleared at the next start. Files that
    were complete before it began were someone else's and are never touched.
  * **Only while nobody is writing them.** The same model may be downloading from a terminal
    too; Ollama then shares one set of files, and they keep changing. (Another Cagentic's
    download may be waiting for the internet, so nothing moves. `pull_records` tells.)
  * **Never a file an installed model uses.** Models share files.

Only for an Ollama on this computer. Files that can't be deleted yet (Windows refuses while
one is open) stay written down and are tried again.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import pull_repair, storage

_log = logging.getLogger(__name__)

_NAMESPACE = "unfinished_downloads"
_DIGEST_RX = re.compile(r"^sha256[:-]([0-9a-f]{64})$")
# Seconds a half file must have stayed the same before it counts as given up. Ollama takes a
# moment to stop after its connection closes, and writes to the files until then.
SETTLE = 2.0
_LOOKS = 4  # in that time
_PATIENCE = 5  # times that long, for files that keep changing
_MANIFEST_LIMIT = 4 * 1024 * 1024


def _is_here(client: Any) -> bool:
    from .desktop import _is_local_host

    host = getattr(client, "host", None)
    return bool(host) and _is_local_host(str(host))


def _blob_folders(client: Any) -> tuple[Path | None, list[Path]]:
    """The folder Ollama says it keeps its files in, and those that may be deleted from.

    What it says counts alone. The usual folder is another Ollama's then: the one from before the
    models were moved, or this account's while a container, WSL or a service answers. A file of
    that one passed for a file of the download, and "Nothing was kept" was said about it.
    """
    if not _is_here(client):
        return None, []
    # On Windows a folder chosen in Ollama's own settings is in no variable we see.
    asked = client.models_folder() if hasattr(client, "models_folder") else None
    if asked:
        home = asked / "blobs"
        if not os.path.isdir(home):  # `Path.is_dir` raises for one in another account's home
            return None, []
        return home, [home] if os.access(home, os.W_OK) else []
    usual = dict.fromkeys(m / "blobs" for m in pull_repair._model_dirs())
    return None, [folder for folder in usual if os.path.isdir(folder)]


class Unfinished:
    """What one download has put on this computer so far."""

    def __init__(self, client: Any, model: str) -> None:
        self.model = model
        self.seen: set[str] = set()
        self._client = client
        self._before: set[str] | None = None
        self.home: Path | None = None  # where Ollama itself says the files go
        self.touched = False  # whether there was anything to look for
        self.removed = False  # and whether some of it was there
        self.out_of_reach = False  # its files are where nothing can be deleted from here
        self._quiet: dict[Path, int] = {}
        record = storage.get(_NAMESPACE, model)
        record = record if isinstance(record, dict) else {}
        # An earlier try of the same model that isn't cleared yet is this one's to clear.
        self.ours: set[str] = {
            m[1] for d in record.get("files") or [] if (m := _DIGEST_RX.match(str(d)))
        }
        self.folders = [Path(str(f)) for f in record.get("folders") or []]

    def _look(self) -> set[str]:
        """Find Ollama's folders and what is complete in them, as the first file starts.

        Not sooner: Ollama may have had to be started for this download.
        """
        self.home, folders = _blob_folders(self._client)
        self.folders = list(dict.fromkeys([*self.folders, *folders]))
        self.out_of_reach = not self.folders and _is_here(self._client)
        names = [p.name for folder in self.folders if folder.is_dir() for p in folder.iterdir()]
        return {m[1] for n in names if (m := _DIGEST_RX.match(n))}

    def saw(self, *digests: str) -> None:
        """These files belong to this download; Ollama fetches them, or already had them.

        Best told all at once, before the first arrives (`pull_repair.plan`): Ollama itself
        mentions a file only once it comes to it, and a small one often not at all.
        """
        new = {m[1] for d in digests if (m := _DIGEST_RX.match(d))} - self.seen
        if not new:
            return
        self.seen |= new
        try:
            if self._before is None:
                self._before = self._look()
            new -= self._before | self.ours
            if not self.folders or not new:
                return
            self.ours |= new
            storage.put(
                _NAMESPACE,
                self.model,
                {
                    "model": self.model,
                    "files": sorted(f"sha256-{d}" for d in self.ours),
                    "folders": [str(f) for f in self.folders],
                },
            )
        except Exception:  # bookkeeping must never stop a download
            _log.warning("could not note a file of %s", self.model, exc_info=True)

    def room(self, files: dict[str, int]) -> tuple[int, int, Path] | None:
        """(bytes *files* still need, bytes free on their drive, their folder), if known."""
        if self.home is None:
            return None
        needed = 0
        for digest, size in files.items():
            whole = self.home / digest.replace(":", "-")
            if not whole.exists():
                needed += max(0, size - _on_disk(whole.with_name(f"{whole.name}-partial")))
        return needed, shutil.disk_usage(self.home).free, self.home

    def finished(self) -> None:
        """The model is installed: its files are its own now."""
        if self.ours:
            storage.delete(_NAMESPACE, self.model)

    def whole(self) -> bool:
        """Whether every file of it has arrived. Then only Ollama's own check of them was left."""
        return bool(self.ours) and all(
            any((folder / f"sha256-{digest}").exists() for folder in self.folders)
            for digest in self.ours
        )

    def settle(self) -> None:
        """Wait until nobody writes to the half files any more, or for ten seconds."""
        stamps: dict[Path, int] = {}
        calm: dict[Path, int] = {}  # looks a file has stayed the same for
        for look in range(_LOOKS * _PATIENCE + 1):
            if look:
                time.sleep(SETTLE / _LOOKS)
            now = {p: t for folder in self.folders for p, t in _stamps(folder, self.ours).items()}
            calm = {p: calm.get(p, 0) + 1 if stamps.get(p) == t else 0 for p, t in now.items()}
            stamps = now
            if look >= _LOOKS and all(looks >= _LOOKS for looks in calm.values()):
                break
        self._quiet = {p: t for p, t in stamps.items() if calm[p] >= _LOOKS}

    def remove(self, in_use: Callable[[str], bool] = lambda digest: False) -> bool:
        """Delete what the download brought in; whether nothing of it is left.

        If a file has changed since `settle`, somebody goes on with it, such as `ollama pull` in a
        terminal, and the finished ones are left as well: they aren't fetched again. *in_use* says
        whether another running download needs a file.
        """
        from . import split_models

        self.touched = bool(self.ours) or self.model in split_models.unfinished()
        parts = split_models.discard(self.model)
        gone, self.removed = parts is not None, self.removed or bool(parts)
        mine = {d for d in self.ours if not in_use(d)}
        for folder in self.folders if mine else ():
            if not folder.is_dir():  # its drive may only be unplugged
                gone = False
                continue
            if any(self._quiet.get(path) != t for path, t in _stamps(folder, mine).items()):
                gone = False
                continue
            for digest in mine:
                deleted = _delete(folder, digest, self._quiet)
                gone = gone and deleted is not None
                self.removed = self.removed or bool(deleted)
        if gone and self.ours:
            storage.delete(_NAMESPACE, self.model)
        return gone

    def discard(self) -> bool:
        self.settle()
        return self.remove()


def _on_disk(path: Path) -> int:
    """Bytes a file really takes. Ollama gives a half file its final size at once, unfilled."""
    try:
        stat = path.stat()
    except OSError:
        return 0
    if sys.platform != "win32":
        return stat.st_blocks * 512
    high = ctypes.c_ulong(0)
    size = ctypes.windll.kernel32.GetCompressedFileSizeW
    size.restype, size.argtypes = ctypes.c_ulong, [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    low = size(str(path), ctypes.byref(high))
    # 0xFFFFFFFF is its error. Then count the file as whole: a download refused for a wrong
    # reason is worse than one that finds the disk full.
    return stat.st_size if low == 0xFFFFFFFF else (high.value << 32) + low


def _files_of(folder: Path, digest: str) -> list[Path]:
    """The data first: without its notes a half file could never be continued or cleared."""
    stem = f"sha256-{digest}-partial"
    return [folder / stem, *folder.glob(f"{stem}-*")]


def _stamps(folder: Path, digests: set[str]) -> dict[Path, int]:
    stamps = {}
    for digest in digests:
        for path in _files_of(folder, digest):
            try:
                stamps[path] = path.stat().st_mtime_ns
            except OSError:
                pass
    return stamps


def _delete(folder: Path, digest: str, earlier: dict[Path, int]) -> bool | None:
    """Whether there was something to delete; None if it can't be deleted yet."""
    now = _stamps(folder, {digest})
    if any(earlier.get(path) != stamp for path, stamp in now.items()):
        return None  # still being written
    whole = folder / f"sha256-{digest}"
    doomed = [p for p in _files_of(folder, digest) if p in now]
    try:
        if whole.exists() and not _is_used(folder, digest):
            doomed.append(whole)
        for path in doomed:
            path.unlink(missing_ok=True)
    except OSError as exc:
        _log.warning("could not delete %s yet: %s", digest[:12], exc)
        return None
    if doomed:
        _log.info("deleted what a stopped download left of %s", digest[:12])
    return bool(doomed)


def drop(folder: Path, digest: str) -> None:
    """Delete a finished file that Ollama has just written, unless an installed model uses it."""
    _delete(folder, digest, {})


def _files_below(top: Path) -> Iterator[Path]:
    """Every file under *top*, through links too, which `rglob` doesn't follow: with half of the
    store on another drive, an installed model would look like none. Each folder once."""
    seen = set()
    for folder, below, names in os.walk(top, followlinks=True):
        real = os.path.realpath(folder)
        if real in seen:
            below.clear()  # a link to a folder above it
            continue
        seen.add(real)
        yield from (Path(folder, name) for name in names)


def _is_used(folder: Path, digest: str) -> bool:
    """Whether an installed model lists this file. Raises OSError when that can't be read."""
    needle = digest.encode()
    for path in _files_below(folder.parent):
        try:
            if path.stat().st_size > _MANIFEST_LIMIT:
                continue
            data = path.read_bytes()
        except FileNotFoundError:
            continue  # another download has just finished with it
        # Newer Ollamas keep manifests among the files too. A model's config also names
        # its files, but it can be there without the model being installed.
        if needle in data and (
            path.parent != folder or b'"layers"' in data and b'"rootfs"' not in data
        ):
            return True
    return False


def noted() -> list[str]:
    """The models that have something on the disk, or may have, from a download not seen through."""
    from . import split_models

    models = {
        str(r.get("model") or "") for r in storage.list_values(_NAMESPACE) if isinstance(r, dict)
    }
    return sorted((models | split_models.unfinished()) - {""})


def is_noted(model: str) -> bool:
    return model in noted()


def clear_interrupted(busy: Callable[[str], bool] = lambda model: False) -> int:
    """Clear downloads that ended without a chance to: the app quit, or the power went."""
    return sum(Unfinished(None, model).discard() for model in noted() if not busy(model))
