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
    too; Ollama then shares one set of files, and they keep changing.
  * **Never a file an installed model uses.** Models share files.

Only for an Ollama on this computer. Files that can't be deleted yet (Windows refuses while
one is open) stay written down and are tried again.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import pull_repair, storage

_log = logging.getLogger(__name__)

_NAMESPACE = "unfinished_downloads"
_DIGEST_RX = re.compile(r"^sha256[:-]([0-9a-f]{64})$")
# Ollama takes a moment to stop after its connection closes, and writes to the files until then.
SETTLE = 2.0
_MANIFEST_LIMIT = 4 * 1024 * 1024


def _blob_folders(client: Any) -> list[Path]:
    from .desktop import _is_local_host

    host = getattr(client, "host", None)
    if not host or not _is_local_host(str(host)):
        return []
    # Asked first: on Windows a folder chosen in Ollama's settings is in no variable we see.
    asked = client.models_folder() if hasattr(client, "models_folder") else None
    models = [*([asked] if asked else []), *pull_repair._model_dirs()]
    return list(dict.fromkeys(m / "blobs" for m in models if (m / "blobs").is_dir()))


class Unfinished:
    """What one download has put on this computer so far."""

    def __init__(self, client: Any, model: str) -> None:
        self.model = model
        self.seen: set[str] = set()
        self._client = client
        self._before: set[str] | None = None
        self.touched = False  # whether there was anything to delete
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
        self.folders = list(dict.fromkeys([*self.folders, *_blob_folders(self._client)]))
        names = [p.name for folder in self.folders if folder.is_dir() for p in folder.iterdir()]
        return {m[1] for n in names if (m := _DIGEST_RX.match(n))}

    def saw(self, digest: str) -> None:
        """Ollama is fetching *digest* for this download, or already had it."""
        match = _DIGEST_RX.match(digest)
        if not match or match[1] in self.seen:
            return
        self.seen.add(match[1])
        try:
            if self._before is None:
                self._before = self._look()
            if not self.folders or match[1] in self._before or match[1] in self.ours:
                return
            self.ours.add(match[1])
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

    def finished(self) -> None:
        """The model is installed: its files are its own now."""
        if self.ours:
            storage.delete(_NAMESPACE, self.model)

    def discard(self, in_use: Callable[[str], bool] = lambda digest: False) -> bool:
        """Delete what the download brought in; whether nothing of it is left.

        *in_use* says whether another running download needs a file.
        """
        from . import split_models

        self.touched = bool(self.ours) or self.model in split_models.unfinished()
        gone = split_models.discard(self.model)
        mine = {d for d in self.ours if not in_use(d)}
        if mine:
            earlier = {folder: _stamps(folder, mine) for folder in self.folders}
            time.sleep(SETTLE)
            for folder in self.folders:
                if not folder.is_dir():  # its drive may only be unplugged
                    gone = False
                    continue
                for digest in mine:
                    if not _delete(folder, digest, earlier[folder]):
                        gone = False
        if gone and self.ours:
            storage.delete(_NAMESPACE, self.model)
        return gone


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


def _delete(folder: Path, digest: str, earlier: dict[Path, int]) -> bool:
    now = _stamps(folder, {digest})
    if any(earlier.get(path) != stamp for path, stamp in now.items()):
        return False  # still being written
    whole = folder / f"sha256-{digest}"
    doomed = [p for p in _files_of(folder, digest) if p in now]
    if whole.exists() and not _is_used(folder, digest):
        doomed.append(whole)
    for path in doomed:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _log.warning("could not delete %s yet: %s", path, exc)
            return False
    if doomed:
        _log.info("deleted what a stopped download left of %s", digest[:12])
    return True


def _is_used(folder: Path, digest: str) -> bool:
    """Whether an installed model lists this file. When that can't be read: yes."""
    needle = digest.encode()
    try:
        for path in folder.parent.rglob("*"):
            if path.is_dir() or path.stat().st_size > _MANIFEST_LIMIT:
                continue
            data = path.read_bytes()
            if needle not in data:
                continue
            # Newer Ollamas keep manifests among the files too. A model's config also names
            # its files, but it can be there without the model being installed.
            if path.parent != folder or b'"layers"' in data and b'"rootfs"' not in data:
                return True
    except OSError:
        return True
    return False


def clear_interrupted(busy: Callable[[str], bool] = lambda model: False) -> int:
    """Clear downloads that ended without a chance to: the app quit, or the power went."""
    from . import split_models

    models = {
        str(r.get("model") or "") for r in storage.list_values(_NAMESPACE) if isinstance(r, dict)
    }
    cleared = 0
    for model in sorted((models | split_models.unfinished()) - {""}):
        if not busy(model) and Unfinished(None, model).discard():
            cleared += 1
    return cleared
