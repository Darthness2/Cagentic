"""What Magnitude itself says of a model that isn't downloaded yet, kept for the lists.

Whether a file fits was our own estimate (`hardware.verdict`, `local_models.with_magnitude`), and
Magnitude only said so once somebody pressed Download. It can be asked before: `models show` reads
the first bytes of a repository's files on Hugging Face and answers for each, in a second or three.

The trades made here:

  * **Only for the one repository somebody opened**, never for a list of search results. Hugging
    Face answers 429 after a few dozen, and then refuses the downloads too.
  * **Nobody waits for it.** The estimate stands until the answer is there. The page asks again.
  * **Kept for a week, and for this computer as it is.** More memory or another graphics card, and
    it is asked again. So is a Magnitude that was updated (`forget`), which may run more.
  * **Started for it only when nothing else is in memory**, since a start measures the graphics
    card. It ends by itself after some minutes (`magnitude.Engine._rest`).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from . import hardware, magnitude, storage

_log = logging.getLogger(__name__)

_NAMESPACE = "magnitude_verdicts"
KEEP = 7 * 86400.0  # seconds
# After an answer that didn't come: Hugging Face's limit counts per five minutes.
PAUSE = 300.0
_DECIDED = ("yes", "no", "unsupported")


def _machine(hw: hardware.Hardware) -> list[int]:
    return [hw.ram, hw.vram, hw.cards]


def known(repo: str, hw: hardware.Hardware) -> dict[str, dict]:
    """What it said of the files of *repo*, by Magnitude's id for each; {} when it hasn't."""
    if hw.elsewhere or magnitude.executable() is None:
        return {}
    kept = storage.get(_NAMESPACE, repo.lower())
    if not isinstance(kept, dict) or kept.get("for") != _machine(hw):
        return {}
    files = kept.get("files")
    fresh = 0 <= time.time() - float(kept.get("at") or 0) < KEEP
    return files if fresh and isinstance(files, dict) else {}


def forget() -> None:
    """Another Magnitude than the one that said so is here now."""
    storage.edit_all(_NAMESPACE, lambda rows: ((), tuple(rows)))


class Asking:
    """The questions that are on their way, one after the other."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._turn = threading.Lock()
        self._coming: set[str] = set()
        self._not_before: dict[str, float] = {}

    def about(
        self, repo: str, hw: hardware.Hardware, may_start: Callable[[], bool] = lambda: False
    ) -> bool:
        """Ask Magnitude about *repo* if it hasn't said; whether an answer is on its way.

        *may_start* says whether Magnitude may be started for that.
        """
        if hw.elsewhere or magnitude.executable() is None or known(repo, hw):
            return False
        with self._lock:
            if repo in self._coming:
                return True
            if time.monotonic() < self._not_before.get(repo, 0.0):
                return False
            self._coming.add(repo)
        name = "cagentic-magnitude-verdict"
        threading.Thread(
            target=self._ask, args=(repo, hw, may_start), name=name, daemon=True
        ).start()
        return True

    def now(self, repo: str, hw: hardware.Hardware, patience: float) -> dict[str, dict]:
        """The same for who can wait *patience* seconds, as in a terminal. Never starts it."""
        end = time.monotonic() + patience
        while self.about(repo, hw) and time.monotonic() < end:
            time.sleep(0.1)
        return known(repo, hw)

    def _ask(self, repo: str, hw: hardware.Hardware, may_start: Callable[[], bool]) -> None:
        done = False
        try:
            with self._turn:
                running = magnitude.alive(magnitude.base_url())
                if running or may_start() and magnitude.engine.ensure():
                    said = magnitude.engine.inspect(repo)
                    files = {id_: v for id_, v in said.items() if v["fit"] in _DECIDED}
                    if files:
                        kept = {"for": _machine(hw), "at": time.time(), "files": files}
                        storage.put(_NAMESPACE, repo.lower(), kept)
                        done = True
                elif not running:
                    done = True  # nothing was asked, so the next look may
        except magnitude.MagnitudeError as exc:
            _log.info("Magnitude didn't say whether %s fits: %s", repo, exc)
        except Exception:
            _log.exception("asking Magnitude about %s failed", repo)
        finally:
            with self._lock:
                if not done:
                    self._not_before[repo] = time.monotonic() + PAUSE
                self._coming.discard(repo)


# One for the process: the page and the terminal's download ask about the same models.
asking = Asking()
