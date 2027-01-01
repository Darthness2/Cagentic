"""Voice chat: what the page says into this computer's ears, and what comes out of its mouth.

The page has the microphone and the loudspeaker and sends the sound here in pieces of a tenth of a
second. `Listener` makes turns of it: it decides when somebody has finished, which is the
difference between a conversation and a walkie-talkie. What was said goes back to the page, which
sends it like a typed message. So a spoken chat is an ordinary one, with the same model, tools and
questions before anything is changed.

The recognising and speaking is done by `voice_worker`, in two processes that exist only while
somebody uses them. Nothing that is said leaves the computer, and no sound is ever stored.
"""

from __future__ import annotations

import contextlib
import logging
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import processes, voice_files, voice_worker
from .fmt import fmt_bytes

_log = logging.getLogger(__name__)

# The names are ours; the order is that of the file with the voices.
VOICES = ("Ada", "Clara", "Iris", "June", "Nora", "Felix", "Hugo", "Leo", "Max", "Oscar")
LANGUAGES = frozenset(
    "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk "
    "vi".split()
)
# Seconds without a sound from the page until nobody is there any more. A page that was closed or
# a computer that slept can't say goodbye.
ABANDONED = 45.0
_START = 90.0  # the longest the models may take to load, from a slow disk
_MOST_SOUND = 4 * 60 * voice_worker.RATE  # four bytes each: a minute, sent late after a hiccup
_MOST_TEXT = 1000

# What the model is told with a spoken message, after the words themselves.
SPOKEN = (
    "[Said aloud, in a voice chat. Your reply will be read out, so answer the way people talk: "
    "short, usually one to three sentences, more only when asked for it. No lists, headings, "
    "tables, charts, code or links, unless the user asks to see something on the screen. The words "
    "were recognised from sound, so one of them can be wrong.]"
)


class VoiceError(Exception):
    """Why it doesn't work, for the person."""


def _command(job: str) -> list[str]:
    """How to start `voice_worker`, from source and from the installed app."""
    words = [job, str(voice_files.folder()), *voice_files.library_names()]
    if not getattr(sys, "frozen", False):
        return [sys.executable, "-m", "cagentic.voice_worker", *words]
    # The terminal program beside the app: the app's own has no standard output on Windows, and
    # would be a second icon in the Dock on a Mac.
    here = Path(sys.executable)
    beside = [here.with_name(name) for name in ("cagentic.com", "cagentic-cli")]
    program = next((p for p in beside if p.is_file()), here)
    return [str(program), voice_worker.FLAG, *words]


class Worker:
    """One `voice_worker`: a question, its answer, then the next one."""

    def __init__(self, job: str) -> None:
        self.job = job
        self._lock = threading.Lock()
        env = processes.child_environment()
        if not getattr(sys, "frozen", False):
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        self._process = subprocess.Popen(
            _command(job),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            **processes.own_group(),
        )
        # Nothing else ends the wait for an answer that never comes.
        late = threading.Timer(_START, self.close)
        late.daemon = True
        late.start()
        try:
            self._hear_back()
        except VoiceError:
            self.close()
            raise
        finally:
            late.cancel()

    def ask(self, about: dict, samples: bytes = b"") -> tuple[dict, bytes]:
        with self._lock:
            try:
                assert self._process.stdin is not None
                voice_worker.send(self._process.stdin, about, samples)
            except (OSError, ValueError) as exc:
                raise VoiceError(_ENDED) from exc
            return self._hear_back()

    def _hear_back(self) -> tuple[dict, bytes]:
        try:
            assert self._process.stdout is not None
            said, samples = voice_worker.receive(self._process.stdout)
        except (EOFError, OSError, ValueError) as exc:
            raise VoiceError(_ENDED) from exc
        if error := said.get("error"):
            _log.warning("the %s said: %s", self.job, error)
            raise VoiceError(_ENDED)
        return said, samples

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._process.wait(5)
        for pipe in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                if pipe is not None:
                    pipe.close()


_ENDED = "The part of Cagentic that listens and speaks has stopped. Start voice chat again."

# A sentence that ends like this isn't over: people stop here to think.
_GOES_ON = re.compile(
    r"(?:,|\b(?:and|or|but|because|the|a|an|um+|uh+|er+|hm+|und|oder|aber|weil|et|mais|pero))\W*$",
    re.IGNORECASE,
)
# Sounds, not words. They say "I'm listening", and were answered like a question.
_ONLY_SOUNDS = re.compile(
    r"(?:\W*\b(?:m+|h+m+|mm+-?hm+|u+h+-?hu+h+|a+h+|o+h+|u+h+|u+m+|e+r+)\b)*\W*",
    re.IGNORECASE,
)


class Listener:
    """Makes turns of a stream of sound. Time is counted in samples, never by the clock: the
    pieces can come late and several at once."""

    def __init__(self, ears: Any) -> None:
        self._ears = ears
        self._words: list[str] = []
        self._quiet = 0.0
        self._fresh = True

    def forget(self) -> None:
        self._words, self._quiet, self._fresh = [], 0.0, True

    def hear(self, samples: bytes) -> dict:
        """`talking`: somebody is. `said`: a whole turn, once it is over. `sounds`: what was heard
        turned out to be nothing (a cough, "mhm"), so whoever was interrupted can go on."""
        answer, _ = self._ears.ask({"afresh": self._fresh}, samples)
        self._fresh = False
        sounds = False
        for words in answer["said"]:
            if _ONLY_SOUNDS.fullmatch(words):
                sounds = True
            else:
                self._words.append(words)
                self._quiet = 0.0
        out: dict[str, Any] = {"talking": bool(answer["talking"])}
        if out["talking"]:
            self._quiet = 0.0
            return out
        self._quiet += len(samples) / 4 / voice_worker.RATE
        text = " ".join(self._words)
        if text and self._quiet >= self._patience(text):
            self._words = []
            out["said"] = text
        elif text:
            out["so_far"] = text
        elif sounds:
            out["sounds"] = True
        return out

    @staticmethod
    def _patience(text: str) -> float:
        """Seconds of silence that end a turn, on top of the 0.4 that end a part of it."""
        if _GOES_ON.search(text):
            return 1.6
        return 0.2 if re.search(r"[.!?…]\W*$", text) else 0.9


class Voice:
    """The one conversation this computer has, whichever page it is with."""

    def __init__(self) -> None:
        self.files = voice_files.Installer()
        self._lock = threading.Lock()  # starting and ending
        self._hearing = threading.Lock()  # one piece of sound after the other
        self._with = ""  # the page that has the floor
        self._listener: Listener | None = None
        self._workers: dict[str, Worker] = {}
        self._heard = 0.0
        self._closed = False

    def status(self) -> dict:
        about = self.files.status()
        about["size"] = fmt_bytes(about["total"])
        about["voices"] = list(VOICES)
        about["languages"] = sorted(LANGUAGES)
        about["on"] = bool(self._with)
        return about

    def start(self, page: str, speaks: bool = True) -> None:
        """Load what is needed, which takes a few seconds. *speaks* is off for dictation."""
        if not page:
            raise VoiceError("Reload the page and try again.")
        if not voice_files.installed():
            raise VoiceError("Voice chat has to be downloaded first.")
        with self._lock:
            if self._closed:
                raise VoiceError("Cagentic is closing.")
            self._with, self._heard = page, time.monotonic()
            jobs = ["ears", "mouth"] if speaks else ["ears"]
            missing = [job for job in jobs if job not in self._workers]
            failed: list[Exception] = []

            def load(job: str) -> None:
                try:
                    self._workers[job] = Worker(job)
                except (VoiceError, OSError) as exc:
                    _log.warning("the %s didn't start", job, exc_info=True)
                    failed.append(exc)

            # Side by side. One after the other took twice as long.
            threads = [threading.Thread(target=load, args=(job,), daemon=True) for job in missing]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if failed:
                self._end()
                raise VoiceError(
                    "Voice chat couldn’t start. Remove it in Settings > Voice and download it again."
                )
            self._listener = Listener(self._workers["ears"])
            self._heard = time.monotonic()
        threading.Thread(
            target=self._watch, args=(page,), name="cagentic-voice", daemon=True
        ).start()

    def hear(self, page: str, samples: bytes, afresh: bool = False) -> dict:
        listener = self._listener
        if page != self._with or listener is None:
            return {"over": True}  # another window has begun one, or the app ended it
        if len(samples) % 4 or len(samples) > _MOST_SOUND:
            raise VoiceError("That isn’t a piece of sound.")
        self._heard = time.monotonic()
        with self._hearing:
            if afresh:
                listener.forget()
            try:
                return listener.hear(samples)
            except VoiceError:
                self.stop(page)
                raise

    def say(self, text: str, voice: str = "", speed: float = 1.0, lang: str = "") -> tuple:
        """(samples per second, 32-bit samples) of *text*, read out."""
        mouth = self._workers.get("mouth")
        if mouth is None:
            raise VoiceError(_ENDED)
        self._heard = time.monotonic()
        about, samples = mouth.ask(
            {
                "text": text[:_MOST_TEXT],
                "voice": VOICES.index(voice) if voice in VOICES else 0,
                "speed": min(2.0, max(0.5, speed)),
                "lang": lang if lang in LANGUAGES else "en",
            }
        )
        return int(about.get("rate") or 0), samples

    def stop(self, page: str = "") -> None:
        """End the conversation of *page*, or whichever there is."""
        with self._lock:
            if page in ("", self._with):
                self._end()

    def remove(self) -> None:
        self.stop()
        try:
            self.files.remove()
        except OSError as exc:
            _log.warning("could not delete the voice files", exc_info=True)
            raise VoiceError("Some of it is still in use. Try again in a moment.") from exc

    def close(self) -> None:
        """The app ends."""
        self._closed = True
        self.files.cancel()
        self.stop()

    def _end(self) -> None:
        self._with, self._listener = "", None
        workers, self._workers = self._workers, {}
        for worker in workers.values():
            worker.close()

    def _watch(self, page: str) -> None:
        while self._with == page:
            if time.monotonic() - self._heard > ABANDONED:
                _log.info("nobody is at the other end of the voice chat any more")
                self.stop(page)
                return
            time.sleep(2.0)
