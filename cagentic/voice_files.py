"""What voice chat needs on the disk, and how it gets there.

Recognising speech and speaking are two models and a library that runs them, 820 MB together. None
of it is part of the app: most people never talk to it, and the download would be five times as large.
So it comes with a click, from where its makers put it:

- sherpa-onnx, the library, as the wheel its makers publish on PyPI. It isn't installed, only
  unpacked: two libraries with a C interface, which `voice_worker` uses. No package of ours needs it;
- Silero VAD (MIT), which hears that somebody is speaking;
- Parakeet Ultra (CC BY 4.0), which understands 25 European languages. On a processor it writes a
  sentence down in a fraction of a second;
- Supertonic 3 (OpenRAIL-M), which speaks 31.

Every file is fixed by its checksum, and the models by the revision as well. What arrives waits in a
folder beside the real one and is moved there when all of it is right, so there is never half of it.
A download that is stopped leaves nothing behind.
"""

from __future__ import annotations

import hashlib
import logging
import platform
import shutil
import sys
import threading
import zipfile
from pathlib import Path
from typing import NamedTuple

import requests

from . import hang_up
from .config import config_dir
from .fmt import fmt_bytes

_log = logging.getLogger(__name__)

_HF = "https://huggingface.co"
_PYPI = "https://files.pythonhosted.org/packages"
_TIMEOUT = (15.0, 60.0)
_CHUNK = 256 * 1024
# Seconds between two tries while the internet is away. The last one goes on for as long as it takes.
_PAUSES = (1, 2, 5, 10, 20, 30)


class Piece(NamedTuple):
    name: str
    size: int
    sha256: str
    url: str


def _model(repo: str, *files: tuple[str, int, str]) -> list[Piece]:
    name, revision = repo.split("@")
    return [Piece(f, size, sha, f"{_HF}/{name}/resolve/{revision}/{f}") for f, size, sha in files]


_MODELS = [
    *_model(
        "csukuangfj/vad@fba88cd2e921609e7675c3aaf51e0b9b295da4bc",
        (
            "silero_vad_v5.onnx",
            2313101,
            "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        ),
    ),
    *_model(
        "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"
        "@4b0343cafa24552cee726dedd0c36d7aaf97d87d",
        (
            "encoder.int8.onnx",
            653312951,
            "11c856ea0e80397aeff33bdb14ff80e7adf67d331da1797626a9c57b16aa1250",
        ),
        (
            "decoder.int8.onnx",
            11845274,
            "1fab98fe6c12aded87d2da66272cc9e148d0a0044ce3850a12fe56302ec4a922",
        ),
        (
            "joiner.int8.onnx",
            6355277,
            "8a71aaccfdba3d451775507a889afd2257d2e754463fd81095a8c8f290f924c2",
        ),
        ("tokens.txt", 93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    ),
    *_model(
        "csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
        "@cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4",
        (
            "duration_predictor.int8.onnx",
            3700147,
            "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
        ),
        (
            "text_encoder.int8.onnx",
            36416150,
            "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
        ),
        (
            "vector_estimator.int8.onnx",
            78400833,
            "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd",
        ),
        (
            "vocoder.int8.onnx",
            25991073,
            "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152",
        ),
        ("tts.json", 8253, "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09"),
        (
            "unicode_indexer.bin",
            262144,
            "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30",
        ),
        ("voice.bin", 517168, "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8"),
    ),
]

_WHEEL = "sherpa_onnx_core-2.0.4-py3-none-"
# By system and processor: the wheel's path, its size and checksum.
_LIBRARIES = {
    ("win32", "x86_64"): (
        f"17/1c/c257f40d17c228c627961f7d65fbb2aa4397c7393cb6779b99eeb32f9947/{_WHEEL}win_amd64.whl",
        18346926,
        "c4ae7a06bedc35b52f1278c2dbddd5d33758ae0573a11357bcf87577c8502574",
    ),
    ("win32", "arm64"): (
        f"3c/de/545af9003993f8e0ba6b282c35dfe3c239e9527a8641ee48c0a28ac8da17/{_WHEEL}win_arm64.whl",
        17480540,
        "426811f4dccde002b962a422e4baa77e17f4089f3eac018621fc0d8701244d43",
    ),
    ("darwin", "arm64"): (
        "23/9b/28d6b76762ced68a3f90328b14117edece2e833f276526b4ef24a1d1197e/"
        f"{_WHEEL}macosx_11_0_arm64.whl",
        10553817,
        "e5ee190b0ec1ffb00b8bacb1b4b3aed1ad6ae4d4d16b9a4f245244cfe9c18e4a",
    ),
    ("darwin", "x86_64"): (
        "45/a3/2f56430a1ee89285ff7777d340a1ea243cec3344e72d2c57b8987477fdb2/"
        f"{_WHEEL}macosx_10_15_x86_64.whl",
        11987278,
        "aa987e6d3bc75b09608cb15b77d6310f5ca68e20c0ed0fd47cf973b1b3f852ca",
    ),
    ("linux", "x86_64"): (
        "eb/49/72fc824414b42d3f0729f9b6ed7f43c1c506b085b0f927f6217ebcbe6c02/"
        f"{_WHEEL}manylinux2014_x86_64.whl",
        11797675,
        "085a997fd0d12f1b0dcc98c72dfeed8127be31d88399fb28122c524cb4585698",
    ),
    ("linux", "arm64"): (
        "5a/70/2f2e7e829a55e445dd63ab1833e4fdb7853f22eb35d165dff7175356ffec/"
        f"{_WHEEL}manylinux2014_aarch64.whl",
        14456127,
        "a3660eb06de68740740877fc9362ef871f2ea37f9bc4b9daf1b6309f5ede54a0",
    ),
}


def library_names() -> list[str]:
    """The two libraries, in the order in which they are loaded."""
    if sys.platform == "win32":
        return ["onnxruntime.dll", "sherpa-onnx-c-api.dll"]
    end = "dylib" if sys.platform == "darwin" else "so"
    return [f"libonnxruntime.{end}", f"libsherpa-onnx-c-api.{end}"]


def _library() -> Piece | None:
    """For the processor that this Python was made for, which on an ARM computer can be another one
    than the computer's own."""
    chip = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(
        platform.machine().lower(), ""
    )
    if sys.platform == "win32" and "arm64" not in sys.version.lower():
        chip = "x86_64" if sys.maxsize > 2**32 else ""
    found = _LIBRARIES.get((sys.platform, chip))
    if found is None:
        return None
    path, size, sha = found
    return Piece("library.whl", size, sha, f"{_PYPI}/{path}")


def pieces() -> list[Piece]:
    """Everything to download, or nothing where it can't run."""
    library = _library()
    return [library, *_MODELS] if library else []


def folder() -> Path:
    return config_dir() / "voice"


def _mark() -> str:
    """What the folder holds, in a word. Another one after an update means: fetch it again."""
    return hashlib.sha256("".join(p.sha256 for p in pieces()).encode()).hexdigest()[:16]


def installed() -> bool:
    try:
        said = (folder() / "complete").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return False
    return said == _mark() and all((folder() / name).is_file() for name in library_names())


class VoiceFilesError(Exception):
    """Why it can't be had, for the person."""


class _Stopped(Exception):
    pass


class Installer:
    """One download at a time, on a thread of its own, so that it goes on when the page is closed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call: hang_up.Call | None = None  # the download that is running
        self._done = 0
        self._waiting = False
        self.error = ""

    def status(self) -> dict:
        total = sum(p.size for p in pieces())
        with self._lock:
            running = self._call is not None
            return {
                "supported": bool(total),
                "installed": not running and installed(),
                "total": total,
                "downloading": running,
                "completed": self._done if running else 0,
                "waiting": running and self._waiting,
                "problem": self.error,  # not "error", which means that the question failed
            }

    def running(self) -> bool:
        return self._call is not None

    def start(self) -> None:
        with self._lock:
            if self._call is not None or installed():
                return
            self._call, self._done, self._waiting, self.error = hang_up.Call(), 0, False, ""
            call = self._call
        threading.Thread(
            target=self._run, args=(call,), name="cagentic-voice-files", daemon=True
        ).start()

    def cancel(self) -> None:
        with self._lock:
            call = self._call
        if call is not None:
            call.hang_up()

    def remove(self) -> None:
        """Delete it all. OSError when something of it is still in use."""
        target = folder()
        (target / "complete").unlink(missing_ok=True)  # first: what is left is not to be used
        if target.exists():
            shutil.rmtree(target)

    def clean_up(self) -> None:
        """What a download left that the end of the app or of the computer cut off."""
        if self._call is None:
            shutil.rmtree(_waiting_room(), ignore_errors=True)

    def _run(self, call: hang_up.Call) -> None:
        room, error = _waiting_room(), ""
        try:
            shutil.rmtree(room, ignore_errors=True)
            self._fetch_all(room, call)
        except _Stopped:
            pass
        except VoiceFilesError as exc:
            error = str(exc)
        except OSError as exc:
            _log.warning("could not store the voice files", exc_info=True)
            error = f"The files couldn’t be saved: {exc.strerror or exc}."
        except Exception:
            _log.exception("the voice download failed")
            error = "The download didn’t work. Try again."
        finally:
            shutil.rmtree(room, ignore_errors=True)
            with self._lock:
                self._call, self.error = None, error

    def _fetch_all(self, room: Path, call: hang_up.Call) -> None:
        todo = pieces()
        if not todo:
            raise VoiceFilesError("Voice chat doesn’t work on this kind of computer yet.")
        room.mkdir(parents=True, exist_ok=True)
        need = sum(p.size for p in todo) + 200_000_000
        free = shutil.disk_usage(room).free
        if free < need:
            raise VoiceFilesError(
                f"There isn’t enough space on the disk: it needs {fmt_bytes(need)}, "
                f"and {fmt_bytes(free)} are free."
            )
        for piece in todo:
            self._fetch(piece, room / piece.name, call)
        wheel = room / todo[0].name
        with zipfile.ZipFile(wheel) as packed:
            for name in library_names():
                with packed.open(f"sherpa_onnx/lib/{name}") as source:
                    with open(room / name, "wb") as target:
                        shutil.copyfileobj(source, target)
        wheel.unlink()
        (room / "complete").write_text(_mark(), encoding="utf-8")
        if call.ended:
            raise _Stopped
        shutil.rmtree(folder(), ignore_errors=True)
        room.replace(folder())

    def _fetch(self, piece: Piece, target: Path, call: hang_up.Call) -> None:
        """One file, for as long as it takes. What has arrived is kept between two tries."""
        digest, have, tries = hashlib.sha256(), 0, 0
        with open(target, "wb") as out:
            while have < piece.size:
                before = have
                try:
                    headers = {"Accept-Encoding": "identity", "User-Agent": "cagentic"}
                    if have:
                        headers["Range"] = f"bytes={have}-"
                    with requests.Session() as session, hang_up.on(call):
                        hang_up.listen(session)
                        with session.get(
                            piece.url, headers=headers, stream=True, timeout=_TIMEOUT
                        ) as r:
                            _check(r, have)
                            for block in r.iter_content(_CHUNK):
                                if call.ended:
                                    raise _Stopped
                                have += len(block)
                                if have > piece.size:
                                    raise VoiceFilesError(_CHANGED)
                                digest.update(block)
                                out.write(block)
                                self._done += len(block)
                                self._waiting = False
                except (requests.RequestException, _Busy) as exc:
                    if call.ended:
                        raise _Stopped from exc
                    _log.info("the voice download waits: %s", exc)
                if call.ended:
                    raise _Stopped
                if have < piece.size:
                    tries = 0 if have > before else tries + 1
                    self._waiting = True
                    if call.wait(_PAUSES[min(tries, len(_PAUSES) - 1)]):
                        raise _Stopped
        if digest.hexdigest() != piece.sha256:
            raise VoiceFilesError(_CHANGED)


_CHANGED = (
    "What arrived isn’t the file it should be, so it was deleted. Something in your network may "
    "have changed it. Try again, or from another network."
)


class _Busy(Exception):
    """The server can't answer now."""


def _check(r: requests.Response, have: int) -> None:
    if r.status_code in (408, 425, 429) or r.status_code >= 500:
        raise _Busy(f"HTTP {r.status_code}")
    if r.status_code == (206 if have else 200):
        return
    if have and r.status_code == 200:
        # It begins at the start again. Skip what is here already.
        left = have
        while left and (block := r.raw.read(min(left, _CHUNK))):
            left -= len(block)
        if not left:
            return
        raise _Busy("cut off")
    raise VoiceFilesError(f"The download was refused (HTTP {r.status_code}). Try again later.")


def _waiting_room() -> Path:
    return folder().with_name("voice.part")
