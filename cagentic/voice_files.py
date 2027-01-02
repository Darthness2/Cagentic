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

Every file is fixed by its checksum, and the models by the revision as well. It is moved to its place
when all of it is right, so there is never half of it, and a download that is stopped leaves nothing
behind (`fetch`).
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import sys
import zipfile
from pathlib import Path

from .config import config_dir
from .fetch import Download, FetchError, Piece

_HF = "https://huggingface.co"
_PYPI = "https://files.pythonhosted.org/packages"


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


class Installer:
    """The download, for `voice.Voice`."""

    def __init__(self) -> None:
        self._download = Download(_waiting_room)

    def status(self) -> dict:
        total, going = sum(p.size for p in pieces()), self._download
        running = going.running()
        return {
            "supported": bool(total),
            "installed": not running and installed(),
            "total": total,
            "downloading": running,
            "completed": going.done if running else 0,
            "waiting": running and going.waiting,
            "problem": going.error,  # not "error", which means that the question failed
        }

    def running(self) -> bool:
        return self._download.running()

    def start(self) -> None:
        if not installed():
            self._download.start("voice", sum(p.size for p in pieces()), self._fetch_all)

    def cancel(self) -> None:
        self._download.cancel()

    def remove(self) -> None:
        """Delete it all. OSError when something of it is still in use."""
        target = folder()
        (target / "complete").unlink(missing_ok=True)  # first: what is left is not to be used
        if target.exists():
            shutil.rmtree(target)

    def clean_up(self) -> None:
        self._download.clean_up()

    def _fetch_all(self, room: Path) -> None:
        todo = pieces()
        if not todo:
            raise FetchError("Voice chat doesn’t work on this kind of computer yet.")
        for piece in todo:
            self._download.fetch(piece, room / piece.name)
        wheel = room / todo[0].name
        with zipfile.ZipFile(wheel) as packed:
            for name in library_names():
                with packed.open(f"sherpa_onnx/lib/{name}") as source:
                    with open(room / name, "wb") as target:
                        shutil.copyfileobj(source, target)
        wheel.unlink()
        (room / "complete").write_text(_mark(), encoding="utf-8")
        self._download.check()
        shutil.rmtree(folder(), ignore_errors=True)
        room.replace(folder())


def _waiting_room() -> Path:
    return folder().with_name("voice.part")
