"""The models that make pictures, and the program that runs them: what there is, and how it gets here.

Ollama makes pictures only on a Mac (Jan 2027), so they come from a program of their own:
stable-diffusion.cpp (MIT, github.com/leejet/stable-diffusion.cpp). Its makers publish it built; it
is only unpacked, needs no Python, and runs on NVIDIA, AMD and Apple graphics. The models are two that
anybody may use for anything (Apache 2.0) and that fit a 16 GB graphics card whole:

- Z-Image Turbo, for a new picture out of a description;
- FLUX.2 Klein 4B, quicker and plainer, which can also change a picture that is there.

Each needs a second model that reads the description, the same one for both, and a small one that
turns the result into pixels. Every file is fixed by revision, size and checksum (`fetch.py`).
Nothing is downloaded without a click. The program comes with the first model and goes with the last.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple

from . import hardware, processes
from .config import config_dir
from .fetch import Download, FetchError, Piece

_log = logging.getLogger(__name__)

_HF = "https://huggingface.co"
_TAG = "master-1307-0a45f1e"
_RELEASE = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{_TAG}"


def _hf(repo: str, path: str, size: int, sha256: str) -> Piece:
    """*repo* with its revision behind an @."""
    name, revision = repo.split("@")
    return Piece(Path(path).name, size, sha256, f"{_HF}/{name}/resolve/{revision}/{path}")


def _built(name: str, size: int, sha256: str) -> Piece:
    return Piece(name, size, sha256, f"{_RELEASE}/{name}")


_READER = _hf(
    "unsloth/Qwen3-4B-GGUF@22c9fc8a8c7700b76a1789366280a6a5a1ad1120",
    "Qwen3-4B-Q4_K_M.gguf",
    2497281312,
    "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
)


class Model(NamedTuple):
    id: str
    name: str
    maker: str
    about: str
    page: str
    steps: int
    edits: bool  # can it change a picture that is there?
    painter: Piece
    pixels: Piece
    reader: Piece = _READER

    @property
    def pieces(self) -> tuple[Piece, ...]:
        return (self.painter, self.pixels, self.reader)


MODELS = (
    Model(
        "z-image-turbo",
        "Z-Image Turbo",
        "Tongyi-MAI",
        "Lifelike pictures from a description, and the better of the two at writing in them.",
        f"{_HF}/Tongyi-MAI/Z-Image-Turbo",
        8,
        False,
        _hf(
            "leejet/Z-Image-Turbo-GGUF@c61c0e422dc8b541b7548cf33a4ef8302b0f8085",
            "z_image_turbo-Q8_0.gguf",
            6577440704,
            "df1c5baa86d1398c979495a6072dbcee79444fdb884a2445582ba0769c44e9a1",
        ),
        _hf(
            "Comfy-Org/Z-Image-Turbo@6fc90a3b1b653e935a0d175e260736de25b84df5",
            "split_files/vae/ae.safetensors",
            335304388,
            "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
        ),
    ),
    Model(
        "flux2-klein-4b",
        "FLUX.2 Klein 4B",
        "Black Forest Labs",
        "Changes a picture you have, the way you say. Also makes new ones, in half the steps.",
        f"{_HF}/black-forest-labs/FLUX.2-klein-4B",
        4,
        True,
        _hf(
            "leejet/FLUX.2-klein-4B-GGUF@3b1f5a9dc3abb32238b053aeb3d823c30afdacbd",
            "flux-2-klein-4b-Q8_0.gguf",
            4300629440,
            "0bba6951258ec8f92d51114a8fa13e66828297bfff58a738f52729b3ef66fa28",
        ),
        _hf(
            "Comfy-Org/Flux-2-Klein-4B@5b3abca5c0dc1ecd4eaf3340868d09063fc1c965",
            "split_files/vae/flux2-vae.safetensors",
            336211292,
            "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
        ),
    ),
)

# The program, by what it runs on. The one for NVIDIA cards is the quickest there, and large.
_BUILDS: dict[str, tuple[Piece, ...]] = {
    "cuda": (
        _built(
            "sd-master-0a45f1e-bin-win-cuda12-x64.zip",
            450331959,
            "b5af0f0f6ef5e758646ff217bada1ac2a922890c9ffab1871120efcd1a9f51c7",
        ),
        # NVIDIA's own libraries. The program links to them, and to the driver's nvcuda.dll: on a
        # computer without that driver it doesn't even start, and Vulkan's is taken.
        _built(
            "cudart-sd-bin-win-cu12-x64.zip",
            563452046,
            "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d",
        ),
    ),
    "vulkan": (
        _built(
            "sd-master-0a45f1e-bin-win-vulkan-x64.zip",
            32977078,
            "c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8",
        ),
    ),
    "metal": (
        _built(
            "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip",
            48843882,
            "01c76ce533a1b1071a6e9c790de6a48f0cbdf254b19f039948e4b94caa6b3b11",
        ),
    ),
    "linux": (
        _built(
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
            48913075,
            "1ad5020b26750e9002e33926f6bcf2f9b94e9c5c3c0e83c04da697ddec0c31e8",
        ),
    ),
}


def supported() -> bool:
    chip = platform.machine().lower()
    if sys.platform == "darwin":
        return chip == "arm64"
    return sys.platform in ("win32", "linux") and chip in ("amd64", "x86_64")


def _kinds() -> list[str]:
    """The builds for this computer, the best one first; none where it can't run."""
    if not supported():
        return []
    if sys.platform == "win32":
        card = hardware.detect().gpu
        nvidia = re.search(r"nvidia|geforce|quadro|\brtx\b", card, re.IGNORECASE)
        return ["cuda", "vulkan"] if nvidia else ["vulkan"]
    return ["metal"] if sys.platform == "darwin" else ["linux"]


def folder() -> Path:
    return config_dir() / "images"


def _waiting_room() -> Path:
    return config_dir() / "images.part"


def _program_in(place: Path) -> Path:
    return place / ("sd-cli.exe" if os.name == "nt" else "sd-cli")


def program() -> Path | None:
    """The program that makes the pictures. One from before an update goes on working until the
    next download brings the new one."""
    places = [folder() / f"engine-{kind}-{_TAG}" for kind in _kinds()]
    if folder().is_dir():
        places += sorted(folder().glob("engine-*"))
    return next((_program_in(p) for p in places if _program_in(p).is_file()), None)


def _has_new_program() -> bool:
    found = program()
    return found is not None and found.parent.name.endswith(_TAG)


def file(piece: Piece) -> Path:
    return folder() / "models" / piece.name


def _is_here(piece: Piece) -> bool:
    try:
        return file(piece).stat().st_size == piece.size
    except OSError:
        return False


def installed() -> list[Model]:
    if program() is None:
        return []
    return [model for model in MODELS if all(map(_is_here, model.pieces))]


def by_id(name: str) -> Model | None:
    return next((model for model in MODELS if model.id == name), None)


def _missing(model: Model) -> list[Piece]:
    return [piece for piece in model.pieces if not _is_here(piece)]


def to_download(model: Model) -> int:
    """Bytes that are still to come for *model*."""
    size = sum(piece.size for piece in _missing(model))
    if not _has_new_program() and (kinds := _kinds()):
        size += sum(piece.size for piece in _BUILDS[kinds[0]])
    return size


def fit(model: Model) -> dict[str, str]:
    """Whether it runs here, in the words the other models have. What doesn't fit the graphics card is
    kept in memory and handed over piece by piece, so it is slow and not impossible."""
    hw = hardware.detect()
    whole = sum(piece.size for piece in model.pieces)
    gb = f"about {whole / 1e9 + 1:.0f} GB"
    room = hw.ram * 0.7 if hw.unified else hw.vram
    if hw.ram and hw.ram + (0 if hw.unified else hw.vram) < whole * 1.2:
        return {"fit": "no", "fit_note": f"Needs {gb} of memory, more than this computer has"}
    if room >= whole + 1e9:
        return {"fit": "good", "fit_note": "Fits your graphics memory"}
    if not hw.ram or hw.unread:
        return {"fit": "unknown", "fit_note": ""}
    if room >= 4e9:
        return {"fit": "slow", "fit_note": f"Needs {gb}, so part of it runs from memory"}
    return {"fit": "slow", "fit_note": "Without a graphics card, one picture takes many minutes"}


class Files:
    """What the Models window does with them."""

    def __init__(self) -> None:
        self.download = Download(_waiting_room)

    def status(self, chosen: str = "") -> dict:
        here, going = installed(), self.download
        running = going.running()
        return {
            "supported": supported(),
            "models": [
                {
                    "id": model.id,
                    "name": model.name,
                    "maker": model.maker,
                    "about": model.about,
                    "page": model.page,
                    "edits": model.edits,
                    "installed": model in here,
                    "size": to_download(model) or sum(piece.size for piece in model.pieces),
                    **fit(model),
                }
                for model in MODELS
            ],
            "chosen": chosen_model(chosen).id if here else "",
            "downloading": going.what if running else "",
            "total": going.total if running else 0,
            "completed": min(going.done, going.total) if running else 0,
            "waiting": running and going.waiting,
            "failed": going.what if going.error else "",
            "problem": going.error,  # not "error", which means that the question failed
        }

    def start(self, name: str) -> None:
        model = by_id(name)
        if model is None or model in installed() or not supported():
            return
        self.download.start(model.id, to_download(model), lambda room: self._get(model, room))

    def _get(self, model: Model, room: Path) -> None:
        pieces = _missing(model)
        engine = None if _has_new_program() else self._get_program(room)
        for piece in pieces:
            self.download.fetch(piece, room / piece.name)
        self.download.check()
        if engine is not None:
            old = list(folder().glob("engine-*"))
            (folder() / "models").mkdir(parents=True, exist_ok=True)
            engine.replace(folder() / engine.name)
            for place in old:
                shutil.rmtree(place, ignore_errors=True)
        (folder() / "models").mkdir(parents=True, exist_ok=True)
        for piece in pieces:
            (room / piece.name).replace(file(piece))

    def _get_program(self, room: Path) -> Path:
        """Fetch and unpack the first build that finds something to run on. On an NVIDIA card with
        an old driver that is the second one."""
        place = room
        for kind in _kinds():
            place = self._unpack(kind, room)
            found = devices(_program_in(place))
            _log.info("the picture program (%s) finds: %s", kind, found)
            if kind != "cuda" or any("cuda" in device.lower() for device in found):
                if not found:
                    raise FetchError(
                        "The program that makes the pictures doesn\u2019t start on this computer."
                        + (_NEEDS_RUNTIME if sys.platform == "win32" else "")
                    )
                return place
            shutil.rmtree(place, ignore_errors=True)
            self.download.total += sum(piece.size for piece in _BUILDS["vulkan"])
        return place

    def _unpack(self, kind: str, room: Path) -> Path:
        place = room / f"engine-{kind}-{_TAG}"
        place.mkdir()
        for piece in _BUILDS[kind]:
            self.download.fetch(piece, room / piece.name)
            with zipfile.ZipFile(room / piece.name) as packed:
                packed.extractall(place)
            (room / piece.name).unlink()
        if os.name != "nt":
            _program_in(place).chmod(0o755)
        return place

    def remove(self, name: str) -> None:
        """Delete a model, except for what another one here needs too. OSError when it is in use."""
        model = by_id(name)
        if model is None:
            return
        others = [other for other in installed() if other is not model]
        shared = {piece.name for other in others for piece in other.pieces}
        for piece in model.pieces:
            if piece.name not in shared:
                file(piece).unlink(missing_ok=True)
        if not others and folder().exists():
            shutil.rmtree(folder())

    def clean_up(self) -> None:
        """What was left when the app or the computer ended in the middle of a download."""
        self.download.clean_up()
        if self.download.running():
            return
        wanted = {piece.name for model in installed() for piece in model.pieces}
        for left in (folder() / "models").glob("*"):
            if left.name not in wanted:
                left.unlink(missing_ok=True)


_NEEDS_RUNTIME = " It may need Microsoft\u2019s Visual C++ runtime: https://aka.ms/vs/17/release/vc_redist.x64.exe"


def chosen_model(name: str = "", edits: bool = False) -> Model:
    """The model to use out of those that are here: *name*, if it can do that. LookupError if none."""
    here = [model for model in installed() if model.edits or not edits]
    if not here:
        raise LookupError(name)
    return next((model for model in here if model.id == name), here[0])


def devices(tool: Path) -> list[str]:
    """What the program can run on here, one line for each; nothing when it doesn't start."""
    try:
        asked = subprocess.run(
            [str(tool), "--list-devices"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=300,  # the first time, a Mac compiles it for its graphics chip: 18 s on a slow one
            cwd=tool.parent,
            env=processes.child_environment(),
            **processes.own_group(),
        )
    except (OSError, subprocess.SubprocessError):
        _log.warning("the picture program doesn't start", exc_info=True)
        return []
    if asked.returncode:
        _log.warning("the picture program ended with %s", asked.returncode)
        return []
    lines = asked.stdout.decode("utf-8", "replace").splitlines()
    return [line.strip() for line in lines if "\t" in line]
