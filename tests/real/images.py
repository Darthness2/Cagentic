"""Pictures with the real program and a real model: download, make one, change it, stop, delete.

Run by the workflow "Real engines" on GitHub's Windows and Mac machines. They have no graphics card
to speak of, so the pictures are small, and how fast it is on one is not seen here. On Windows the
build for NVIDIA cards is fetched as well, only to see that nothing but the driver is missing.

    python tests/real/images.py

It downloads about 17 GB, one model after the other, into a folder of its own.
"""

from __future__ import annotations

import base64
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="cagentic-real-images-"))
os.environ["XDG_CONFIG_HOME"] = str(HOME / "config")
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # not so on Windows

from cagentic import image_engine, image_files  # noqa: E402

image_engine.folder = lambda: HOME / "Pictures"  # not the ones of whoever runs this
image_engine.SHAPES["square"] = (256, 256)
Z, FLUX = image_files.MODELS
began = time.monotonic()


if sys.platform == "darwin":
    # The graphics chip that GitHub's Macs pretend to have can't do the sums ("buffer is nil"). So
    # this shows all of it on a Mac but that: nobody has seen it draw on a real chip by this test.
    _command = image_engine._command
    image_engine._command = lambda *args: [*_command(*args), "--backend", "cpu"]


def note(text: str) -> None:
    print(f"{time.monotonic() - began:7.1f}s  {text}", flush=True)


def left() -> list[str]:
    config = image_files.config_dir()
    return [str(p) for p in config.rglob("*") if p.is_file() and "images" in str(p)]


def download(files: image_files.Files, model: image_files.Model) -> None:
    files.start(model.id)
    told = 0
    while files.download.running():
        time.sleep(1)
        if files.download.done - told > 1e9:
            told = files.download.done
            note(f"{told / 1e9:.1f} of {files.download.total / 1e9:.1f} GB")
    assert not files.download.error, files.download.error


def main() -> None:
    files = image_files.Files()
    files.start(Z.id)
    while files.download.done < 200e6:
        assert files.download.running(), files.download.error
        time.sleep(0.2)
    files.download.cancel(20)
    assert not files.download.running() and not left(), left()
    note("a cancelled download left nothing")

    download(files, FLUX)
    tool = image_files.program()
    assert tool is not None and image_files.installed() == [FLUX]
    note(f"runs on: {image_files.devices(tool)}")

    said: list[str] = []
    fox, _, _ = image_engine.draw(
        'a red fox in the snow, a sign that says "A\u011fa\u00e7"', say=lambda t: said.append(t)
    )
    note(f"made {fox.name}, {fox.stat().st_size} bytes; it said {said}")
    assert image_engine.picture_size(fox) == (256, 256)
    assert any(text.startswith("step ") for text in said), "its progress isn't understood any more"

    show(fox)

    image_engine._like = lambda source: (256, 256)
    blue, _, _ = image_engine.draw("make the fox blue", source=fox)
    note(f"changed it: {blue.name}")
    assert blue.read_bytes() != fox.read_bytes()

    stop = threading.Event()
    threading.Timer(3, stop.set).start()
    try:
        image_engine.draw("a boat", stopping=stop.is_set)
        raise AssertionError("it was not stopped")
    except image_engine.Stopped:
        note("stopped")
    assert len(list((HOME / "Pictures").iterdir())) == 2

    files.remove(FLUX.id)
    assert not left(), left()
    note("deleting the model left nothing, its program included")

    if shutil.disk_usage(HOME).free > 12e9:
        download(files, Z)
        sign, _, model = image_engine.draw("a wooden sign that says HELLO")
        assert model is Z
        show(sign)
        files.remove(Z.id)
        assert not left(), left()
    else:
        note("NOT TRIED: Z-Image Turbo, there is too little space on this disk")

    if sys.platform == "win32":
        nvidia(files)


def show(picture: Path) -> None:
    """An agent in the cloud can read this log and nothing else of the run, so the picture is in it."""
    note(f"made {picture.name}")
    print("PICTURE", base64.b64encode(picture.read_bytes()).decode(), flush=True)


def nvidia(files: image_files.Files) -> None:
    """The build for NVIDIA cards can't start here, without a driver. So look at what it asks Windows
    for: all of it has to be there but the one library that comes with the driver."""
    missing: dict[str, set[str]] = {}

    def work(room: Path) -> None:
        place = files._unpack("cuda", room)
        note(
            f"the build for NVIDIA cards finds: {image_files.devices(image_files._program_in(place))}"
        )
        windows = Path(os.environ["SystemRoot"]) / "System32"
        for file in [*place.glob("*.exe"), *place.glob("*.dll")]:
            for name in imports(file.read_bytes()):
                system = name.startswith(("api-ms-", "ext-ms-")) or (windows / name).exists()
                if not system and not (place / name).exists():
                    missing.setdefault(name, set()).add(file.name)

    files.download.start("cuda", sum(p.size for p in image_files._BUILDS["cuda"]), work)
    while files.download.running():
        time.sleep(1)
    assert not files.download.error, files.download.error
    note(f"what it misses here: {missing}")
    assert set(missing) == {"nvcuda.dll"}, missing


def imports(data: bytes) -> list[str]:
    """The libraries a Windows program is linked to: its import table."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    sections, size = (
        struct.unpack_from("<H", data, pe + 6)[0],
        struct.unpack_from("<H", data, pe + 20)[0],
    )
    assert struct.unpack_from("<H", data, pe + 24)[0] == 0x20B, "not a 64-bit program"
    table = pe + 24 + size

    def at(address: int) -> int:
        for n in range(sections):
            length, start, raw, there = struct.unpack_from("<IIII", data, table + 40 * n + 8)
            if start <= address < start + max(length, raw):
                return address - start + there
        raise ValueError(address)

    found, entry = [], struct.unpack_from("<I", data, pe + 24 + 120)[0]
    if not entry:
        return []
    entry = at(entry)
    while name := struct.unpack_from("<I", data, entry + 12)[0]:
        start = at(name)
        found.append(data[start : data.index(0, start)].decode("ascii").lower())
        entry += 20
    return found


if __name__ == "__main__":
    main()
