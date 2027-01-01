"""Pictures with the real program and a real model: download, make one, change it, stop, delete.

Run by the workflow "Real engines" on GitHub's Windows and Mac machines. They have no graphics card
to speak of, so the pictures are small, and how fast it is on one is not seen here. On Windows the
build for NVIDIA cards is fetched as well, only to see that it starts: it needs NVIDIA's own files
beside it, and without them it ended before its first line.

    python tests/real/images.py

It downloads about 7 GB (Windows: 8 GB) into a folder of its own.
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="cagentic-real-images-"))
os.environ["XDG_CONFIG_HOME"] = str(HOME / "config")

from cagentic import image_engine, image_files  # noqa: E402

image_engine.folder = lambda: HOME / "Pictures"  # not the ones of whoever runs this
image_engine.SHAPES["square"] = (256, 256)
Z, FLUX = image_files.MODELS
began = time.monotonic()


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

    # An agent in the cloud can read this log and nothing else of the run, so the picture is in it.
    print("PICTURE", base64.b64encode(fox.read_bytes()).decode(), flush=True)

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

    if sys.platform == "win32":
        pieces = image_files._BUILDS["cuda"]
        found: list[list[str]] = []

        def work(room: Path) -> None:
            place = files._unpack("cuda", room)
            found.append(image_files.devices(image_files._program_in(place)))

        files.download.start("cuda", sum(piece.size for piece in pieces), work)
        while files.download.running():
            time.sleep(1)
        assert not files.download.error, files.download.error
        note(f"the build for NVIDIA cards finds: {found}")
        assert found[0], "the build for NVIDIA cards doesn't start"


if __name__ == "__main__":
    main()
