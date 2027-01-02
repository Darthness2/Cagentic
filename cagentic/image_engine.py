"""Making a picture: one run of the picture program (`image_files`) for each.

The same makers have a server that keeps the model in memory between two pictures. That is a few
seconds quicker for the second one, and it holds ten gigabytes that the chat's model needs for its
next word. A run of its own gives all of it back when it ends, whatever way it ends, needs no port,
and Stop is the end of a process.

The chat's model leaves the graphics card first (*room*), because both together don't fit on most.

Pictures go to the folder "Cagentic" in the person's own Pictures. The text they were made from isn't
written into the file, as the program would do by itself: who passes a picture on doesn't expect it.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from . import image_files, known_folders, processes

_log = logging.getLogger(__name__)

# About a million pixels each, which is what the models were trained on.
SHAPES = {"square": (1024, 1024), "wide": (1344, 768), "tall": (768, 1344)}
READS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})

Say = Callable[[str], None]
Room = Callable[[Say, Callable[[], bool]], contextlib.AbstractContextManager[Any]]

_one_at_a_time = threading.Lock()
_running: set[subprocess.Popen] = set()


class ImageError(Exception):
    """Why there is no picture."""


class NoModel(ImageError):
    """There is no model here that could make it."""


class Stopped(Exception):
    """The person pressed Stop."""


def folder() -> Path:
    """Where pictures go. On many Windows computers OneDrive has the real Pictures."""
    pictures = known_folders.moved().get("Pictures") or Path.home() / "Pictures"
    return pictures / "Cagentic"


def close_all() -> None:
    """The app is closing."""
    for proc in list(_running):
        processes.kill_tree(proc)


def busy() -> bool:
    return bool(_running)


def draw(
    prompt: str,
    shape: str = "",
    source: Path | None = None,
    *,
    model: str = "",
    say: Say = lambda text: None,
    stopping: Callable[[], bool] = lambda: False,
    room: Room | None = None,
) -> tuple[Path, tuple[int, int], image_files.Model]:
    """Make a picture of *prompt*, or change *source* the way it says. Where it is, and its size."""
    try:
        chosen = image_files.chosen_model(model, edits=source is not None)
    except LookupError as exc:
        raise NoModel from exc
    tool = image_files.program()
    assert tool is not None
    size = SHAPES.get(shape) or (_like(source) if source else None) or SHAPES["square"]

    with contextlib.ExitStack() as held:
        while not _one_at_a_time.acquire(timeout=0.2):
            say("waiting for another picture")
            if stopping():
                raise Stopped
        held.callback(_one_at_a_time.release)
        if room is not None:
            held.enter_context(room(say, stopping))
        if stopping():
            raise Stopped
        scratch = held.enter_context(
            tempfile.TemporaryDirectory(prefix="cagentic-picture-", ignore_cleanup_errors=True)
        )
        made = Path(scratch) / "picture.png"
        _run(_command(tool, chosen, prompt, size, source, made), chosen.steps, say, stopping)
        if not made.is_file():
            raise ImageError("the picture program ended without a picture")
        return _keep(made, prompt), size, chosen


def _command(
    tool: Path,
    model: image_files.Model,
    prompt: str,
    size: tuple[int, int],
    source: Path | None,
    made: Path,
) -> list[str]:
    command = [
        str(tool),
        *("--diffusion-model", str(image_files.file(model.painter))),
        *("--vae", str(image_files.file(model.pixels))),
        *("--llm", str(image_files.file(model.reader))),
        *("--cfg-scale", "1", "--steps", str(model.steps), "--sampling-method", "euler"),
        *("-W", str(size[0]), "-H", str(size[1])),
        *("--seed", "-1", "--disable-image-metadata"),
        *("-p", prompt, "-o", str(made)),
    ]
    return [*command, "-r", str(source)] if source else command


# "|=====>     | 3/8 -  1.20s/it - ETA 00:06", drawn again and again over one line. The same with "MB/s"
# tells how far the model is read from the disk.
_BAR = re.compile(rb"\|[=>#\s]*\|\s*(\d+)/(\d+) - +(?:first step|[\d.]+\s?(s/it|it/s|[KMG]?B/s))")


def _told(line: bytes, steps: int) -> str:
    """What a line of its output means to somebody who waits, or ""."""
    bar = _BAR.search(line)
    if not bar:
        return ""
    at, of, unit = int(bar[1]), int(bar[2]), bar[3] or b""
    if unit.endswith(b"B/s"):
        return f"loading the model, {at * 100 // max(of, 1)}%"
    if of != steps:
        return ""  # the last stage counts the tiles of a large picture
    return "finishing" if at >= of else f"step {at + 1} of {of}"


def _run(command: list[str], steps: int, say: Say, stopping: Callable[[], bool]) -> None:
    say("loading the model")
    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=Path(command[0]).parent,
            env=processes.child_environment(),
            **processes.own_group(),
        )
    except OSError as exc:
        raise ImageError(f"the picture program couldn't be started: {exc.strerror or exc}") from exc
    _running.add(proc)
    output = bytearray()
    assert proc.stdout is not None
    reader = threading.Thread(target=_read, args=(proc.stdout, output, steps, say), daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            if stopping():
                raise Stopped
            time.sleep(0.1)
        reader.join(5)
    finally:
        if proc.poll() is None:
            processes.kill_tree(proc)
        _running.discard(proc)
    if stopping():
        raise Stopped
    if proc.returncode:
        text = output.decode("utf-8", "replace")
        _log.warning("the picture program ended with %s:\n%s", proc.returncode, text[-4000:])
        raise ImageError(_why(proc.returncode, text))


def _read(pipe: IO[bytes], output: bytearray, steps: int, say: Say) -> None:
    """Keep the end of what it prints, and pass on how far it is."""
    line, last = b"", ""
    with pipe:
        while block := os.read(pipe.fileno(), 65536):
            output += block
            del output[:-20_000]
            *done, line = re.split(rb"[\r\n]", line + block)
            for text in (_told(part, steps) for part in [*done, line]):
                if text and text != last:
                    last = text
                    say(text)


_NO_ROOM = re.compile(r"out of memory|failed to allocate|alloc\w* .*failed|OutOfDeviceMemory", re.I)


def _why(code: int, output: str) -> str:
    if _NO_ROOM.search(output):
        return (
            "there wasn't enough free memory for the picture model. Closing other programs that "
            "use the graphics card, such as a game, can help"
        )
    if "load image from" in output:
        return "the picture to change couldn't be read"
    if code & 0xFFFFFFFF == 0xC0000135:  # a library is missing
        return "the picture program doesn't start." + image_files._NEEDS_RUNTIME
    # "[E] what went wrong --- file.cpp:12"
    errors = re.findall(r"^\[E\] (.+?)(?: --- \S+)?$", output, re.MULTILINE)
    said = errors[-1].strip() if errors else ""
    return f"the picture program ended with an error ({said or code & 0xFFFFFFFF})"


def _keep(made: Path, prompt: str) -> Path:
    """Put the picture where the person finds it, under the first words it was made from."""
    words = re.sub(r"[^\w\s'-]|_", " ", prompt).split()
    name = ""
    for word in words:
        if len(name) + len(word) > 50:
            break
        name = f"{name} {word}".strip()
    name = name.strip(" -'") or "picture"
    if re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", name, re.IGNORECASE):
        name += " picture"  # Windows keeps these names for itself
    there = folder()
    there.mkdir(parents=True, exist_ok=True)
    data, n = made.read_bytes(), 1
    while True:
        target = there / (f"{name}.png" if n == 1 else f"{name} ({n}).png")
        try:
            with open(target, "xb") as out:
                out.write(data)
            return target
        except FileExistsError:
            n += 1


def _like(source: Path) -> tuple[int, int] | None:
    """The shape of *source* in about a million pixels, each side a multiple of 16."""
    found = picture_size(source)
    if not found or not all(found):
        return None
    ratio = min(max(found[0] / found[1], 0.33), 3.0)
    wide = math.sqrt(1024 * 1024 * ratio)
    return round(wide / 16) * 16, round(wide / ratio / 16) * 16


def picture_size(path: Path) -> tuple[int, int] | None:
    """Width and height of a PNG, JPEG, WebP or BMP, from its first bytes."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
            if head.startswith(b"\x89PNG"):
                return struct.unpack(">II", head[16:24])
            if head.startswith(b"BM"):
                wide, high = struct.unpack("<ii", head[18:26])
                return wide, abs(high)
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                return _webp_size(head)
            if head.startswith(b"\xff\xd8"):
                f.seek(2)
                return _jpeg_size(f)
    except (OSError, struct.error):
        pass
    return None


def _webp_size(head: bytes) -> tuple[int, int] | None:
    kind, data = head[12:16], head[20:]
    if kind == b"VP8X":
        return 1 + int.from_bytes(data[4:7], "little"), 1 + int.from_bytes(data[7:10], "little")
    if kind == b"VP8L":
        bits = int.from_bytes(data[1:5], "little")
        return 1 + (bits & 0x3FFF), 1 + (bits >> 14 & 0x3FFF)
    if kind == b"VP8 ":
        wide, high = struct.unpack("<HH", data[6:10])
        return wide & 0x3FFF, high & 0x3FFF
    return None


def _jpeg_size(f: IO[bytes]) -> tuple[int, int] | None:
    while (mark := f.read(2)) and mark[0] == 0xFF:
        (length,) = struct.unpack(">H", f.read(2))
        if 0xC0 <= mark[1] <= 0xCF and mark[1] not in (0xC4, 0xC8, 0xCC):
            _, high, wide = struct.unpack(">BHH", f.read(5))
            return wide, high
        f.seek(length - 2, os.SEEK_CUR)
    return None
