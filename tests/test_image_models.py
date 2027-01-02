"""Pictures made on this computer: what is downloaded, what runs, and what is left when it stops.

The program that makes them is a stand-in here, a script that behaves like `sd-cli` seen from
outside: it prints its bars, takes its time and writes a PNG. The real one is run by
`tests/real/images.py`.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
import sys
import threading
import time
import zipfile
import zlib
from pathlib import Path

import pytest

from cagentic import fetch, image_engine, image_files, steps, tools
from cagentic.agent import Agent
from cagentic.fetch import Piece
from cagentic.gateway import Gateway
from cagentic.hardware import Hardware
from cagentic.ollama_client import OllamaClient

posix = pytest.mark.skipif(os.name == "nt", reason="the stand-in is a script with a #! line")

Z, FLUX = image_files.MODELS


def png(wide: int = 8, high: int = 8) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        check = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + check

    rows = b"".join(b"\0" + b"\x40\x80\xc0" * wide for _ in range(high))
    head = struct.pack(">IIBBBBB", wide, high, 8, 2, 0, 0, 0)
    parts = chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + parts


PROGRAM = f"""#!{sys.executable}
import sys, time, pathlib
args = sys.argv[1:]
here = pathlib.Path(__file__).parent
if "--list-devices" in args:
    print("Vulkan0\\tStand-in card")
    raise SystemExit
(here / "asked.txt").write_text("\\n".join(args))
mood = (here / "mood.txt").read_text() if (here / "mood.txt").exists() else ""
if mood == "full":
    print("[E] weight residency failed to allocate a 9-byte buffer --- residency.cpp:1150")
    raise SystemExit(1)
print("  |====>     | 50/100 - 812.10MB/s", end="\\r", flush=True)
for step in range(1, 9):
    time.sleep(30 if mood == "slow" else 0.02)
    print(f"  |====>     | {{step}}/8 -   1.20s/it - ETA 00:09\\x1b[K", end="\\r", flush=True)
pathlib.Path(args[args.index("-o") + 1]).write_bytes({png()!r})
"""


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(
        image_engine.known_folders, "moved", lambda: {"Pictures": tmp_path / "Pictures"}
    )
    monkeypatch.setattr(image_files, "supported", lambda: True)
    monkeypatch.setattr(image_files, "_kinds", lambda: ["linux"])


def install(*models: image_files.Model) -> Path:
    """Put *models* where a download leaves them, as files of the right size without content."""
    place = image_files.folder() / f"engine-linux-{image_files._TAG}"
    place.mkdir(parents=True, exist_ok=True)
    tool = image_files._program_in(place)
    tool.write_text(PROGRAM)
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    for model in models:
        for piece in model.pieces:
            there = image_files.file(piece)
            there.parent.mkdir(parents=True, exist_ok=True)
            with open(there, "wb") as f:
                f.truncate(piece.size)
    return place


def until(check, seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.02)


# -- making one --


@posix
def test_a_picture_lands_in_the_persons_pictures_under_its_own_words(tmp_path):
    install(Z)
    said: list[str] = []
    made, size, model = image_engine.draw("A red fox: in the snow?", "wide", say=said.append)
    assert made == tmp_path / "Pictures" / "Cagentic" / "A red fox in the snow.png"
    assert made.read_bytes() == png() and size == (1344, 768) and model is Z
    assert image_engine.draw("A red fox: in the snow?")[0].name == "A red fox in the snow (2).png"
    assert "loading the model, 50%" in said and "step 4 of 8" in said


@posix
def test_the_prompt_is_one_argument_whatever_is_in_it():
    place = install(Z)
    image_engine.draw('--help "; rm -rf $(pwd)')
    asked = (place / "asked.txt").read_text().split("\n")
    assert asked[asked.index("-p") + 1] == '--help "; rm -rf $(pwd)'
    assert "--disable-image-metadata" in asked


@posix
def test_changing_a_picture_keeps_its_shape_and_takes_the_model_that_can(tmp_path):
    place = install(Z, FLUX)
    photo = tmp_path / "photo.png"
    photo.write_bytes(png(40, 20))
    _, size, model = image_engine.draw("make it night", source=photo, model=Z.id)
    asked = (place / "asked.txt").read_text().split("\n")
    assert model is FLUX and asked[asked.index("-r") + 1] == str(photo)
    assert size[0] > size[1] and not size[0] % 16 and not size[1] % 16


def test_without_a_model_for_it_nothing_is_started(tmp_path):
    with pytest.raises(image_engine.NoModel):
        image_engine.draw("a fox")


@posix
def test_stop_ends_the_program_and_leaves_no_picture(tmp_path):
    (install(Z) / "mood.txt").write_text("slow")
    stop = threading.Event()
    threading.Timer(0.6, stop.set).start()
    began = time.monotonic()
    with pytest.raises(image_engine.Stopped):
        image_engine.draw("a fox", stopping=stop.is_set)
    assert time.monotonic() - began < 10 and not image_engine.busy()
    assert not (tmp_path / "Pictures").exists()


@posix
def test_too_little_memory_is_said_in_words():
    (install(Z) / "mood.txt").write_text("full")
    with pytest.raises(image_engine.ImageError, match="enough free memory"):
        image_engine.draw("a fox")


def test_any_other_error_is_passed_on_without_where_it_is_in_the_code():
    printed = "[I] loading\n[E] unknown tensor 'x' --- model_loader.cpp:12\n[I] the end\n"
    assert image_engine._why(1, printed).endswith("with an error (unknown tensor 'x')")


@pytest.mark.parametrize(
    "data",
    [
        png(640, 480),
        b"BM" + bytes(16) + struct.pack("<ii", 640, -480) + bytes(8),
        b"RIFF\0\0\0\0WEBPVP8X"
        + bytes(8)
        + (639).to_bytes(3, "little")
        + (479).to_bytes(3, "little"),
        b"\xff\xd8\xff\xe0\0\x04ab\xff\xc2\0\x11\x08" + struct.pack(">HH", 480, 640) + bytes(20),
    ],
    ids=["png", "bmp", "webp", "jpeg"],
)
def test_the_size_of_a_picture_is_read_from_its_first_bytes(tmp_path, data):
    (tmp_path / "x").write_bytes(data)
    assert image_engine.picture_size(tmp_path / "x") == (640, 480)


# -- downloading one --


@pytest.fixture()
def small(monkeypatch):
    """The two models and the program in a few bytes, and a stand-in for where they come from."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr("sd-cli", PROGRAM)
    files: dict[str, bytes] = {"program.zip": packed.getvalue()}

    def piece(name: str) -> Piece:
        data = files.setdefault(name, name.encode() * 50)
        return Piece(name, len(data), hashlib.sha256(data).hexdigest(), f"https://x.test/{name}")

    reader = piece("reader")
    models = tuple(
        m._replace(painter=piece(f"{m.id}-painter"), pixels=piece(f"{m.id}-pixels"), reader=reader)
        for m in image_files.MODELS
    )
    monkeypatch.setattr(image_files, "MODELS", models)
    monkeypatch.setattr(image_files, "_BUILDS", {"linux": (piece("program.zip"),)})
    fetched: list[str] = []

    def get(self, piece, target):
        self.check()
        fetched.append(piece.name)
        target.write_bytes(files[piece.name])
        self.done += piece.size

    monkeypatch.setattr(fetch.Download, "fetch", get)
    return models, fetched


@posix
def test_the_second_model_brings_only_what_is_missing(small):
    (z, flux), fetched = small
    files = image_files.Files()
    files.start(z.id)
    until(lambda: not files.download.running())
    assert not files.download.error and image_files.installed() == [z]
    assert len(fetched) == 4 and not image_files._waiting_room().exists()
    files.start(flux.id)
    until(lambda: not files.download.running())
    assert fetched[4:] == [flux.painter.name, flux.pixels.name]
    # What both need stays until the last one goes, and then nothing is left.
    files.remove(z.id)
    assert image_files.installed() == [flux]
    files.remove(flux.id)
    assert not [p for p in image_files.folder().rglob("*") if p.is_file()]


@posix
def test_a_cancelled_or_failed_download_leaves_nothing(small, monkeypatch):
    (z, _flux), _ = small
    files, started = image_files.Files(), threading.Event()

    def hangs(self, piece, target):
        target.write_bytes(b"half")
        started.set()
        while True:
            self.check()
            time.sleep(0.01)

    monkeypatch.setattr(fetch.Download, "fetch", hangs)
    files.start(z.id)
    assert started.wait(5)
    assert files.status()["downloading"] == z.id
    files.download.cancel(5)

    def breaks(self, piece, target):
        target.write_bytes(b"half")
        raise fetch.FetchError("No.")

    left = [p for p in image_files.config_dir().rglob("*") if "images" in str(p) and p.is_file()]
    assert not left and not files.download.running() and not files.download.error
    monkeypatch.setattr(fetch.Download, "fetch", breaks)
    files.start(z.id)
    until(lambda: not files.download.running())
    assert files.status()["problem"] == "No." and files.status()["failed"] == z.id
    assert not image_files._waiting_room().exists() and not image_files.installed()


def test_every_file_is_pinned_by_size_and_checksum():
    builds = [piece for build in image_files._BUILDS.values() for piece in build]
    assert set(image_files._BUILDS) == {"cuda", "vulkan", "metal", "linux"}
    for piece in [*builds, *Z.pieces, *FLUX.pieces]:
        assert piece.size > 1_000_000 and len(piece.sha256) == 64, piece.name
        assert piece.url.startswith(("https://huggingface.co/", "https://github.com/"))
        assert "/main/" not in piece.url


@pytest.mark.parametrize(
    "hw, fit",
    [
        (Hardware(ram=64 * 10**9, vram=16 * 10**9, gpu="GeForce RTX 5080"), "good"),
        (Hardware(ram=32 * 10**9, vram=8 * 10**9, gpu="GeForce RTX 4060"), "slow"),
        (Hardware(ram=8 * 10**9), "no"),
        (Hardware(), "unknown"),
    ],
)
def test_what_fits_is_said_in_the_words_of_the_other_models(monkeypatch, hw, fit):
    monkeypatch.setattr(image_files.hardware, "detect", lambda: hw)
    assert image_files.fit(Z)["fit"] == fit


# -- the tool and its step --


def test_the_model_hears_how_to_get_one_and_the_page_gets_a_button(tmp_path):
    ctx = tools.ToolContext(root=tmp_path)
    answer = tools.dispatch("create_image", {"prompt": "a fox"}, ctx)
    assert answer.startswith("ERROR") and "Models > Pictures" in answer
    step = steps.told("create_image", {"prompt": "a fox"}, answer, "a fox")
    assert step["outcome"] == "There is no model for pictures yet"
    assert step["body"] == {"needs": "picture model"}


@posix
def test_the_step_holds_the_picture(tmp_path):
    install(Z)
    ctx = tools.ToolContext(root=tmp_path)
    answer = tools.dispatch("create_image", {"prompt": "a fox (red)"}, ctx)
    step = steps.told("create_image", {"prompt": "a fox (red)"}, answer, "a fox")
    assert step["body"]["picture"] == str(tmp_path / "Pictures" / "Cagentic" / "a fox red.png")
    assert step["body"]["text"] == "a fox (red)" and step["went"] == "ok"


def test_a_picture_from_outside_the_folder_is_not_read(tmp_path):
    work, secret = tmp_path / "work", tmp_path / "secret.png"
    work.mkdir()
    secret.write_bytes(png())
    args = {"prompt": "brighter", "source": str(secret)}
    answer = tools.dispatch("create_image", args, tools.ToolContext(root=work))
    assert answer.startswith("ERROR") and "no model" not in answer


# -- in the app --


@pytest.fixture()
def gw(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    made = Gateway(Agent(OllamaClient("http://127.0.0.1:1"), "test-model", work), {}, port=18971)
    yield made
    made.stop()


class Inside:
    """An engine with one model in memory, which takes a moment to leave."""

    def __init__(self, *names: str) -> None:
        self.names, self.asked = list(names), []

    def rows(self):
        return [{"name": name, "state": "loaded"} for name in self.names]

    def unload(self, name):
        self.asked.append(name)
        threading.Timer(0.2, self.names.remove, (name,)).start()

    def leaving(self):
        return False


def test_every_model_leaves_the_card_before_a_picture(gw, monkeypatch):
    ours, big = Inside("test-model"), Inside("magnitude:large")
    monkeypatch.setattr(gw, "model_memory", ours)
    monkeypatch.setattr(gw, "big_memory", big)
    monkeypatch.setattr(gw, "_ollama_is_here", lambda: True)
    chat = gw._open
    with gw._picture_room(chat, lambda text: None, lambda: False):
        assert chat.drawing and ours.asked == ["test-model"] and big.asked == ["magnitude:large"]
        assert not ours.names and not big.names
    assert not chat.drawing and chat.drew  # its model comes back before it is asked again


def test_a_model_on_another_computer_stays_where_it_is(gw, monkeypatch):
    theirs = Inside("test-model")
    monkeypatch.setattr(gw, "model_memory", theirs)
    monkeypatch.setattr(gw, "big_memory", Inside())
    monkeypatch.setattr(gw, "_ollama_is_here", lambda: False)
    with gw._picture_room(gw._open, lambda text: None, lambda: False):
        assert not theirs.asked


def test_the_page_can_show_a_made_picture_and_nothing_beside_it(gw, tmp_path):
    made = image_engine.folder() / "fox.png"
    made.parent.mkdir(parents=True)
    made.write_bytes(png())
    (tmp_path / "Pictures" / "private.png").write_bytes(png())
    assert gw.read_picture(str(made)) == (png(), "image/png")
    assert gw.read_picture(str(tmp_path / "Pictures" / "private.png")) is None
    assert gw.read_picture(str(made.parent / ".." / "private.png")) is None


def test_the_models_window_is_told_what_there_is(gw):
    told = gw.image_models()
    assert [m["id"] for m in told["models"]] == [Z.id, FLUX.id]
    assert told["downloading"] == "" and not any(m["installed"] for m in told["models"])
    assert gw.change_image_models("download", "no-such-model")[1] == 400
    install(Z, FLUX)
    told, status = gw.change_image_models("choose", FLUX.id)
    assert status == 200 and told["chosen"] == FLUX.id and image_files.installed() == [Z, FLUX]


def test_quitting_says_that_a_download_is_lost(gw, small, monkeypatch):
    def hangs(self, piece, target):
        while True:
            self.check()
            time.sleep(0.01)

    monkeypatch.setattr(fetch.Download, "fetch", hangs)
    gw.change_image_models("download", Z.id)
    assert gw.is_busy() and Z.name in gw.quit_warning()
    gw.change_image_models("cancel", "")
    until(lambda: not gw.images.download.running())
    assert not gw.quit_warning()
