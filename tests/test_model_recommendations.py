"""Recommending models for this computer, and one row per model in the Hugging Face search.

Two things made choosing a model guesswork. Nothing said which of them this machine could run, so
the advice was a paragraph about "free memory"; and a Hugging Face search for a popular model
returned the same weights a dozen times, once per person who had re-uploaded them. The rules
pinned here: what was detected is never invented (an unreadable machine gets "unknown", not a
guess), a graphics card decides "runs well" while system memory decides "runs, slowly", and a
re-upload is folded under one row without becoming unreachable.
"""

from __future__ import annotations

import itertools
import os
import re
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import gateway as gateway_module
from cagentic import hardware, local_models, model_hub, ollama_support, storage, tuning
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.hardware import Hardware
from cagentic.ollama_client import OllamaClient, OllamaError

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")

GB = 1024**3

GAMING_PC = Hardware(ram=32 * GB, gpu="NVIDIA GeForce RTX 4070", vram=12 * GB)
OFFICE_LAPTOP = Hardware(ram=8 * GB, gpu="Intel(R) UHD Graphics", vram=0)
MACBOOK = Hardware(ram=16 * GB, gpu="Apple M3", vram=0, unified=True)
UNKNOWN = Hardware()


# -- reading the machine ------------------------------------------------------------------------


def test_linux_memory_is_read_from_meminfo() -> None:
    text = "MemTotal:       32780128 kB\nMemFree:         1024 kB\n"
    assert hardware.parse_meminfo(text) == 32780128 * 1024
    assert hardware.parse_meminfo("nonsense") == 0


def test_every_nvidia_card_counts() -> None:
    # Ollama spreads a model over all of them; only the largest used to be read.
    text = "NVIDIA GeForce GTX 1650, 4096\nNVIDIA GeForce RTX 4090, 24564\n"
    assert hardware.parse_nvidia_smi(text) == [
        ("NVIDIA GeForce GTX 1650", 4096 * 1024**2),
        ("NVIDIA GeForce RTX 4090", 24564 * 1024**2),
    ]
    assert hardware.parse_nvidia_smi("command not found") == []
    assert hardware.parse_nvidia_smi("") == []
    # What it prints where the memory can't be asked for.
    assert hardware.parse_nvidia_smi("NVIDIA GB10, [N/A]\n") == [("NVIDIA GB10", 0)]


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        ([("A", 24 * GB)], Hardware(gpu="A", vram=24 * GB)),
        ([("A", 24 * GB)] * 2, Hardware(gpu="2 × A", vram=48 * GB, cards=2)),
        (
            [("GTX 1650", 4 * GB), ("RTX 4090", 24 * GB)],
            Hardware(gpu="RTX 4090 and GTX 1650", vram=28 * GB, cards=2),
        ),
        # A second card too small to help is not worth a word, or the room it would cost.
        ([("RTX 4090", 24 * GB), ("GT 710", 1 * GB)], Hardware(gpu="RTX 4090", vram=24 * GB)),
        # NVIDIA's own chips for small computers share the memory, as Apple's do.
        ([("NVIDIA GB10", 0)], Hardware(gpu="NVIDIA GB10", unified=True)),
        ([("NVIDIA RTX 4000", 0)], Hardware(gpu="NVIDIA RTX 4000", unread=True)),
        ([], Hardware()),
    ],
)
def test_several_cards_are_one_pool(cards, expected) -> None:
    assert hardware.pool(cards) == expected


def test_a_windows_adapter_is_chosen_by_dedicated_memory() -> None:
    adapters = [
        ("Intel(R) UHD Graphics 770", 1 * GB),
        ("AMD Radeon RX 7800 XT", 16 * GB),
        ("Microsoft Basic Display Adapter", 0),
    ]
    assert hardware.pick_adapter(adapters) == ("AMD Radeon RX 7800 XT", 16 * GB)
    # Integrated graphics borrow system memory: the name is worth showing, the number is not
    # memory a model can have to itself.
    assert hardware.pick_adapter([("Intel(R) UHD Graphics 770", 1 * GB)]) == (
        "Intel(R) UHD Graphics 770",
        0,
    )
    assert hardware.pick_adapter([]) == ("", 0)


@pytest.mark.parametrize(
    ("name", "gigabytes", "expected"),
    [
        # Ollama leaves graphics inside the processor alone, however much memory the firmware
        # reserved for them (0.40: "dropping integrated GPU").
        ("AMD Radeon(TM) Graphics", 4, Hardware(gpu="AMD Radeon(TM) Graphics")),
        ("AMD Radeon 780M Graphics", 8, Hardware(gpu="AMD Radeon 780M Graphics")),
        ("AMD Radeon(TM) RX Vega 11 Graphics", 2, None),
        ("AMD Radeon(TM) R7 Graphics", 2, None),
        ("Intel(R) Arc(TM) Graphics", 0, None),
        ("Intel(R) Arc(TM) 140V GPU (16GB)", 8, None),
        ("Intel(R) Arc(TM) B390 GPU", 8, None),
        ("Qualcomm(R) Adreno(TM) X1-85 GPU", 0, None),
        # Except this one, which is the fast part of its computer.
        ("AMD Radeon(TM) 8060S Graphics", 96, True),
        ("Intel(R) Arc(TM) B580 Graphics", 12, True),
        ("Intel(R) Arc(TM) A770 Graphics", 16, True),
        ("AMD Radeon RX Vega 64", 8, True),
        ("AMD Radeon (TM) R9 390 Series", 8, True),
        ("AMD Radeon RX 7600M XT", 8, True),
        # A card whose driver didn't write its memory down isn't "no card".
        ("AMD Radeon RX 7800 XT", 0, Hardware(gpu="AMD Radeon RX 7800 XT", unread=True)),
        (
            "Radeon (TM) RX 480 Graphics",
            0,
            Hardware(gpu="Radeon (TM) RX 480 Graphics", unread=True),
        ),
        ("NVIDIA GeForce RTX 4070", 0, Hardware(gpu="NVIDIA GeForce RTX 4070", unread=True)),
    ],
)
def test_graphics_inside_the_processor_are_not_a_card(name, gigabytes, expected) -> None:
    if expected is True:
        expected = Hardware(gpu=name, vram=gigabytes * GB)
    expected = expected or Hardware(gpu=name)
    assert hardware.adapters([(name, gigabytes * GB)]) == expected


def test_a_card_is_found_behind_a_gap_in_windows_numbers(monkeypatch) -> None:
    # A new card gets the next free number, and the old one's goes with its driver: "0001" alone.
    keys = {
        "0001": {"DriverDesc": "AMD Radeon RX 9070 XT", "HardwareInformation.qwMemorySize": 16 * GB}
    }

    class Key(dict):
        __enter__ = lambda self: self  # noqa: E731
        __exit__ = lambda self, *_: None  # noqa: E731

    def opened(root, name):
        if root == "HKLM":
            return Key()
        if name not in keys:
            raise FileNotFoundError(2, "The system cannot find the file specified")
        return Key(keys[name])

    def value(key, name):
        if name not in key:
            raise FileNotFoundError(2, "The system cannot find the file specified")
        return key[name], 11

    winreg = SimpleNamespace(HKEY_LOCAL_MACHINE="HKLM", OpenKey=opened, QueryValueEx=value)
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    assert hardware._windows_adapters() == [("AMD Radeon RX 9070 XT", 16 * GB)]


def test_detection_never_raises(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise OSError("no such thing")

    monkeypatch.setattr(hardware, "_read_ram", boom)
    monkeypatch.setattr(hardware, "_read_gpu", boom)
    hw = hardware.detect(refresh=True)
    assert hw.ram == 0 and hw.vram == 0
    hardware.detect(refresh=True)  # leave the cache honest for other tests


def test_a_graphics_card_that_takes_its_time_is_found_all_the_same(monkeypatch) -> None:
    # nvidia-smi took 9 s. "Without a graphics card, models up to about 4.5 GB run well here", said
    # a computer with an RTX 5080 until the app was restarted.
    answers = threading.Event()

    def run(command, patience=4.0):
        if patience < 10:
            return None
        assert answers.wait(20)
        return "NVIDIA GeForce RTX 5080, 16303\n"

    monkeypatch.setattr(hardware, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(hardware.shutil, "which", os.path.abspath)
    monkeypatch.setattr(hardware, "_linux_cards", lambda: [])
    monkeypatch.setattr(hardware, "_run", run)
    hw = hardware.detect(refresh=True)
    assert hw.unread and "graphics memory unknown" in hardware.describe(hw)["facts"]
    assert hardware.verdict(replace(hw, ram=64 * GB), 12 * GB)["fit"] == "unknown"
    answers.set()
    deadline = time.monotonic() + 20
    while hardware.detect().unread:
        assert time.monotonic() < deadline, "it was never asked again"
        time.sleep(0.01)
    found = hardware.detect()
    assert (found.gpu, found.vram, found.ram) == (
        "NVIDIA GeForce RTX 5080",
        16303 * 1024**2,
        hw.ram,
    )
    monkeypatch.undo()
    hardware.detect(refresh=True)  # leave the cache honest for other tests


# -- will it run --------------------------------------------------------------------------------

OWNER = Hardware(ram=63 * GB, gpu="NVIDIA GeForce RTX 5080", vram=int(15.9 * GB))
LAPTOP_16 = Hardware(ram=int(15.7 * GB), gpu="Intel(R) Iris(R) Xe Graphics")
AMD_PC = Hardware(ram=32 * GB, gpu="AMD Radeon RX 7800 XT", vram=16 * GB)
MAC_64 = Hardware(ram=64 * GB, gpu="Apple M4 Max", unified=True)
TWO_CARDS = Hardware(ram=64 * GB, gpu="2 × NVIDIA GeForce RTX 3090", vram=48 * GB, cards=2)
UNREAD = Hardware(ram=32 * GB, gpu="AMD Radeon RX 7800 XT", unread=True)

COMPUTERS = {
    "owner": OWNER,
    "gaming": GAMING_PC,
    "laptop16": LAPTOP_16,
    "laptop8": OFFICE_LAPTOP,
    "mac16": MACBOOK,
    "mac64": MAC_64,
    "two cards": TWO_CARDS,
    "amd": AMD_PC,
    "unread": UNREAD,
    "unknown": UNKNOWN,
}

# The kinds of model there are, by what Hugging Face or Ollama says about them.
QWEN4 = {"name": "unsloth/Qwen4-35B-A3B-GGUF", "architecture": "qwen4exp"}
GEMMA_31B = {"name": "unsloth/gemma-4-31B-it-GGUF", "architecture": "gemma4"}
QWEN3 = {"name": "Qwen/Qwen3-14B-GGUF", "architecture": "qwen3"}
QWEN35 = {"name": "qwen3.5:9b", "architecture": "qwen35"}
LLAMA = {"name": "bartowski/Llama-3.3-70B-Instruct-GGUF", "architecture": "llama"}
GPT_OSS = {"name": "gpt-oss:20b", "architecture": "gptoss"}
DEEPSEEK = {"name": "unsloth/DeepSeek-V4.1-Flash-GGUF", "architecture": "deepseek41"}
LING = {"name": "inclusionAI/Ling-mini-2.0-GGUF", "architecture": "bailingmoe2"}
KINDS = (QWEN4, GEMMA_31B, QWEN3, QWEN35, LLAMA, GPT_OSS, DEEPSEEK, LING, {})


def _gb(size: float) -> int:
    return int(size * 1e9)  # as file sizes are counted


@pytest.mark.parametrize(
    ("computer", "model", "size", "expected"),
    [
        # Mete's PC. The labels of one repository contradicted each other (M5): 26.8 to 48.6 GB
        # "Runs slowly", 55.9 GB "Should run", 105 GB "Might run".
        ("owner", QWEN4, 26.8, "good"),
        ("owner", QWEN4, 48.6, "good"),
        ("owner", QWEN4, 55.9, "slow"),
        ("owner", QWEN4, 105, "no"),
        ("owner", DEEPSEEK, 217, "no"),
        # "Runs well" for 20 GB that all have to work for every word, on a 16 GB card (M6).
        ("owner", GEMMA_31B, 20.2, "slow"),
        ("owner", QWEN3, 9.3, "good"),
        ("owner", LLAMA, 42.5, "slow"),
        ("owner", LLAMA, 75, "no"),
        ("owner", GPT_OSS, 13.8, "good"),
        # The number behind "moe" says which of them it is, and only the kind tells here.
        ("owner", LING, 17.3, "good"),
        ("gaming", QWEN35, 6.6, "good"),
        ("gaming", QWEN3, 9.3, "slow"),
        ("gaming", GPT_OSS, 13.8, "good"),
        ("amd", QWEN3, 9.3, "good"),
        ("amd", GEMMA_31B, 20.2, "slow"),
        # No card: only what is small, or uses a small part of itself, answers quickly.
        ("laptop16", QWEN35, 3.4, "good"),
        ("laptop16", QWEN35, 6.6, "slow"),
        ("laptop16", QWEN3, 5.2, "slow"),
        ("laptop16", GPT_OSS, 13.8, "no"),
        ("laptop8", QWEN35, 2.7, "good"),
        ("laptop8", QWEN35, 3.4, "slow"),
        ("laptop8", QWEN35, 6.6, "no"),
        # Apple silicon shares its memory with the graphics.
        ("mac16", QWEN35, 6.6, "good"),
        ("mac16", GPT_OSS, 13.8, "no"),
        ("mac64", QWEN4, 36, "good"),
        ("mac64", LLAMA, 42.5, "slow"),
        # Ollama spreads a model over all cards.
        ("two cards", QWEN3, 20, "good"),
        ("two cards", LLAMA, 75, "slow"),
        # A card is there, but its memory couldn't be read: only what doesn't depend on it is said.
        ("unread", QWEN35, 3.4, "good"),
        ("unread", QWEN3, 9.3, "unknown"),
        ("unread", LLAMA, 75, "no"),
        ("unknown", QWEN35, 3.4, "unknown"),
        ("unknown", LLAMA, 400, "unknown"),
    ],
)
def test_the_label_is_true_for_this_kind_of_model(computer, model, size, expected) -> None:
    verdict = hardware.verdict(COMPUTERS[computer], _gb(size), **model)
    assert verdict["fit"] == expected, verdict["fit_note"]
    # One plain sentence says why, and it isn't about a card nobody has.
    assert len(verdict["fit_note"]) > 20 and not verdict["fit_note"].endswith(".")
    if not COMPUTERS[computer].vram and computer != "unread":
        assert "your graphics card" not in verdict["fit_note"]


def test_a_bigger_file_never_has_the_better_label() -> None:
    order = {"good": 0, "slow": 1, "unknown": 1.5, "no": 2}
    for (label, hw), model in itertools.product(COMPUTERS.items(), KINDS):
        for context in (2048, 32768, 262144):
            sizes = [int(0.05e9 * 1.07**n) for n in range(140)]
            fits = [hardware.fit(hw, s, context=context, **model) for s in sizes]
            assert fits == sorted(fits, key=order.__getitem__), (label, model, context)


def test_more_memory_or_a_card_never_makes_a_computer_look_worse() -> None:
    order = {"good": 0, "slow": 1, "no": 2}
    for model, tenths in itertools.product(KINDS, range(3, 1200, 7)):
        size = _gb(tenths / 10)
        for ram in (8, 16, 32, 64):
            seen = [
                hardware.fit(Hardware(ram=ram * GB, vram=vram * GB, cards=cards), size, **model)
                for vram, cards in ((0, 1), (2, 1), (4, 1), (8, 1), (16, 1), (24, 2), (48, 2))
            ]
            assert seen == sorted(seen, key=order.__getitem__, reverse=True), (model, size, ram)
            more = hardware.fit(Hardware(ram=2 * ram * GB), size, **model)
            assert order[more] <= order[seen[0]]


def test_the_conversation_counts_at_the_size_the_app_asks_for() -> None:
    # Ollama sets the whole context aside when it loads a model: Qwen3 0.6B, a file of 0.4 GB,
    # takes 0.7 GB with 2K tokens and 4.3 GB with 32K (0.40.25).
    small = {"name": "Qwen/Qwen3-0.6B-GGUF", "architecture": "qwen3"}
    assert hardware.needed(_gb(0.4), context=2048, **small) < _gb(1.1)
    assert _gb(3.8) < hardware.needed(_gb(0.4), context=32768, **small) < _gb(4.8)
    llama = {"name": "llama3.2:3b", "architecture": "llama"}
    assert hardware.fit(OFFICE_LAPTOP, _gb(2.0), context=8192, **llama) == "good"
    verdict = hardware.verdict(OFFICE_LAPTOP, _gb(2.0), context=32768, **llama)
    # A 2 GB file on 8 GB: "too big" alone would be a riddle.
    assert verdict["fit"] == "no" and "context length of 32K" in verdict["fit_note"]
    card = hardware.verdict(Hardware(ram=32 * GB, gpu="Card", vram=8 * GB), _gb(5.2), **QWEN3)
    assert card["fit"] == "slow" and "context length of 32K" in card["fit_note"]
    # A model that can't take that much doesn't get it.
    assert hardware.fit(OFFICE_LAPTOP, _gb(2.0), context=32768, longest=8192, **llama) == "good"
    assert hardware.DEFAULT_CONTEXT == tuning.AUTO_CONTEXT


def test_the_note_says_why() -> None:
    def note(hw, size, model):
        return hardware.verdict(hw, _gb(size), **model)["fit_note"]

    assert note(OWNER, 9.3, QWEN3) == "Fits your graphics card"
    assert note(TWO_CARDS, 9.3, QWEN3) == "Fits your graphics cards"
    assert note(MACBOOK, 4.9, QWEN35) == "Fits this computer's memory"
    assert "only a small part of it works at a time" in note(OWNER, 36, QWEN4)
    assert note(OWNER, 20.2, GEMMA_31B) == (
        "Bigger than your graphics card, so part of it runs from memory and replies are slow"
    )
    assert note(OWNER, 217, DEEPSEEK).startswith("Needs about 2")
    assert "63 GB of memory and 16 GB on the graphics card" in note(OWNER, 217, DEEPSEEK)
    assert "8 GB of memory" in note(OFFICE_LAPTOP, 20, QWEN35)
    assert "couldn't be read" in note(UNREAD, 9.3, QWEN3)
    assert "couldn't be read" in note(UNKNOWN, 9.3, QWEN3)
    assert note(OWNER, 0, QWEN3) == "Its size isn't known, so whether it fits isn't known"
    # 6.6 GB is less than 8, so "bigger than your graphics card" would read as a mistake.
    card = Hardware(ram=16 * GB, gpu="NVIDIA GeForce RTX 4060", vram=8 * GB)
    assert note(card, 6.6, QWEN35).startswith("With a context length of 32K it needs about 8 GB")
    assert note(card, 9.3, QWEN3).startswith("Bigger than your graphics card")


def test_the_same_model_has_one_label_however_it_is_named() -> None:
    # Ollama's lists have a name and a family, Hugging Face a repository and an architecture.
    for hw, size in itertools.product(COMPUTERS.values(), (17, 24, 36, 50, 60)):
        for names in (
            (("qwen3.5:35b", "qwen35moe"), ("unsloth/Qwen3.5-35B-A3B-GGUF", "")),
            (("gemma4:26b", "gemma4"), ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma4")),
            (("gpt-oss:120b", "gptoss"), ("unsloth/gpt-oss-120b-GGUF", "gpt-oss")),
            (("mixtral:8x7b", "llama"), ("TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF", "")),
        ):
            labels = {
                hardware.fit(hw, _gb(size), name=name, architecture=arch) for name, arch in names
            }
            assert len(labels) == 1, (names, size, hw)


@pytest.mark.parametrize(
    "name, kind, size, fit",
    [
        ("ggml-org/Clef-2-GGUF", "clef2", 34, "good"),
        ("Aleph-Alpha/Kolibri-1.1-GGUF", "kolibri1", 45, "good"),
        ("KRAFTON/Raon-1-mini-gguf", "raon1", 18, "good"),
        ("aj9o9/Ling-3.0-flash-GGUF", "bailing-hybrid", 48, "good"),
        ("ggml-org/LongCat-Flash-Lite-GGUF", "longcat-flash-ngram", 42, "good"),
        # Their small siblings use all of themselves.
        ("ggml-org/Clef-GGUF", "clef", 27, "slow"),
        ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "muse-glimmer", 27, "slow"),
    ],
)
def test_a_mixture_is_known_by_its_kind_where_its_name_says_nothing(name, kind, size, fit) -> None:
    # Dec 2026: "Runs slowly" stood at models that a gaming PC runs well.
    assert hardware.fit(OWNER, _gb(size), name=name, architecture=kind) == fit


def test_an_unreadable_machine_is_not_guessed_at() -> None:
    assert hardware.fit(UNKNOWN, 5 * GB) == "unknown"
    assert hardware.fit(GAMING_PC, 0) == "unknown"
    assert hardware.describe(UNKNOWN)["known"] is False
    # What fits the card is known to run well, whatever else there is.
    assert hardware.fit(Hardware(vram=16 * GB, gpu="Card"), 5 * GB) == "good"
    assert hardware.fit(Hardware(vram=16 * GB, gpu="Card"), 40 * GB) == "unknown"
    # A load was said to wait for the program that has the other model, "beyond doubt".
    assert not hardware.no_room_beside(UNKNOWN, 5 * GB, [(4 * GB, 0)])
    assert hardware.no_room_beside(OFFICE_LAPTOP, 5 * GB, [(4 * GB, 0)])


def test_the_summary_says_what_was_found() -> None:
    described = hardware.describe(GAMING_PC)
    assert described["known"] is True
    assert described["facts"] == [
        "32 GB memory",
        "NVIDIA GeForce RTX 4070",
        "12 GB graphics memory",
    ]
    assert hardware.describe(OFFICE_LAPTOP)["facts"] == ["8 GB memory", "Intel(R) UHD Graphics"]
    # 15.7 GB of usable memory is a "16 GB" machine to the person who bought it.
    assert hardware.describe(Hardware(ram=int(15.7 * GB)))["facts"] == ["16 GB memory"]
    assert hardware.describe(UNREAD)["facts"] == [
        "32 GB memory",
        "AMD Radeon RX 7800 XT",
        "graphics memory unknown",
    ]


def test_the_sentence_on_the_first_tab_is_true_by_the_same_rule() -> None:
    # "Models up to about 26.1 GB run well here" was half of the system memory, beside a card of 16.
    for hw, context in itertools.product(COMPUTERS.values(), (8192, 32768)):
        told = hardware.describe(hw, context)
        for key, kind in (
            ("comfortable", {}),
            ("comfortable_mixture", {"name": "x-30B-A3B"}),
        ):
            size = told[key]
            if size:
                assert hardware.fit(hw, size, context=context, **kind) == "good"
                assert hardware.fit(hw, int(size * 1.02), context=context, **kind) != "good"
    assert _gb(8) < hardware.describe(OWNER)["comfortable"] < _gb(11)
    assert _gb(45) < hardware.describe(OWNER)["comfortable_mixture"] < _gb(60)
    assert "about 9" in hardware.describe(OWNER)["summary"]
    # "some kinds up to 55 GB" stood above five cards that were all of that kind, and left it to the
    # reader to find out which one it is.
    assert hardware.describe(OWNER)["summary"].endswith(", mixture-of-experts models up to 55 GB")
    # Without a graphics card it is another kind that may be larger, and that one has no name.
    small = hardware.describe(Hardware(ram=8 * GB))
    assert small["comfortable_lean"] > small["comfortable_mixture"]
    assert small["summary"].endswith(" run well here, some up to 2.9 GB")
    assert hardware.describe(UNKNOWN)["summary"] == "This computer's memory couldn't be read"


def test_models_on_another_computer_are_not_judged_by_this_one() -> None:
    there = Hardware(elsewhere=True)
    verdict = hardware.verdict(there, 5 * GB)
    assert verdict["fit"] == "unknown" and "another computer" in verdict["fit_note"]
    assert "another computer" in hardware.describe(there)["summary"]


# -- what to recommend --------------------------------------------------------------------------


BIG_CARD = Hardware(ram=64 * GB, gpu="NVIDIA GeForce RTX 4090", vram=24 * GB)
MAC_128 = Hardware(ram=128 * GB, gpu="Apple M4 Max", unified=True)


def _picks(hw: Hardware, have: Iterable[dict] = ()) -> dict[str, dict]:
    picks = model_hub.recommend(hw, have=have)
    assert len({p["role"] for p in picks}) == len({p["model"] for p in picks}) == len(picks)
    return {p["role"]: p for p in picks}


@pytest.mark.parametrize("hw", [h for h in COMPUTERS.values() if h.ram] + [BIG_CARD, MAC_128])
def test_picks_are_models_this_machine_runs_well(hw: Hardware) -> None:
    picks = _picks(hw)
    assert next(iter(picks)) == "best"
    assert all(p["fit"] == "good" and p["fit_note"] and p["why"] for p in picks.values())
    # Nothing that can't hold a conversation or use the assistant's tools.
    assert all("tools" in p["caps"] for p in picks.values())
    if "alt" in picks:
        # Another size of the same family is no second opinion.
        maker, other = (re.match("[a-z]+", picks[r]["model"])[0] for r in ("best", "alt"))
        assert maker != other


def test_a_computer_too_small_for_any_model_is_offered_none() -> None:
    assert model_hub.recommend(Hardware(ram=4 * GB)) == []


def test_a_better_computer_is_offered_a_more_capable_model() -> None:
    # It went by the number of parameters, and led with a dense 31B that ran at 3 words a second.
    order = [model_hub._BEST.index(_picks(hw)["best"]["model"]) for hw in (OWNER, MACBOOK)]
    assert order == sorted(order) and len(set(order)) == 2
    assert _picks(OFFICE_LAPTOP)["best"]["size"] < 3e9


def test_the_quicker_pick_is_quicker_than_the_best_one() -> None:
    # The owner's best one works from memory as well, so what fits the graphics card is quicker.
    best, fast = (_picks(OWNER)[role] for role in ("best", "fast"))
    assert best["size"] > OWNER.vram > fast["size"]
    assert fast["fit_note"] == "Fits your graphics card"
    # Where the best one fits the card as well, only one that has much less to do is quicker.
    best, fast = (_picks(BIG_CARD)[role] for role in ("best", "fast"))
    assert best["fit_note"] == fast["fit_note"] == "Fits your graphics card"
    assert not hardware.is_mixture(best["model"], "") and hardware.is_mixture(fast["model"], "")


def test_a_better_model_that_takes_patience_is_not_the_first_suggestion() -> None:
    picks = _picks(BIG_CARD)
    # 58 GB, of which two thirds are read from memory: worth offering, not worth starting with.
    assert picks["best"]["size"] < 24e9 < 40e9 < picks["big"]["size"]
    assert "a minute or more to load" in picks["big"]["why"]
    # With 128 GB for models it is the best one and nothing special.
    apple = _picks(MAC_128)
    assert apple["best"]["model"] == picks["big"]["model"] and "big" not in apple


def test_a_long_load_is_said_of_whatever_takes_one() -> None:
    # The 22 GB one said "Loading it can take a minute or more", the 36 GB one above it nothing,
    # and both "Runs well".
    best = _picks(OWNER)["best"]
    assert best["size"] > 30e9 and "a minute or more to load, and then" in best["why"]
    big = local_models.big_picks(OWNER, 2)
    assert {p["size"] > 30e9: "minute" in p["why"] for p in big} == {True: True, False: False}
    assert "minute" not in _picks(GAMING_PC)["best"]["why"]


def test_a_model_for_code_is_offered_where_there_is_a_good_one() -> None:
    assert _picks(OWNER)["code"]["desc"] and _picks(BIG_CARD)["code"]["desc"]
    # The coding models for an 8 GB laptop are from 2024, and today's general ones beat them.
    assert "code" not in _picks(OFFICE_LAPTOP)


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("qwen4:35b-a3b", ("qwen4", "35b")),
        ("qwen4:35b-a3b-q4_K_M", ("qwen4", "35b")),
        ("hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", ("qwen4", "35b")),
        ("magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Q4/Qwen4-35B-A3B-Q4_K_M.gguf", ("qwen4", "35b")),
        ("magnitude:local:Qwen4-35B-A3B-UD-Q4_K_M:ab12", ("qwen4", "35b")),
        ("Qwen4 35B A3B", ("qwen4", "35b")),
        ("hf.co/bartowski/google_gemma-4-31B-it-GGUF:Q4_K_M", ("gemma4", "31b")),
        ("gemma4:31b-it-qat", ("gemma4", "31b")),
        ("gemma4:latest", ("gemma4", "")),
        ("nemotron-3.5-bolt:74b-a9b-iq2", ("nemotron35bolt", "74b")),
        (
            "magnitude:hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/x.gguf",
            ("nemotron35bolt", "74b"),
        ),
        ("hf.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M", ("devstralsmall2", "24b")),
        # Another model, though it began as this one.
        ("huihui_ai/qwen3.5-abliterated:9b", ("qwen35abliterated", "9b")),
        ("gpt-oss:20b-cloud", ("gptosscloud", "20b")),
        ("", ("", "")),
    ],
)
def test_one_model_is_known_under_all_its_names(name: str, model: tuple[str, str]) -> None:
    assert model_hub.identity(name) == model


def test_the_rows_of_every_list_say_which_model_they_are() -> None:
    # The first thing Hugging Face offered Mete for "qwen" was the model he has from Ollama.
    which = model_hub.which_model
    everywhere = ["qwen4:35b-a3b", "hf.co/unsloth/Qwen4-35B-A3B-GGUF", "qwen4:35b-a3b-q8_0"]
    assert {which(name) for name in everywhere} == {"qwen4 35b"}
    (family,) = (m for m in model_hub.search_library("qwen4") if m["name"] == "qwen4")
    assert set(family["identities"].values()) == {"qwen4 35b"}
    # Its size tells which one "latest" is, where the library knows the family.
    assert which("gemma4:latest", 8_000_000_000) == which("gemma4:12b")
    assert which("somebodys-own:latest", 8_000_000_000) == "somebodysown"
    # What was changed, and what runs on Ollama's servers, are others.
    assert which("hf.co/x/Qwen4-35B-A3B-abliterated-GGUF") != "qwen4 35b" != which("qwen4:cloud")


@pytest.mark.parametrize(
    "name",
    [
        "qwen4:35b-a3b",
        "qwen4:latest",
        "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M.gguf",
    ],
)
def test_a_model_that_is_here_already_is_not_suggested(name: str) -> None:
    # The first tab offered the owner the 35 GB file he was chatting with, because the other
    # engine would have run it as well.
    assert _picks(OWNER)["best"]["family"] == "qwen4" and not _picks(OWNER)["best"]["have"]
    picks = _picks(OWNER, [{"name": name, "size": 36_000_000_000}])
    assert picks["best"]["have"] == name
    assert not any(p["have"] for role, p in picks.items() if role != "best")


def test_the_second_opinion_is_one_you_do_not_have() -> None:
    first = _picks(OWNER)["alt"]["model"]
    second = _picks(OWNER, [{"name": first}])["alt"]
    assert second["model"] != first and not second["have"]


def test_a_changed_model_does_not_stand_in_for_the_real_one() -> None:
    picks = _picks(OWNER, [{"name": "someone/qwen4-abliterated:35b", "size": 36 * GB}])
    assert not any(p["have"] for p in picks.values())
    # Nor does another size of the same family.
    assert not _picks(OWNER, [{"name": "qwen3.5:4b", "size": 3 * GB}])["fast"]["have"]


def test_an_unreadable_machine_still_gets_a_safe_start() -> None:
    picks = model_hub.recommend(UNKNOWN)
    assert picks and all(p["fit"] == "unknown" for p in picks)
    # With nothing known, nothing above what an 8 GB laptop could load is suggested.
    assert all(p["size"] <= 3 * GB for p in picks)


def test_every_pick_is_a_tag_from_the_curated_library() -> None:
    known = {
        f"{entry['name']}:{size}" for entry in model_hub.OLLAMA_LIBRARY for size in entry["sizes"]
    }
    for hw in (GAMING_PC, OFFICE_LAPTOP, MACBOOK, UNKNOWN):
        assert {p["model"] for p in model_hub.recommend(hw)} <= known


def test_the_quant_recommended_is_the_best_one_that_fits() -> None:
    quants = [
        {"quant": "Q2_K", "size": 2 * GB, "model": "hf.co/a/b:Q2_K"},
        {"quant": "Q4_K_M", "size": int(4.7 * GB), "model": "hf.co/a/b:Q4_K_M"},
        {"quant": "Q8_0", "size": 8 * GB, "model": "hf.co/a/b:Q8_0"},
    ]
    info = {"repo": "a/b", "quants": quants, "recommended": "hf.co/a/b:Q4_K_M"}
    on_gaming = model_hub.fit_quants(info, GAMING_PC, architecture="qwen35")
    assert on_gaming["recommended"] == "hf.co/a/b:Q4_K_M"
    assert [q["fit"] for q in on_gaming["quants"]] == ["good", "good", "good"]
    assert all(q["fit_note"] == "Fits your graphics card" for q in on_gaming["quants"])
    on_laptop = model_hub.fit_quants(info, OFFICE_LAPTOP, architecture="qwen35")
    # Q4_K_M would not load in 8 GB without a graphics card, so the default moves down.
    assert on_laptop["recommended"] == "hf.co/a/b:Q2_K"
    assert [q["fit"] for q in on_laptop["quants"]] == ["good", "no", "no"]
    # The cached listing is shared between requests and must not be written to.
    assert "fit" not in quants[0] and info["recommended"] == "hf.co/a/b:Q4_K_M"


def _recommended(hw: Hardware, sizes: dict[str, float], **model) -> str:
    """The label of the file recommended among *sizes*, in GB."""
    quants = [
        {"quant": q, "label": q, "size": int(gb * 1e9), "model": f"hf.co/a/b:{q}"}
        for q, gb in sizes.items()
    ]
    info = {"repo": "a/b", "quants": quants, "recommended": ""}
    return model_hub.fit_quants(info, hw, **model)["recommended"].partition(":")[2]


def test_nothing_is_recommended_when_nothing_fits() -> None:
    # DeepSeek R1 on a laptop: the smallest file, 140 GB, had the "Recommended" on it.
    sizes = {"UD-IQ1_S": 140, "Q4_K_M": 404}
    for hw in (OWNER, OFFICE_LAPTOP, MACBOOK):
        assert _recommended(hw, sizes, architecture="deepseek2") == ""
    # Unknown stays unknown, and then the usual choice is as good as any.
    assert _recommended(UNKNOWN, sizes, architecture="deepseek2") == "Q4_K_M"


def test_two_bits_are_the_last_resort() -> None:
    # Muse Glimmer 30B on the owner's 16 GB card: the 2-bit file led because it "runs well".
    muse = {"UD-Q2_K_XL": 12.0, "UD-IQ3_XXS": 11.5, "UD-IQ3_S": 12.5, "UD-Q4_K_XL": 15.7}
    assert _recommended(OWNER, muse, architecture="museglimmer") == "UD-IQ3_S"
    # Nothing between: better a good answer that takes its time.
    del muse["UD-IQ3_XXS"], muse["UD-IQ3_S"]
    assert _recommended(OWNER, muse, architecture="museglimmer") == "UD-Q4_K_XL"
    # And where only that fits, it is what this computer can do.
    assert _recommended(OWNER, {"IQ2_XXS": 51, "Q4_K_M": 87}, architecture="moe") == "IQ2_XXS"
    # Unless it is slow on top of it.
    assert _recommended(OWNER, {"IQ2_XXS": 24, "Q4_K_M": 87}, architecture="llama") == ""


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        # Four bits by any name before eight: twice the size, half the speed, hardly better.
        ({"IQ4_NL": 5, "Q8_0": 9, "F16": 12}, "IQ4_NL"),
        ({"MXFP4": 5, "Q8_0": 9}, "MXFP4"),
        ({"Q8_0": 1, "F16": 2, "F32": 4}, "Q8_0"),
        ({"Q3_K_M": 4, "Q5_K_M": 6}, "Q5_K_M"),
        # Trained in one or two bits: the 16-bit file is the same model, unpacked.
        ({"Q1_0": 1.2, "F16": 9}, "Q1_0"),
        # The plain one, and not the build for one maker's cards, though that is larger.
        ({"Q4_K_M-hip-optimized": 0.3, "Q4_K_M": 0.25}, "Q4_K_M"),
        # And one that everything can read before one that only some programs can.
        ({"NVFP4": 16.1, "IQ4_NL": 15.2, "Q8_0": 28}, "IQ4_NL"),
    ],
)
def test_the_usual_file_is_the_recommended_one(sizes: dict[str, float], expected: str) -> None:
    assert _recommended(TWO_CARDS, sizes, architecture="qwen35") == expected


def test_a_quant_that_cannot_be_downloaded_is_never_the_recommendation() -> None:
    # Dec 2026, a 32 GB Mac: the pick for a 35B repo was a two-file quant that nothing could
    # download then, so it failed the moment it was clicked. Whole sets of parts work now
    # (split_models); files that only share a label still can't be fetched.
    MAC_32 = Hardware(ram=32 * GB, gpu="Apple M3 Pro", vram=0, unified=True)
    quants = [
        {"quant": "Q3_K_M", "size": 16 * GB, "model": "hf.co/a/b:Q3_K_M", "downloadable": True},
        {"quant": "Q4_K_M", "size": 17 * GB, "model": "hf.co/a/b:Q4_K_M", "downloadable": False},
    ]
    info = {"repo": "a/b", "quants": quants, "recommended": "hf.co/a/b:Q4_K_M"}
    assert model_hub.fit_quants(info, MAC_32)["recommended"] == "hf.co/a/b:Q3_K_M"
    quants[1]["downloadable"] = True
    assert model_hub.fit_quants(info, MAC_32)["recommended"] == "hf.co/a/b:Q4_K_M"
    quants[1]["downloadable"] = False
    only_that = {"repo": "a/b", "quants": quants[1:], "recommended": "hf.co/a/b:Q4_K_M"}
    alone = model_hub.fit_quants(only_that, MAC_32)
    assert alone["recommended"] == ""
    # It said "Runs well" next to "Can't download".
    assert alone["quants"][0]["fit"] == "unknown"
    assert "Parts of it are missing" in alone["quants"][0]["fit_note"]


def test_a_quant_that_cannot_be_downloaded_offers_no_button() -> None:
    assert "cant:q.downloadable===false&&" in _JS
    row = _JS[_JS.index("function mbRenderChoices(") : _JS.index("function mbIsWanted(")]
    assert "(r.cant?'<span class=" in row and ":mbActionButton(" in row


# -- one row per model --------------------------------------------------------------------------


def _repo(repo_id: str, downloads: int = 0, base: str = "", **extra) -> dict:
    author, _, name = repo_id.partition("/")
    return {
        "id": repo_id,
        "author": author,
        "name": name,
        "downloads": downloads,
        "base": base,
        **extra,
    }


def test_reuploads_of_one_model_become_one_row() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("bartowski/Qwen2.5-7B-Instruct-GGUF", 900, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("Qwen/Qwen2.5-7B-Instruct-GGUF", 500, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("mradermacher/Qwen2.5-7B-Instruct-i1-GGUF", 50, "Qwen/Qwen2.5-7B-Instruct"),
            _repo("lmstudio-community/gemma-3-4b-it-GGUF", 70, "google/gemma-3-4b-it"),
        ]
    )
    assert [g["id"] for g in grouped] == [
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "lmstudio-community/gemma-3-4b-it-GGUF",
    ]
    # The model's own maker leads even when a re-upload has more downloads; the rest stay
    # reachable, most used first.
    assert [v["id"] for v in grouped[0]["variants"]] == [
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "mradermacher/Qwen2.5-7B-Instruct-i1-GGUF",
    ]
    assert grouped[1]["variants"] == []


def test_without_a_declared_base_the_name_groups_them() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("TheBloke/Mistral-7B-Instruct-v0.2-GGUF", 800),
            _repo("someone/mistral-7b-instruct-v0.2.Q4_K_M-GGUF", 5),
            _repo("QuantFactory/Mistral-7B-Instruct-v0.2-GGUF", 60),
        ]
    )
    assert len(grouped) == 1 and grouped[0]["id"] == "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
    assert len(grouped[0]["variants"]) == 2


def test_different_models_are_never_folded_together() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("a/Qwen2.5-7B-Instruct-GGUF", 9),
            _repo("a/Qwen2.5-14B-Instruct-GGUF", 8),
            _repo("a/Qwen2.5-Coder-7B-Instruct-GGUF", 7),
            # A fine-tune names the model it started from, but it is a different model.
            _repo(
                "b/Qwen2.5-7B-Instruct-abliterated-GGUF",
                6,
                "huihui/Qwen2.5-7B-Instruct-abliterated",
            ),
        ]
    )
    assert len(grouped) == 4 and all(g["variants"] == [] for g in grouped)


def test_a_changed_model_is_not_the_same_model_from_somebody_else() -> None:
    # "Other versions: the same model, packaged by someone else" listed uncensored and merged ones,
    # because those declare the original as what they were quantized from (Dec 2026).
    qwen = "Qwen/Qwen4-35B-A3B"
    grouped = model_hub.group_repos(
        [
            _repo("unsloth/Qwen4-35B-A3B-GGUF", 900, qwen),
            _repo("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", 800, qwen),
            _repo("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", 700, "unsloth/Qwen4-35B-A3B-GGUF"),
            _repo("synthetic0x/Qwen4-35B-A3B-Heretic-GGUF", 600, qwen),
            _repo("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", 500, qwen),
            _repo("LoyalAI/Underdog-Saluki-35B-1.0", 400, qwen),
            _repo("TernaryNet/T-Qwen4-35B-A3B-GGUF", 300, qwen),
            # These are the same: only the way they are packed is in the name.
            _repo("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", 90, qwen),
            _repo("bartowski/Qwen_Qwen4-35B-A3B-GGUF", 80, qwen),
            _repo("mudler/Qwen4-35B-A3B-APEX-MTP-GGUF", 70, "unsloth/Qwen4-35B-A3B-GGUF"),
            _repo("mradermacher/Qwen4-35B-A3B-i1-GGUF", 60, qwen),
            _repo("anybody/qwen4-35b-a3b-v2-iMatrix-NVFP4-24GB-gguf", 50, qwen),
        ]
    )
    assert [g["downloads"] for g in grouped] == [900, 800, 700, 600, 500, 400, 300]
    assert [v["downloads"] for v in grouped[0]["variants"]] == [90, 80, 70, 60, 50]


def test_two_changed_models_are_the_same_only_when_one_was_made_from_the_other() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", 9, "Qwen/Qwen4-35B-A3B"),
            _repo("OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF", 8, "Qwen/Qwen4-35B-A3B"),
            _repo(
                "mradermacher/Qwen4-35B-A3B-Uncensored-i1-GGUF",
                7,
                "OpenUncensored/Qwen4-35B-A3B-Uncensored",
            ),
        ]
    )
    assert [(g["downloads"], len(g["variants"])) for g in grouped] == [(9, 0), (8, 1)]


def test_one_model_under_two_names_is_one_row() -> None:
    # Meta's older name for it, and two that only say it by their own name.
    grouped = model_hub.group_repos(
        [
            _repo(
                "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                9,
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
            ),
            _repo("unsloth/Llama-3.1-8B-Instruct-GGUF", 8, "meta-llama/Llama-3.1-8B-Instruct"),
            _repo("a/Llama-3.1-8B-Instruct-bnb-4bit-GGUF", 7),
            _repo("b/llama3.1-8b-instruct.Q4_K_M-GGUF", 6),
            # The one it was made from only goes on with a text, and can't answer.
            _repo("c/Llama-3.1-8B-GGUF", 5, "meta-llama/Llama-3.1-8B"),
        ]
    )
    assert [(g["downloads"], len(g["variants"])) for g in grouped] == [(9, 3), (5, 0)]


def test_a_known_packagers_build_stands_for_the_others() -> None:
    # A stranger's was at the front, because it had been downloaded a little more.
    grouped = model_hub.group_repos(
        [
            _repo("ljingjing/deepseek-v4-gguf", 334, "deepseek-ai/DeepSeek-V4-Flash"),
            _repo("unsloth/DeepSeek-V4-Flash-GGUF", 310, "deepseek-ai/DeepSeek-V4-Flash"),
        ]
    )
    assert [g["id"] for g in grouped] == ["unsloth/DeepSeek-V4-Flash-GGUF"]


def test_a_model_called_after_who_trained_it_is_one_of_its_own() -> None:
    grouped = model_hub.group_repos(
        [
            _repo("bartowski/Llama-3.1-8B-GGUF", 9, "meta-llama/Llama-3.1-8B"),
            _repo("sam-llm-dev/Llama-3.1-8B-SAM-GGUF", 8, "meta-llama/Llama-3.1-8B"),
            # Files that go with it and how the original was kept don't make another model.
            _repo("magnitudedev/Llama-3.1-8B-GGUF", 7, "RadixArk/Llama-3.1-8B-Dflash2"),
            _repo("lmstudio-community/Llama-3.1-8B-GGUF", 6, "meta-llama/Llama-3.1-8B-INT4"),
        ]
    )
    assert [(g["downloads"], len(g["variants"])) for g in grouped] == [(9, 2), (8, 0)]


def test_a_build_nobody_can_download_does_not_stand_for_the_others() -> None:
    # A gated repository is refused to Ollama, which has no account there.
    grouped = model_hub.group_repos(
        [
            _repo("google/gemma-3-4b-it-GGUF", 9, "google/gemma-3-4b-it", gated=True),
            _repo("unsloth/gemma-3-4b-it-GGUF", 8, "google/gemma-3-4b-it"),
        ]
    )
    assert [g["id"] for g in grouped] == ["unsloth/gemma-3-4b-it-GGUF"]


def test_the_order_of_the_search_is_kept() -> None:
    grouped = model_hub.group_repos(
        [_repo("x/Zeta-GGUF", 1), _repo("x/Alpha-GGUF", 99), _repo("y/Zeta-GGUF", 2)]
    )
    assert [g["name"] for g in grouped] == ["Zeta-GGUF", "Alpha-GGUF"]


def test_the_base_model_is_read_from_the_hub_tags() -> None:
    summary = model_hub._repo_summary(
        {
            "id": "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "tags": [
                "gguf",
                "base_model:Qwen/Qwen2.5-7B-Instruct",
                "base_model:quantized:Qwen/Qwen2.5-7B-Instruct",
            ],
        }
    )
    assert summary is not None and summary["base"] == "Qwen/Qwen2.5-7B-Instruct"
    finetune = model_hub._repo_summary(
        {"id": "a/b-GGUF", "tags": ["base_model:finetune:Qwen/Qwen2.5-7B-Instruct"]}
    )
    # Only "this is a quantization of X" makes two repositories the same model.
    assert finetune is not None and finetune["base"] == ""


# -- the gateway and the page -------------------------------------------------------------------


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Iterator[Gateway]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: GAMING_PC)
    (tmp_path / "root").mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    yield Gateway(agent, {"gateway": {"port": 19516}}, port=19516)
    # What a search started in the background would go on with the real Hugging Face.
    for thread in threading.enumerate():
        if thread.name in ("cagentic-sizes", "cagentic-kinds"):
            thread.join(5)


def test_the_gateway_reports_the_machine_and_its_picks(gw) -> None:
    result = gw.model_recommendations()
    assert result["hardware"]["facts"][0] == "32 GB memory"
    assert result["picks"][0]["role"] == "best"
    assert "error" not in result


def test_search_results_arrive_grouped(gw, monkeypatch) -> None:
    monkeypatch.setattr(
        model_hub,
        "_hf_get",
        lambda path, params=None: [
            {"id": name, "downloads": n, "tags": ["base_model:quantized:microsoft/phi-4"]}
            for name, n in (("a/Phi-4-GGUF", 9), ("b/phi-4-GGUF", 3))
        ],
    )
    results = gw.hub_search("phi", "trending")["results"]
    assert len(results) == 1 and [v["id"] for v in results[0]["variants"]] == ["b/phi-4-GGUF"]


def _dory(monkeypatch) -> None:
    """A search that finds two models of a new kind, one of them a mixture of experts."""
    read = {"total": 4e9, "totalFileSize": 8e9}
    found = [
        {
            "id": f"nvidia/{name}-GGUF",
            "downloads": 9,
            "gguf": {**read, "architecture": kind, "context_length": 4096, "bos_token": "<s>"},
            "siblings": [{"rfilename": f"{name}-BF16.gguf"}],
            "pipeline_tag": "text-generation",
        }
        for name, kind in (("Dory2.0-4B", "dory2"), ("Qwen4-4B-A1B", "qwen4exp"))
    ]
    monkeypatch.setattr(model_hub, "_hf_get", lambda path, params=None: found)
    monkeypatch.setattr(ollama_support, "_probe", lambda client, kind: kind == "llama")


def _said(gw) -> dict[str, str]:
    results = gw.hub_search("", "trending")["results"]
    return {row["name"]: row["unsupported"] for row in results}


def _asked(gw) -> dict[str, str]:
    """The same once Ollama has said what it can run, which the page looks for a moment later."""
    deadline = time.monotonic() + 5
    while gw.hub_search("", "trending")["asking"]:
        assert time.monotonic() < deadline, "it never said"
        time.sleep(0.01)
    return _said(gw)


def test_a_search_marks_the_kinds_of_model_this_ollama_cannot_run(gw, monkeypatch) -> None:
    # NVIDIA's Dory2.0 was sixth in Trending, and looked like any other until it was opened.
    _dory(monkeypatch)
    version = [0, 40, 25]
    monkeypatch.setattr(OllamaClient, "version", lambda self: tuple(version))
    asked: list[str] = []

    def probe(client, kind):
        asked.append(kind)
        return version[1] > 40

    monkeypatch.setattr(ollama_support, "_probe", probe)
    first = gw.hub_search("", "trending")
    assert first["asking"] and {row["unsupported"] for row in first["results"]} == {""}
    marked = _asked(gw)
    assert "can't run this model yet" in marked["Dory2.0-4B-GGUF"]
    assert marked["Qwen4-4B-A1B-GGUF"] == ""  # Magnitude may
    assert _asked(gw) == marked and asked == ["dory2"]  # once is enough
    # An update can bring support, so it is asked again after one.
    version[1] = 41
    assert set(_asked(gw).values()) == {""} and asked == ["dory2"] * 2


@pytest.mark.parametrize("needed", ["reply", "load"])
def test_nothing_is_asked_about_a_list_while_somebody_needs_ollama(gw, monkeypatch, needed) -> None:
    _dory(monkeypatch)
    monkeypatch.setattr(OllamaClient, "version", lambda self: (0, 40, 25))
    asked: list[str] = []
    monkeypatch.setattr(ollama_support, "_probe", lambda client, kind: asked.append(kind) or False)
    status = {"models": [{"state": "loading"}] if needed == "load" else []}
    monkeypatch.setattr(gw.model_memory, "status", lambda wait=True: status)
    if needed == "reply":
        gw._turn_lock.acquire()
    for _ in range(5):
        assert gw.hub_search("", "trending")["asking"]  # there is something to know yet
        time.sleep(0.02)
    assert asked == []
    status["models"] = []
    if needed == "reply":
        gw._turn_lock.release()
    assert "can't run" in _asked(gw)["Dory2.0-4B-GGUF"]


def test_a_question_without_a_clear_answer_is_not_repeated_at_once(gw, monkeypatch) -> None:
    _dory(monkeypatch)
    monkeypatch.setattr(OllamaClient, "version", lambda self: (0, 40, 25))
    asked: list[str] = []
    monkeypatch.setattr(ollama_support, "_probe", lambda client, kind: asked.append(kind))
    assert set(_asked(gw).values()) == {""}
    assert not gw.hub_search("", "trending")["asking"] and asked == ["dory2"]


def _without_sizes(monkeypatch, lists: dict[str, list[int]], asked: list[str]) -> None:
    """A search whose rows don't say how big their files are; *lists* has that, in GB. For a 0
    Hugging Face takes no more questions."""
    read = {"architecture": "deepseek4", "context_length": 4096, "bos_token": "<s>"}
    rows = [
        {
            "id": repo,
            "downloads": 9,
            "gguf": read,
            "siblings": [{"rfilename": f"x-Q{4 + 4 * n}_K.gguf"} for n in range(len(sizes))],
            "pipeline_tag": "text-generation",
        }
        for repo, sizes in lists.items()
    ]

    def answer(path, params=None):
        repo = path.removeprefix("/models/").removesuffix("/tree/main")
        if repo not in lists:
            return rows
        asked.append(repo)
        if not lists[repo][0]:
            raise model_hub.HubError("Hugging Face has had too many requests.")
        return [
            {"type": "file", "path": f"x-Q{4 + 4 * n}_K.gguf", "size": size * 10**9}
            for n, size in enumerate(lists[repo])
        ]

    monkeypatch.setattr(model_hub, "_cache", {})
    monkeypatch.setattr(model_hub, "_smallest", {})
    monkeypatch.setattr(model_hub, "_hf_get", answer)


def _fits(gw) -> dict[str, str]:
    deadline = time.monotonic() + 5
    while (found := gw.hub_search("", "trending"))["asking"]:
        assert time.monotonic() < deadline, "it never said"
        time.sleep(0.01)
    return {row["id"]: row["fit_note"] for row in found["results"] if row["fit"] == "no"}


def test_a_row_says_that_nothing_in_it_fits_before_it_is_opened(gw, monkeypatch) -> None:
    """Eighth and ninth in Trending were models that begin at 105 GB. Neither their names nor what
    a search says gives a size, so they looked like all the others until somebody opened them."""
    asked: list[str] = []
    lists = {"a/Flash-GGUF": [105, 140], "a/Lite-GGUF": [9, 140], "a/Lite-7B-GGUF": [4]}
    _without_sizes(monkeypatch, lists, asked)
    first = gw.hub_search("", "trending")
    fits = {row["id"]: row["fit"] for row in first["results"]}
    assert first["asking"] and fits["a/Flash-GGUF"] == fits["a/Lite-GGUF"] == "unknown"
    assert fits["a/Lite-7B-GGUF"] == "good"  # its name tells
    said = _fits(gw)
    assert list(said) == ["a/Flash-GGUF"] and "at least 111 GB" in said["a/Flash-GGUF"]
    # Each once, and only those that a search can't tell about.
    assert _fits(gw) == said and sorted(asked) == ["a/Flash-GGUF", "a/Lite-GGUF"]


def test_a_size_that_comes_in_during_a_search_is_still_said(gw, monkeypatch) -> None:
    """It came after the rows were judged and before the page was told whether to ask again: the
    page heard "that's all", and the row never said that nothing in it fits (Jan 2027, CI)."""
    lists = {"a/Flash-GGUF": [105, 140], "a/Lite-GGUF": [9, 140]}
    _without_sizes(monkeypatch, lists, [])
    find = model_hub.find

    def and_then_the_sizes(*args):
        found = find(*args)
        for repo in lists:
            model_hub.hf_files(repo)
        return found

    monkeypatch.setattr(model_hub, "find", and_then_the_sizes)
    first = gw.hub_search("", "trending")
    assert first["asking"] and {row["fit"] for row in first["results"]} == {"unknown"}
    again = gw.hub_search("", "trending")
    assert not again["asking"]  # said once, or the page would ask for ever
    assert {row["id"]: row["fit"] for row in again["results"]}["a/Flash-GGUF"] == "no"


def test_a_row_near_the_limit_is_looked_into_as_well(gw, monkeypatch) -> None:
    """Muse Glimmer 1.5 30B looked like any other on a computer with 16 GB, and every file in it was
    "Too big" once it was opened. By its name a decent copy takes 10 GB, which would just have
    fitted, so nobody looked: the smallest there is has 14.6. And the "1M" in one's name, tokens
    that it reads at once, was taken for a million parameters."""
    asked: list[str] = []
    lists = {"a/Muse-22B-GGUF": [15, 22], "a/Muse-Mini-22B-GGUF": [11, 22], "a/Muse-8B-GGUF": [5]}
    lists |= {"a/Muse-Long-22B-1M-GGUF": [15, 22]}
    _without_sizes(monkeypatch, lists, asked)
    small = hardware.Hardware(ram=16 * GB)
    monkeypatch.setattr(hardware, "detect", lambda refresh=False: small)
    assert sorted(_fits(gw)) == ["a/Muse-22B-GGUF", "a/Muse-Long-22B-1M-GGUF"]
    assert sorted(asked) == [*sorted(_fits(gw)), "a/Muse-Mini-22B-GGUF"]


def test_a_row_says_that_there_is_nothing_to_download_in_it(gw, monkeypatch) -> None:
    """It opened to an empty list, though the look into it had found that before the click."""
    _without_sizes(monkeypatch, {"a/Flash-GGUF": [9], "a/Lite-GGUF": [9]}, [])
    answer = model_hub._hf_get
    monkeypatch.setattr(
        model_hub,
        "_hf_get",
        lambda path, params=None: [] if "Flash" in path else answer(path, params),
    )
    assert _fits(gw) == {}
    rows = {row["id"]: row for row in gw.hub_search("", "trending")["results"]}
    assert (rows["a/Flash-GGUF"]["fit"], rows["a/Lite-GGUF"]["fit"]) == ("none", "good")
    assert "Nothing here can be downloaded" in rows["a/Flash-GGUF"]["fit_note"]


def test_a_repository_of_adapters_offers_none_to_chat_with(gw, monkeypatch) -> None:
    """Four files of 0.04 GB, called after a purpose and not after a model, were offered as "Runs
    well". Hugging Face says of one it read that it takes no context, which a whole model does."""
    _without_sizes(monkeypatch, {"a/Guardian-GGUF": [4]}, [])
    rows = model_hub._hf_get("/models")
    said = {**rows[0], "gguf": {"architecture": "qwen3", "eos_token": "<e>"}}
    size = {"now": 44_000_000}
    tree = [{"type": "file", "path": "guardian-r8-f16.gguf"}]
    monkeypatch.setattr(
        model_hub,
        "_hf_get",
        lambda path, params=None: (
            [{**tree[0], "size": size["now"]}] if path.endswith("main") else said
        ),
    )
    monkeypatch.setattr(model_hub, "_file_head", lambda repo, path: b"")
    assert model_hub.repository("a/Guardian-GGUF")["cannot_chat"].startswith("These files are only")
    model_hub.clear_cache()
    size["now"] = 700_000_000  # a model that somebody packed without that
    assert model_hub.repository("a/Guardian-GGUF")["cannot_chat"] == ""


def test_looking_into_the_rows_of_a_search_stays_polite(gw, monkeypatch) -> None:
    """Hugging Face takes 500 questions in five minutes, from everybody behind one address."""
    asked: list[str] = []
    _without_sizes(monkeypatch, {f"a/M{n:02}-GGUF": [200] for n in range(30)}, asked)
    assert len(_fits(gw)) == len(asked) == model_hub.Listings.MOST < 15
    # Refused, it stops at once and asks nothing for a while.
    asked.clear()
    _without_sizes(monkeypatch, {f"b/M{n:02}-GGUF": [0] for n in range(9)}, asked)
    assert _fits(gw) == _fits(gw) == {} and len(asked) == 1


@pytest.mark.parametrize("fault", ["silent", "off"])
def test_a_search_does_not_wait_for_ollama(gw, monkeypatch, fault) -> None:
    _dory(monkeypatch)
    host = gateway_module._build_client(gw.config, "ollama").host
    storage.put("ollama_architectures", f"{host} 0.40.25 dory2", {"runs": False})
    awake = threading.Event()

    def version(self):
        if fault == "off":
            raise OllamaError("nothing is listening")
        awake.wait(20)
        return 0, 40, 25

    monkeypatch.setattr(OllamaClient, "version", version)
    began = time.monotonic()
    try:
        assert set(_said(gw).values()) == {""}
        assert time.monotonic() - began < 5
    finally:
        awake.set()


def test_library_sizes_say_whether_they_fit(gw) -> None:
    family = next(r for r in gw.library_search("llama3.1")["results"] if r["name"] == "llama3.1")
    assert family["fits"] == {"8b": "good", "70b": "no", "405b": "no"}
    assert family["best"] == "8b"
    assert "32 GB of memory" in family["fit_notes"]["70b"]


def test_every_page_gives_a_model_the_same_label(gw, monkeypatch) -> None:
    for hw in COMPUTERS.values():
        monkeypatch.setattr(hardware, "detect", lambda refresh=False, hw=hw: hw)
        library = {
            f"{family['name']}:{size}": (family["fits"][size], family["fit_notes"][size])
            for family in gw.library_search("")["results"]
            for size in family["sizes"]
        }
        for pick in gw.model_recommendations()["picks"]:
            if pick["role"] != "big":
                assert (pick["fit"], pick["fit_note"]) == library[pick["model"]]


def test_a_shorter_context_lets_more_models_run_well(gw) -> None:
    def best() -> str:
        return next(r["best"] for r in gw.library_search("")["results"] if r["name"] == "qwen3")

    gw.config["ollama"] = {"num_ctx": 32768}
    long = best()
    gw.config["ollama"] = {"num_ctx": 4096}
    assert (long, best()) == ("30b", "30b")
    fits = next(r["fits"] for r in gw.library_search("")["results"] if r["name"] == "qwen3")
    assert fits["14b"] == "good"
    gw.config["ollama"] = {"num_ctx": 32768}
    fits = next(r["fits"] for r in gw.library_search("")["results"] if r["name"] == "qwen3")
    assert fits["14b"] == "slow"


def test_an_ollama_on_another_computer_is_not_judged_by_this_one(gw, monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    gw.config["host"] = "http://192.168.1.20:11434"
    monkeypatch.setattr(gw, "_models_here", lambda *_: [])
    family = next(r for r in gw.library_search("llama3.1")["results"] if r["name"] == "llama3.1")
    assert set(family["fits"].values()) == {"unknown"} and family["best"] == ""
    told = gw.model_recommendations()
    assert "another computer" in told["hardware"]["summary"]
    assert {p["fit"] for p in told["picks"]} == {"unknown"}


def test_the_browser_opens_on_recommendations() -> None:
    assert 'id="mbTabRec"' in _HTML and 'data-tab="recommended"' in _HTML
    assert "tab:'recommended'" in _JS
    assert "/api/models/recommended" in _JS
    assert "function mbRenderRecommended()" in _JS


def test_other_versions_stay_reachable_from_the_model() -> None:
    assert "function mbVariantsHtml(" in _JS
    assert "The same model from others" in _JS
    assert ".mb-variant" in _CSS


def test_fit_is_shown_as_a_status_not_a_colour_theme() -> None:
    assert "function mbFit(" in _JS
    for label in ("Runs well", "Runs slowly", "Too big"):
        assert label in _JS
    for rule in (".mb-fit-good", ".mb-fit-slow", ".mb-fit-no"):
        assert rule in _CSS
