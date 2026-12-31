"""What this computer can run: memory and graphics card, read with the standard library.

The model browser recommends models and marks each download as "runs well", "runs slowly" or
"too big". That needs two numbers: system memory, and the memory of a graphics card a model can
have to itself. Everything here is best effort and none of it may raise, because the answer only
decorates a list the user can still choose from freely.

The trades it makes:

  * **No dependency.** `psutil` and vendor SDKs would read this more thoroughly; the four-package
    rule matters more. Memory comes from the OS (GlobalMemoryStatusEx, /proc/meminfo, sysconf),
    an NVIDIA card from `nvidia-smi`, any other Windows adapter from the display class in the
    registry (the 64-bit `HardwareInformation.qwMemorySize` the driver writes), an AMD card on
    Linux from sysfs, and Apple silicon is treated as memory shared with the graphics.
  * **Unknown stays unknown.** When nothing can be read the fit is "unknown" and the page says
    so. A guess shown as a fact would be worse than no badge.
  * **One rule says whether a model fits** (`verdict`), for both engines and in every list. A model
    needs its file and room for the conversation. It runs well if that fits the graphics card,
    or if only a small part of it works at a time (a mixture of experts) and it fits card and
    memory together with room to spare. What fits only with a part of it in system memory runs
    slowly, and the rest is too big. It is an estimate that errs toward "slower than promised"
    rather than "failed to load".
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

GB = 1024**3

# The context Cagentic asks Ollama for when nobody changed it (`tuning.DIALS`).
DEFAULT_CONTEXT = 32768

# A card with less than this is integrated graphics reporting the slice of system memory the
# firmware reserved for it, which is not memory a model can have to itself.
_MIN_DEDICATED = 2 * GB

_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


@dataclass(frozen=True)
class Hardware:
    """`ram` and `vram` in bytes, 0 when unknown. `unified` is Apple silicon's shared memory.

    `vram` is that of all `cards` together. `unread` means that there is a card, but no telling
    how much memory it has, and `elsewhere` that the models run on another computer.
    """

    ram: int = 0
    gpu: str = ""
    vram: int = 0
    unified: bool = False
    cards: int = 1
    unread: bool = False
    elsewhere: bool = False


# ------------------------------------------------------------------ parsing --


def parse_meminfo(text: str) -> int:
    match = re.search(r"^MemTotal:\s+(\d+)\s*kB", text or "", re.MULTILINE)
    return int(match.group(1)) * 1024 if match else 0


def parse_nvidia_smi(text: str) -> list[tuple[str, int]]:
    """The cards in `--query-gpu=name,memory.total --format=csv,noheader,nounits`.

    Where the memory can't be asked for it says so in brackets ("[N/A]"), which is 0 here.
    """
    cards = []
    for line in (text or "").splitlines():
        name, _, mib = (part.strip() for part in line.rpartition(","))
        if name and (mib.isdigit() or mib.startswith("[")):
            cards.append((name, int(mib) * 1024**2 if mib.isdigit() else 0))
    return cards


# NVIDIA's chips for small computers (DGX Spark, Jetson), whose memory is the computer's.
_SHARED_CHIP = re.compile(r"\b(?:GB10|Orin|Xavier|Thor|Tegra|nvgpu)\b", re.IGNORECASE)


def pool(cards: list[tuple[str, int]]) -> Hardware:
    """Several cards as the one pool of memory they are for Ollama, which splits a model over them."""
    real = sorted((c for c in cards if c[1] >= _MIN_DEDICATED), key=lambda c: -c[1])
    if real:
        names = [
            f"{n} × {name}" if n > 1 else name for name, n in Counter(c[0] for c in real).items()
        ]
        return Hardware(gpu=" and ".join(names), vram=sum(c[1] for c in real), cards=len(real))
    name = cards[0][0] if cards else ""
    if _SHARED_CHIP.search(name):
        return Hardware(gpu=name, unified=True)
    return Hardware(gpu=name, unread=bool(name) and not cards[0][1])


def pick_adapter(adapters: list[tuple[str, int]]) -> tuple[str, int]:
    """The adapter worth reporting from `(name, dedicated bytes)` pairs.

    The one with the most dedicated memory wins. Below `_MIN_DEDICATED` the name is still
    returned, because "Intel UHD Graphics" explains why only small models are suggested, but
    its memory is reported as 0.
    """
    real = [(n, v) for n, v in adapters if n and "basic display" not in n.lower()]
    if not real:
        return ("", 0)
    name, vram = max(real, key=lambda a: a[1])
    return (name, vram if vram >= _MIN_DEDICATED else 0)


# Graphics inside the processor. Ollama doesn't use them unless told to ("dropping integrated GPU;
# to enable, set OLLAMA_IGPU_ENABLE=1", 0.34 and later), however much memory the firmware gave
# them. The Ryzen AI Max (8050S, 8060S) is the exception, there and here.
_INTEGRATED = re.compile(
    r"\b(?:UHD|HD Graphics|Iris|Adreno|Arc (?:Pro )?(?:Graphics|1\d\d[TV]|B3\d0)"
    r"|Radeon (?:Graphics|R\d Graphics|\d{3}M|(?:RX )?Vega (?:\d|1[01])\b))",
    re.IGNORECASE,
)
_CARD = re.compile(
    r"\b(?:GeForce|RTX|GTX|Quadro|Tesla|Radeon (?:RX|Pro|VII|R9)|Arc (?:Pro )?[AB]\d)",
    re.IGNORECASE,
)


def adapters(found: list[tuple[str, int]]) -> Hardware:
    """What Windows lists as display adapters, `(name, dedicated bytes)`, as graphics for a model."""

    def matches(kind: re.Pattern[str], name: str) -> bool:
        return bool(kind.search(" ".join(re.sub(r"\((?:TM|R)\)|[™®]", " ", name).split())))

    # Windows keeps what was built in earlier in the list as well, so two of a kind may be one
    # that was moved, and the memory of the best one is all that is sure to be there.
    name, vram = pick_adapter([a for a in found if not matches(_INTEGRATED, a[0])] or found)
    if matches(_INTEGRATED, name):
        return Hardware(gpu=name)
    return Hardware(gpu=name, vram=vram, unread=not vram and matches(_CARD, name))


# ------------------------------------------------------------------ reading --


def _read_ram() -> int:
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.ullTotalPhys)
        return 0
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                found = parse_meminfo(handle.read())
            if found:
                return found
        except OSError:
            pass
    return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def _run(command: list[str], patience: float = 4) -> str | None:
    """A short command's stdout, '' on any failure and None if it takes longer than *patience*.
    Never shows a console window."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=patience,
            creationflags=flags,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def _windows_adapters() -> list[tuple[str, int]]:
    import winreg  # type: ignore[import-not-found,unused-ignore]

    found: list[tuple[str, int]] = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as root:  # type: ignore[attr-defined]
        for index in range(32):
            try:
                sub = winreg.OpenKey(root, f"{index:04d}")  # type: ignore[attr-defined]
            except OSError:
                # The number of a card that was taken out stays free until the next one comes. The
                # search ended there, and a card with a higher number was no card at all.
                continue
            with sub:
                try:
                    name = str(winreg.QueryValueEx(sub, "DriverDesc")[0])  # type: ignore[attr-defined]
                except OSError:
                    continue
                vram = 0
                # The DWORD value tops out at 4 GB, so the 64-bit one is asked first.
                for value in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                    try:
                        raw = winreg.QueryValueEx(sub, value)[0]  # type: ignore[attr-defined]
                    except OSError:
                        continue
                    if isinstance(raw, bytes):
                        raw = int.from_bytes(raw[:8], "little")
                    if isinstance(raw, int) and raw > 0:
                        vram = raw
                        break
                found.append((name, vram))
    return found


def _linux_cards() -> list[tuple[str, int]]:
    """The cards of AMD and Intel whose driver tells their memory, and NVIDIA's without a driver."""
    found = []
    try:
        names = sorted(os.listdir("/sys/class/drm"))
    except OSError:
        return []

    def read(card: str, file: str) -> str:
        try:
            with open(f"/sys/class/drm/{card}/{file}", encoding="ascii") as f:
                return f.read().strip()
        except (OSError, ValueError):
            return ""

    for card in names:
        if not re.fullmatch(r"card\d+", card):
            continue
        amd, intel = read(card, "device/mem_info_vram_total"), read(card, "lmem_total_bytes")
        if amd.isdigit() and int(amd) >= _MIN_DEDICATED:
            found.append(("AMD Radeon", int(amd)))
        elif intel.isdigit() and int(intel) >= _MIN_DEDICATED:
            found.append(("Intel Arc", int(intel)))
        elif read(card, "device/vendor") == "0x10de":
            found.append(("NVIDIA card", 0))
    return found


def _read_gpu(patience: float = 4) -> tuple[Hardware, bool]:
    """The graphics, and whether that is all: a card can take longer than *patience* to answer."""
    if sys.platform == "darwin":
        if platform.machine() == "arm64":
            chip = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
            return Hardware(gpu=chip or "Apple silicon", unified=True), True
        return Hardware(), True
    smi = shutil.which("nvidia-smi")
    told: str | None = ""
    # Not one in the folder we stand in, where Windows looks first: at the terminal that is the
    # project.
    if smi and os.path.isabs(smi):
        command = [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        told = _run(command, patience)
        cards = parse_nvidia_smi(told or "")
        if cards:
            return pool(cards), True
    found = adapters(_windows_adapters()) if sys.platform == "win32" else pool(_linux_cards())
    if told is None and not found.gpu:
        found = Hardware(gpu="NVIDIA card", unread=True)
    return found, told is not None


_lock = threading.Lock()
_cached: Hardware | None = None


def detect(refresh: bool = False) -> Hardware:
    """This machine, read once per process. Never raises; what can't be read is 0 or ''."""
    global _cached
    with _lock:
        if _cached is not None and not refresh:
            return _cached
        try:
            ram = max(0, int(_read_ram()))
        except Exception:
            ram = 0
        try:
            graphics, complete = _read_gpu()
        except Exception:
            graphics, complete = Hardware(), True
        _cached = replace(graphics, ram=ram)
        if not complete:
            threading.Thread(target=_wait_for_the_card, daemon=True).start()
        return _cached


def _wait_for_the_card() -> None:
    """Ask again, with the time that no page can wait.

    Without its persistence mode NVIDIA's driver on Linux starts each card anew for every question,
    1 to 3 s apiece. Four seconds were waited, once, and until the app was restarted it said
    "Without a graphics card, models up to about 4.5 GB run well here".
    """
    global _cached
    try:
        graphics, _ = _read_gpu(patience=60)
    except Exception:
        return
    with _lock:
        _cached = replace(graphics, ram=_cached.ram if _cached else 0)


# -------------------------------------------------------------------- fit --

# Kinds of model (GGUF architectures, without punctuation) that use a part of themselves at a time.
# Those whose name ends in "moe" say so, with a number or without. A file of the others says it as
# `<kind>.expert_count` in its first 64 KB: read from the 200 kinds people download in Dec 2026.
_MIXTURES = frozenset(
    {
        *("qwen3next", "qwen4exp", "gptoss", "llama4", "dbrx", "grok", "arctic", "jamba", "olmoe"),
        *("deepseek2", "deepseek32", "deepseek4", "deepseek41", "glmdsa", "glm5next", "ergo"),
        *("inkling2", "inkling2loop", "nemochonk", "mistral4", "mistral5", "mimo2"),
        *("minimaxm2", "minimaxm3"),
        *("hyv3", "hyv4", "hyv4flash", "hunyuanmoe", "laguna", "flint", "step35"),
        *("kimik2", "kimik3", "kimik31", "kimilinear", "dots1", "dots3note", "cogvlmmoe"),
        *("bailinghybrid", "bienenelfe1", "clef2", "clefomni", "ernie55", "gigachat4", "glmloop"),
        *("inkling", "k2horizon", "kolibri1", "longcatflash", "longcatflashngram", "maple"),
        *("longcatflashsparse", "mellum", "musespark", "olala", "raon1", "solaropen2", "step5"),
        *("xing40", "zaya", "zaya1"),
    }
)
# Kinds that keep only a part of the conversation in full, and so need little memory for it: 5 to
# 70 KB for each token, where others need 100 to 330. From the headers of 180 repositories.
_LEAN = frozenset(
    {
        *("qwen35", "gemma3", "gemma3n", "lfm2", "lfm3", "nemotronh", "granitehybrid", "falconh1"),
        *("mamba", "mamba2", "rwkv6", "rwkv7", "museglimmer", "spark25", "smollm3", "glm4"),
    }
)
# "35B-A3B": 35 billion, 3 of them at work. "8x7B" is the older way to write it.
_EXPERTS = re.compile(
    r"\d+(?:\.\d+)?B-?A\d+(?:\.\d+)?B(?![a-z])|\d+x\d+(?:\.\d+)?B(?![a-z])|mixtral"
    r"|(?<![a-z])moe(?![a-z])|gemma-?4[:-]26b|granite-?4.*-h-(?:small|tiny)",
    re.IGNORECASE,
)
_LEAN_NAME = re.compile(r"gemma-?4[:n-]e\d|qwen-?3\.[5-9]", re.IGNORECASE)
# Google's small models are mostly tables to look words up in.
_TABLES = re.compile(r"gemma-?(?:4|3n)[:-]e\d", re.IGNORECASE)

# The most a model may read for each word to answer at a reading pace from system memory, and the
# most when a graphics card takes over the heavy part of it.
_QUICK = 4.5e9
_QUICK_BESIDE_A_CARD = 10e9
# "Room to spare" is a fifth of what there is.
_ROOMY = 0.8
# What a card whose memory can't be read has at most, among those people have at home.
_LARGEST_CARD = 32 * GB


def _kind(architecture: str) -> str:
    return re.sub(r"[^a-z0-9]", "", architecture.lower())  # "gpt-oss" is "gptoss" in Ollama


def is_mixture(name: str, architecture: str) -> bool:
    """Whether this is a mixture of experts, which uses a small part of itself at a time."""
    kind = _kind(architecture)
    return kind in _MIXTURES or bool(re.search(r"moe\d*$", kind) or _EXPERTS.search(name))


def at_work(size: float, *, name: str = "", architecture: str = "", **_: Any) -> float:
    """Roughly how many bytes of a model are read for each word: the fewer, the quicker it is."""
    if is_mixture(name, architecture):
        return size / 8
    return size * 0.4 if _TABLES.search(name) else size


def needed(
    size: int, *, name: str = "", architecture: str = "", context: int = DEFAULT_CONTEXT
) -> float:
    """Bytes a model takes up once it is loaded: its file, and room for *context* tokens."""
    # Ollama sets the room for the whole context aside when it loads a model. A token takes about
    # 100 KB, and more in a larger model, so 32K tokens are 4 GB beside the 5 GB of an 8B model.
    token = 100e3 + 7e-6 * size
    kind = _kind(architecture)
    if is_mixture(name, architecture):
        token = 50e3
    elif (
        kind in _LEAN
        or _LEAN_NAME.search(name)
        or (kind.startswith("qwen2") and size < 6e9)
        or (size < 1.5e9 and not kind.startswith("qwen3"))
    ):
        token /= 4
    return size * 1.05 + 0.2 * GB + max(context, 0) * token


def _rooms(hw: Hardware) -> tuple[float, float]:
    """Bytes a model can have in graphics memory, and in that and system memory together."""
    # An eighth, and at least 3 GB, is for the system and what else is open.
    memory = max(0.0, hw.ram - max(3 * GB, hw.ram / 8))
    if hw.unified:
        # macOS lets the graphics have two thirds of the memory, three quarters from 36 GB up.
        # llama.cpp leaves 1 GB of what it finds free.
        card = max(0.0, hw.ram * (0.75 if hw.ram > 34 * GB else 2 / 3) - GB)
        return card, max(card, memory)
    # The screen takes some of each card as well.
    card = max(0.0, hw.vram - 1.5 * GB * hw.cards) if hw.vram >= _MIN_DEDICATED else 0.0
    return card, card + memory


def in_graphics_memory(hw: Hardware, size: int, *, longest: int = 0, **model: Any) -> bool:
    """Whether a model fits the graphics card (or, on a Mac, what stands for one) whole."""
    context = model.pop("context", DEFAULT_CONTEXT)
    need = needed(size, context=min(context, longest or context), **model)
    return size > 0 and need <= _rooms(hw)[0]


def has_room_beside(
    hw: Hardware, size: int, loaded: Iterable[tuple[int, int]], **model: Any
) -> bool:
    """Whether Ollama will hold a model beside the *loaded* ones: (bytes, those on the card) each.

    It does when all of it fits where they are, and has one of them make room otherwise. No, when
    the computer or the size couldn't be read.
    """
    card, together = _rooms(hw)
    taken = sum(on_card if card else total for total, on_card in loaded)
    room = 0.0 if hw.unread else (card or together) - taken
    return 0 < size and needed(size, **model) <= room


def no_room_beside(hw: Hardware, size: int, loaded: Iterable[tuple[int, int]]) -> bool:
    """Whether one of the *loaded* ones has to go for a model, beyond doubt: its file alone is more
    than they leave of the whole card, or of all the memory where there is none."""
    card = hw.ram if hw.unified else hw.vram if hw.vram >= _MIN_DEDICATED else 0
    taken = sum(on_card if card else total for total, on_card in loaded)
    room = card or hw.ram  # 0 where neither could be read
    return room > 0 and not hw.unread and size > max(0, room - taken)


def verdict(
    hw: Hardware,
    size: int,
    *,
    name: str = "",
    architecture: str = "",
    context: int = DEFAULT_CONTEXT,
    longest: int = 0,
) -> dict[str, str]:
    """Whether a model fits this computer: `fit`, and `fit_note` with the reason in a sentence.

    `fit` is 'good', 'slow' or 'no', or 'unknown' when the computer or the size couldn't be read.
    *name* and *architecture* (a repository and its GGUF architecture, or an Ollama tag and its
    family) tell a mixture of experts from other models; without them it is taken for an ordinary
    one. *context* is `ollama.num_ctx`, and *longest* the most this model can take, if known.
    """
    context = min(context, longest or context)
    need = needed(size, name=name, architecture=architecture, context=context)
    mixture = is_mixture(name, architecture)
    card, together = _rooms(hw)
    roomy = need <= together * _ROOMY
    working = at_work(size, name=name, architecture=architecture)
    limit = _QUICK_BESIDE_A_CARD if card and working < size else _QUICK

    unread = ""
    if hw.elsewhere:
        unread = "Your models run on another computer"
    elif size <= 0:
        unread = "Its size isn't known"
    elif need <= card or hw.ram > 0 and roomy and working <= limit:
        return {"fit": "good", "fit_note": _why_quick(hw, working < size, whole=need <= card)}
    elif hw.ram <= 0:
        unread = "This computer's memory couldn't be read"
    elif hw.unread and need <= _rooms(replace(hw, vram=_LARGEST_CARD))[1]:
        unread = "Your graphics card's memory couldn't be read"
    if unread:
        return {"fit": "unknown", "fit_note": f"{unread}, so whether it fits isn't known"}

    cards = f"graphics card{'s' if hw.cards > 1 else ''}"
    # A person sees the size of the file. Where the conversation is what takes the room, say so.
    needs = f"about {need / 1e9:.0f} GB"
    long = f"With a context length of {_thousands(context)} it needs {needs}"
    if need > together:
        has = f"{_whole(hw.ram)} GB of memory"
        if hw.vram >= _MIN_DEDICATED:
            has += f" and {_whole(hw.vram)} GB on the {cards}"
        if need < hw.ram + hw.vram:
            has += ", and needs some of it itself"
        start = long if need > size * 1.4 else f"Needs {needs}"
        return {"fit": "no", "fit_note": f"{start}; this computer has {has}"}
    if hw.unified or mixture and not roomy:
        note = "Takes nearly all of this computer's memory, so replies are slow"
    elif mixture:
        note = "So large that replies are slow, even with a small part of it at work"
    elif not card:
        note = "Without a graphics card, a model of this size replies slowly"
    elif size < hw.vram:
        room = "have room for" if hw.cards > 1 else "has room for"
        note = f"{long}, more than your {cards} {room}, so replies are slow"
    else:
        note = f"Bigger than your {cards}, so part of it runs from memory and replies are slow"
    return {"fit": "slow", "fit_note": note}


def _why_quick(hw: Hardware, partly: bool, whole: bool) -> str:
    cards = f"your graphics card{'s' if hw.cards > 1 else ''}"
    if hw.unified:
        return "Fits this computer's memory"
    if whole:
        return f"Fits {cards}"
    if not partly:
        return "Small enough to run well without a graphics card"
    if hw.vram >= _MIN_DEDICATED:
        why = "but only a small part of it works at a time, so it stays quick"
        return f"Bigger than {cards}, {why}"
    return "Only a small part of it works at a time, so it runs well without a graphics card"


# A file larger than this takes a minute or more to get from the SSD of most computers into memory.
_LONG_TO_LOAD = 30e9


def loading(size: int) -> str:
    """What to say of a model of *size* that runs well and keeps one waiting before that; or ""."""
    slow = size > _LONG_TO_LOAD
    return "It takes a minute or more to load, and then answers at a good pace." if slow else ""


def patience(hw: Hardware, size: int) -> str:
    """What to expect of a model that takes up most of this computer."""
    room = "It fills much of this computer's memory."
    if hw.vram >= _MIN_DEDICATED:
        cards = f"graphics card{'s' if hw.cards > 1 else ''}"
        room = f"Larger than your {cards}, so it uses this computer's memory as well."
    return f"{room} {loading(size)}".strip()


def fit(hw: Hardware, size: int, **model: Any) -> str:
    """Only the `fit` of `verdict`, which see."""
    return verdict(hw, size, **model)["fit"]


def _whole(size: float) -> int:
    return max(1, round(size / GB))


def _thousands(tokens: int) -> str:
    return f"{tokens // 1024}K" if tokens >= 1024 else str(tokens)


def _largest(hw: Hardware, **model: Any) -> int:
    """The largest file that runs well here, by asking `verdict`, so the two can't disagree."""
    low, high = 0, 1 << 42
    while high - low > 10_000_000:
        middle = (low + high) // 2
        if fit(hw, middle, **model) == "good":
            low = middle
        else:
            high = middle
    return low


def longest_context(hw: Hardware, size: int, limit: int, **model: Any) -> dict[str, int | None]:
    """How many tokens of context this computer can give a model, up to *limit*, by asking `verdict`:
    the most with which it runs well (`good`), and with which it can be loaded at all (`slow`).

    0 when that takes less than any context needs, None where it can't be told.
    """

    def most(*verdicts: str) -> int | None:
        def at(thousands: int) -> str:
            return fit(hw, size, context=thousands * 1024, **model)

        low, high = 0, max(1, limit // 1024)
        if at(high) in verdicts:
            return limit
        while high - low > 1:
            middle = (low + high) // 2
            if at(middle) in verdicts:
                low = middle
            else:
                high = middle
        return None if at(high) == "unknown" else low * 1024

    return {"good": most("good"), "slow": most("good", "slow")}


def _limits(hw: Hardware, any_kind: int, lean: int, mixture: int) -> str:
    """The sentence above the suggestions: what runs well here."""
    if hw.elsewhere:
        return "Your models run on another computer, so what fits there isn't known"
    if hw.ram <= 0:
        return "This computer's memory couldn't be read"
    if not lean:
        return "This computer has too little memory for local models"

    def gb(size: int) -> str:
        return f"{size / 1e9:.0f}" if size >= 9.5e9 else f"{size / 1e9:.1f}".removesuffix(".0")

    # Two numbers are enough ("up to about 9.4 to 13 GB"), and the second one says which models it is
    # about: "some kinds up to 55 GB" was read twice, above five cards that were all of that kind.
    upto, most = gb(any_kind or lean), gb(max(lean, mixture))
    kind = "mixture-of-experts models" if mixture > lean else "some"
    if hw.unread:
        why = "even without the graphics card, whose memory couldn't be read"
        return f"Models up to about {upto} GB run well here {why}"
    models = "Models" if _rooms(hw)[0] else "Without a graphics card, models"
    more = f", {kind} up to {most} GB" if most != upto else ""
    return f"{models} up to about {upto} GB run well here{more}"


def describe(hw: Hardware, context: int = DEFAULT_CONTEXT) -> dict:
    """The machine as the page shows it: short facts, never a number that wasn't read."""
    facts: list[str] = []
    if hw.ram > 0:
        facts.append(f"{_whole(hw.ram)} GB memory")
    if hw.gpu:
        facts.append(hw.gpu)
    if hw.vram > 0:
        facts.append(f"{_whole(hw.vram)} GB graphics memory")
    elif hw.unread:
        facts.append("graphics memory unknown")
    known = hw.ram > 0 and not hw.elsewhere
    any_kind = _largest(hw, context=context) if known else 0
    lean = _largest(hw, context=context, architecture="qwen35") if known else 0
    mixture = _largest(hw, context=context, name="30B-A3B") if known else 0
    return {
        "known": known,
        "facts": facts,
        "ram": hw.ram,
        "gpu": hw.gpu,
        "vram": hw.vram,
        "unified": hw.unified,
        # The largest downloads that still "run well": of any kind, of the kinds that need little
        # room for the conversation, and of mixtures of experts.
        "comfortable": any_kind,
        "comfortable_lean": lean,
        "comfortable_mixture": mixture,
        "summary": _limits(hw, any_kind, lean, mixture),
        "dedicated": hw.unified or hw.vram >= _MIN_DEDICATED,
    }
