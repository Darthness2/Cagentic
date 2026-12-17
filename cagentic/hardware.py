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
  * **The fit is an estimate.** A model needs roughly its file size plus room for the context
    window, so `fit()` adds headroom and errs toward "slower than promised" rather than "failed
    to load". Ollama splits a model between the card and system memory when it has to, which
    is what "runs slowly" means.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass

GB = 1024**3

# Room a loaded model needs beyond its file: tensors are padded, and the context window is
# allocated on top. 15% + 1.5 GB matches what `ollama ps` reports for 4-bit models at the
# default context closely enough to sort models into three buckets.
_OVERHEAD = 1.15
_CONTEXT_BYTES = int(1.5 * GB)

# A card with less than this is integrated graphics reporting the slice of system memory the
# firmware reserved for it, which is not memory a model can have to itself.
_MIN_DEDICATED = 2 * GB

_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


@dataclass(frozen=True)
class Hardware:
    """`ram` and `vram` in bytes, 0 when unknown. `unified` is Apple silicon's shared memory."""

    ram: int = 0
    gpu: str = ""
    vram: int = 0
    unified: bool = False


# ------------------------------------------------------------------ parsing --


def parse_meminfo(text: str) -> int:
    match = re.search(r"^MemTotal:\s+(\d+)\s*kB", text or "", re.MULTILINE)
    return int(match.group(1)) * 1024 if match else 0


def parse_nvidia_smi(text: str) -> tuple[str, int]:
    """The largest card in `--query-gpu=name,memory.total --format=csv,noheader,nounits`."""
    best = ("", 0)
    for line in (text or "").splitlines():
        name, sep, mib = line.rpartition(",")
        if not sep or not mib.strip().isdigit():
            continue
        vram = int(mib.strip()) * 1024**2
        if vram > best[1]:
            best = (name.strip(), vram)
    return best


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


def _run(command: list[str]) -> str:
    """A short command's stdout, '' on any failure. Never shows a console window."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=4,
            creationflags=flags,
            check=False,
        )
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
                # Adapter keys are numbered without gaps; "Properties" and the like follow.
                break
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


def _linux_amd() -> tuple[str, int]:
    best = 0
    try:
        cards = sorted(os.listdir("/sys/class/drm"))
    except OSError:
        return ("", 0)
    for card in cards:
        if not re.fullmatch(r"card\d+", card):
            continue
        try:
            with open(f"/sys/class/drm/{card}/device/mem_info_vram_total", encoding="ascii") as f:
                best = max(best, int(f.read().strip()))
        except (OSError, ValueError):
            continue
    return ("AMD Radeon", best) if best >= _MIN_DEDICATED else ("", 0)


def _read_gpu() -> tuple[str, int, bool]:
    """`(name, dedicated bytes, unified)`."""
    if sys.platform == "darwin":
        if platform.machine() == "arm64":
            chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
            return (chip or "Apple silicon", 0, True)
        return ("", 0, False)
    smi = shutil.which("nvidia-smi")
    if smi:
        name, vram = parse_nvidia_smi(
            _run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        )
        if vram:
            return (name, vram, False)
    if sys.platform == "win32":
        name, vram = pick_adapter(_windows_adapters())
        return (name, vram, False)
    name, vram = _linux_amd()
    return (name, vram, False)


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
            gpu, vram, unified = _read_gpu()
        except Exception:
            gpu, vram, unified = "", 0, False
        _cached = Hardware(ram=ram, gpu=gpu, vram=max(0, int(vram)), unified=bool(unified))
        return _cached


# -------------------------------------------------------------------- fit --


def _budgets(hw: Hardware) -> tuple[float, float]:
    """`(runs well up to, loads at all up to)` in bytes of loaded model."""
    if hw.unified:
        # The system and the model share one pool; leave the system its third.
        return (hw.ram * 0.7, hw.ram * 0.75)
    if hw.vram >= _MIN_DEDICATED:
        # Entirely on the card is fast. Past that Ollama keeps the rest in system memory, and
        # a card must never make a machine look worse than the same machine without one.
        return (max(hw.vram * 0.95, hw.ram * 0.5), hw.ram * 0.75 + hw.vram * 0.9)
    # Processor only: half the memory keeps a small model responsive with the app, a browser
    # and the OS alongside it.
    return (hw.ram * 0.5, hw.ram * 0.75)


def needed(size: int) -> float:
    """Bytes a model of this file size occupies once loaded."""
    return size * _OVERHEAD + _CONTEXT_BYTES


def fit(hw: Hardware, size: int) -> str:
    """'good', 'slow', 'no', or 'unknown' when the machine or the size couldn't be read."""
    if hw.ram <= 0 or size <= 0:
        return "unknown"
    well, at_all = _budgets(hw)
    need = needed(size)
    if need <= well:
        return "good"
    return "slow" if need <= at_all else "no"


def describe(hw: Hardware) -> dict:
    """The machine as the page shows it: short facts, never a number that wasn't read."""
    facts: list[str] = []
    if hw.ram > 0:
        facts.append(f"{max(1, round(hw.ram / GB))} GB memory")
    if hw.gpu:
        facts.append(hw.gpu)
    if hw.vram > 0:
        facts.append(f"{max(1, round(hw.vram / GB))} GB graphics memory")
    comfortable = 0
    if hw.ram > 0:
        comfortable = max(0, int((_budgets(hw)[0] - _CONTEXT_BYTES) / _OVERHEAD))
    return {
        "known": hw.ram > 0,
        "facts": facts,
        "ram": hw.ram,
        "gpu": hw.gpu,
        "vram": hw.vram,
        "unified": hw.unified,
        # The largest download that still "runs well", for the one-line explanation.
        "comfortable": comfortable,
        "dedicated": hw.unified or hw.vram >= _MIN_DEDICATED,
    }
