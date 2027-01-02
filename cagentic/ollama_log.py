"""What only Ollama's log tells: how far a model has read, and how much of it missed the graphics card.

Ollama says nothing over its API until the first word of an answer. "Hey" to a model that ran mostly
on the processor was "Reading your message" for 19 minutes, and it looked stuck (Jan 2027). Its log
has a line for every piece that was read, and, for each load, what didn't fit and why.

It is read from the end, only on this computer, and only where Ollama's own app keeps it (macOS and
Windows). On Linux it goes to the system's journal. Everything here may come to nothing: the lines
are made for people and can change with any version, so without them all goes on as it did before.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

_log = logging.getLogger(__name__)

_START = "starting llama-server"
_AT_RX = re.compile(
    r"prompt processing, n_tokens =\s*(\d+), progress = ([\d.]+).*?/\s*([\d.]+) tokens per second"
)
# What is logged once it has read everything, or has been stopped.
_OVER_RX = re.compile(r"init_sampler|prompt eval time|stop processing|cancel|release:|" + _START)
_BATCH_RX = re.compile(r" -ub (\d+)")
_CONTEXT_RX = re.compile(r" -c (\d+)")
# With flash attention missing it sets the context up a second time, and logs all of it again.
_AGAIN = "Flash Attention not supported"
_MEMORY_RX = re.compile(r"KV buffer size =\s*([\d.]+) MiB")
_SHORT_RX = re.compile(r"need to reduce device memory by (\d+) MiB")
_BUFFER_RX = re.compile(r"sched_reserve:\s+(\S+) compute buffer size =\s*([\d.]+) MiB")
_LAYERS_RX = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_OVERFLOW_RX = re.compile(r"\d+ layers \(\s*(\d+) overflowing\)")

# With less than this, reading gets slow by itself.
SMALLEST_BATCH = 128


class Reading(NamedTuple):
    share: float  # of the request, 0 to 1
    seconds_left: int


class Placement(NamedTuple):
    """How a model was loaded."""

    spilled: bool  # a part of it runs on the processor, for want of room
    batch: int = 0  # how many tokens it reads at once
    short: int = 0  # MiB that were missing on the graphics card
    buffer: float = 0  # MiB of working memory there, which goes by the batch
    context: int = 0
    memory: float = 0  # MiB that the context takes, which goes by its length

    def what_fits(self, shortest: int) -> tuple[int, int] | None:
        """The context and the batch with which all of it would fit. None when it does, or when
        nothing helps: the model itself is too big. The context stays as long as it can, and never
        gets shorter than *shortest*.

        For a longer context Ollama takes a bigger batch, by a rule that doesn't know what some
        models need for it: 18.9 GB for a model of 11, at 64K and 1,024. Nearly all of its experts
        went to the processor for that, and it read 30 tokens a second.
        """
        if not (self.spilled and self.short and self.batch):
            return None
        context = self.context
        while True:
            saved = self.memory * (1 - context / self.context) if self.context else 0
            batch = self.batch
            while batch >= SMALLEST_BATCH:
                if saved + self.buffer * (1 - batch / self.batch) >= self.short:
                    return context, batch
                batch //= 2
            context //= 2
            if not context or context < shortest:
                return None


def path() -> Path | None:
    if sys.platform == "darwin":
        return Path.home() / ".ollama" / "logs" / "server.log"
    if sys.platform == "win32" and (folder := os.environ.get("LOCALAPPDATA")):
        return Path(folder) / "Ollama" / "server.log"
    return None


def _from(host: str) -> Path | None:
    from .desktop import _is_local_host

    return path() if _is_local_host(host) else None


def mark(host: str) -> int:
    """Where the log ends now, for `placement`."""
    try:
        file = _from(host)
        return file.stat().st_size if file else 0
    except OSError:
        return 0


def _read(host: str, since: int | None, most: int) -> str:
    """The log from *since* on, or, for None, its end; *most* bytes of it."""
    try:
        file = _from(host)
        if file is None:
            return ""
        with open(file, "rb") as log:
            size = log.seek(0, os.SEEK_END)
            if since is None:
                since = max(0, size - most)
            elif since > size:
                since = 0  # Ollama was started again, and with a new log
            log.seek(since)
            return log.read(most).decode("utf-8", "replace")
    except OSError:
        return ""


def reading(host: str) -> Reading | None:
    """How far the request is that a model of this Ollama reads right now."""
    for line in reversed(_read(host, None, 32_000).splitlines()):
        if at := _AT_RX.search(line):
            tokens, share, speed = int(at[1]), float(at[2]), float(at[3])
            if not 0 < share <= 1 or speed <= 0:
                return None
            return Reading(share, round(tokens * (1 / share - 1) / speed))
        if _OVER_RX.search(line):
            return None
    return None


def placement(host: str, since: int) -> Placement | None:
    """How the model was loaded that came in after *since*. None when none did, or nobody says."""
    text = _read(host, since, 4_000_000)
    start = text.rfind(_START)
    if start < 0:
        return None
    text = text[start:]
    command = text.partition("\n")[0]
    layers, batch = _LAYERS_RX.findall(text), _BATCH_RX.search(command)
    context = _CONTEXT_RX.search(command)
    short, over = _SHORT_RX.findall(text), _OVERFLOW_RX.findall(text)
    buffers = [
        float(size)
        for device, size in _BUFFER_RX.findall(text)
        if device != "CPU" and not device.endswith("_Host")
    ]
    spilled = bool(short) and (
        bool(over and int(over[-1])) or bool(layers and int(layers[-1][0]) < int(layers[-1][1]))
    )
    found = Placement(
        spilled,
        batch=int(batch[1]) if batch else 0,
        short=int(short[-1]) if short else 0,
        buffer=max(buffers, default=0),
        context=int(context[1]) if context else 0,
        memory=sum(map(float, _MEMORY_RX.findall(text.rpartition(_AGAIN)[2]))),
    )
    _log.info("loaded: %s", found)
    return found
