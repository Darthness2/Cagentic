"""What holds for every test: nothing of the person's is written, and no real engine is asked.

`logs.py` decides where the log goes when it is first used, so one test without a config folder of
its own was enough for a whole run to write into the real one. And a test left on the default
address asked whatever Ollama runs on this computer: the suite passed in the cloud, and hung
beside a real model.
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
from collections.abc import Iterator

import pytest

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="cagentic-tests-")
os.environ.pop("OLLAMA_HOST", None)

_ENGINES = (11434, 10100)  # Ollama, Magnitude


@pytest.fixture(autouse=True)
def _no_real_engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    connect = socket.socket.connect

    def refused(self: socket.socket, address) -> None:
        if isinstance(address, tuple) and address[1] in _ENGINES:
            raise ConnectionRefusedError(f"tests don't talk to a real engine: {address}")
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", refused)
    # A learning pass begins minutes after a reply, which would be in the middle of another test.
    monkeypatch.setattr("cagentic.learn.QUIET_SECONDS", 3600.0)
    yield
    # A gateway asks for the models as it starts, on a thread. On a busy computer that ran on into
    # the next test and called the stand-in it had put in place of Ollama ("2 == 1", macOS).
    for thread in threading.enumerate():
        if thread.name == "cagentic-model-discovery":
            thread.join(2)
