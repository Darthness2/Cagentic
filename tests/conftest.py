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

import pytest

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="cagentic-tests-")
os.environ.pop("OLLAMA_HOST", None)

_ENGINES = (11434, 10100)  # Ollama, Magnitude


@pytest.fixture(autouse=True)
def _no_real_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    connect = socket.socket.connect

    def refused(self: socket.socket, address) -> None:
        if isinstance(address, tuple) and address[1] in _ENGINES:
            raise ConnectionRefusedError(f"tests don't talk to a real engine: {address}")
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", refused)
    # Asking first who listens is for Windows, and would go past a test's own `requests.post`.
    monkeypatch.setattr("cagentic.ollama_client._REFUSES_SLOWLY", False)
    # A learning pass begins minutes after a reply, which would be in the middle of another test.
    monkeypatch.setattr("cagentic.learn.QUIET_SECONDS", 3600.0)
