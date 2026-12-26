"""What holds for every test: nothing of the person's is written, no real engine is asked, and
nothing goes to the internet.

`logs.py` decides where the log goes when it is first used, so one test without a config folder of
its own was enough for a whole run to write into the real one. And a test left on the default
address asked whatever Ollama runs on this computer: the suite passed in the cloud, and hung
beside a real model. Another one went on to GitHub, with the access token of whoever ran the tests,
once the function it had put a stand-in in place of wasn't the one that asks any more.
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
for _name in [name for name in os.environ if name.upper().endswith("_PROXY")]:
    del os.environ[_name]  # through one on this computer, a request to the internet looks local

_ENGINES = (11434, 10100)  # Ollama, Magnitude


@pytest.fixture(autouse=True)
def _no_real_engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    connect = socket.socket.connect

    def refused(self: socket.socket, address) -> None:
        if isinstance(address, tuple) and address[1] in _ENGINES:
            raise ConnectionRefusedError(f"tests don't talk to a real engine: {address}")
        if isinstance(address, tuple) and self.type == socket.SOCK_STREAM:
            if not str(address[0]).startswith(("127.", "localhost", "::1")):
                raise ConnectionRefusedError(f"tests don't talk to the internet: {address}")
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


@pytest.fixture
def model_is_there(monkeypatch):
    """For a test whose model is a stand-in: it is installed and in memory. The terminal looks for
    that before it asks anything, and there is no Ollama here."""
    from cagentic import model_choice, terminal_models

    def prepare(cfg, *, named="", project="", ask=False):
        return named or project or cfg.get("model") or "test-model", False

    monkeypatch.setattr(model_choice, "prepare", prepare)
    monkeypatch.setattr(
        model_choice, "resolve", lambda typed, _cfg, **_kw: model_choice.Model(typed, typed)
    )
    monkeypatch.setattr(terminal_models.Engines, "get_ready", lambda *_: 0)
