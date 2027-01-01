"""What holds for every test: nothing of the person's is written, no real engine is asked, and
nothing leaves this computer.

`logs.py` decides where the log goes when it is first used, so one test without a config folder of
its own was enough for a whole run to write into the real one. And a test left on the default
address asked whatever Ollama runs on this computer: the suite passed in the cloud, and hung
beside a real model.

Two tests sent the GitHub token of whoever ran them to github.com. Their stand-in stood where the
request was no longer made, and nobody noticed, because the real GitHub answered. So a request to
another computer ends here as if there were no connection, and the test fails with its address: the
stand-in belongs where the request is made. The browser tests' app runs in this process, too.
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from urllib.parse import urlsplit

import pytest
import requests

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="cagentic-tests-")
os.environ.pop("OLLAMA_HOST", None)
for _name in [name for name in os.environ if name.upper().endswith("_PROXY")]:
    del os.environ[_name]  # through one on this computer, a request to the internet looks local

from cagentic.loopback import is_this_computer

_ENGINES = (11434, 10100)  # Ollama, Magnitude
_asked: list[str] = []  # what another computer was asked for
_older: set[threading.Thread] = set()  # left running by an earlier test: not this one's fault
_send, _open = requests.adapters.HTTPAdapter.send, urllib.request.OpenerDirector.open
_look_up = socket.getaddrinfo


def _leaves(url: str) -> bool:
    at = urlsplit(url)
    if is_this_computer(at.hostname or ""):
        return False
    if threading.current_thread() not in _older:
        _asked.append(f"{at.scheme}://{at.hostname}{at.path}")
    return True


def _only_here_send(self, request, *args, **kwargs):
    # A test with a web of its own on this computer looks its names up itself. A proxy wouldn't.
    own = socket.getaddrinfo is not _only_here_look_up
    through = requests.utils.select_proxy(request.url, kwargs.get("proxies"))
    if (through or not own) and _leaves(request.url):
        raise requests.ConnectionError("no connection", request=request)
    return _send(self, request, *args, **kwargs)


def _only_here_open(self, fullurl, *args, **kwargs):
    if _leaves(getattr(fullurl, "full_url", fullurl)):
        raise urllib.error.URLError("no connection")
    return _open(self, fullurl, *args, **kwargs)


def _only_here_look_up(host, *args, **kwargs):  # whatever else connects: mail, a plain socket
    name = host.decode() if isinstance(host, bytes) else host or ""
    if _leaves(f"any://{f'[{name}]' if ':' in name else name}"):
        raise socket.gaierror(socket.EAI_NONAME, "no connection")
    return _look_up(host, *args, **kwargs)


# Once for the whole run, not test by test: a thread that outlives its test is held back as well.
requests.adapters.HTTPAdapter.send = _only_here_send
urllib.request.OpenerDirector.open = _only_here_open
socket.getaddrinfo = _only_here_look_up


@pytest.fixture(autouse=True)
def _nothing_leaves_this_computer() -> Iterator[list[str]]:
    _asked.clear()
    _older.clear()
    _older.update(t for t in threading.enumerate() if t is not threading.main_thread())
    yield _asked
    assert not _asked, f"asked another computer, so it needs a stand-in: {', '.join(_asked)}"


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
    # A program that ends frees the models it used: here those of all the tests before, too.
    monkeypatch.setattr("cagentic.ollama_client._LAST_ASKED", {})
    # A learning pass begins minutes after a reply, which would be in the middle of another test.
    monkeypatch.setattr("cagentic.learn.QUIET_SECONDS", 3600.0)
    yield
    # A gateway asks for the models as it starts, on a thread. On a busy computer that ran on into
    # the next test and called the stand-in it had put in place of Ollama ("2 == 1", macOS).
    for thread in threading.enumerate():
        if thread.name == "cagentic-model-discovery":
            thread.join(2)


@pytest.fixture(autouse=True)
def system_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Stands in for the variables the system hands to a new Ollama, which on Windows are in the
    registry: no test reads the person's, writes them, or ends an Ollama of theirs."""
    from cagentic import ollama_env

    kept: dict[str, str] = {}

    def write(wanted: dict[str, str]) -> None:
        kept.update(wanted)
        for name in [name for name, value in kept.items() if not value]:
            del kept[name]

    monkeypatch.setattr(ollama_env, "_read", lambda name: kept.get(name, ""))
    monkeypatch.setattr(ollama_env, "_write_windows", write)
    monkeypatch.setattr(ollama_env, "_write_mac", write)
    monkeypatch.setattr(ollama_env, "stop", lambda: None)
    for name in (ollama_env.KIND, ollama_env.FLASH):
        monkeypatch.setenv(name, "")  # so that it is put back when a test changed it
        monkeypatch.delenv(name)
    return kept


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
