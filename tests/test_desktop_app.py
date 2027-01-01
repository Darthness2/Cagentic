"""The desktop app: the gateway UI in a native window, and the first-run setup in front of it.

None of this opens a window. pywebview is an optional extra and CI has no display, so the window
is a fake that records what the shell asked of it; what is under test is the shell's decisions —
which model it starts with, which setup screen it shows, where it points the window — and the
serve-mode hook it relies on in cli.py.
"""

from __future__ import annotations

import errno
import http.server
import io
import json
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import cli, config, desktop, hardware, model_memory, ollama_client

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("CAGENTIC_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    # Twenty seconds after a start it asks GitHub, from a thread that outlives the test.
    monkeypatch.setattr("cagentic.updater.UpdateManager.start", lambda self: None)
    return tmp_path


class FakeWindow:
    def __init__(self) -> None:
        self.scripts: list[str] = []
        self.loaded_url: str | None = None

    def evaluate_js(self, script: str) -> None:
        self.scripts.append(script)

    def load_url(self, url: str) -> None:
        self.loaded_url = url

    def splash_views(self) -> list[str]:
        views = []
        for script in self.scripts:
            if "cagenticSplash.show(" in script:
                payload = script.split("cagenticSplash.show(", 1)[1].rsplit(")", 1)[0]
                views.append(json.loads(payload)["view"])
        return views


def make_app(tmp_path) -> tuple[desktop.DesktopApp, FakeWindow]:
    app = desktop.DesktopApp(tmp_path / "desktop.log")
    window = FakeWindow()
    app.window = window
    app.on_loaded()
    return app, window


def listed(*names: str, **facts) -> list[dict]:
    """Models as Ollama's `/api/tags` lists them."""
    return [{"name": name, **facts} for name in names]


def ollama_lists(monkeypatch, models: list[dict]) -> None:
    client = "cagentic.ollama_client.OllamaClient"
    monkeypatch.setattr(f"{client}.list_models_detailed", lambda self: models)
    monkeypatch.setattr(f"{client}.loaded_models", lambda self, *a, **k: [])


# ---------------------------------------------------------------- choosing a model ----------


def test_an_installed_chat_model_is_preferred_over_an_embedding_model():
    models = listed("nomic-embed-text:latest", "phi3:mini", "llama3.2:latest", "qwen3:8b")
    assert desktop.pick_installed_model(models) == "qwen3:8b"
    assert desktop.pick_installed_model(listed("nomic-embed-text:latest")) is None
    assert desktop.pick_installed_model(listed("phi3:mini")) == "phi3:mini"
    assert desktop.pick_installed_model(listed("hf.co/someone/Qwen3-GGUF:Q4_K_M")) is not None


def test_an_embedding_model_is_never_chosen_whatever_its_name():
    # What Ollama 0.40 says about these two. Neither name has "embed" in it, so the app opened
    # on one of them, beside a model that could have answered.
    embedding = listed(
        "bge-m3:latest",
        "all-minilm:latest",
        capabilities=["embedding"],
        details={"family": "nomic-bert"},
    )
    chat = listed("hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M", capabilities=["completion"])
    assert desktop.pick_installed_model(embedding + chat) == chat[0]["name"]
    assert desktop.pick_installed_model(embedding) is None


def test_a_cloud_model_in_ollamas_list_is_never_chosen_unasked():
    cloud = listed("gpt-oss:120b-cloud", remote_host="https://ollama.com", capabilities=["tools"])
    assert desktop.pick_installed_model(cloud) is None
    assert desktop.pick_installed_model(cloud + listed("phi3:mini")) == "phi3:mini"


def test_the_choice_skips_what_cannot_run_and_prefers_what_can_act(monkeypatch):
    GB = 1024**3
    monkeypatch.setattr("cagentic.hardware.detect", lambda: hardware.Hardware(ram=16 * GB))
    broken = listed("qwen3:4b", size=2 * GB, capabilities=["completion", "tools"])
    too_big = listed("qwen3:235b", size=142 * GB, capabilities=["completion", "tools"])
    no_tools = listed("gemma3:4b", size=3 * GB, capabilities=["completion", "vision"])
    good = listed("mistral:7b", size=4 * GB, capabilities=["completion", "tools"])

    def problem(model: dict) -> str:
        return "this Ollama is too old for it" if model["name"] == "qwen3:4b" else ""

    pick = desktop.pick_installed_model
    assert pick(broken + too_big + no_tools + good, problem) == "mistral:7b"
    assert pick(broken + too_big + no_tools, problem) == "gemma3:4b"
    assert pick(broken + too_big, problem) == "qwen3:235b", "better than no model at all"
    assert pick(broken, problem) is None


def test_the_choice_knows_a_mixture_of_experts_from_an_ordinary_model(monkeypatch):
    """36 GB run well with 48 GB of memory, if only a part is at work. As if it were an ordinary
    model it counted as too big, and the smallest one here was chosen."""
    GB = 1024**3
    monkeypatch.setattr("cagentic.hardware.detect", lambda: hardware.Hardware(ram=48 * GB))
    small = listed("phi3:mini", size=2 * GB)
    by_name = listed("qwen4:35b-a3b", size=36 * 10**9)
    by_kind = listed("hf.co/a/Qwen4-GGUF:Q8_0", size=36 * 10**9, details={"family": "qwen4exp"})
    assert desktop.pick_installed_model(small + by_name) == "qwen4:35b-a3b"
    assert desktop.pick_installed_model(small + by_kind) == "hf.co/a/Qwen4-GGUF:Q8_0"


def test_first_run_with_models_installed_saves_one_and_starts(tmp_path, monkeypatch):
    ollama_lists(monkeypatch, listed("llama3.2:latest"))
    app, window = make_app(tmp_path)
    assert app._prepare() == "llama3.2:latest"
    assert config.load()["model"] == "llama3.2:latest", "the CLI should find the same model"


def test_the_app_opens_without_a_model(tmp_path, monkeypatch):
    """A computer without a model was held on a screen that offered two old ones and nothing else:
    no way in for somebody with only a cloud key, or who had just deleted their last model."""
    ollama_lists(monkeypatch, [])
    app, window = make_app(tmp_path)
    assert app._prepare() == ""
    ollama_lists(monkeypatch, listed("nomic-embed-text:latest"))
    assert app._prepare() == "", "an embedding model can't answer anybody"
    assert set(window.splash_views()) == {"starting"}


def test_a_cloud_model_needs_no_ollama(tmp_path, monkeypatch):
    def unreachable(self):
        raise AssertionError("a cloud model must not wait on Ollama")

    monkeypatch.setattr("cagentic.ollama_client.OllamaClient.list_models_detailed", unreachable)
    cfg = config.load()
    cfg["model"] = "anthropic:claude-sonnet-5-5"
    config.save(cfg)
    app, _ = make_app(tmp_path)
    assert app._prepare() == "anthropic:claude-sonnet-5-5"


def ollama_is_off(monkeypatch, *, installed: bool) -> None:
    from cagentic.ollama_client import OllamaUnreachableError

    def down(self, *a, **k):
        raise OllamaUnreachableError("connection refused")

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(f"cagentic.ollama_client.OllamaClient.{question}", down)
    monkeypatch.setattr(
        desktop, "ollama_launch_command", lambda: ["ollama", "serve"] if installed else None
    )


def nobody_is(name: str) -> bool:
    """Whether every thread called *name* has come to its end, or does within two seconds."""
    for _ in range(100):
        if not any(t.name == name for t in threading.enumerate()):
            return True
        time.sleep(0.02)
    return False


def choose(model: object) -> None:
    cfg = config.load()
    cfg["model"] = model
    config.save(cfg)


def test_missing_ollama_shows_the_install_screen(tmp_path, monkeypatch):
    ollama_is_off(monkeypatch, installed=False)
    monkeypatch.setattr(desktop.DesktopApp, "_watch_for_ollama", lambda self, client: None)
    app, window = make_app(tmp_path)
    for model in (None, "qwen3:8b"):
        choose(model)
        assert app._prepare() is None
        assert window.splash_views()[-1] == "ollama"


@pytest.mark.parametrize("model", ["", "qwen3:8b"])
def test_the_app_can_be_opened_without_ollama(tmp_path, monkeypatch, model):
    ollama_is_off(monkeypatch, installed=False)
    choose(model)
    app, window = make_app(tmp_path)
    assert app._prepare() is None
    desktop.DesktopApi(app).skip_setup()
    assert app._retry.is_set(), "a click on the start screen moves the start on"
    assert app._prepare() == model
    assert nobody_is("cagentic-ollama-watch")


@pytest.mark.parametrize("host", ["http://127.0.0.1:11434", "http://nas:11434"])
def test_use_chatgpt_or_claude_instead_leads_to_their_keys(tmp_path, monkeypatch, host):
    """It opened a page that asked for Ollama once more. The button of the other screen, about an
    Ollama somewhere else, says "Open Cagentic anyway", and that is all it does."""
    app, window = make_app(tmp_path)
    app._show_ollama_missing(host)
    desktop.DesktopApi(app).skip_setup()
    app._loaded.set()
    app._on_gateway(Gateway("openai:gpt-5.2"))
    page = "http://127.0.0.1:18765/?shell=desktop"
    assert window.loaded_url == page + ("&open=keys" if "127" in host else "")


def test_an_installed_ollama_is_not_waited_for(tmp_path, monkeypatch):
    """The window stood on "Starting Ollama…" for up to 25 seconds, and then said that Ollama
    didn't start, on a computer where it only needed 30. The app is there meanwhile."""
    ollama_is_off(monkeypatch, installed=True)
    monkeypatch.setattr(
        desktop, "start_ollama", lambda *a: pytest.fail("the page is there before Ollama")
    )
    app, window = make_app(tmp_path)
    for model in ("", "qwen3:8b"):
        choose(model)
        assert app._prepare() == model
    assert set(window.splash_views()) == {"starting"}


@pytest.mark.parametrize("model", ["", "qwen3:8b"])
def test_an_ollama_that_answers_slowly_does_not_hold_the_window_back(tmp_path, monkeypatch, model):
    """It is there, so the app can open: it stood on "Looking for Ollama…" for six seconds."""
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    app, window = make_app(tmp_path)
    with socket.create_server(("127.0.0.1", 0)) as busy:  # takes the call and says nothing
        cfg = config.load()
        cfg.update(model=model, host=f"http://127.0.0.1:{busy.getsockname()[1]}")
        config.save(cfg)
        start = time.monotonic()
        assert app._prepare() == model
        assert time.monotonic() - start < 3


def test_a_computer_that_does_not_even_refuse_is_not_waited_for(tmp_path, monkeypatch):
    """Windows needs seconds to find out that nobody listens, here or on a computer that is off."""
    over = threading.Event()
    monkeypatch.setattr(
        "cagentic.ollama_client.OllamaClient.loaded_models", lambda self, *a, **k: over.wait(20)
    )
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr(desktop.DesktopApp, "_watch_for_ollama", lambda self, client: None)
    app, window = make_app(tmp_path)
    for host, opens in (("http://localhost:11434", None), ("http://192.0.2.7:11434", "qwen3:8b")):
        cfg = config.load()
        cfg.update(model="qwen3:8b", host=host)
        config.save(cfg)
        start = time.monotonic()
        assert app._prepare() == opens, "without an Ollama here either, the start screen says so"
        assert time.monotonic() - start < 3
    over.set()


class Ollama:
    """An Ollama that is off until something starts it, for whoever asks how it is."""

    def __init__(self, monkeypatch, *, installed: bool = True, comes_up: bool = True) -> None:
        self.up = threading.Event()
        self.starts: list[list[str]] = []
        self.host = "http://127.0.0.1:11434"
        self._comes_up = comes_up
        monkeypatch.setattr(desktop, "_starts", {})
        monkeypatch.setattr(ollama_client, "_FACTS", {})
        monkeypatch.setattr(desktop, "OLLAMA_LOOK", 0.01)
        monkeypatch.setattr(
            desktop, "ollama_launch_command", lambda: ["ollama", "serve"] if installed else None
        )
        monkeypatch.setattr(desktop, "start_ollama", self._start)

    def _start(self, command, host=""):
        self.starts.append(command)
        if self._comes_up:
            threading.Timer(0.1, self.up.set).start()
        return True

    def loaded_models(self, strict=False, timeout=5):
        from cagentic.ollama_client import OllamaUnreachableError

        if not self.up.is_set():
            raise OllamaUnreachableError("nothing is listening")
        return []


def test_ollama_is_started_once_however_many_ask_for_it(monkeypatch):
    """The start of the app, a message and a download each started an Ollama of their own when
    they found it missing in the same second, and each gave up on its own after 25 seconds."""
    ollama = Ollama(monkeypatch)
    answers: list[str] = []
    asking = [
        threading.Thread(target=lambda: answers.append(desktop.wake_ollama(ollama)))
        for _ in range(5)
    ]
    for thread in asking:
        thread.start()
    assert desktop.ollama_is_starting(ollama.host)
    for thread in asking:
        thread.join(5)
    assert answers == [""] * 5
    assert ollama.starts == [["ollama", "serve"]]
    assert not desktop.ollama_is_starting(ollama.host)

    assert desktop.wake_ollama(ollama) == "" and len(ollama.starts) == 1, "it is running already"
    ollama.up.clear()  # it quit meanwhile, and is needed again
    assert desktop.wake_ollama(ollama) == "" and len(ollama.starts) == 2


def test_an_ollama_that_is_only_slow_is_not_started_again(monkeypatch):
    # It has its port but no answer yet: just started, or out of breath. A second one was started
    # beside it, which on a port of its own would even have gone on running.
    from cagentic.ollama_client import OllamaError

    ollama = Ollama(monkeypatch)
    looks = iter([OllamaError("Ollama stopped responding mid-request."), None])

    def look(strict=False, timeout=5):
        if (answer := next(looks)) is not None:
            raise answer
        return []

    ollama.loaded_models = look
    assert desktop.wake_ollama(ollama) == ""
    assert not ollama.starts


def test_a_port_that_windows_refuses_slowly_is_an_ollama_that_is_off(monkeypatch):
    # On Windows it takes over two seconds until a connection to this computer is refused, which
    # is a timeout by then. It counted as an Ollama that is only slow, and none was started.
    import requests

    from cagentic.ollama_client import OllamaClient

    def times_out(error):
        def get(*a, **k):
            raise error("timed out")

        monkeypatch.setattr("cagentic.ollama_client.requests.get", get)

    times_out(requests.ConnectTimeout)
    assert desktop.ollama_state(OllamaClient()) == "stopped"
    times_out(requests.ReadTimeout)
    assert desktop.ollama_state(OllamaClient()) == "slow"


@pytest.fixture
def listening():
    """The port of a program that answers like an Ollama with nothing in memory, at 127.0.0.1."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET  # noqa: N815

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_a_proxy_is_not_asked_for_an_ollama_on_this_computer(listening, monkeypatch):
    """With a proxy set on the computer the requests to Ollama went there too, and an Ollama that
    was running counted as switched off. A browser never does that."""
    import requests

    from cagentic.gateway import Gateway
    from cagentic.ollama_client import OllamaClient

    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        proxy = f"http://127.0.0.1:{closed.getsockname()[1]}"
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("127.0.0.1", "localhost"):
        assert desktop.ollama_state(OllamaClient(f"http://{name}:{listening}")) == "running"
    # The terminal's /token asks the running app, with the key to it.
    assert Gateway.open_pairing_on_running_gateway(listening, "key") == ({}, None)
    asked_for = requests.utils.get_environ_proxies
    for elsewhere in ("http://192.168.1.20:11434", "http://example.com"):
        assert asked_for(elsewhere)["http"] == proxy, "that one is for the proxy to reach"


def test_localhost_is_looked_for_where_ollama_listens(monkeypatch):
    """ "localhost" is ::1 before it is 127.0.0.1, where Ollama is, and Windows takes two seconds to
    find out that nobody is at the first. They were in front of every request to Ollama."""
    from cagentic import loopback

    there = {("127.0.0.1", 11434), ("::1", 5000), ("192.168.1.20", 11434)}
    tried = []
    a_connection = SimpleNamespace(settimeout=lambda seconds: None)

    def connect(address, *a, **k):
        tried.append(address)
        if address not in there:
            raise ConnectionRefusedError(address)
        return a_connection

    monkeypatch.setattr(loopback, "_connect", connect)
    monkeypatch.setattr(loopback, "_create_connection", connect)
    monkeypatch.setattr(loopback, "_answers_at", {})
    for _ in range(2):
        assert loopback.create_connection(("localhost", 11434), 5) is a_connection
    assert tried == [("127.0.0.1", 11434)] * 2

    tried.clear()  # a server in WSL can be at ::1 only, and is found there from then on
    for _ in range(2):
        assert loopback.create_connection(("localhost", 5000), 5) is a_connection
    assert tried == [("127.0.0.1", 5000), ("::1", 5000), ("::1", 5000)]

    tried.clear()
    loopback.create_connection(("192.168.1.20", 11434), 5)
    with pytest.raises(ConnectionRefusedError):
        loopback.create_connection(("localhost", 1), 5)
    assert tried == [("192.168.1.20", 11434), ("127.0.0.1", 1), ("::1", 1)]


def test_only_connecting_to_this_computer_has_half_a_second(listening):
    """That short limit stayed on the connection. On Windows an Ollama that didn't take what it was
    sent for half a second, because its disk was busy, lost it: a big model on its way into its
    store, or a message with pictures."""
    from cagentic import loopback

    for asked, stays in ((7, 7), (0.2, 0.2), (None, None), (object(), socket.getdefaulttimeout())):
        with loopback.create_connection(("localhost", listening), asked) as connection:
            assert connection.gettimeout() == stays


def test_an_ollama_that_is_off_is_off_at_once():
    """Windows asks a port that refused it three times, half a second apart. With Ollama off every
    page that shows models took a second to open, and the look at the memory called it "slow"."""
    from cagentic import loopback
    from cagentic.ollama_client import OllamaClient

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        nobody = taken.getsockname()[1]
    began = time.monotonic()
    for name in ("localhost", "127.0.0.1", "[::1]"):
        with pytest.raises(ConnectionRefusedError):
            loopback.create_connection((name, nobody), 5)
    assert desktop.ollama_state(OllamaClient(f"http://localhost:{nobody}")) == "stopped"
    # "localhost" is two addresses, so that was six connections, and half a second for each.
    assert time.monotonic() - began < 1.5


def test_ollama_behind_a_proxy_is_not_ours_to_start(monkeypatch):
    # One started here would answer at another address than the one Cagentic asks.
    for host in ("https://localhost", "http://127.0.0.1:8080/ollama", "http://192.168.1.20:11434"):
        ollama = Ollama(monkeypatch)
        ollama.host = host
        assert desktop.wake_ollama(ollama) and not ollama.starts
    for host in ("http://127.0.0.1:11434", "http://localhost:11500", "http://127.0.1.1:11434"):
        ollama = Ollama(monkeypatch)
        ollama.host = host
        assert desktop.wake_ollama(ollama) == "" and ollama.starts


def test_the_reason_why_ollama_cannot_be_started_is_a_sentence(monkeypatch):
    missing = Ollama(monkeypatch, installed=False)
    assert desktop.wake_ollama(missing) == "Ollama isn't installed on this computer."

    elsewhere = Ollama(monkeypatch)
    elsewhere.host = "http://192.168.1.20:11434"
    problem = desktop.wake_ollama(elsewhere)
    assert "http://192.168.1.20:11434" in problem and not elsewhere.starts

    monkeypatch.setattr(desktop, "OLLAMA_PATIENCE", 0.05)
    hangs = Ollama(monkeypatch, comes_up=False)
    assert "doesn't answer" in desktop.wake_ollama(hangs)
    assert not desktop.ollama_is_starting(hangs.host)


def test_ollama_set_up_as_a_linux_service_is_not_started_as_another_user(monkeypatch, tmp_path):
    """The service keeps the models in the folder of a user of its own. `ollama serve`, started by
    Cagentic, answered with an empty list, as if every model had been deleted."""
    (tmp_path / "ollama.service").touch()
    monkeypatch.setattr(desktop, "_SERVICE_FOLDERS", (str(tmp_path),))
    monkeypatch.setattr(desktop, "OLLAMA_SERVICE_PATIENCE", 0.01)
    down = Ollama(monkeypatch, comes_up=False)
    assert "sudo systemctl start ollama" in desktop.wake_ollama(down)
    assert not down.starts and not desktop._can_start(down.host)

    down.host = "http://localhost:11500"  # another one than the service's
    assert desktop._can_start(down.host)


def test_a_start_that_fails_at_once_is_not_waited_for(monkeypatch, caplog):
    class Ended:
        stderr = io.BytesIO(b"Unable to find application named 'Ollama'")

        def poll(self):
            return 1

    ollama = Ollama(monkeypatch)
    monkeypatch.setattr(desktop, "start_ollama", lambda command, host="": Ended())
    assert "stopped again" in desktop.wake_ollama(ollama)
    assert "Unable to find" in caplog.text, "the reason is in the log"


def test_a_mac_that_asks_for_the_password_is_said(monkeypatch, tmp_path):
    """Its first start waits for the password before there is a server: on a real Mac that was
    "doesn't answer. Restart it", which only asks for the password again."""
    monkeypatch.setattr(desktop, "OLLAMA_PATIENCE", 0.05)
    monkeypatch.setattr(desktop, "_MAC_LINK", str(tmp_path / "ollama"))
    first = Ollama(monkeypatch, comes_up=False)
    monkeypatch.setattr(desktop.sys, "platform", "darwin")
    assert "your Mac's password" in desktop.wake_ollama(first)

    (tmp_path / "ollama").symlink_to(tmp_path / "app")
    assert desktop.wake_ollama(first).endswith("Restart it, then try again.")


def test_the_ollama_of_a_mac_is_found_and_opened_by_its_path(monkeypatch, tmp_path):
    """By its name a Mac didn't know it yet right after it was installed ("Unable to find
    application named 'Ollama'"), and one from Homebrew "wasn't installed" for an app that was
    opened from the Dock."""
    monkeypatch.setattr(desktop.sys, "platform", "darwin")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(desktop, "_MAC_APP", tmp_path / "Ollama.app")
    monkeypatch.setattr(desktop, "_MAC_FOLDERS", str(tmp_path / "brew"))
    assert desktop.ollama_launch_command() is None

    brewed = tmp_path / "brew" / "ollama"
    brewed.parent.mkdir()
    brewed.write_text("#!/bin/sh\n")
    brewed.chmod(0o755)
    assert desktop.ollama_launch_command() == [str(brewed), "serve"]

    (tmp_path / "Ollama.app").mkdir()
    command = desktop.ollama_launch_command()
    assert command[0] == "open" and str(tmp_path / "Ollama.app") in command


def test_starting_ollama_does_not_open_its_window(monkeypatch, tmp_path):
    """Ollama's own app opens a chat window unless it is told to start hidden: it covered
    Cagentic at every start, and came up by itself at sign-in."""
    app = tmp_path / "Programs" / "Ollama" / "ollama app.exe"
    app.parent.mkdir(parents=True)
    app.write_bytes(b"")
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    command = desktop.ollama_launch_command()
    assert command[0] == str(app) and "hidden" in command[1:]


def test_ollama_is_started_where_cagentic_looks_for_it(monkeypatch):
    # Settings can name another port. Ollama came up on its usual one, and the wait was in vain.
    seen: list[dict] = []
    monkeypatch.setattr(
        desktop.subprocess, "Popen", lambda command, **kw: seen.append(kw["env"]) or object()
    )
    desktop.start_ollama(["ollama", "serve"], "http://127.0.0.1:11500")
    desktop.start_ollama(["ollama", "serve"], "http://localhost:11434")
    assert seen[0]["OLLAMA_HOST"] == "127.0.0.1:11500"
    assert "OLLAMA_HOST" not in seen[1]
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11500")
    desktop.start_ollama(["ollama", "serve"], "http://127.0.0.1:11500")
    assert seen[2]["OLLAMA_HOST"] == "0.0.0.0:11500", "the person's own setting stands"


def test_ollama_installed_while_cagentic_is_open_comes_up_with_its_server(monkeypatch, tmp_path):
    """Its app finds `ollama.exe` on the PATH only. A Cagentic that was open before Ollama was
    installed has the old one, and on a real Windows machine the app came up without a server."""
    seen: list[dict] = []
    monkeypatch.setattr(
        desktop.subprocess, "Popen", lambda command, **kw: seen.append(kw["env"]) or object()
    )
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setenv("PATH", "from before")
    app = tmp_path / "Ollama" / "ollama app.exe"
    desktop.start_ollama([str(app), "hidden"])
    assert seen[0]["PATH"].split(desktop.os.pathsep) == [str(app.parent), "from before"]


def test_an_ollama_that_answered_a_minute_ago_is_not_called_missing(monkeypatch):
    """One from Docker or the zip isn't where an installer puts it, so when it stopped while a
    message loaded its model it "wasn't installed on this computer"."""
    stopped = Ollama(monkeypatch, installed=False)
    monkeypatch.setattr(ollama_client.requests, "get", lambda *a, **k: Listed())
    ollama_client.OllamaClient(stopped.host).list_models_detailed()
    said = "Ollama isn't running. Start it, then try again."
    assert desktop.wake_ollama(stopped) == said
    assert model_memory._cannot_start(stopped.host) == said
    assert desktop.ollama_is_missing("http://127.0.0.1:11500"), "nobody has seen one there"


class Listed:
    """Ollama's list of models with one in it."""

    status_code = 200
    text = ""

    def json(self) -> dict:
        return {"models": [{"name": "llama3.2:latest"}]}


def test_trying_again_leaves_one_watcher_and_the_old_ones_keep_quiet(tmp_path, monkeypatch):
    """Each press left one more thread watching for Ollama. When it appeared they all moved the
    screen on, one after the other."""
    from cagentic.ollama_client import OllamaUnreachableError

    up = threading.Event()

    def ask(self, *a, **k):
        if not up.is_set():
            raise OllamaUnreachableError("connection refused")
        return []

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(f"cagentic.ollama_client.OllamaClient.{question}", ask)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr(desktop, "OLLAMA_POLL", 0.01)
    app, window = make_app(tmp_path)
    for _ in range(4):
        assert app._prepare() is None
    assert window.splash_views()[-1] == "ollama"

    up.set()
    assert app._retry.wait(5), "Ollama is there now, so the start goes on by itself"
    app._retry.clear()
    assert app._prepare() == ""
    before = len(window.scripts)
    assert not app._retry.wait(0.3), "a watcher from an earlier try moved the start on again"
    assert len(window.scripts) == before, "and drew over the screen"
    assert nobody_is("cagentic-ollama-watch")


def test_try_again_tries_again_whatever_went_wrong(tmp_path, monkeypatch):
    """After an error the start was over for good. "Try again" put "Starting…" on the screen,
    and nothing was there any more to start anything."""
    app, window = make_app(tmp_path)
    tries = []

    def prepare():
        tries.append(1)
        if len(tries) == 1:
            raise ValueError("Port out of range 0-65535")
        return "qwen3:8b"

    monkeypatch.setattr(app, "_prepare", prepare)
    monkeypatch.setattr(app, "_run", lambda model: app._stop.set())
    boot = threading.Thread(target=app.boot, daemon=True)
    boot.start()
    for _ in range(200):
        if "error" in window.splash_views():
            break
        time.sleep(0.02)
    assert window.splash_views()[-1] == "error"
    assert "Port out of range" not in window.scripts[-1], "a sentence, not Python's words"
    app.retry()
    boot.join(5)
    assert not boot.is_alive() and len(tries) == 2


# ---------------------------------------------------------------- what follows the page -----


class Gateway:
    """As much of the gateway as the shell looks at once the page is there."""

    port = 18765
    start_problem = ""

    def __init__(self, model: str = "") -> None:
        self.model, self.config = model, config.load()
        self.voice_ends: list[bool] = []
        self.voice = SimpleNamespace(stop=lambda: self.voice_ends.append(True))

    def choose_first_model(self, spec: str) -> bool:
        if self.model:
            return False
        self.model = spec
        return True


def test_a_first_model_is_chosen_once_ollama_is_there(tmp_path, monkeypatch):
    """The app is open before Ollama is up, so the choice between the installed models follows."""
    from cagentic.ollama_client import OllamaUnreachableError

    up = threading.Event()

    def ask(self, *a, **k):
        if not up.is_set():
            raise OllamaUnreachableError("connection refused")
        return listed("nomic-embed-text:latest", "qwen3:8b")

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(f"cagentic.ollama_client.OllamaClient.{question}", ask)
    started = []
    monkeypatch.setattr(desktop, "_starts", {})
    monkeypatch.setattr(desktop, "OLLAMA_LOOK", 0.01)
    monkeypatch.setattr(desktop, "OLLAMA_POLL", 0.01)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: ["ollama", "serve"])
    monkeypatch.setattr(desktop, "start_ollama", lambda *a: started.append(up.set()) or object())
    app, window = make_app(tmp_path)
    gateway = Gateway()
    app._catch_up(gateway)
    assert len(started) == 1 and gateway.model == "qwen3:8b"

    busy = Gateway("openai:gpt-5")
    app._catch_up(busy)
    assert busy.model == "openai:gpt-5", "somebody chose one meanwhile"


def test_a_chosen_model_without_its_key_is_not_replaced(tmp_path, monkeypatch):
    # It can't answer now, and is there again with the key. A local one took its place for good.
    ollama_lists(monkeypatch, listed("qwen3:8b"))
    monkeypatch.setattr(desktop, "wake_ollama", lambda client: "")
    choose("openai:gpt-5.2")
    app, _ = make_app(tmp_path)
    gateway = Gateway("")
    app._catch_up(gateway)
    assert gateway.model == ""


def test_the_page_hears_that_ollama_has_come_up(tmp_path, monkeypatch):
    # It asks every 20 seconds, and said "Ollama is off" until then.
    monkeypatch.setattr(desktop, "wake_ollama", lambda client: "")
    app, window = make_app(tmp_path)
    app._catch_up(Gateway("qwen3:8b"))
    page = (ROOT / "cagentic" / "gateway_assets" / "app.js").read_text(encoding="utf-8")
    for ask in ("memPoll", "loadModelCatalog"):
        assert any(f"{ask}()" in script for script in window.scripts)
        assert f"function {ask}(" in page, "the page still has it under this name"


def test_the_window_says_what_is_wrong_with_the_settings_until_it_is_read(tmp_path):
    app, window = make_app(tmp_path)
    app.gateway = Gateway()
    app.gateway.start_problem = 'The address "x" can\'t be used.'
    app._inject_cards()
    assert f"notice({json.dumps(app.gateway.start_problem)})" in window.scripts[-1]
    desktop.DesktopApi(app).dismiss_notice()
    before = len(window.scripts)
    app._inject_cards()  # the page was loaded again
    assert not any('notice("' in script for script in window.scripts[before:])


def test_ollama_is_found_when_it_is_installed_later(tmp_path, monkeypatch):
    from cagentic.ollama_client import OllamaUnreachableError

    looks = []

    def ask(self, *a, **k):
        looks.append(1)
        if len(looks) < 6:
            raise OllamaUnreachableError("connection refused")
        return listed("qwen3:8b")

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(f"cagentic.ollama_client.OllamaClient.{question}", ask)
    monkeypatch.setattr(desktop, "_starts", {})
    monkeypatch.setattr(desktop, "OLLAMA_POLL", 0.01)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    app, _ = make_app(tmp_path)
    gateway = Gateway()
    app._catch_up(gateway)
    assert gateway.model == "qwen3:8b"


# ---------------------------------------------------------------- the handoff --------------


def test_the_window_moves_to_the_gateway_once_it_is_up(tmp_path, monkeypatch):
    seen = {}

    def fake_runtime(options):
        seen["options"] = options
        options.on_gateway(Gateway("openai:gpt-5.2"))
        return 0

    monkeypatch.setattr(cli, "_run_runtime", fake_runtime)
    monkeypatch.setattr(desktop.time, "sleep", lambda s: None)
    app, window = make_app(tmp_path)
    app._run("llama3.2")
    assert seen["options"].mode == "desktop"
    assert seen["options"].stop_event is app._stop
    assert seen["options"].cwd == Path.home(), "never the install folder a shortcut starts in"
    # IPv4 literal: "localhost" can try ::1 first on Windows and the gateway binds IPv4.
    assert window.loaded_url == "http://127.0.0.1:18765/?shell=desktop"


def test_a_runtime_that_dies_early_shows_an_error_not_a_frozen_splash(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_run_runtime", lambda options: 1)
    app, window = make_app(tmp_path)
    app._run("llama3.2")
    assert window.loaded_url is None
    assert window.splash_views()[-1] == "error"


def test_the_page_api_exposes_nothing_but_its_methods(tmp_path):
    """pywebview publishes every public attribute to JavaScript, recursively."""
    api = desktop.DesktopApi(desktop.DesktopApp(tmp_path / "log"))
    public = {name for name in vars(api) if not name.startswith("_")}
    assert public == set()


# ---------------------------------------------------------------- single instance ----------


def test_a_second_launch_brings_the_first_window_forward():
    shown = threading.Event()
    first = desktop.SingleInstance(on_show=shown.set)
    assert first.stays()
    try:
        second = desktop.SingleInstance(on_show=lambda: None)
        assert not second.stays()
        assert shown.wait(2)
    finally:
        first.release()
    third = desktop.SingleInstance(on_show=lambda: None)
    assert third.stays()
    third.release()


@pytest.mark.parametrize(
    ("runs", "said"), [("9.9.9", ""), ("0.6.0", "0.6.0"), (None, "0.7.1 or earlier")]
)
def test_a_new_version_says_that_the_old_one_is_still_running(monkeypatch, runs, said):
    """Installed over one in the tray, the new version brought the old one's window up."""
    first = desktop.SingleInstance()
    assert first.stays()
    try:
        data = json.loads(first._path.read_text(encoding="utf-8"))
        assert data.pop("version") == desktop.__version__
        first._path.write_text(json.dumps(data | ({"version": runs} if runs else {})), "utf-8")
        monkeypatch.setattr(desktop, "__version__", "0.8.0")
        second = desktop.SingleInstance()
        assert not second.stays() and second.older == said
    finally:
        first.release()


def test_the_window_a_second_launch_brings_up_gets_the_keyboard(monkeypatch):
    # Windows gives that right to the launch, which has to pass it on before it asks: the window
    # came up, and what was typed went on into the program used before.
    order: list[str] = []
    monkeypatch.setattr(desktop.desktop_windows, "hand_over_focus", lambda: order.append("focus"))
    first = desktop.SingleInstance(on_show=lambda: None)
    assert first.stays(quietly=True) and not order
    try:
        second = desktop.SingleInstance(on_show=lambda: None)
        ask = second._ask
        monkeypatch.setattr(second, "_ask", lambda verb: order.append(verb) or ask(verb))
        assert not second.stays()
    finally:
        first.release()
    assert order == ["focus", "show"]


def test_of_two_launches_in_the_same_moment_one_stays():
    """Both found nobody and stayed: two windows, two tray icons, two gateways."""
    launches = [desktop.SingleInstance(on_show=lambda: None) for _ in range(8)]
    stayed = []
    line = threading.Barrier(len(launches))

    def launch(instance):
        line.wait(5)
        if instance.stays():
            stayed.append(instance)

    threads = [threading.Thread(target=launch, args=(one,)) for one in launches]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    try:
        assert len(stayed) == 1
    finally:
        for instance in launches:
            instance.release()


def test_a_window_that_is_slow_to_come_up_does_not_look_like_nobody():
    """The one that was asked to come forward did so before it listened again. A third launch got
    no answer for two seconds, took it for a crashed one and opened a second Cagentic."""
    up = threading.Event()
    first = desktop.SingleInstance(on_show=lambda: up.wait(10))
    assert first.stays()
    try:
        for _ in range(3):  # somebody clicks until something happens
            assert not desktop.SingleInstance(on_show=lambda: None).stays()
    finally:
        up.set()
        first.release()


def test_a_launch_while_the_last_cagentic_still_quits_waits_for_it(tmp_path, monkeypatch):
    """It got a window that was going away to come forward, and nothing opened. Half a second
    later it opened beside the quitting one, which stopped the Magnitude it had found, freed the
    model it had just loaded and still had its port."""
    old, _ = make_app(tmp_path)
    old.instance = desktop.SingleInstance(old.bring_forward, old.ending)
    assert old.instance.stays()
    old.on_closed()

    new, window = make_app(tmp_path)
    new.instance = desktop.SingleInstance(new.bring_forward, new.ending)
    started = threading.Event()
    monkeypatch.setattr(new, "_prepare", lambda: started.set() or new._stop.set())
    boot = threading.Thread(target=new.boot)
    try:
        assert new.instance.stays(), "the one that is there is going away"
        boot.start()
        assert not started.wait(0.5)
        assert "closing" in window.scripts[-1], "it says what it waits for"
        old.instance.release()  # its process has come to its end
        assert started.wait(10)
        assert desktop.SingleInstance(on_show=lambda: None)._ask("ping"), "the new one is there"
    finally:
        old.instance.release()
        new._stop.set()
        boot.join(10)
        new.instance.release()


def test_a_launch_while_an_update_goes_in_leaves_it_alone(tmp_path):
    """The installer waits until no Cagentic runs, and opens the new one itself."""
    app, _ = make_app(tmp_path)
    app.instance = desktop.SingleInstance(app.bring_forward, app.ending)
    assert app.instance.stays()
    app._restart_for_update()
    try:
        assert not desktop.SingleInstance(on_show=lambda: None).stays()
    finally:
        app.instance.release()


def test_the_uninstaller_has_the_running_app_quit(tmp_path):
    assert desktop.SingleInstance().end_the_other(1), "nobody is there"
    asked = threading.Event()
    app = desktop.SingleInstance(on_quit=asked.set)
    assert app.stays()
    try:
        assert not desktop.SingleInstance().end_the_other(0.5), "it was asked, and is still there"
        assert asked.wait(2)
        ending = threading.Timer(0.5, app.release)
        ending.start()
        before = time.monotonic()
        assert desktop.SingleInstance().end_the_other(10)
        assert time.monotonic() - before > 0.3, "not before it has ended"
    finally:
        app.release()
    assert desktop.SingleInstance().alone(), "and nothing is left behind"


def test_window_preferences_round_trip():
    desktop.save_prefs({"width": 1400, "height": 900, "theme": "light"})
    prefs = desktop.load_prefs()
    assert prefs["width"] == 1400
    assert desktop.resolve_theme(prefs) == "light"


@pytest.mark.parametrize(
    "text",
    [
        '{"width": "wide", "height": null, "x": "left", "y": []}',
        '{"width": NaN, "height": 1e999, "x": Infinity, "y": NaN}',
        '{"width": [1], "height": {"px": 900}, "x": true, "y": 100}',
        '{"width": 1000000000, "height": -5, "x": 100}',
        '["width", 900]',
        '{"width": 14',
        "",
    ],
)
def test_no_saved_window_size_keeps_the_app_from_opening(text, monkeypatch):
    # Not the screen of the computer that runs the tests.
    monkeypatch.setattr(desktop.desktop_windows, "work_area", lambda x, y, width: None)
    (desktop._desktop_dir() / "window.json").write_text(text, encoding="utf-8")
    assert desktop.window_box(desktop.load_prefs()) == {
        "width": 1280,
        "height": 840,
        "x": None,
        "y": None,
    }


def test_the_window_opens_where_it_was_unless_it_was_minimised(tmp_path, monkeypatch):
    """Quit from the tray with the window minimised: its real size and place are still known."""
    monkeypatch.setattr(desktop.desktop_windows, "work_area", lambda x, y, width: None)
    app, _window = make_app(tmp_path)
    app.on_resized(1500, 900)
    app.on_moved(200, 120)
    app.on_moved(-32000, -32000)  # what Windows says of a minimised window
    app.on_resized(160, 28)
    app._remember_geometry()
    where = {"width": 1500, "height": 900, "x": 200, "y": 120}
    assert desktop.window_box(desktop.load_prefs()) == where


SCREEN = (0, 0, 1920, 1040)  # what the taskbar leaves of a full-HD monitor
LEFT_ONE = (-1600, 60, 0, 900)


@pytest.mark.parametrize(
    ("area", "saved", "opens"),
    [
        # As it was, also when Windows put it beside another window (its frame is over the edge).
        (SCREEN, (1200, 800, 300, 100), (1200, 800, 300, 100)),
        (SCREEN, (974, 1047, -7, 0), (974, 1040, -7, 0)),
        # On a monitor to the left of the main one. It was forgotten at every start.
        (LEFT_ONE, (1000, 700, -1500, 100), (1000, 700, -1500, 100)),
        # The monitor it was on is gone: Windows then names the main one.
        (SCREEN, (1200, 800, 2100, 100), (1200, 800, None, None)),
        (SCREEN, (1200, 800, -1500, 100), (1200, 800, None, None)),
        (SCREEN, (1200, 800, 300, -900), (1200, 800, None, None)),
        # Half of it was on the one that is gone.
        (SCREEN, (1200, 800, 1500, 700), (1200, 800, 730, 250)),
        # A laptop at 150 %: the first window was taller than the screen, and the message box was
        # below its edge.
        ((0, 0, 1280, 672), None, (1280, 672, None, None)),
        ((0, 0, 1280, 672), (1800, 1000, 40, 30), (1280, 672, 10, 10)),
        # A screen too small for the page still gets the whole page.
        ((0, 0, 700, 400), None, (760, 520, None, None)),
    ],
)
def test_the_window_opens_in_full_view_on_a_screen_that_is_there(monkeypatch, area, saved, opens):
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop.desktop_windows, "work_area", lambda x, y, width: area)
    names = ("width", "height", "x", "y")
    assert desktop.window_box(dict(zip(names, saved or ()))) == dict(zip(names, opens))


class NativeWindow(FakeWindow):
    """A window as Qt has it; on Windows the app asks Windows for the same."""

    def __init__(self) -> None:
        super().__init__()
        self.native = self
        self.state = "normal"
        self.asked: list[str] = []
        self.on_top = False

    def isMinimized(self) -> bool:
        return self.state == "minimized"

    def isMaximized(self) -> bool:
        return self.state == "maximized"

    def show(self) -> None:
        self.asked.append("show")

    def restore(self) -> None:
        self.asked.append("restore")
        self.state = "normal"

    def destroy(self) -> None:
        self.state = "gone"
        del self.native


def on_windows(monkeypatch, window: NativeWindow) -> None:
    """The same window with Windows' own words for its state."""
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop.desktop_windows, "shape", lambda hwnd: window.state if hwnd else "")
    monkeypatch.setattr(
        desktop.DesktopApp, "_hwnd", lambda self: 7 if hasattr(window, "native") else 0
    )


@pytest.mark.parametrize("windows", [True, False])
def test_a_window_that_filled_the_screen_does_so_again(tmp_path, monkeypatch, windows):
    """It came back as a normal window as large as the screen, and "restore" did nothing."""
    desktop.save_prefs({"theme": "dark"})  # or Windows' registry is asked for one
    monkeypatch.setattr(desktop.sys, "platform", "linux")
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = window = NativeWindow()
    if windows:
        on_windows(monkeypatch, window)
    app.on_resized(1100, 700)
    app.on_moved(200, 120)
    window.state = "maximized"
    app.on_resized(1936, 1056)
    app.on_moved(-8, -8)
    app._quit_now()
    prefs = desktop.load_prefs()
    assert prefs["maximized"] is True
    assert [prefs[name] for name in ("width", "height", "x", "y")] == [1100, 700, 200, 120]
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = window = NativeWindow()
    if windows:
        on_windows(monkeypatch, window)
    app.on_closing()  # there is no tray: the window goes
    assert desktop.load_prefs()["maximized"] is False


def test_opening_from_the_tray_leaves_the_size_alone(tmp_path, monkeypatch):
    """Each click on the tray icon, and each second launch, gave a window that filled the screen
    its small size back."""
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = window = NativeWindow()
    on_windows(monkeypatch, window)
    back, seen = [], []
    monkeypatch.setattr(desktop.desktop_windows, "unminimise", back.append)
    monkeypatch.setattr(
        desktop.desktop_windows, "bring_into_view", lambda hwnd: seen.append(window.asked.copy())
    )
    for state in ("normal", "maximized"):
        window.state = state
        window.asked.clear()
        app.bring_forward()
        assert window.state == state and not back
        assert seen.pop() == [], "put on a screen before it shows"
    window.state = "minimized"
    app.bring_forward()
    assert back == [7] and "restore" not in window.asked


def test_the_window_comes_to_the_front_on_its_own_thread(tmp_path, monkeypatch):
    """pywebview puts it on top on the thread that asks, with Python's lock in its hand. Windows
    then waits for the window's thread, which may be waiting for that lock: the app stood still."""
    generic = {"Func": {"Type": lambda do: do}, "Type": "Type"}
    monkeypatch.setitem(sys.modules, "System", SimpleNamespace(**generic))
    done: list[tuple[bool, str]] = []

    class Form:
        def Invoke(self, do) -> None:
            thread = threading.Thread(target=do, name="the window's own")
            thread.start()
            thread.join()

        def __setattr__(self, name: str, value: bool) -> None:
            assert name == "TopMost"
            done.append((value, threading.current_thread().name))

    app = desktop.DesktopApp(tmp_path / "log")
    app.window = window = NativeWindow()
    window.native = Form()
    on_windows(monkeypatch, window)
    monkeypatch.setattr(desktop.desktop_windows, "bring_into_view", lambda hwnd: None)
    app.bring_forward()
    assert window.asked == ["show"]
    assert done == [(True, "the window's own"), (False, "the window's own")]


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_windows_says_how_a_window_is_and_gives_it_back():
    import ctypes

    from cagentic import desktop_windows

    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.restype = ctypes.c_void_p
    hwnd = user32.CreateWindowExW(
        0, "Static", "Cagentic test", 0x00CF0000, 50, 50, 500, 400, None, None, None, None
    )
    handle = ctypes.c_void_p(hwnd)
    assert hwnd
    try:
        assert desktop_windows.shape(hwnd) == "normal"
        user32.ShowWindow(handle, 3)  # SW_SHOWMAXIMIZED
        user32.ShowWindow(handle, 0)  # hidden, as in the tray
        assert desktop_windows.shape(hwnd) == "maximized"
        user32.ShowWindow(handle, 6)  # SW_MINIMIZE
        assert desktop_windows.shape(hwnd) == "minimized"
        desktop_windows.unminimise(hwnd)
        assert desktop_windows.shape(hwnd) == "maximized"
    finally:
        user32.DestroyWindow(handle)
    main = desktop_windows.work_area(None, None, 1280)
    assert main and main[2] > main[0] and main[3] > main[1]
    assert desktop_windows.work_area(-15_000, 100, 1280) == main, "there is no screen that far out"


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
@pytest.mark.parametrize("filled_the_screen", [False, True])
def test_a_window_whose_screen_is_gone_opens_on_another_one(filled_the_screen):
    """Windows moves a window when its screen is unplugged, but not one that is in the tray."""
    import ctypes

    from cagentic import desktop_windows

    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.restype = user32.MonitorFromWindow.restype = ctypes.c_void_p
    hwnd = user32.CreateWindowExW(
        0, "Static", "Cagentic test", 0x00CF0000, 50, 50, 500, 400, None, None, None, None
    )
    handle = ctypes.c_void_p(hwnd)
    try:
        if filled_the_screen:
            user32.ShowWindow(handle, 3)
            user32.ShowWindow(handle, 0)
        user32.SetWindowPos(handle, None, 25_000, 300, 500, 400, 0x14)  # nothing else changes
        assert not user32.MonitorFromWindow(handle, 0)
        desktop_windows.bring_into_view(hwnd)
        assert user32.MonitorFromWindow(handle, 0)
        assert desktop_windows.shape(hwnd) == ("maximized" if filled_the_screen else "normal")
        place = desktop_windows._Placement(length=ctypes.sizeof(desktop_windows._Placement))
        user32.GetWindowPlacement(handle, ctypes.byref(place))
        desktop_windows.bring_into_view(hwnd)
        again = desktop_windows._Placement(length=ctypes.sizeof(desktop_windows._Placement))
        user32.GetWindowPlacement(handle, ctypes.byref(again))
        assert bytes(place) == bytes(again), "one that is in view stays where it is"
    finally:
        user32.DestroyWindow(handle)


# ---------------------------------------------------------------- the page's browser -------


class Event:
    """A .NET event, as far as `+=` and raising it go."""

    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def __call__(self, *args) -> None:
        for handler in self.handlers:
            handler(*args)


class MenuEntries(list):
    """WebView2's IList of what the menu for a right click holds."""

    def __init__(self, *entries: str) -> None:
        super().__init__(
            SimpleNamespace(Name="" if e == "-" else e, Kind="Separator" if e == "-" else "Command")
            for e in entries
        )

    Count = property(len)
    RemoveAt = list.pop

    def names(self) -> list[str]:
        return [entry.Name or "-" for entry in self]


@pytest.fixture
def webview2(monkeypatch):
    """The window of pywebview on Windows, with the browser in it."""
    generic = {"Func": {"Type": lambda do: do}, "Type": "Type"}
    monkeypatch.setitem(sys.modules, "System", SimpleNamespace(**generic))
    core = SimpleNamespace(
        ProcessFailed=Event(),
        ContextMenuRequested=Event(),
        PermissionRequested=Event(),
        Settings=SimpleNamespace(AreDefaultContextMenusEnabled=False),
        reloads=[],
        devtools=[],
    )
    core.Reload = lambda: core.reloads.append(True)
    core.CallDevToolsProtocolMethodAsync = lambda *call: core.devtools.append(call)
    view = SimpleNamespace(CoreWebView2=core, ZoomFactor=1.0)
    return SimpleNamespace(browser=SimpleNamespace(webview=view), Invoke=lambda do: do())


@pytest.mark.parametrize(
    ("address", "what", "allowed"),
    [
        ("http://127.0.0.1:8700/", "Microphone", True),
        ("https://example.com/", "Microphone", False),
        ("http://127.0.0.1:8700/", "Camera", False),
    ],
)
def test_only_our_own_page_gets_the_microphone_unasked(webview2, address, what, allowed):
    from cagentic import desktop_windows

    desktop_windows.set_up_page(webview2, 1.0, lambda: None)

    class State(str):
        Allow = "Allow"

    args = SimpleNamespace(Uri=address, PermissionKind=what, State=State("Default"))
    webview2.browser.webview.CoreWebView2.PermissionRequested(None, args)
    assert args.State == ("Allow" if allowed else "Default")


@pytest.mark.parametrize(
    ("there", "left"),
    [
        # A misspelt word in the message box.
        (
            "spellCheck spellCheck addToDictionary - emoji - undo redo - cut copy paste "
            "pasteAsPlainText selectAll - webCapture - print - inspectElement",
            "spellCheck spellCheck addToDictionary - emoji - undo redo - cut copy paste "
            "pasteAsPlainText selectAll",
        ),
        ("copy - print - share", "copy"),
        ("openLinkInNewWindow - saveLinkAs copyLink - inspectElement", "copyLink"),
        ("back reload - saveAs print - share", ""),  # beside everything
        ("", ""),
    ],
)
def test_a_right_click_offers_what_is_for_text_and_not_a_browsers_menu(webview2, there, left):
    """It offered nothing at all: no pasting with the mouse, and no help with a misspelt word."""
    from cagentic import desktop_windows

    desktop_windows.set_up_page(webview2, 1.25, lambda: pytest.fail("lost"))
    core = webview2.browser.webview.CoreWebView2
    assert (
        core.Settings.AreDefaultContextMenusEnabled and webview2.browser.webview.ZoomFactor == 1.25
    )
    asked = SimpleNamespace(MenuItems=MenuEntries(*there.split()), Handled=None)
    core.ContextMenuRequested(core, asked)
    assert asked.MenuItems.names() == left.split()
    assert asked.Handled is (not left), "nothing to offer, so no empty box either"
    broken = SimpleNamespace(MenuItems=None, Handled=None)
    core.ContextMenuRequested(core, broken)
    assert broken.Handled is True, "rather none than one with Back in it"


def test_a_page_whose_process_ended_is_opened_again(webview2):
    from cagentic import desktop_windows

    lost: list[bool] = []
    desktop_windows.set_up_page(webview2, 1.0, lambda: lost.append(True))
    core = webview2.browser.webview.CoreWebView2
    for kind, reloads, gone in (
        ("GpuProcessExited", 0, 0),
        ("RenderProcessExited", 1, 0),
        ("BrowserProcessExited", 1, 1),
    ):
        core.ProcessFailed(core, SimpleNamespace(ProcessFailedKind=kind))
        assert (len(core.reloads), len(lost)) == (reloads, gone), kind


def test_the_start_screen_is_forgotten_once_the_page_is_there(tmp_path, monkeypatch, webview2):
    """A swipe on the touchpad led back to it, and there it said "Starting…" for ever."""
    app, window = make_app(tmp_path)
    window.native = webview2
    core = webview2.browser.webview.CoreWebView2
    monkeypatch.setattr(sys, "platform", "win32")
    app.on_loaded()
    assert core.devtools == [], "the start screen itself"
    app.gateway = SimpleNamespace(start_problem="")
    app._inject_cards()
    assert core.devtools == [("Page.resetNavigationHistory", "{}")]
    core.CallDevToolsProtocolMethodAsync = None
    app._inject_cards()  # says so in the log, and the page gets its cards all the same
    assert sum("cagenticUpdate" in script for script in window.scripts) >= 2


def test_the_size_of_the_page_is_kept(tmp_path, monkeypatch, webview2):
    from cagentic import desktop_windows

    app, window = make_app(tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    assert app.zoom(1) is None, "only where the window can do it"
    window.native = webview2
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(app, "_hwnd", lambda: 0)
    api = desktop.DesktopApi(app)
    assert [api.zoom(1), api.zoom(1), api.zoom(-1), api.zoom(7)] == [110, 125, 110, None]
    assert webview2.browser.webview.ZoomFactor == 1.1
    assert desktop.load_prefs()["zoom"] == 1.1
    webview2.browser.webview.ZoomFactor = 1.0  # the next start
    app._set_up_page()
    assert webview2.browser.webview.ZoomFactor == 1.1
    assert api.zoom(0) == 100
    for saved in (0, "big", None, 40.0):
        app.prefs["zoom"] = saved
        assert app._zoom() == 1.0
    assert desktop_windows.next_zoom(2.0, 1) == 2.0 and desktop_windows.next_zoom(0.5, -1) == 0.5


def test_the_title_bar_keeps_the_apps_theme(tmp_path, monkeypatch, webview2):
    """pywebview painted it in Windows' own whenever something changed in Windows' settings."""
    app, window = make_app(tmp_path)
    window.native = webview2
    monkeypatch.setattr(sys, "platform", "win32")
    painted: list[bool] = []
    monkeypatch.setattr(desktop, "apply_windows_chrome", lambda hwnd, dark: painted.append(dark))
    webview2.FormClosing = Event()
    webview2.update_title_bar_theme = lambda: pytest.fail("Windows' theme")
    app.theme = "light"
    app.on_shown()
    webview2.update_title_bar_theme()
    assert painted == [False, False]


def test_a_browser_that_never_came_up_is_said_when_somebody_looks(tmp_path, monkeypatch, webview2):
    """pywebview writes it to the log only, and the window stays empty for good."""
    app, window = make_app(tmp_path)
    window.native = webview2
    webview2.browser.webview.CoreWebView2InitializationCompleted = ready = Event()
    window.show = lambda: pytest.fail("an empty window")
    monkeypatch.setattr(sys, "platform", "win32")
    said: queue.Queue[str] = queue.Queue()
    monkeypatch.setattr(desktop, "_show_fatal", said.put)
    app.on_before_show()
    ready(None, SimpleNamespace(IsSuccess=True))
    assert not app._blank
    app._window_hidden = True  # a start at sign-in
    why = SimpleNamespace(Message="The profile is in use. ")
    ready(None, SimpleNamespace(IsSuccess=False, InitializationException=why))
    assert said.empty(), "a box out of nowhere"
    app.bring_forward()
    message = said.get(timeout=5)
    assert "couldn't start" in message and message.endswith("(The profile is in use.)")
    # The gateway goes on without a page: reminders, routines and the extension don't need one.
    app.gateway = None
    app._loaded.set()
    app._on_gateway(SimpleNamespace(port=1, start_problem="", model="openai:x"))
    assert window.loaded_url is None and app.gateway is not None
    app._stop.set()


class PyWebview:
    """What `desktop.main` needs of pywebview, up to the moment a window would open."""

    def __init__(self, engine: str = "edgechromium", error: str = "") -> None:
        self.settings: dict = {}
        self.engine, self.error = engine, error
        self.opened = False
        names = "initialized before_show shown loaded resized moved closed closing"
        self.window = SimpleNamespace(
            events=SimpleNamespace(**{name: Event() for name in names.split()})
        )

    def create_window(self, title, **options):
        return self.window

    def start(self, boot, **options):
        if self.error:
            raise RuntimeError(self.error)
        wanted = [handler(self.engine) for handler in self.window.events.initialized.handlers]
        self.opened = False not in wanted


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """`desktop.main` on Windows, with no window, no tray and nothing left behind."""

    def run(pywebview: PyWebview, *args: str, yes: bool = True) -> tuple[int, list[str], list[str]]:
        said: list[str] = []
        browsed: list[str] = []

        def show(message: str, question: bool = False) -> bool:
            said.append(message)
            return question and yes

        monkeypatch.setitem(sys.modules, "webview", pywebview)
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(desktop, "_show_fatal", show)
        monkeypatch.setattr("webbrowser.open", browsed.append)
        monkeypatch.setattr(desktop, "setup_logging", lambda: tmp_path / "desktop.log")
        monkeypatch.setattr(desktop, "resolve_theme", lambda prefs: "dark")
        monkeypatch.setattr(desktop, "_hold_running_mutex", lambda: None)
        monkeypatch.setattr(desktop, "window_box", lambda prefs: {})
        monkeypatch.setattr(desktop, "_leave", lambda app: None)
        monkeypatch.setattr(desktop.processes, "hide_consoles", lambda: None)
        monkeypatch.setattr(desktop.desktop_windows, "be_dpi_aware", lambda: None)
        monkeypatch.setattr(desktop.desktop_background, "repair_autostart", lambda: None)
        monkeypatch.setattr(desktop.desktop_background, "tray_supported", lambda: False)
        monkeypatch.setattr(desktop.DesktopApp, "on_closed", desktop.DesktopApp._end)
        alone = SimpleNamespace(stays=lambda quietly=False: True)
        monkeypatch.setattr(desktop, "SingleInstance", lambda *callbacks: alone)
        return desktop.main(list(args)), said, browsed

    return run


def test_a_pc_without_webview2_is_told_where_to_get_it(launch):
    """pywebview shows the app with Internet Explorer's engine there: a white window."""
    code, said, browsed = launch(PyWebview(engine="mshtml"))
    assert code == 1 and len(said) == 1
    assert "needs WebView2" in said[0] and "Evergreen Bootstrapper" in said[0]
    assert browsed == [desktop.WEBVIEW2_DOWNLOAD_URL]
    assert launch(PyWebview(engine="mshtml"), yes=False)[2] == [], "only after a yes"
    # At sign-in nobody asked for a window; the next click on the icon says it.
    assert launch(PyWebview(engine="mshtml"), "--background")[1:] == ([], [])


def test_only_a_missing_webview2_is_blamed_on_webview2(launch):
    pywebview = PyWebview()
    assert launch(pywebview) == (0, [], []) and pywebview.opened
    code, said, browsed = launch(PyWebview(error="Failed to resolve Python.Runtime.Loader"))
    assert code == 1 and browsed == []
    assert "couldn't open its window" in said[0] and "WebView2" not in said[0]
    assert "Python.Runtime.Loader" in said[0] and "desktop.log" in said[0]


def test_what_the_app_starts_doesnt_run_in_its_install_folder(launch, monkeypatch):
    """Or in Windows' own, at sign-in: a hook and an MCP server looked for their files there."""
    moved: list = []
    monkeypatch.setattr(desktop.os, "chdir", moved.append)
    launch(PyWebview())
    assert moved == [], "from source it stays where it was started"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    launch(PyWebview())
    assert moved == [Path.home()]


# ------------------------------------------------------- a disk that is full or protected --


class FullDisk:
    def write(self, data: bytes) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")


def test_a_log_that_cant_be_written_stops_nobody(tmp_path):
    """On a full disk the first `print` of the start ended the start."""
    log = desktop.LogFile(tmp_path / "logs" / "desktop.log")
    print("before", file=log)
    file, log._file = log._file, FullDisk()
    print("lost", file=log, flush=True)
    log._file = file  # something was deleted
    print("after: şğı", file=log)
    text = (tmp_path / "logs" / "desktop.log").read_text(encoding="utf-8")
    assert text.split() == ["before", "after:", "şğı"]
    (tmp_path / "a file").write_text("")
    print("no folder for it", file=desktop.LogFile(tmp_path / "a file" / "desktop.log"))


def test_a_message_in_the_middle_of_another_does_not_hang_the_log(tmp_path):
    """Python cleans up at any moment, and what that has to say goes to the log as well."""
    log = desktop.LogFile(tmp_path / "desktop.log")

    class CleansUp(str):
        def replace(self, *args) -> str:
            log.write("in between\n")
            return str(self).replace(*args)

    writer = threading.Thread(target=log.write, args=(CleansUp("said\n"),), daemon=True)
    writer.start()
    writer.join(5)
    assert not writer.is_alive()
    assert (tmp_path / "desktop.log").read_text().split("\n") == ["in between", "said", ""]


def test_the_log_starts_over_while_the_app_runs(tmp_path, monkeypatch):
    """It was looked at when the app started, and in the tray the app runs for weeks."""
    monkeypatch.setattr(desktop, "LOG_BYTES", 2000)
    path = tmp_path / "desktop.log"
    log = desktop.LogFile(path)

    def write(name: str) -> None:
        for number in range(50):
            log.write(f"{name}{number:02d}\n")

    threads = [threading.Thread(target=write, args=(name,)) for name in "abcdefghijklmno"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    kept = path.with_suffix(".log.1").read_text().split() + path.read_text().split()
    assert path.stat().st_size <= 2000 and len(kept) > 400
    assert {len(line) for line in kept} == {3}, "whole lines only"
    # Another program reads it, and Windows doesn't let it be renamed: it grows for now.
    monkeypatch.setattr(desktop.os, "replace", mock_denied)
    for name in "pqrstuvwxy":
        write(name)
    assert "y49" in path.read_text() and path.stat().st_size > 2000


def mock_denied(*paths) -> None:
    raise PermissionError(errno.EACCES, "The process cannot access the file")


def test_a_folder_that_cant_be_written_to_is_named(launch, tmp_path, monkeypatch):
    """It ended with a Python traceback in a box."""
    (tmp_path / "a file").write_text("")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "a file"))
    code, said, _ = launch(PyWebview())
    assert code == 1 and "can't write to its own folder" in said[0]
    assert str(config.config_dir()) in said[0]
    assert launch(PyWebview(), "--background")[1] == [], "nobody asked for a window"


def test_a_full_disk_doesnt_keep_the_app_from_opening(launch, monkeypatch):
    def full(**options):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(desktop.tempfile, "TemporaryFile", full)
    pywebview = PyWebview()
    assert launch(pywebview) == (0, [], []) and pywebview.opened


# ---------------------------------------------------------------- the cli hook -------------


def test_desktop_mode_hands_the_window_its_gateway(tmp_path, monkeypatch):
    """No terminal parking, and it ends when the window's stop event is set."""
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cfg_dir = tmp_path / "config" / "cagentic"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text(
        json.dumps({"browser": {"enabled": False}, "gateway": {"port": port}})
    )
    (tmp_path / "work").mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "work"))

    stop = threading.Event()
    got = {}

    def on_gateway(gateway):
        got["port"] = gateway.port
        got["bind"] = gateway.bind
        stop.set()

    options = cli.RuntimeOptions(
        mode="desktop",
        model="llama3.2",
        cwd=tmp_path / "work",
        before_gateway=lambda gw: got.update(early=gw.proactive_monitor.running),
        on_gateway=on_gateway,
        stop_event=stop,
    )
    result: dict = {}
    worker = threading.Thread(target=lambda: result.update(code=cli._run_runtime(options)))
    worker.start()  # off the main thread, as the desktop app runs it
    worker.join(30)
    assert not worker.is_alive()
    assert result["code"] == 0
    assert got["port"] >= port
    assert got["bind"] == "127.0.0.1", "loopback unless LAN mode is switched on"
    assert got["early"] is False, "the first reminders go out in the moment it starts"


def test_desktop_mode_is_refused_without_a_window():
    """The gateway lives in the desktop app; there is no standalone mode to start it in."""
    with pytest.raises(ValueError):
        cli._run_runtime(cli.RuntimeOptions(mode="desktop", model="llama3.2"))


# ---------------------------------------------------------------- packaging ----------------


def test_the_desktop_extra_keeps_the_core_at_four():
    try:
        import tomllib
    except ImportError:  # pragma: no cover - only on <3.11
        tomllib = pytest.importorskip("tomli")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(
        d.startswith("pywebview") for d in project["project"]["optional-dependencies"]["desktop"]
    )
    assert project["project"]["gui-scripts"]["cagentic-desktop"] == "cagentic.desktop:main"
    data = project["tool"]["setuptools"]["package-data"]["cagentic"]
    for pattern in ("desktop_assets/*.html", "desktop_assets/*.png", "desktop_assets/*.ico"):
        assert pattern in data


def test_the_desktop_assets_ship():
    for name in ("splash.html", "cagentic.png", "cagentic.ico"):
        assert desktop._asset_path(name).is_file(), name


def test_the_self_test_passes_from_source(monkeypatch, capsys):
    # self_test() points these at a temp dir of its own; registering them here restores them.
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", "")
    pytest.importorskip("webview", reason="the desktop extra isn't installed")
    assert desktop.self_test() == 0


def test_the_self_test_misses_what_nobody_would_notice_at_first(tmp_path, monkeypatch):
    """A build without the certificates starts, chats with Ollama, and can't open one web page."""
    import certifi

    from cagentic import gateway, updater

    assert desktop._left_out() == []
    monkeypatch.setitem(sys.modules, "cagentic.documents", None)
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setattr(certifi, "where", lambda: str(tmp_path / "cacert.pem"))
    monkeypatch.setattr(updater, "public_key", lambda: None)
    monkeypatch.setattr(gateway, "_FONTS", {})
    said = "\n".join(desktop._left_out())
    for what in ("cagentic.documents", "pypdf", "https", "updates", "typefaces"):
        assert what in said, what


def test_windows_gets_an_ico_and_every_entry_is_a_bitmap(monkeypatch):
    """The first Windows launch crashed: pywebview handed a PNG to System.Drawing.Icon.

    .NET Framework's Icon also refuses PNG-compressed entries inside an .ico, so the file has to
    be classic bitmaps throughout, not just carry the right extension.
    """
    import struct

    monkeypatch.setattr(desktop.sys, "platform", "win32")
    assert desktop.window_icon_name() == "cagentic.ico"
    monkeypatch.setattr(desktop.sys, "platform", "linux")
    assert desktop.window_icon_name() == "cagentic.png"

    data = desktop._asset_path("cagentic.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1) and count >= 8
    for i in range(count):
        size, offset = struct.unpack("<II", data[6 + 16 * i + 8 : 6 + 16 * i + 16])
        assert data[offset : offset + 4] != b"\x89PNG", f"entry {i} is PNG-compressed"


# ---------------------------------------------------------------- running in the background -


class TrayStub:
    def __init__(self) -> None:
        self.running = True
        self.notes: list[str] = []
        self.titles: list[str] = []
        self.clicked = None
        self.stopped = False

    def notify(self, message: str, title: str = "Cagentic", clicked=None) -> None:
        self.notes.append(message)
        self.titles.append(title)
        self.clicked = clicked

    def stop(self) -> None:
        self.stopped = True
        self.running = False


class HideableWindow(FakeWindow):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = threading.Event()
        self.destroyed = False
        self.shown = 0

    def hide(self) -> None:
        self.hidden.set()

    def show(self) -> None:
        self.shown += 1

    def restore(self) -> None:
        pass

    def destroy(self) -> None:
        self.destroyed = True


def test_closing_the_window_hides_it_to_the_tray(tmp_path):
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = HideableWindow()
    app.tray = TrayStub()
    assert app.on_closing() is False, "the close must be cancelled"
    assert app.window.hidden.wait(2)
    assert not app._stop.is_set(), "the gateway keeps running"
    assert len(app.tray.notes) == 1
    where = "in the menu bar" if sys.platform == "darwin" else "next to the clock"
    assert where in app.tray.notes[0], "where to find it, in words anybody uses"
    app.on_closing()
    assert len(app.tray.notes) == 1, "the hint is shown once, not at every close"


def test_without_a_tray_closing_quits(tmp_path):
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = HideableWindow()
    assert app.on_closing() is True


def test_quit_from_the_tray_really_closes(tmp_path):
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = HideableWindow()
    app.tray = TrayStub()
    app.quit()
    assert app.tray.stopped and app.window.destroyed
    assert app.on_closing() is True, "the close that destroy() triggers must go through"


LOST = "Qwen3 8B is still downloading: 43%, 15.5 of 36 GB. What has arrived is deleted."


class AskingWindow(HideableWindow):
    """A window whose page shows the question, and what the person answers."""

    def __init__(self, app: desktop.DesktopApp, answers: list[bool] | None) -> None:
        super().__init__()
        self.app, self.answers = app, answers
        self.questions: list[dict] = []
        self.boxes: list[str] = []
        self.box_answer: bool | None = None
        self.asked = threading.Event()

    def evaluate_js(self, script: str):
        super().evaluate_js(script)
        if "cagenticUpdate.ask(" not in script or self.answers is None:
            return None  # a page that doesn't know the question, or doesn't answer
        question = json.loads(script.split("cagenticUpdate.ask(", 1)[1].rsplit(")", 1)[0])
        if question:
            self.questions.append(question)
            self.asked.set()
            if self.answers:
                desktop.DesktopApi(self.app).answer_quit(self.answers.pop(0))
        return True

    def create_confirmation_dialog(self, title: str, message: str) -> bool:
        self.boxes.append(message)
        if self.box_answer is None:
            raise RuntimeError("no display")
        return self.box_answer


def downloading_app(tmp_path, monkeypatch, answers: list[bool] | None, tray: bool = True):
    monkeypatch.setattr(desktop, "ASK_AGAIN", 0.05)
    app = desktop.DesktopApp(tmp_path / "log")
    app.window = AskingWindow(app, answers)
    app.tray = TrayStub() if tray else None
    app.gateway = Gateway("qwen3:8b")
    app.gateway.quit_warning = lambda: LOST
    return app


def test_a_quit_that_throws_a_download_away_asks_first(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[False, True])
    app.quit()
    [question] = app.window.questions
    assert question["message"] == LOST and app.window.shown == 1
    assert question["no"] == "Keep downloading" and question["yes"] == "Quit anyway"
    assert not app._stop.is_set() and not app.window.destroyed and app.tray.running
    app.quit()
    assert app._stop.is_set() and app.window.destroyed


def test_a_quit_in_the_middle_of_a_reply_asks_first(tmp_path, monkeypatch):
    # It ended the reply without a word, also one in a chat that wasn't on the screen.
    app = downloading_app(tmp_path, monkeypatch, answers=[False])
    app.gateway.quit_warning = lambda: ""
    unfinished = 'The reply in "Heat pump" isn\'t finished. If you quit now, it ends there.'
    app.gateway.replies_warning = lambda: unfinished
    app.quit()
    [question] = app.window.questions
    assert (question["message"], question["no"]) == (unfinished, "Not now")
    assert not app.window.destroyed

    # Both at once: the update waits for the download first, and the question names the two.
    app.gateway.quit_warning = lambda: LOST
    assert app._restart_cuts_off() == "download"
    app.window.answers = [True]
    app.quit()
    assert app.window.questions[-1]["message"] == f"{LOST} {unfinished}"
    assert app.window.questions[-1]["no"] == "Keep downloading"
    assert app.window.destroyed


def test_a_quit_that_ends_a_helper_asks_first(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[False])
    app.gateway.quit_warning = lambda: ""
    app.gateway.background_warning = lambda: "A helper is still at work."
    app.quit()
    [question] = app.window.questions
    assert (question["message"], question["no"]) == ("A helper is still at work.", "Not now")
    app.gateway.quit_warning = lambda: LOST
    assert app._lost_by_quitting() == f"{LOST} A helper is still at work."


def test_nothing_is_asked_when_nothing_is_lost(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[False])
    app.gateway.quit_warning = lambda: ""
    app.quit()
    assert app.window.destroyed and not app.window.scripts and not app.window.boxes


def test_closing_the_window_on_the_question_is_no_yes_to_it(tmp_path, monkeypatch):
    """The question stayed behind the hidden window, and an hour later, with the download through,
    the app in the tray ended out of nowhere."""
    app = downloading_app(tmp_path, monkeypatch, answers=[])
    quitting = threading.Thread(target=app.quit)
    quitting.start()
    assert app.window.asked.wait(5)
    assert app.on_closing() is False
    quitting.join(5)
    app.gateway.quit_warning = lambda: ""  # the download ends
    assert not quitting.is_alive() and not app._stop.is_set() and app._window_hidden
    for _ in range(100):
        if app.window.scripts[-1].endswith("cagenticUpdate.ask(null) : false"):
            break
        time.sleep(0.02)
    else:
        pytest.fail("the question is still on the page")


def test_a_download_that_ends_meanwhile_ends_the_question(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[])
    sentences = [LOST, LOST.replace("43%", "99%")]
    app.gateway.quit_warning = lambda: sentences.pop(0) if sentences else ""
    app.quit()
    assert [q["message"] for q in app.window.questions] == [LOST, LOST.replace("43%", "99%")]
    assert app.window.scripts[-1].endswith("cagenticUpdate.ask(null) : false")
    assert app.window.destroyed, "they had asked for the quit, and nothing speaks against it now"


def test_the_system_asks_when_the_page_does_not_answer(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=None)
    app.window.box_answer = False
    app.quit()
    assert LOST in app.window.boxes[0] and not app.window.destroyed
    app.window.box_answer = None  # and nobody can ask: "quit" is what they said
    app.quit()
    assert app.window.destroyed


def test_a_second_quit_shows_the_question_that_is_open(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[])
    first = threading.Thread(target=app.quit, daemon=True)
    first.start()
    assert app.window.asked.wait(2)
    app.quit()
    assert app.window.shown == 2 and not app.window.destroyed
    desktop.DesktopApi(app).answer_quit(True)
    first.join(2)
    assert app.window.destroyed


def test_the_close_button_asks_where_closing_means_quitting(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[True], tray=False)
    assert app.on_closing() is False
    assert nobody_is("cagentic-quit") and app.window.destroyed
    assert app.on_closing() is True


def test_closing_to_the_tray_asks_nothing_as_the_download_goes_on(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[])
    assert app.on_closing() is False
    assert app.window.hidden.wait(2) and not app.window.questions


def test_windows_can_shut_down_with_cagentic_in_the_tray(tmp_path, monkeypatch):
    """Windows asks every window whether it may end. "No, hidden instead" stopped the shutdown,
    with "This app is preventing you from shutting down" on the screen."""
    app = downloading_app(tmp_path, monkeypatch, answers=[])

    class Closing:
        """`Form.FormClosing`: every handler in turn, on the same arguments."""

        def __init__(self) -> None:
            self.handlers: list = []

        def __iadd__(self, handler):
            self.handlers.append(handler)
            return self

        def fire(self, reason: str):
            args = SimpleNamespace(CloseReason=reason, Cancel=False)
            for handler in self.handlers:
                handler(None, args)
            return args

    form = SimpleNamespace(FormClosing=Closing())

    def pywebviews_own(sender, args) -> None:
        if app.on_closing() is False:
            args.Cancel = True

    form.FormClosing += pywebviews_own
    app.window.native = form
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "apply_windows_chrome", lambda *a: None)
    app.on_shown()
    assert form.FormClosing.fire("UserClosing").Cancel is True, "the close button only hides"
    assert form.FormClosing.fire("WindowsShutDown").Cancel is False
    assert form.FormClosing.fire("WindowsShutDown").Cancel is False, "it is asked twice"
    assert not app.window.questions
    # Another program said no, and Windows goes on: the close button still only hides.
    assert form.FormClosing.fire("UserClosing").Cancel is True


class TrayWindow:
    """pystray's icon as far as Windows talks to it: 0 for all it doesn't know."""

    WM_NOTIFY = 0x400 + 11

    def __init__(self) -> None:
        self.asked: list[str] = []
        self._message_handlers = {self.WM_NOTIFY: self._on_notify}

    def _on_notify(self, wparam: int, lparam: int) -> None:
        self.asked.append(f"pystray {lparam:#x}")

    def update_menu(self) -> None:
        self.asked.append("menu")

    def send(self, message: int, wparam: int = 0, lparam: int = 0) -> int:
        return int(self._message_handlers.get(message, lambda w, l: 0)(wparam, lparam) or 0)


@pytest.fixture
def pystrays_windows_side(monkeypatch):
    """`pystray._util.win32`, which can't be imported anywhere else."""
    names = {"WM_NOTIFY": TrayWindow.WM_NOTIFY, "NIM_MODIFY": 1}
    win32 = SimpleNamespace(**names, NOTIFYICONDATAW=lambda **fields: fields)
    for name, module in (("pystray", SimpleNamespace()), ("pystray._util", SimpleNamespace())):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["pystray._util"], "win32", win32, raising=False)
    monkeypatch.setattr("cagentic.desktop_windows.ctypes.sizeof", lambda _type: 976)
    return win32


def test_the_tray_icon_lets_windows_end_and_the_app_finish(tmp_path, pystrays_windows_side):
    """Its hidden window answered "may Windows end?" with 0, which is a no, and the app was ended
    without a word, in the middle of saving a reply."""
    from cagentic import desktop_windows

    app, _window = make_app(tmp_path)
    saved = []
    app._runtime = threading.Thread(target=lambda: (app._stop.wait(5), saved.append(True)))
    app._runtime.start()
    icon = TrayWindow()
    desktop_windows.teach_tray_icon(icon, app.end_with_the_session, app.bring_forward)
    assert icon.send(0x0011) == 1  # WM_QUERYENDSESSION
    assert icon.send(0x0016, 0) == 0 and not app._stop.is_set(), "another program said no"
    icon.send(0x0016, 1)  # WM_ENDSESSION: the process may be gone once this returns
    assert saved == [True]


def test_a_click_on_a_message_of_the_tray_icon_does_something(
    tmp_path, monkeypatch, pystrays_windows_side
):
    from cagentic import desktop_background, desktop_windows

    monkeypatch.setattr(sys, "platform", "win32")
    did: list[str] = []
    both = threading.Event()
    tray = desktop_background.Tray(tmp_path / "icon.png", lambda: did.append("open"), lambda: None)
    icon = TrayWindow()
    desktop_windows.teach_tray_icon(icon, lambda: None, tray._message_clicked)
    tray._icon = SimpleNamespace(notify=lambda *text: did.append(text[0]))
    tray._came_up()
    tray.notify("Hello")
    icon.send(icon.WM_NOTIFY, 0, 0x405)  # NIN_BALLOONUSERCLICK
    tray.notify("A reminder", clicked=lambda: (did.append("bell"), both.set()))
    icon.send(icon.WM_NOTIFY, 0, 0x405)
    assert both.wait(2)
    assert sorted(did) == ["A reminder", "Hello", "bell", "open"]
    assert not icon.asked, "nothing for pystray in it"


def test_a_message_waits_until_the_icon_is_there(tmp_path, monkeypatch, pystrays_windows_side):
    """Right after sign-in the taskbar isn't, and what was due then was never seen."""
    from cagentic import desktop_background

    monkeypatch.setattr(sys, "platform", "win32")
    said: list[tuple] = []
    tray = desktop_background.Tray(tmp_path / "icon.png", lambda: None, lambda: None)
    tray._icon = SimpleNamespace(notify=lambda *text: said.append(text))
    tray.notify("This was due today at 8:30.", title="Call the dentist")
    tray.notify("Cagentic 9.0.0 is available. Open it to update.")
    assert said == []
    tray._came_up()
    assert [title for _text, title in said] == ["Call the dentist", "Cagentic"]
    tray.notify("Hello")
    assert len(said) == 3


class WindowInUse(HideableWindow):
    """Its page can say whether the person is looking at it."""

    focused = False

    def evaluate_js(self, script: str):
        super().evaluate_js(script)
        return self.focused if "hasFocus" in script else None


def app_in_the_corner(
    tmp_path, monkeypatch, gateway, platform="win32"
) -> tuple[desktop.DesktopApp, list[str]]:
    app = desktop.DesktopApp(tmp_path / "log")
    app.window, app.tray = WindowInUse(), TrayStub()
    monkeypatch.setattr(sys, "platform", platform)
    opened: list[str] = []
    monkeypatch.setattr(app, "bring_forward", lambda: opened.append("window"))
    app._before_gateway(gateway)
    return app, opened


def test_a_reminder_comes_from_cagentic_and_a_click_opens_the_bell(tmp_path, monkeypatch):
    """It came from "Windows PowerShell", a click on it did nothing, and it came on top of what the
    person was looking at anyway."""
    from cagentic import proactive, reminders

    monkeypatch.setattr(proactive, "_desktop_notify", lambda item: pytest.fail("PowerShell"))
    monitor = proactive.ProactiveMonitor({})
    gateway = SimpleNamespace(proactive_monitor=monitor, unnoticed=dict)
    app, opened = app_in_the_corner(tmp_path, monkeypatch, gateway)
    try:
        reminders.add("Call the dentist", due_at=time.time() - 1)
        monitor.look()
        assert app.tray.titles == ["Call the dentist"] and "Reminder for" in app.tray.notes[0]
        app.tray.clicked()
        assert opened == ["window"] and "openNotices" in app.window.scripts[-1]
        # Windows shows only the last of several in a row.
        for n in range(3):
            reminders.add(f"Thing {n}", due_at=time.time() - 1 - n)
        monitor.look()
        assert app.tray.titles[1:] == ["3 things are waiting"]
        assert not monitor.for_the_page
        app.window.focused = True
        reminders.add("Pay the rent", due_at=time.time() - 1)
        (seen,) = monitor.look()
        assert len(app.tray.notes) == 2 and monitor.for_the_page == {seen["id"]}
    finally:
        app._stop.set()


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_the_computer_stays_awake_while_cagentic_works(tmp_path, monkeypatch, platform):
    """It is sent to sleep when nobody touches it, also in the middle of a download."""
    from cagentic import desktop_macos, desktop_windows
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway
    from cagentic.ollama_client import OllamaClient

    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    gateway = Gateway(Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path), {}, port=0)
    works = gateway.works_alone
    assert not works()
    download = {"state": "running", "waiting": False}
    monkeypatch.setattr(gateway, "list_pulls", lambda: [download])
    assert works()
    download["waiting"] = True  # for the internet, which may be gone until tomorrow
    assert not works()
    marks = {"a chat": "answering"}
    monkeypatch.setattr(gateway, "chat_marks", lambda: marks)
    assert works()
    marks["a chat"] = "waiting"  # for the person
    assert not works()
    download["waiting"] = False
    assert works()
    download["state"] = "done"

    asked: list[bool] = []
    system = desktop_macos if platform == "darwin" else desktop_windows
    monkeypatch.setattr(system, "stay_awake", asked.append)
    monkeypatch.setattr(desktop, "AWAKE_LOOK", 0.01)
    app, _ = app_in_the_corner(tmp_path, monkeypatch, gateway, platform)

    def wait_for(expected: list[bool]) -> None:
        deadline = time.monotonic() + 5
        while asked != expected and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        assert asked == expected, "once each time"

    try:
        wait_for([])
        download["state"] = "running"
        wait_for([True])
        download["state"] = "error"
        wait_for([True, False])
    finally:
        app._stop.set()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own answer")
def test_windows_hears_that_the_computer_should_stay_awake():
    import ctypes

    from cagentic import desktop_windows

    change = ctypes.WinDLL("kernel32").SetThreadExecutionState  # answers with what it was before
    change.restype = ctypes.c_uint32
    desktop_windows.stay_awake(True)
    assert change(ctypes.c_uint32(0x80000000)) == 0x80000001
    desktop_windows.stay_awake(True)
    desktop_windows.stay_awake(False)
    assert change(ctypes.c_uint32(0x80000000)) == 0x80000000


def test_a_question_in_a_window_behind_others_is_said(tmp_path, monkeypatch):
    """A task waited at its first command for as long as the person did something else."""
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway
    from cagentic.ollama_client import OllamaClient

    monkeypatch.setattr(desktop, "PROMPT_LOOK", 0.02)
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path)
    gateway = Gateway(agent, {}, port=0)
    asked: list[str] = []
    gateway._active_emit = lambda kind, data: asked.append(data["id"])
    app, opened = app_in_the_corner(tmp_path, monkeypatch, gateway)

    def ask(answer: str, call, *args, notes: int) -> None:
        """Ask, and answer once there are that many *notes* in all."""
        count = len(asked)
        turn = threading.Thread(target=call, args=args, daemon=True)
        turn.start()
        deadline = time.monotonic() + 5
        while (len(asked) == count or len(app.tray.notes) < notes) and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)  # several looks more
        if answer:
            gateway.deliver_answer(answer, asked[-1])
        else:
            gateway.deliver_permission("deny", asked[-1])
        turn.join(5)
        assert not turn.is_alive() and not gateway.waiting()

    left = gateway._open
    left.session["title"] = "Paint"
    try:
        with left.lock:  # its reply is being written, while the window shows another chat
            gateway.new_chat()
            ask("Red", gateway.ask_user, "Which colour?", ["Red", "Blue"], left, notes=1)
        assert app.tray.titles == ["Waiting for your answer"]
        assert app.tray.notes == ["Cagentic has a question in \u201cPaint\u201d."]
        app.tray.clicked()
        assert opened == ["window"] and app.window.scripts[-1] == f'loadChat("{left.id}")'
        gateway._active_emit = left.emit
        ask("", gateway._resolve, "run_bash", {"command": "ls"}, gateway.engine.state, notes=2)
        assert app.tray.titles[1:] == ["Waiting for your OK"], "once, however long it waits"
        app.window.focused = True
        ask("Blue", gateway.ask_user, "And now?", ["Red", "Blue"], notes=2)
        app.window.focused = False
        gateway.proactive_monitor.desktop_notifications = False
        ask("Blue", gateway.ask_user, "And now?", ["Red", "Blue"], notes=2)
        assert len(app.tray.notes) == 2
    finally:
        app._stop.set()


def test_a_long_reply_in_a_window_behind_others_is_said_once(tmp_path, monkeypatch):
    """Whoever left a slow model to work on an answer came back again and again to look."""
    from cagentic import gateway as gateway_module
    from cagentic.agent import Agent
    from cagentic.ollama_client import OllamaClient
    from cagentic.replies import Reply

    monkeypatch.setattr(desktop, "PROMPT_LOOK", 0.02)
    monkeypatch.setattr(gateway_module, "LONG_REPLY", 0.1)
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path)
    gateway = gateway_module.Gateway(agent, {}, port=0)
    app, opened = app_in_the_corner(tmp_path, monkeypatch, gateway)
    chat = gateway._open
    chat.session["title"] = "Paint"

    def reply(text: str, takes: float = 0.12) -> None:
        def turn(emit: Reply) -> None:
            time.sleep(takes)
            chat.engine.messages.append({"role": "assistant", "content": text})

        written = Reply(chat.id)
        gateway._write_reply(written, turn)
        deadline = time.monotonic() + 5
        while not written.over and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)  # several looks

    try:
        reply("Matt paint, in *two* coats.")
        deadline = time.monotonic() + 5  # a busy computer looks later
        while not app.tray.notes and time.monotonic() < deadline:
            time.sleep(0.01)
        assert app.tray.titles == ["\u201cPaint\u201d is answered"], "once"
        assert app.tray.notes == ["Matt paint, in two coats."]
        app.tray.clicked()
        assert opened == ["window"] and app.window.scripts[-1] == f'loadChat("{chat.id}")'
        gateway._replies.clear()  # so that the next one isn't the message that waited for it
        # A tenth of a second was long for the first one; GitHub's Windows took that for this one, too.
        monkeypatch.setattr(gateway_module, "LONG_REPLY", 30)
        reply("Two days.", takes=0)
        assert len(app.tray.notes) == 1, "nobody goes away for a short one"
        monkeypatch.setattr(gateway_module, "LONG_REPLY", 0.1)
        gateway._replies.clear()
        app.window.focused = True
        reply("Three days.")
        app.window.focused = False
        gateway.proactive_monitor.desktop_notifications = False
        reply("Four days.")
        assert len(app.tray.notes) == 1
    finally:
        app._stop.set()


def test_the_tray_menu_is_drawn_when_it_is_opened(pystrays_windows_side):
    # "Start when I sign in" kept its tick after it had been turned off in Settings.
    from cagentic import desktop_windows

    icon = TrayWindow()
    desktop_windows.teach_tray_icon(icon, lambda: None, lambda: None)
    icon.send(icon.WM_NOTIFY, 0, 0x205)
    icon.send(icon.WM_NOTIFY, 0, 0x202)
    assert icon.asked == ["menu", "pystray 0x205", "pystray 0x202"]


def test_a_tray_icon_that_a_busy_taskbar_refused_is_asked_for_again(
    monkeypatch, pystrays_windows_side
):
    from cagentic import desktop_windows

    answers = iter([0, 0, 1])
    pystrays_windows_side.Shell_NotifyIcon = lambda code, data: next(answers)
    monkeypatch.setattr(desktop_windows, "LOOK_AGAIN", (0, 0, 0, 0, 0))
    shown = []
    icon = SimpleNamespace(visible=False, _hwnd=7, _show=lambda: shown.append(True))
    desktop_windows.show_tray_icon(icon, threading.Event())
    assert icon.visible and len(shown) == 2
    # Quitting meanwhile: pystray waits for this thread, up to 5 s.
    pystrays_windows_side.Shell_NotifyIcon = lambda code, data: 0
    gone = threading.Event()
    gone.set()
    desktop_windows.show_tray_icon(icon, gone)
    assert len(shown) == 2


def test_a_long_message_is_cut_to_what_windows_has_room_for():
    from cagentic.desktop_windows import message_fits

    assert message_fits("Çay demle", 63) == "Çay demle"
    for text in ("x" * 400, "ş" * 256, "🍵" * 200, "a" + "🍵" * 200):
        short = message_fits(text, 255)
        assert short.endswith("…") and len(short.encode("utf-16-le")) // 2 <= 255


@pytest.mark.skipif(sys.platform != "win32", reason="Windows picks the picture")
def test_the_tray_icon_is_the_one_drawn_for_its_size():
    """It was the one for a window, shrunk by the taskbar to a dull ring."""
    import ctypes
    from ctypes import wintypes

    from cagentic import desktop_windows

    class IconInfo(ctypes.Structure):
        _fields_ = [
            ("fIcon", wintypes.BOOL),
            ("xHotspot", wintypes.DWORD),
            ("yHotspot", wintypes.DWORD),
            ("hbmMask", wintypes.HBITMAP),
            ("hbmColor", wintypes.HBITMAP),
        ]

    icon = desktop_windows.small_icon(ROOT / "cagentic" / "desktop_assets" / "cagentic.ico")
    user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    info, bitmap = IconInfo(), (ctypes.c_long * 8)()  # BITMAP begins with type, width, height
    assert icon and user32.GetIconInfo(wintypes.HICON(icon), ctypes.byref(info))
    assert gdi32.GetObjectW(wintypes.HBITMAP(info.hbmColor), ctypes.sizeof(bitmap), bitmap)
    assert (bitmap[1], bitmap[2]) == (user32.GetSystemMetrics(49), user32.GetSystemMetrics(50))
    assert desktop_windows.small_icon(ROOT / "no such.ico") is None, "pystray's own way, then"


@pytest.mark.skipif(sys.platform != "win32", reason="a real icon in the real taskbar")
def test_the_real_tray_icon_answers_windows():
    import ctypes
    from ctypes import wintypes

    pytest.importorskip("pystray")
    from cagentic import desktop_background

    send = ctypes.WinDLL("user32").SendMessageTimeoutW
    send.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    send.argtypes += [wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
    ended, opened = threading.Event(), threading.Event()
    tray = desktop_background.Tray(
        ROOT / "cagentic" / "desktop_assets" / "cagentic.png",
        on_open=opened.set,
        on_quit=lambda: None,
        on_session_end=ended.set,
    )
    assert tray.start()
    icon = tray._icon
    assert icon._icon_handle, "the taskbar's size"
    try:
        deadline = time.monotonic() + 10
        while not (icon._hwnd and icon.visible) and time.monotonic() < deadline:
            time.sleep(0.05)
        tray.notify("Çay demle " * 60, "T" * 100)
        answer = ctypes.c_size_t()
        assert send(icon._hwnd, 0x0011, 0, 0, 2, 5000, ctypes.byref(answer))
        assert answer.value & 0xFFFF_FFFF == 1, "Windows may end"
        send(icon._hwnd, 0x0016, 1, 0, 2, 5000, ctypes.byref(answer))
        assert ended.is_set(), "and waits for what this does"
        send(icon._hwnd, 0x400 + 11, 0, 0x405, 2, 5000, ctypes.byref(answer))
        assert opened.wait(2)
    finally:
        tray.stop()


def test_a_shutdown_of_windows_is_seen_before_anything_is_hidden(tmp_path, monkeypatch):
    app = downloading_app(tmp_path, monkeypatch, answers=[])
    monkeypatch.setattr(desktop, "windows_is_ending", lambda: True)
    assert app.on_closing() is True
    assert not app.window.hidden.is_set() and not app.tray.notes


def test_a_sign_in_launch_never_pops_up_a_question(tmp_path, monkeypatch):
    """At sign-in Ollama is often not up yet, or on a computer that is still asleep: the window
    opened by itself, on every such morning, to say so. The app opens behind the tray instead."""
    ollama_is_off(monkeypatch, installed=False)
    app = desktop.DesktopApp(tmp_path / "log")
    window = HideableWindow()
    app.window = window
    app.tray = TrayStub()
    app.on_loaded()
    app._window_hidden = True
    opened = []
    monkeypatch.setattr(app, "_run", lambda model: opened.append(model) or app._stop.set())
    app.boot()
    assert opened == [""] and window.shown == 0


def test_a_hidden_launch_whose_tray_failed_shows_the_window(tmp_path, monkeypatch):
    # Hidden is only reachable through the tray; without one the app would be running with
    # no window and no icon.
    app = desktop.DesktopApp(tmp_path / "log")
    window = HideableWindow()
    app.window = window
    app._window_hidden = True
    app.tray = None
    monkeypatch.setattr(app, "_prepare", lambda: app._stop.set())
    app.boot()
    assert window.shown == 1 and app._window_hidden is False


def test_a_sign_in_launch_does_not_pop_an_open_window():
    shown = threading.Event()
    first = desktop.SingleInstance(on_show=shown.set)
    assert first.stays(quietly=True)
    try:
        assert not desktop.SingleInstance(on_show=lambda: None).stays(quietly=True)
        assert not shown.wait(0.3)
    finally:
        first.release()


def test_start_at_sign_in_round_trips_on_linux(monkeypatch):
    from cagentic import desktop_background as bg

    monkeypatch.setattr(bg.sys, "platform", "linux")
    assert bg.autostart_supported()
    assert bg.set_autostart(True) and bg.autostart_enabled()
    text = bg._xdg_autostart_file().read_text(encoding="utf-8")
    assert "--background" in text and "cagentic.desktop" in text
    assert bg.set_autostart(False) and not bg.autostart_enabled()


def test_the_sign_in_command_starts_hidden_and_windowless(monkeypatch, tmp_path):
    from cagentic import desktop_background as bg

    monkeypatch.setattr(bg.sys, "frozen", True, raising=False)
    monkeypatch.setattr(bg.sys, "executable", r"C:\Program Files\Cagentic\Cagentic.exe")
    command = bg.launch_command()
    assert command[-1] == "--background"
    # The installer writes exactly this form, so the tray toggle and the installer agree.
    assert (
        bg._windows_command_line(command)
        == r'"C:\Program Files\Cagentic\Cagentic.exe" --background'
    )


def _frozen_linux(monkeypatch, tmp_path, exe):
    from cagentic import desktop_background as bg

    monkeypatch.setattr(bg.sys, "platform", "linux")
    monkeypatch.setattr(bg.sys, "frozen", True, raising=False)
    monkeypatch.setattr(bg.sys, "executable", exe)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return bg


def test_a_sign_in_entry_for_another_copy_is_pointed_back_at_this_app(monkeypatch, tmp_path):
    # The entry stores a full path; a source run or a moved install left it naming a file that
    # was gone, and the toggle still read "on" (the "file moved or deleted" report).
    bg = _frozen_linux(monkeypatch, tmp_path, "/old/place/Cagentic")
    assert bg.set_autostart(True)
    monkeypatch.setattr(bg.sys, "executable", "/opt/Cagentic/Cagentic")

    assert bg.repair_autostart()
    assert bg._stored_command() == "/opt/Cagentic/Cagentic --background"
    assert not bg.repair_autostart(), "an entry that already names this app is left alone"


def test_repair_never_turns_start_at_sign_in_on(monkeypatch, tmp_path):
    bg = _frozen_linux(monkeypatch, tmp_path, "/opt/Cagentic/Cagentic")
    assert not bg.repair_autostart()
    assert not bg.autostart_enabled()


def test_a_source_run_does_not_take_sign_in_from_the_installed_app(monkeypatch, tmp_path):
    bg = _frozen_linux(monkeypatch, tmp_path, "/opt/Cagentic/Cagentic")
    assert bg.set_autostart(True)
    monkeypatch.setattr(bg.sys, "frozen", False)
    monkeypatch.setattr(bg.sys, "executable", "/home/me/Cagentic/.venv/bin/python")

    assert not bg.repair_autostart()
    assert bg._stored_command() == "/opt/Cagentic/Cagentic --background"


@pytest.fixture
def registry(monkeypatch):
    """The two registry keys that have to do with starting at sign-in: Run, and Windows' own notes
    on which of them are off. The packaged app asks."""

    class Key(dict):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def missing_is_an_error(func):
        def call(key, name, *_rest):
            try:
                return func(key, name)
            except KeyError:
                raise FileNotFoundError(name) from None

        return call

    def short(path):
        return "StartupApproved" if "StartupApproved" in path else "Run"

    keys = {"Run": Key(), "StartupApproved": Key()}
    fake = SimpleNamespace(
        HKEY_CURRENT_USER=object(),
        KEY_SET_VALUE=2,
        REG_SZ=1,
        OpenKey=missing_is_an_error(lambda _root, path: keys[short(path)]),
        CreateKeyEx=lambda _root, path, *_rest: keys.setdefault(short(path), Key()),
        QueryValueEx=missing_is_an_error(lambda key, name: (key[name], 1)),
        SetValueEx=lambda key, name, _r, _t, value: key.__setitem__(name, value),
        DeleteValue=missing_is_an_error(lambda key, name: key.pop(name)),
    )
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    exe = r"C:\Users\Me\AppData\Local\Programs\Cagentic\Cagentic.exe"
    monkeypatch.setattr(sys, "executable", exe)
    return keys


def test_start_at_sign_in_is_off_when_task_manager_says_so(registry):
    """Task Manager leaves the entry and notes beside it that it is off. Cagentic said "on", and
    turning it off and on again in the app didn't bring it back."""
    from cagentic import desktop_background as bg

    run, approved = registry["Run"], registry["StartupApproved"]
    assert bg.set_autostart(True) and bg.autostart_enabled()
    approved["Cagentic"] = bytes([2]) + bytes(11)
    assert bg.autostart_enabled()
    approved["Cagentic"] = bytes([3]) + bytes(3) + bytes(range(1, 9))  # since when
    assert not bg.autostart_enabled()

    run["Cagentic"] = r"C:\old\Cagentic.exe --background"
    assert bg.repair_autostart(), "the path is put right"
    assert not bg.autostart_enabled(), "and off stays off"

    assert bg.set_autostart(True) and bg.autostart_enabled()
    assert bg.set_autostart(False) and not bg.autostart_enabled()
    assert not run and not approved


def test_start_at_sign_in_works_where_nothing_has_ever_started_with_windows(registry):
    """A new account has no Run key, and the switch went back to "off" by itself."""
    from cagentic import desktop_background as bg

    registry.clear()
    assert not bg.autostart_enabled()
    assert bg.set_autostart(False)
    assert bg.set_autostart(True) and bg.autostart_enabled()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own registry")
def test_start_at_sign_in_round_trips_in_the_real_registry(monkeypatch):
    import winreg

    from cagentic import desktop_background as bg

    monkeypatch.setattr(bg, "AUTOSTART_NAME", "CagenticTest")
    try:
        assert not bg.autostart_enabled()
        assert bg.set_autostart(True) and bg.autostart_enabled()
        assert bg._stored_command() == bg._expected_command()
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, bg._APPROVED_KEY) as key:
            winreg.SetValueEx(key, "CagenticTest", 0, winreg.REG_BINARY, bytes([3]) + bytes(11))
        assert not bg.autostart_enabled()
        assert bg.set_autostart(True) and bg.autostart_enabled()
    finally:
        assert bg.set_autostart(False)
    assert not bg.autostart_enabled() and bg._windows_value(bg._APPROVED_KEY) is None


def test_the_windows_run_value_is_repaired_ignoring_case(registry):
    from cagentic import desktop_background as bg

    values, exe = registry["Run"], sys.executable
    values["Cagentic"] = (
        r"C:\Users\Me\Cagentic\.venv\Scripts\pythonw.exe -m cagentic.desktop --background"
    )
    assert bg.repair_autostart()
    assert values["Cagentic"] == exe + " --background"

    values["Cagentic"] = exe.upper() + " --background"
    assert not bg.repair_autostart(), "Windows paths compare without case"


def test_the_splash_url_carries_its_settings_in_the_fragment_not_a_query():
    # WebView2 gets the URL through .NET's System.Uri under 4.0 quirks, which escapes a file
    # URI's "?" into the file name: every Windows launch showed "may have been moved, edited,
    # or deleted" until the gateway loaded.
    from urllib.parse import parse_qs, urlsplit

    from cagentic import desktop

    parts = urlsplit(desktop.splash_page_url("light", "9.9.9"))
    assert parts.scheme == "file" and not parts.query
    assert parts.path.endswith("/splash.html")
    assert parse_qs(parts.fragment) == {"theme": ["light"], "v": ["9.9.9"]}
    page = (Path(desktop.__file__).parent / "desktop_assets" / "splash.html").read_text(
        encoding="utf-8"
    )
    assert "location.hash" in page, "the splash reads what the app passes"


class DeafWindow(FakeWindow):
    """A window that is going away: pywebview waits for its page's answer, which never comes."""

    def evaluate_js(self, script: str) -> None:
        super().evaluate_js(script)
        threading.Event().wait()


def test_quitting_during_the_start_ends_the_start(tmp_path, monkeypatch):
    """The start waited for a page that was gone, up to 30 s a message, and then went on: an
    invisible process that still started Ollama and opened the gateway, after the quit."""
    asked = []

    def ask(self, *a, **k):
        asked.append(1)
        app._stop.set()  # the window was closed meanwhile
        return listed("llama3.2:latest")

    for question in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(f"cagentic.ollama_client.OllamaClient.{question}", ask)
    monkeypatch.setattr(cli, "_run_runtime", lambda options: pytest.fail("started after the quit"))
    app = desktop.DesktopApp(tmp_path / "desktop.log")
    app.window = DeafWindow()
    app.on_loaded()
    start = threading.Thread(target=app.boot, daemon=True)
    start.start()
    start.join(8)
    assert not start.is_alive(), "still waiting for a window that is gone"
    assert asked


def test_the_process_ends_although_pywebview_still_waits_for_a_closed_page(tmp_path):
    """pywebview hands a page its bridge on a thread that waits for the answer without a limit.
    Closing the window at that moment left the thread, and with it the whole process, for good."""
    script = tmp_path / "leave.py"
    script.write_text(
        "import atexit, pathlib, threading\n"
        "from cagentic import desktop\n"
        f"app = desktop.DesktopApp(pathlib.Path({str(tmp_path)!r}) / 'desktop.log')\n"
        "app.instance = desktop.SingleInstance(app.bring_forward, app.ending)\n"
        "app.instance.stays(), app.on_closed()\n"
        "atexit.register(print, 'cleaned up', flush=True)\n"
        "def free():\n"
        "    other = desktop.SingleInstance(on_show=lambda: None)\n"
        "    print('model freed', other._ask('show'), other.alone(), flush=True)\n"
        "app._runtime = threading.Thread(target=free)\n"
        "app._runtime.start()\n"
        "threading.Thread(target=threading.Event().wait, name='generate_js_object').start()\n"
        "desktop._leave(app)\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=30, cwd=ROOT
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["model freed quitting False", "cleaned up"]
    after = desktop.SingleInstance(on_show=lambda: None)
    assert after._ask("show") == "" and after.alone(), "nothing is left that the next one waits for"
    after.release()


def test_the_start_does_not_wait_for_a_page_that_never_loads(tmp_path):
    app = desktop.DesktopApp(tmp_path / "desktop.log")
    app.window = FakeWindow()
    show = threading.Thread(target=app.status, args=("Looking for Ollama…",), daemon=True)
    show.start()
    app.on_closed()
    show.join(2)
    assert not show.is_alive()


def test_the_start_screen_has_a_way_past_a_missing_ollama():
    page = (Path(desktop.__file__).parent / "desktop_assets" / "splash.html").read_text(
        encoding="utf-8"
    )
    for name in ("ollama", "error"):
        screen = page.split(f'data-view="{name}"', 1)[1].split("</section>", 1)[0]
        actions = [part.split('"', 1)[0] for part in screen.split('data-action="')[1:]]
        assert actions and all(hasattr(desktop.DesktopApi, action) for action in actions), actions
        assert ("skip_setup" in actions) == (name == "ollama")


def test_the_first_run_screen_puts_back_its_own_words():
    """A state without a title kept the one of the screen before it."""
    page = (Path(desktop.__file__).parent / "desktop_assets" / "splash.html").read_text(
        encoding="utf-8"
    )
    assert "if (s.title) $('errorTitle')" not in page
    assert "s.title || defaults.errorTitle" in page
    assert "s.title || defaults.ollamaTitle" in page
