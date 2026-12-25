"""The model button, its menu and the settings about models, in a real browser.

Dec 2026, Mete: "the 20 bugs and annoyances you encounter when just trying to use a model". Most
of them were the page believing something that was no longer true: a header naming one model while
another answered, a green dot with Ollama off, "Saved" for what wasn't. So these tests change
things behind the page's back, answer late or not at all, and click the way people do.

The engine is pretended (`Ollama` below); the gateway and the page are the real ones.
"""

from __future__ import annotations

import os
import socket
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import providers  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaClient, OllamaUnreachableError  # noqa: E402

from .test_browser_smoke import ScriptedClient  # noqa: E402

expect = sync_api.expect
QWEN = "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
LLAMA = "llama3.2:3b"
GEMMA = "gemma3:4b"


class Ollama:
    """What this computer's Ollama has and does. Tests change it while the page is open."""

    def __init__(self) -> None:
        self.names = [QWEN, LLAMA, GEMMA]
        self.quants: dict[str, str] = {}
        self.inside: dict[str, dict] = {}
        self.up = True
        self.loading = 0.0  # seconds a load takes
        self.refuses = ""  # why a load fails

    def _answers(self) -> None:
        if not self.up:
            raise OllamaUnreachableError("Ollama isn't running. Start it, then try again.")

    def list_models_detailed(self, *_a) -> list[dict]:
        self._answers()
        return [
            {
                "name": n,
                "size": 4_000_000_000,
                "details": {
                    "parameter_size": "4B",
                    "quantization_level": self.quants.get(n, "Q4_K_M"),
                    "family": "qwen3",
                },
            }
            for n in self.names
        ]

    def loaded_models(self, *_a, strict=False) -> list[dict]:
        if not self.up and not strict:
            return []
        self._answers()
        return list(self.inside.values())

    def load(self, model: str, *_a, **_k) -> None:
        self._answers()
        time.sleep(self.loading)
        if self.refuses:
            raise OllamaUnreachableError(self.refuses)
        self.inside[model] = {"name": model, "size": 6_000_000_000, "size_vram": 6_000_000_000}

    def unload(self, model: str, *_a, **_k) -> bool:
        self.inside.pop(model, None)
        return True


@pytest.fixture()
def ollama(monkeypatch) -> Ollama:
    pretend = Ollama()
    for name in ("list_models_detailed", "loaded_models"):
        monkeypatch.setattr(OllamaClient, name, lambda _s, _n=name, **k: getattr(pretend, _n)(**k))
    monkeypatch.setattr(
        OllamaClient, "list_models", lambda _s: [m["name"] for m in pretend.list_models_detailed()]
    )
    monkeypatch.setattr(OllamaClient, "model_limits", lambda _s, _m: {})
    monkeypatch.setattr(OllamaClient, "model_vram_status", lambda _s, m: pretend.inside.get(m))
    script = ScriptedClient()
    for name in ("chat", "chat_stream", "chat_stream_assembled"):
        monkeypatch.setattr(
            OllamaClient, name, lambda _s, *a, _n=name, **k: getattr(script, _n)(*a, **k)
        )
    return pretend


@pytest.fixture()
def gw(tmp_path, monkeypatch, ollama):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    with socket.socket() as probe:  # A free port, so nothing else on this machine is in the way.
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    agent = Agent(OllamaClient("http://127.0.0.1:1"), QWEN, workspace, stream=True)
    gateway = Gateway(agent, {}, port=port)
    monkeypatch.setattr(gateway.model_memory, "_client", lambda: ollama)
    assert gateway.start()
    try:
        yield gateway
    finally:
        gateway.stop()


@pytest.fixture()
def pg(gw):
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        page = browser.new_page()
        page.set_default_timeout(8000)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{gw.port}/")
        page.wait_for_selector("#modelSwitch:enabled")
        yield page
        browser.close()
        assert errors == []


def ticked(pg) -> list[str]:
    return pg.eval_on_selector_all(
        "#mmList [aria-selected=true]", "rows => rows.map(r => r.dataset.m)"
    )


def until(pg, condition: str, seconds: float = 5.0) -> None:
    """Wait for a JavaScript expression. `wait_for_function` needs eval, which the page forbids."""
    deadline = time.monotonic() + seconds
    while not pg.evaluate(condition):
        assert time.monotonic() < deadline, f"never true: {condition}"
        pg.wait_for_timeout(30)


def slowly(pg, path: str, seconds: float, times: int = 1) -> None:
    """The first *times* answers of *path* arrive late; the gateway acts on them at once."""
    left = [times]

    def handle(route):
        late = left[0] > 0
        left[0] -= 1
        answer = route.fetch()
        if late:
            pg.wait_for_timeout(seconds * 1000)
        route.fulfill(response=answer)

    pg.route(path, handle)


# -- the header says which model answers -------------------------------------------------------


def test_a_model_has_its_short_name_from_the_first_moment(gw, pg) -> None:
    # The header read "unsloth/Qwen3-0.6B-GGUF:Q4_K_M" until the menu had been opened once.
    pg.route("**/api/models/catalog", lambda route: route.abort())
    pg.reload()
    pg.wait_for_selector("#modelSwitch:enabled")

    assert pg.inner_text("#msName") == "Qwen3-0.6B"
    # The page has the gateway's rule for these names; the two must not drift apart.
    for spec in [
        QWEN,
        "huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q5_K_M",
        "hf.co/a/B_gguf",
        "hf.co/odd",
        LLAMA,
        "openai:gpt-5",
        "anthropic:claude-opus-4-5",
        "magnitude:hf:LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q4_K_M.gguf",
        "magnitude:local:my model:abcdef",
    ]:
        assert (
            pg.evaluate("s => modelShortName(s)", spec)
            == gateway_module.model_display_name(spec)[0]
        )


def test_two_files_of_one_model_can_be_told_apart(gw, pg, ollama) -> None:
    # Both were called "Qwen3-0.6B" in the header, and nothing there said which one answered.
    big, other = QWEN.replace("Q4_K_M", "Q8_0"), QWEN.replace("unsloth", "bartowski")
    ollama.names = [QWEN, big, other]
    ollama.quants = {big: "Q8_0"}
    pg.reload()
    pg.click("#modelSwitch")
    pg.click(f'#mmList [data-m="{big}"]')

    expect(pg.locator("#msName")).to_have_text("Qwen3-0.6B \u00b7 Q8_0")
