"""Models in the terminal: one list, one way to name them, and no way into a chat that can't answer.

`/models`, `/model`, `-m`, `--setup`, `--doctor` and the question at the first start each had their
own idea of what was installed and what a short name meant. The first start took "9", "qwen" or an
embedding model for an answer and saved it; `/model` knew only the engine in use; and none of them
showed what the app shows. These hold them to the one list in `model_choice`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest
import requests

from cagentic import (
    cli,
    config,
    desktop,
    hardware,
    local_models,
    magnitude,
    model_choice,
    model_hub,
    ollama_client,
    ollama_support,
    providers,
    terminal_models,
    ui,
)
from cagentic.agent import Agent
from cagentic.ollama_client import CANT_RUN, OllamaClient, OllamaError, OllamaUnreachableError
from cagentic.openai_client import OpenAIClient

GB = 10**9
QWEN = "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
HUB = "hf.co/unsloth/Qwen3-8B-GGUF"
EMBED = "hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q4_K_M"
BIG = (
    "magnitude:hf:unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)


def tag(name: str, size: float = 5.2, params: str = "8.2B", quant: str = "Q4_K_M", **more) -> dict:
    """One row of Ollama's /api/tags."""
    return {
        "name": name,
        "size": int(size * GB),
        "details": {"parameter_size": params, "quantization_level": quant, "family": "qwen3"},
        "capabilities": ["completion", "tools"],
        **more,
    }


class Ollama:
    """What the fake Ollama has, and whether it answers."""

    def __init__(self) -> None:
        self.models: list[dict] = []
        self.inside: list[str] = []  # the names of those in memory
        self.down: Exception | None = None
        self.asked = 0  # how often its list was asked for
        self.load_fails: Exception | None = None
        self.loading: list = []  # the calls over which a load is waited for, with `slow`
        self.slow = False  # a load goes on until somebody hangs up
        self.held: set[str] = set()  # models that another program is using
        # What the cloud providers list; nothing for a key they refuse.
        self.cloud = {"openai": ["gpt-5.6"], "anthropic": ["claude-opus-5-6"]}

    def cloud_models(self, cfg: dict, provider: str) -> list[str]:
        providers.build_client(cfg, provider)  # which raises without a key
        return [f"{provider}:{name}" for name in self.cloud[provider]]

    def rows(self) -> list[dict]:
        self.asked += 1
        if self.down:
            raise self.down
        return [dict(m) for m in self.models]

    def loaded(self) -> list[dict]:
        if self.down:
            raise self.down
        return [{"name": name, "size": GB, "size_vram": GB} for name in self.inside]

    def load(self, model: str, call) -> None:
        if self.load_fails:
            raise self.load_fails
        self.loading.append(call)
        if self.slow:
            assert call.wait(10), "nobody hung up"
            raise OllamaError("Loading was cancelled.")
        self.inside.append(model)

    def unload(self, model: str) -> bool:
        if model in self.inside and model not in self.held:
            self.inside.remove(model)
        return True


@pytest.fixture()
def ollama(monkeypatch, tmp_path) -> Ollama:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("OLLAMA_HOST", "CAGENTIC_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    fake = Ollama()
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: fake.rows())
    monkeypatch.setattr(OllamaClient, "list_models", lambda _self: [m["name"] for m in fake.rows()])
    monkeypatch.setattr(OllamaClient, "loaded_models", lambda _self, **_kw: fake.loaded())
    monkeypatch.setattr(OllamaClient, "load", lambda _self, name, call: fake.load(name, call))
    monkeypatch.setattr(OllamaClient, "unload", lambda _self, name, **_kw: fake.unload(name))
    monkeypatch.setattr(terminal_models.Engines, "LOOK_EVERY", 0.01)
    monkeypatch.setattr(ollama_support, "installed_problem", lambda *_a, **_kw: "")
    monkeypatch.setattr(magnitude, "executable", lambda: None)
    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: None)
    monkeypatch.setattr(desktop, "_starts", {})
    for noted in ("_FACTS", "_LAST_ASKED", "_USES"):  # by the tests before this one
        monkeypatch.setattr(f"cagentic.ollama_client.{noted}", {})
    machine = hardware.Hardware(ram=32 * 2**30, vram=16 * 2**30)
    monkeypatch.setattr(hardware, "detect", lambda *_a: machine)
    monkeypatch.setattr(model_choice, "_cloud_models", fake.cloud_models)
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(terminal_models, "_engines", None)
    return fake


class Lines:
    """A prompt that types these lines."""

    status_note = None
    backend = "test"

    def __init__(self, *lines: str) -> None:
        self._lines = iter(lines)

    def ask(self, _prefix: str, default: str = "") -> str:
        return next(self._lines)


@pytest.fixture()
def chat(ollama, monkeypatch, tmp_path, capsys):
    """Runs lines through the REPL. Answers what was on the screen, and the agent as it was left."""

    def run(
        *lines: str,
        cfg: dict | None = None,
        model: str = "qwen3:8b",
        client=None,
        tools: bool = True,
    ):
        monkeypatch.setattr(cli, "Prompt", lambda: Lines(*lines, "/quit"))
        agent = Agent(client or OllamaClient(), model, tmp_path, tools_enabled=tools, stream=True)
        agent.state.update(active_model_spec=model)
        capsys.readouterr()
        assert cli.repl(agent, cfg if cfg is not None else {"model": model}) == 0
        said = capsys.readouterr()
        return " ".join((said.out + said.err).split()), agent

    return run


def names(models) -> list[str]:
    return [m.name for m in models]


# -- the list --------------------------------------------------------------------------------


def test_the_terminal_lists_both_local_engines_and_the_cloud(ollama, monkeypatch, chat) -> None:
    """`/models` asked only the engine in use, so with a cloud model chosen nothing here was
    listed, and a Magnitude model never appeared beside Ollama's."""
    ollama.models = [tag("qwen3:8b"), tag(QWEN, 0.397, "0.6B")]
    monkeypatch.setattr(
        local_models,
        "installed",
        lambda *_a: [
            {"name": BIG, "params": "35B", "quant": "UD-Q4_K_M", "size": 35 * GB, "unsupported": ""}
        ],
    )
    said, _ = chat("/models", cfg={"providers": {"anthropic": {"api_key": "sk-ant"}}})
    listed = said[said.index("On this computer") :]
    assert listed.index("Qwen4 35B A3B") < listed.index("Qwen3 8B") < listed.index("Qwen3 0.6B")
    assert "Claude Opus 5.6" in listed[listed.index("Anthropic") :]


def test_a_model_of_both_engines_is_not_called_by_the_name_of_the_other(ollama, monkeypatch):
    """Nobody asks Ollama when a model of Magnitude's is chosen, so the first line of the chat and
    the one below it had the name of Ollama's copy, until `/models` was used."""
    ollama.models = [tag("qwen4:35b-a3b", 36, "35B")]
    big = {"name": BIG, "params": "35B", "quant": "Q4_K_M", "size": 35 * GB, "unsupported": ""}
    monkeypatch.setattr(local_models, "installed", lambda *_a: [big])
    monkeypatch.setattr(magnitude, "executable", lambda: "magnitude")
    monkeypatch.setattr(magnitude.engine, "ensure", lambda: True)
    monkeypatch.setattr(terminal_models.Engines, "_rows", lambda _self: [])
    chosen = model_choice.resolve(BIG, {}, exact=True)
    assert chosen.name == terminal_models.display_name(BIG) == "Qwen4 35B A3B (Magnitude)"
    assert terminal_models.display_name("qwen4:35b-a3b") == "Qwen4 35B A3B (Ollama)"
    # And one that is off, or slow, is no reason to wait or to fail.
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    ollama.down = OllamaUnreachableError("connection refused")
    assert model_choice.resolve(BIG, {}, exact=True).spec == BIG


def test_a_model_reads_as_it_does_in_the_app(ollama) -> None:
    ollama.models = [tag(QWEN, 0.397, "0.6B"), tag("qwen3:8b")]
    models, trouble = model_choice.local({})
    assert trouble is None
    assert (models[0].name, models[0].facts) == ("Qwen3 0.6B", "unsloth · 0.6B · Q4_K_M · 397 MB")
    assert (models[1].name, models[1].facts) == ("Qwen3 8B", "8.2B · Q4_K_M · 5.2 GB")


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (35.96e9, "36 GB"),
        (5.2e9, "5.2 GB"),
        (119.6e9, "120 GB"),
        (999.7e6, "1 GB"),
        (397e6, "397 MB"),
    ],
)
def test_a_size_is_written_as_in_the_app(size: float, text: str) -> None:
    """One model had 36 GB in the menu, and 36.0 GB in the terminal and in every sentence."""
    assert terminal_models.size_text(size) == text


def test_the_list_says_what_fits_and_what_is_in_memory(chat, ollama) -> None:
    """The app says so in its menu and its Models window. Here a 42 GB model looked like any
    other, and nothing told which one answers at once."""
    ollama.models = [tag("qwen3:8b"), tag("qwen3:32b", 20), tag("llama3.3:70b", 42)]
    ollama.inside = ["qwen3:8b"]
    said, _ = chat("/models")
    assert "● 1 Qwen3 8B 8.2B · Q4_K_M · 5.2 GB · in memory · current" in said
    assert "Q4_K_M · 20 GB · runs slowly" in said
    assert "Q4_K_M · 42 GB · too big for this computer" in said

    said, _ = chat("/host 10.0.0.2", "/models")  # which says nothing about that one's memory
    assert "runs slowly" not in said and "too big" not in said


def test_a_model_has_one_name_in_every_place(chat, ollama) -> None:
    """The first line, the bar below the prompt and the switch all said
    "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M", cut off after "hf.co/unsloth/SmolLM2-1…"."""
    ollama.models = [tag(QWEN, 0.397, "0.6B"), tag("qwen3:8b")]
    said, _ = chat("/model qwen3:8b", "/model 0.6", "/model", model=QWEN)
    assert "model: Qwen3 0.6B" in said
    assert "switched to Qwen3 0.6B, and saved" in said
    assert "hf.co" not in said
    assert config.load()["model"] == QWEN


def test_two_builds_of_one_model_are_told_apart(chat, ollama) -> None:
    ollama.models = [tag(QWEN), tag(QWEN.replace("Q4_K_M", "Q8_0"), quant="Q8_0"), tag("qwen3:8b")]
    said, _ = chat("/model qwen3-0.6b", "/model 2")
    assert "1 Qwen3 0.6B (Q4_K_M)" in said and "2 Qwen3 0.6B (Q8_0)" in said
    assert "switched to Qwen3 0.6B (Q8_0), and saved" in said


def test_the_whole_name_that_is_shown_wins_over_parts_of_others(ollama) -> None:
    """With Qwen3 30B and Qwen3 Coder 30B here, the first one's name "fits more than one model"."""
    short, longer = "hf.co/a/Qwen3-30B-GGUF:Q4_K_M", "qwen3-coder:30b"
    ollama.models = [tag(longer), tag(short)]
    for typed in ("Qwen3 30B", "qwen3-30b", "qwen3:30b"):
        assert model_choice.resolve(typed, {}).spec == short


def test_the_model_in_use_is_marked_however_it_is_spelled(chat, ollama) -> None:
    ollama.models = [tag("qwen3:latest"), tag("llama3.2:3b")]
    said, _ = chat("/models", model="qwen3")
    assert "● 1 Qwen3" in said and "current" in said
    assert "● 2" not in said


# -- naming one ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "spec"),
    [
        ("qwen3:8b", "qwen3:8b"),
        ("QWEN3:8B", "qwen3:8b"),
        ("ollama:qwen3:8b", "qwen3:8b"),
        ("gemma", "gemma3:latest"),
        ("gemma3", "gemma3:latest"),
        # "ollama" contains "llama", and that made this one fit every model.
        ("llama", "llama3.2:3b"),
        ("qwen 0.6", QWEN),
        ("Qwen3-0.6B", QWEN),
        ("hf.co/unsloth/Qwen3-0.6B-GGUF", QWEN),
        ("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF", QWEN),
        ("ollama run qwen3:8b", "qwen3:8b"),
        ("2", "gemma3:latest"),
        ("#2", "gemma3:latest"),
    ],
)
def test_a_name_means_the_same_wherever_it_is_typed(ollama, typed: str, spec: str) -> None:
    ollama.models = [tag("qwen3:8b"), tag("gemma3:latest"), tag("llama3.2:3b"), tag(QWEN)]
    assert model_choice.resolve(typed, {}).spec == spec


def test_a_name_that_fits_several_lists_them(ollama) -> None:
    ollama.models = [tag("qwen3:8b"), tag("qwen3:14b"), tag("gemma3:4b")]
    with pytest.raises(model_choice.Unusable) as caught:
        model_choice.resolve("qwen", {})
    assert names(caught.value.choices) == ["Qwen3 8B", "Qwen3 14B"]


@pytest.mark.parametrize("typed", ["9", "0", "banana", "magnitude:qwen", "magnitude:hf:a/b/c.gguf"])
def test_what_is_not_there_is_not_taken(ollama, typed: str) -> None:
    ollama.models = [tag("qwen3:8b")]
    with pytest.raises(model_choice.Unusable):
        model_choice.resolve(typed, {})


def test_the_terminal_switches_to_any_model_from_any_engine(chat, ollama) -> None:
    """With a Magnitude or cloud model in use, `/model ollama:qwen` looked through that engine's
    list, found nothing and saved the unfinished name."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b")]
    said, agent = chat("/model llama", model="openai:gpt-4o", client=OpenAIClient("sk"))
    assert agent.model == "llama3.2:3b"
    assert isinstance(agent.client, OllamaClient)
    assert config.load()["model"] == "llama3.2:3b"


def test_a_model_that_is_not_there_is_not_saved(chat, ollama) -> None:
    """`/model magnitude:…` switched to a model that didn't exist, and the next start failed."""
    ollama.models = [tag("qwen3:8b")]
    said, agent = chat("/model magnitude:hf:a/b/c.gguf", "/model banana")
    assert agent.model == "qwen3:8b"
    assert config.load()["model"] is None
    assert "banana" in said and "/models" in said


def test_a_number_means_the_row_it_was_shown_beside(chat, ollama, monkeypatch) -> None:
    """A model downloaded in the app after `/models` moved every number, and `/model 2` picked
    another model than the one on the screen."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b")]
    shown = model_choice.show

    def then_one_arrives(*args, **kwargs):
        listed = shown(*args, **kwargs)
        ollama.models.insert(0, tag("gemma3:4b"))
        return listed

    monkeypatch.setattr(model_choice, "show", then_one_arrives)
    _said, agent = chat("/models", "/model 2")
    assert agent.model == "llama3.2:3b"


def test_a_cloud_model_without_a_key_says_how_to_add_one(chat, ollama) -> None:
    said, agent = chat("/model openai:gpt-4o")
    assert agent.model == "qwen3:8b"
    assert "/login openai" in said and "export" not in said


def test_ollama_being_down_is_said_in_words(chat, ollama) -> None:
    ollama.down = OllamaUnreachableError("nothing is listening at http://localhost:11434 …")
    said, _ = chat("/models")
    assert "Ollama isn't installed on this computer. · get it at https://ollama.com" in said
    assert "unexpected" not in said


def test_a_choice_between_several_can_be_made_by_number(chat, ollama) -> None:
    """The numbers belonged to another list, so picking one of two meant typing it out or
    running `/models` first."""
    ollama.models = [tag("gemma3:4b"), tag("qwen3:8b"), tag("qwen3:14b")]
    said, agent = chat("/model qwen", "/model 2", model="gemma3:4b")
    assert "fits more than one model" in said
    assert agent.model == "qwen3:14b"


def test_a_current_model_that_is_gone_is_pointed_out(chat, ollama) -> None:
    ollama.models = [tag("qwen3:8b")]
    said, _ = chat("/models", model="llama3.2:3b")
    assert "Llama 3.2 3B, the current model, isn't installed" in said


def test_a_cloud_model_in_use_is_listed_even_when_its_provider_does_not(chat, ollama) -> None:
    """With a preview, or one that came out today, `/models` said that "the current model isn't
    installed"."""
    ollama.models = [tag("qwen3:8b")]
    cfg = {"providers": {"openai": {"api_key": "sk"}}}
    said, _ = chat("/models", model="openai:gpt-6-preview", cfg=cfg)
    assert "OpenAI ● 2 GPT-6 preview current 3 GPT-5.6" in said  # as its header and the app
    assert "installed" not in said


def test_a_key_that_is_refused_is_said(chat, ollama) -> None:
    ollama.cloud["openai"] = []
    said, _ = chat("/models", cfg={"providers": {"openai": {"api_key": "sk-old"}}})
    assert "OpenAI doesn't accept the saved key. · put in a new one with /login openai" in said


def test_what_stands_in_openais_place_has_its_own_name(chat, ollama, monkeypatch) -> None:
    """LM Studio, or OpenRouter: the app calls it "localhost:1234". Here it was all "OpenAI", which
    is the one who has nothing to do with it."""
    ollama.models = [tag("qwen3:8b")]
    monkeypatch.setattr(OpenAIClient, "list_models", lambda _self: ["openai:gemma-4"])
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "any")
    ollama.cloud["openai"] = ["gemma-4"]
    cfg = config.load()
    config.set_value(cfg, "providers.openai.base_url", "http://localhost:1234/v1")
    lines = ("/login openai", "/models", "/model openai:gemma-4", "/models", "/logout openai")
    said, _ = chat(*lines, cfg=cfg)
    assert "localhost:1234 2 Gemma 4" in said and "● 2 Gemma 4" in said
    assert "Nothing answers at localhost:1234." in said and "localhost:1234 key removed" in said
    assert "OpenAI" not in said

    # Its newest model isn't in its list, and a key it refuses.
    said, _ = chat("/models", model="openai:gemma-5", cfg=cfg, client=OpenAIClient("any"))
    assert "localhost:1234 ● 2 Gemma 5 current" in said
    config.set_value(cfg, "providers.openai.base_url", "https://router.example/v1")
    said, _ = chat("/model openai:gemma-4", cfg=cfg)
    assert "Gemma 4 runs at router.example, and there is no router.example key yet" in said
    config.set_value(cfg, "providers.openai.api_key", "sk-old")
    ollama.cloud["openai"] = []
    said, _ = chat("/models", cfg=cfg)
    assert "router.example doesn't accept the saved key" in said
    config.set_value(cfg, "providers.openai.base_url", "http://localhost:1234/v1")
    config.set_value(cfg, "providers.openai.api_key", None)
    said, _ = chat("/models", cfg=cfg)
    assert "localhost:1234 needs a key, and there is none yet" in said


def test_a_start_does_not_ask_for_the_models_twice(ollama, monkeypatch, capsys, tmp_path) -> None:
    """After the model was settled, the start listed everything once more. With a cloud model it
    then said "model 'gpt-6-preview' not found in provider list. Available: … whisper-1"."""
    config.save({**config.load(), "model": "openai:gpt-6-preview"})
    config.save(config.load() | {"providers": {"openai": {"api_key": "sk"}}})
    monkeypatch.setattr(
        OllamaClient, "list_models_detailed", lambda _self: pytest.fail("it isn't one of Ollama's")
    )
    monkeypatch.setattr(cli, "repl", lambda agent, _cfg, **_kw: print(agent.model) or 0)
    options = cli.RuntimeOptions(mode="chat", cwd=tmp_path)
    assert cli._run_terminal(options) == 0
    assert capsys.readouterr().out.split() == ["gpt-6-preview"]


def test_tools_that_are_described_in_words_are_not_off(chat, ollama) -> None:
    """A model that can't use tools by itself gets them in words, and does use them. The first
    line and the bar below the prompt said "tools off", and the start "running tool-less"."""
    said, _ = chat("/tools", tools=False)
    assert "tools on" in said and "tools off" not in said
    assert "described in words" in said


# -- where Ollama is -------------------------------------------------------------------------


def test_a_new_address_counts_though_a_variable_names_another(chat, ollama, monkeypatch) -> None:
    """`/host` said "host set to …", and the next `/model` asked the old address again: the
    variable is read before the settings."""
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.1:11434")
    monkeypatch.setattr(cli, "_OLLAMA_HOST", "http://10.0.0.1:11434")
    monkeypatch.setattr(OllamaClient, "_show", lambda *_a, **_kw: {})
    ollama.models = [tag("qwen3:8b")]
    said, agent = chat("/host", "/host 10.0.0.2", "/model qwen3")
    assert "http://10.0.0.1:11434 · it comes from OLLAMA_HOST" in said
    assert "OLLAMA_HOST is set, too, and counts again at the next start" in said
    assert agent.client.host == config.load()["host"] == "http://10.0.0.2:11434"


def test_a_wrong_address_can_be_corrected_from_a_cloud_model(chat, ollama) -> None:
    """ "/host applies to Ollama only — currently on openai. Switch back with /model
    <ollama-model> first." With a wrong address there was no Ollama model to switch to."""
    ollama.models = [tag("qwen3:8b")]
    said, _ = chat("/host http://10.0.0.2:11434/api/tags", model="openai:gpt-5.6")
    assert "Ollama's address is http://10.0.0.2:11434 now, and saved" in said
    assert config.load()["host"] == "http://10.0.0.2:11434"


def test_what_a_new_address_has_is_said_at_once(chat, ollama) -> None:
    ollama.models = [tag("llama3.2:3b")]
    said, _ = chat("/host 10.0.0.2")
    assert "Qwen3 8B, the current model, isn't there. · /models shows what is" in said
    ollama.down = OllamaUnreachableError("connection refused")
    said, _ = chat("/host 10.0.0.3")
    assert "Ollama can't be reached at http://10.0.0.3:11434." in said


def test_models_on_another_computer_are_not_on_this_one(chat, ollama, monkeypatch) -> None:
    """`/models` had all of them "On this computer", where the app says whose they are."""
    ollama.models = [tag("qwen3:8b")]
    said, _ = chat("/host 10.0.0.2", "/models")
    assert "On another computer" in said and "On this computer" not in said
    big = {"name": BIG, "params": "35B", "quant": "Q4_K_M", "size": 35 * GB, "unsupported": ""}
    monkeypatch.setattr(local_models, "installed", lambda *_a: [big])
    said, _ = chat("/host 10.0.0.2", "/models")
    assert "On your computers" in said and "On this computer" not in said
    said, _ = chat("/host localhost", "/models")
    assert "On this computer" in said and "On your computers" not in said


@pytest.mark.parametrize("typed", ["localhost:not-a-port", "localhost:99999", "ftp://x"])
def test_what_cannot_be_an_address_is_not_taken(chat, ollama, typed) -> None:
    said, _ = chat(f"/host {typed}")
    assert "That address can't be used. It should look like http://localhost:11434" in said
    assert config.load()["host"] == "http://localhost:11434"


def test_model_alone_lists_them_and_asks(chat, ollama, answers, monkeypatch) -> None:
    """It said "current model: Qwen3 8B · use /models, then /model <number|unique words>", so
    another model took two commands, and what the first one was for had to be read."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b", 2.0)]
    monkeypatch.setattr(ui, "keyboard_attached", lambda: True)
    asked = answers("2", "")
    said, agent = chat("/model", "/model")
    assert asked == [("Number or name", "1"), ("Number or name", "2")]  # Enter keeps the one in use
    assert "switched to Llama 3.2 3B, and saved" in said and "Llama 3.2 3B stays" in said
    assert agent.state.active_model_spec == config.load()["model"] == "llama3.2:3b"


@pytest.mark.parametrize("answer", ["", KeyboardInterrupt])
def test_a_number_means_the_row_of_the_question_too(chat, ollama, monkeypatch, answer) -> None:
    """`/model` shows the list as well. "/unload 3" below it counted the models in memory instead:
    "There is no number 3 in the list: it has 1", or it unloaded another one than the third."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b"), tag("gemma3:4b")]
    monkeypatch.setattr(ui, "keyboard_attached", lambda: True)

    def types(_label: str, _default: str = "") -> str:
        if answer:
            raise answer
        return ""

    monkeypatch.setattr(ui, "input_prompt", types)
    said, _ = chat("/load gemma3:4b", "/model", "/unload 3")
    assert "Gemma 3 4B is unloaded" in said and "no number 3" not in said


def test_model_alone_takes_no_answer_from_a_script(chat, ollama, answers) -> None:
    """The next line of a file is its next command."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b", 2.0)]
    asked = answers()
    said, agent = chat("/model")
    assert "current model: Qwen3 8B" in said and not asked
    assert agent.state.active_model_spec == "qwen3:8b"


# -- the first question ------------------------------------------------------------------------


@pytest.fixture()
def answers(monkeypatch):
    """Types these lines at the questions outside a chat. Answers what was asked, with the value
    Enter would have taken."""

    def give(*lines: str) -> list[tuple[str, str]]:
        asked: list[tuple[str, str]] = []
        typed = iter(lines)

        def ask(label: str, default: str = "") -> str:
            asked.append((label, default))
            return next(typed)

        monkeypatch.setattr(ui, "input_prompt", ask)
        return asked

    return give


def test_a_first_start_with_several_models_suggests_the_best_one(ollama, answers) -> None:
    """It listed the models and ended with "unexpected AttributeError: 'str' object has no
    attribute 'get'", so nobody with two models could start the terminal for the first time."""
    ollama.models = [tag("smollm2:135m", 0.1), tag("qwen3:8b"), tag("llama3.2:3b", 2.0)]
    asked = answers("")
    assert model_choice.prepare({}, ask=True) == ("qwen3:8b", True)
    assert asked == [("Number or name", "2")]


def silent() -> OllamaError:
    """What a client says of an Ollama that takes the question and never answers."""
    exc = OllamaError("Ollama at http://localhost:11434 is taking too long to answer.")
    exc.__cause__ = requests.ReadTimeout()
    return exc


def test_an_ollama_that_does_not_answer_is_asked_once(ollama, capsys) -> None:
    """The start stood still for 20 seconds and then said "Ollama didn't answer in time" twice:
    once for the saved model, and once for the list to choose another from."""
    ollama.down = silent()
    with pytest.raises(model_choice.Unusable, match="taking too long to answer") as caught:
        model_choice.prepare({"model": "qwen3:8b"}, ask=True)
    assert "restart it" in caught.value.outside
    assert ollama.asked == 1
    assert capsys.readouterr().out == ""  # the caller says it


def test_a_cloud_model_can_be_taken_while_ollama_is_silent(ollama, answers, capsys) -> None:
    ollama.down = silent()
    answers("1")
    cfg = {"model": "qwen3:8b", "providers": {"anthropic": {"api_key": "sk-ant"}}}
    assert model_choice.prepare(cfg, ask=True)[0].startswith("anthropic:claude")
    assert "taking too long to answer" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("host", "hint"),
    [
        ("http://localhost:11434", "https://ollama.com/download"),
        ("http://192.168.1.20:11434", "Is http://192.168.1.20:11434 the right address?"),
        ("http://localhost:9999/ollama", "Is http://localhost:9999/ollama the right address?"),
    ],
)
def test_a_start_without_ollama_says_what_to_do(ollama, monkeypatch, capsys, host, hint) -> None:
    if "ollama" in host:  # a proxy on this computer: Ollama is installed, and not started for it
        monkeypatch.setattr(desktop, "ollama_launch_command", lambda: ["ollama", "serve"])
    ollama.down = OllamaUnreachableError("connection refused")
    config.save({**config.load(), "model": "qwen3:8b", "host": host})
    assert cli._run_terminal(cli.RuntimeOptions(mode="print", prompt="hello")) == 1
    said = " ".join("".join(capsys.readouterr()).split())
    assert hint in said and "ollama serve" not in said


def test_an_ollama_that_is_asleep_is_started_for_the_saved_model(ollama, monkeypatch) -> None:
    ollama.models = [tag("qwen3:8b")]
    ollama.down = OllamaUnreachableError("connection refused")

    def start(_command, _host="") -> bool:
        ollama.down = None
        return True

    monkeypatch.setattr(desktop, "ollama_launch_command", lambda: ["ollama", "serve"])
    monkeypatch.setattr(desktop, "start_ollama", start)
    monkeypatch.setattr(desktop, "OLLAMA_LOOK", 0.001)
    assert model_choice.prepare({"model": "qwen3:8b"}) == ("qwen3:8b", False)


# -- downloading -----------------------------------------------------------------------------


class Registry:
    """What the fake Ollama says while it downloads: `(bytes so far, bytes in all)`, or a failure
    to raise. When it is through, the model is installed."""

    def __init__(self, ollama: Ollama) -> None:
        self.steps: list = [(1 * GB, 5 * GB), (5 * GB, 5 * GB)]
        self.row: dict = {}  # what Ollama's list says of the model, beside the usual
        self.problem: str | None = None  # why it can't be loaded
        self._ollama = ollama

    def pull_stream(self, name: str):
        while self.steps:
            step = self.steps.pop(0)
            if isinstance(step, Exception):
                raise step
            yield {
                "status": "pulling",
                "digest": "sha256:a",
                "completed": step[0],
                "total": step[1],
            }
        self._ollama.models.append(tag(name, **self.row))
        yield {"status": "success"}

    def list_models_detailed(self) -> list[dict]:
        return self._ollama.rows()


@pytest.fixture()
def registry(ollama, monkeypatch):
    """The terminal's downloads, by the app's downloader, from a registry that a test fills."""
    fake = Registry(ollama)
    monkeypatch.setattr(
        model_hub,
        "ollama_downloads",
        lambda _client, **_kw: model_hub.PullManager(
            lambda: fake, retry_delays=(0.05,), load_check=lambda *_a: fake.problem
        ),
    )
    monkeypatch.setattr(terminal_models._Line, "EVERY", 0.001)
    yield fake
    terminal_models.close()


def test_a_model_that_is_not_here_can_be_downloaded_from_the_chat(
    chat, ollama, registry, answers
) -> None:
    """The yes to "Download qwen3:8b now?" ended the program: "unexpected TypeError:
    PullManager.__init__() got an unexpected keyword argument 'prepare'". The terminal built a
    downloader of its own, for one that has changed since."""
    ollama.models = [tag("llama3.2:3b")]
    asked = answers("y")
    said, agent = chat("/model qwen3:8b", model="llama3.2:3b")
    assert asked == [("Download Qwen3 8B (5.2 GB) now?", "y/N")]
    assert "Qwen3 8B is ready" in said
    assert agent.model == config.load()["model"] == "qwen3:8b"


def test_ctrl_c_stops_a_download_and_says_what_is_left_of_it(
    chat, ollama, registry, answers, monkeypatch
) -> None:
    ollama.models = [tag("llama3.2:3b")]
    registry.steps = [(1 * GB, 5 * GB)] * 100_000
    answers("y")

    def interrupted(*_a) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(terminal_models._Line, "show", interrupted)
    said, agent = chat("/model qwen3:8b", model="llama3.2:3b")
    assert "Stopped downloading Qwen3 8B." in said
    assert agent.model == "llama3.2:3b"
    assert terminal_models._engines is not None
    assert not terminal_models._engines.pulls.active()


def test_a_download_that_waits_says_what_for_and_goes_on(registry, capsys) -> None:
    """The line itself has room for "trying again in 5s" and no more. For the first minute that was
    all: "waiting for the connection", also when Hugging Face was busy or Ollama wasn't there."""
    busy = OllamaError("pull model manifest: 429: too many requests")
    registry.steps = [(1 * GB, 5 * GB), busy, busy, busy, (5 * GB, 5 * GB)]
    assert terminal_models.engines({}).download("qwen3:8b")
    said = " ".join(capsys.readouterr().out.split())
    assert said.count("! The download server is limiting downloads right now.") == 1
    assert said.count("· What has arrived is kept, and the download goes on") == 1
    assert said.endswith("Qwen3 8B is ready.") and "connection" not in said


@pytest.mark.parametrize(
    ("row", "text"),
    [
        ({"status": "Starting download…"}, "Starting download"),
        ({"rate": 38e6, "eta": 79}, "42% · 2.2 of 5.2 GB · 38 MB/s · about 1 min left"),
        ({"rate": 38e6, "eta": 12}, "42% · 2.2 of 5.2 GB · 38 MB/s · less than a minute left"),
        ({"rate": 1e6, "eta": 8000}, "42% · 2.2 of 5.2 GB · 1 MB/s · about 2 h 10 min left"),
        ({"rate": 2e6, "eta": 2210}, "42% · 2.2 of 5.2 GB · 2 MB/s · about 35 min left"),
        ({}, "42% · 2.2 of 5.2 GB"),
        ({"completed": 440e6}, "8% · 440 MB of 5.2 GB"),
        ({"stalled": 4}, "42% · 2.2 of 5.2 GB · waiting for the connection"),
        (
            {"status": "It's busy. Trying again in 5s…", "waiting": True, "rate": 38e6},
            "42% · 2.2 of 5.2 GB · trying again in 5s",
        ),
        ({"status": "It's busy. Trying again…", "waiting": True, "total": 0}, "trying again"),
        (
            {"status": "It's busy. The download starts as soon as it can.", "waiting": True},
            "42% · 2.2 of 5.2 GB · waiting",
        ),
        (
            {"completed": 5.2e9, "status": "Downloaded. Checking the files…"},
            "Downloaded. Checking the files",
        ),
    ],
)
def test_the_line_of_a_download(row: dict, text: str) -> None:
    """It had neither the speed nor a word about a line that is gone."""
    whole = {"status": "Downloading…", "completed": 2.2e9, "total": 5.2e9, "waiting": False}
    assert (
        terminal_models.progress({**whole, "rate": None, "eta": None, "stalled": 0, **row}) == text
    )


def repository(repo: str, *files: tuple[str, float], architecture: str = "qwen3") -> dict:
    """What `model_hub.repository` says of one with these `(quantization, GB)`."""
    return {
        "repo": repo,
        "quants": [
            {
                "quant": quant,
                "label": quant,
                "size": int(size * GB),
                "files": [f"{repo.rpartition('/')[2]}-{quant}.gguf"],
                "shared": False,
                "downloadable": True,
                "model": f"hf.co/{repo}:{quant}",
            }
            for quant, size in files
        ],
        "architecture": architecture,
        "context_length": 32768,
        "cannot_chat": "",
    }


@pytest.fixture()
def hub(registry, monkeypatch) -> dict[str, dict]:
    """The repositories on Hugging Face, by name."""
    repos: dict[str, dict] = {}

    def look(repo: str) -> dict:
        if repo not in repos:
            raise model_hub.NoSuchRepo("That repository was not found on Hugging Face.")
        return repos[repo]

    monkeypatch.setattr(model_hub, "repository", look)
    monkeypatch.setattr(model_hub, "find", lambda *_a, **_kw: {"results": []})
    monkeypatch.setattr(ollama_support, "unreadable", lambda *_a: "")
    return repos


@pytest.mark.parametrize(
    ("typed", "question", "model"),
    [
        # The one that suits this computer best, and what for, instead of "latest".
        ("gemma4", "Download Gemma 4 26B (18 GB)?", "gemma4:26b"),
        ("hf.co/unsloth/Qwen3-8B-GGUF", "Download Qwen3 8B (5 GB)?", f"{HUB}:Q4_K_M"),
        (
            "https://huggingface.co/unsloth/Qwen3-8B-GGUF",
            "Download Qwen3 8B (5 GB)?",
            f"{HUB}:Q4_K_M",
        ),
        # A size that was named is what is meant.
        ("hf.co/unsloth/Qwen3-8B-GGUF:q8_0", None, f"{HUB}:Q8_0"),
        ("qwen3:8b", None, "qwen3:8b"),
        ("somebody/their-model", None, "somebody/their-model"),
        # Too big: said before the hours it takes, not after.
        ("qwen3:32b", "Download it anyway?", "qwen3:32b"),
    ],
)
def test_pull_finds_out_what_a_name_means(
    chat, hub, ollama, answers, monkeypatch, typed, question, model
) -> None:
    monkeypatch.setattr(
        hardware, "detect", lambda *_a: hardware.Hardware(ram=16 * GB, vram=16 * GB)
    )
    hub["unsloth/Qwen3-8B-GGUF"] = repository(
        "unsloth/Qwen3-8B-GGUF", ("Q2_K", 3), ("Q4_K_M", 5), ("Q8_0", 9)
    )
    asked = answers("y")
    said, _ = chat(f"/pull {typed}", model="llama3.2:3b")
    assert [label for label, _default in asked] == ([question] if question else [])
    assert ollama.models[-1]["name"] == model
    assert "is ready" in said and "switches to it" in said


@pytest.mark.parametrize(
    ("typed", "why"),
    [
        (
            "hf.co/unsloth/Qwen3-8B-GGUF:Q9",
            "Qwen3 8B doesn't come as Q9. It comes as: Q2_K, Q4_K_M",
        ),
        ("hf.co/unsloth/nothing-GGUF", "not found on Hugging Face"),
        ("hf.co/nomic-ai/embed-GGUF", "you can't chat with it"),
        ("hf.co/unsloth/huge-GGUF", "No size of Huge runs on this computer. Needs"),
    ],
)
def test_pull_says_what_cannot_be_downloaded(chat, hub, ollama, typed, why) -> None:
    hub["unsloth/Qwen3-8B-GGUF"] = repository("unsloth/Qwen3-8B-GGUF", ("Q2_K", 3), ("Q4_K_M", 5))
    hub["unsloth/huge-GGUF"] = repository("unsloth/huge-GGUF", ("Q2_K", 300))
    hub["nomic-ai/embed-GGUF"] = {
        **repository("nomic-ai/embed-GGUF", ("Q8_0", 1)),
        "cannot_chat": "This model searches text, so you can't chat with it.",
    }
    said, _ = chat(f"/pull {typed}")
    assert why in said
    assert ollama.models == []


def test_pull_asks_before_it_installs_another_program(chat, hub, ollama, answers) -> None:
    """A mixture of experts larger than this computer: Magnitude runs those, and isn't here."""
    hub["unsloth/Big-120B-A5B-GGUF"] = repository(
        "unsloth/Big-120B-A5B-GGUF", ("Q4_K_M", 70), architecture="qwen4exp"
    )
    asked = answers("")
    said, _ = chat("/pull hf.co/unsloth/Big-120B-A5B-GGUF:Q4_K_M")
    assert "one more free program: Magnitude" in said
    assert asked == [("Install it and download Big 120B A5B (70 GB)?", "y/N")]
    assert "Starting download" not in said


@pytest.mark.parametrize("needs", ["install", "update"])
def test_pull_says_what_magnitudes_own_version_needs(
    chat, hub, ollama, answers, monkeypatch, needs
) -> None:
    repo = "magnitudedev/Muse-Glimmer-1.5-30B-Magnitude"
    hub[repo] = repository(repo, ("EQ3", 1), architecture="museglimmer")
    monkeypatch.setattr(magnitude, "needs", lambda _model: needs)
    asked = answers("")
    said, _ = chat(f"/pull hf.co/{repo}:EQ3")
    assert ("made for Magnitude" if needs == "install" else "newer Magnitude") in said
    assert asked[0][0].startswith("Install it" if needs == "install" else "Update it")
    assert "too big" not in said and "Starting download" not in said


def found(repo: str, **more) -> dict:
    """What `model_hub.find` answers: this repository."""
    row = {"id": repo, "author": repo.partition("/")[0], "downloads": 1234, "cannot_chat": ""}
    return {"results": [{**row, "fit": "unknown", **more}]}


def test_pull_with_words_searches(chat, hub, ollama, answers, monkeypatch) -> None:
    """ "gemma 4" isn't a name, but it is what somebody types who looks for one."""
    monkeypatch.setattr(model_hub, "find", lambda *_a, **_kw: found("a/gemma-4-12b-it-GGUF"))
    asked = answers("", "9")
    said, _ = chat("/pull gemma 4", "/pull gemma 4")
    assert "Ollama's library 1 gemma4:" in said
    assert "too big for this computer" not in said
    assert "Gemma 4 12B a · 1,234 downloads" in said
    assert "There is no number 9 in the list" in said
    assert asked == [("Number or name to download", "")] * 2


NO_SUCH = OllamaError("pull model manifest: file does not exist")
NO_GGUF = {
    **repository("Qwen/Qwen3-8B"),
    "cannot_chat": "This repository has no GGUF files.",
}


@pytest.mark.parametrize(
    ("typed", "why"),
    [
        ("qwen3:9b", "There is no qwen3:9b to download."),
        ("hf.co/unsloth/Qwen3-8-GGUF", "not found on Hugging Face"),
        # The address of the model itself, which its maker publishes in another format.
        ("https://huggingface.co/Qwen/Qwen3-8B", "This repository has no GGUF files."),
    ],
)
def test_a_name_that_leads_nowhere_leads_to_what_was_meant(
    chat, hub, ollama, registry, answers, monkeypatch, typed, why
) -> None:
    """ "That model or size wasn't found. Check the name, or pick one from the list." There was no
    list. The app opens one there ("Pick another")."""
    builds = found(HUB.removeprefix("hf.co/"))
    searched = []
    monkeypatch.setattr(model_hub, "find", lambda q, **_kw: searched.append(q) or builds)
    hub["Qwen/Qwen3-8B"] = NO_GGUF
    hub["unsloth/Qwen3-8B-GGUF"] = repository("unsloth/Qwen3-8B-GGUF", ("Q4_K_M", 5))
    if typed == "qwen3:9b":
        registry.steps.insert(0, NO_SUCH)
    asked = answers(HUB)
    said, _ = chat(f"/pull {typed}", model="llama3.2:3b")
    assert why in said
    assert "from the list" not in said
    assert "Qwen3 8B unsloth · 1,234 downloads" in said
    assert searched == [typed]
    assert asked == [("Number or name to download", "")]


def test_a_search_says_what_does_not_fit(chat, hub, answers, monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect", lambda *_a: hardware.Hardware(ram=16 * GB))
    answers("")
    said, _ = chat("/pull qwen 4")
    assert "qwen4:35b-a3b about 36 GB" in said and "too big for this computer" in said


def test_a_search_says_what_this_ollama_cannot_run(chat, hub, answers, monkeypatch) -> None:
    """The app's list says it. Here it was said once the model had been chosen."""
    rows = [
        *found("nvidia/Dory2.0-8B-GGUF", architecture="dory2")["results"],
        *found("a/Dory-Llama-8B-GGUF", architecture="llama", fit="slow")["results"],
        *found("b/Dory-Empty-GGUF", architecture="llama", fit="none")["results"],
    ]
    monkeypatch.setattr(model_hub, "find", lambda *_a, **_kw: {"results": rows})
    monkeypatch.setattr(ollama_support, "can_run", lambda _c, kind, **_kw: kind != "dory2")
    answers("")
    said, _ = chat("/pull dory 2")
    assert "Dory2.0 8B nvidia · 1,234 downloads · can't run yet" in said
    assert "Dory Llama 8B a · 1,234 downloads · runs slowly" in said
    assert "Empty" not in said


def test_a_name_that_nothing_is_like_says_what_to_do(chat, hub, registry, answers) -> None:
    registry.steps = [NO_SUCH]
    asked = answers()
    said, _ = chat("/pull zzz")
    assert "There is no zzz to download." in said
    assert "/pull with a few words searches" in said
    assert asked == []


def test_the_first_question_takes_words_too(ollama, hub, registry, answers) -> None:
    """ "or any other name", and "qwen coder" was "not installed": with nothing installed at all,
    what is typed there is what to download."""
    asked = answers("qwen coder", "1")
    spec, chosen = model_choice.prepare({}, ask=True)
    assert chosen and "coder" in spec
    assert asked == [("Number or name to download", "")] * 2


def test_a_size_that_there_is_not_leads_to_those_there_are(
    chat, hub, ollama, registry, answers, monkeypatch
) -> None:
    """`/pull qwen3:8`, one letter short, offered qwen3.8:27b and Hugging Face's
    "qwen-38-27b-surgery-patient". And "qwen3 comes in 8 sizes" didn't say which."""
    monkeypatch.setattr(model_hub, "find", lambda *_a, **_kw: {"results": []})
    registry.steps.insert(0, NO_SUCH)
    answers("4")
    said, _ = chat("/pull qwen3:8", model="llama3.2:3b")
    assert "There is no qwen3:8 to download." in said
    assert "about 523 MB 2" in said and "8 qwen3:235b about 142 GB" in said
    assert ollama.models[-1]["name"] == "qwen3:8b"

    answers("n", "n")
    hub["unsloth/Qwen3-8B-GGUF"] = repository("unsloth/Qwen3-8B-GGUF", ("Q2_K", 3), ("Q4_K_M", 5))
    said, _ = chat("/pull gemma4", f"/pull {HUB}")
    assert "comes as e2b, e4b, 12b, 26b, 31b, and 26b suits this computer best" in said
    assert "comes as Q2_K, Q4_K_M, and Q4_K_M suits this computer best" in said
    ollama.models.append(tag("gemma4:26b"))
    said, _ = chat("/pull gemma4")
    assert "and 26b suits this computer best" in said  # and nothing was asked


def test_a_size_can_be_the_answer(chat, hub, ollama, answers) -> None:
    """ "gemma4 comes as e2b, e4b, 12b, 26b, 31b… Download 26B? [Y/n]", and "12b" was a no."""
    asked = answers("12B")
    said, _ = chat("/pull gemma4")
    assert ollama.models[-1]["name"] == "gemma4:12b" and "Gemma 4 12B is ready" in said
    assert [default for _, default in asked] == ["Y/n, or a size"]

    hub["unsloth/Qwen3-8B-GGUF"] = repository("unsloth/Qwen3-8B-GGUF", ("Q2_K", 3), ("Q4_K_M", 5))
    answers("q2_k")
    chat(f"/pull {HUB}")
    assert ollama.models[-1]["name"] == f"{HUB}:Q2_K"

    answers("99b", "no")
    said, _ = chat("/pull gemma3", "/pull gemma3")
    assert said.count("It doesn't come as 99b.") == 1
    assert not any("gemma3" in m["name"] for m in ollama.models)


def test_a_model_that_is_gone_has_the_name_of_the_lists(ollama) -> None:
    """ "! hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M isn't installed. It's the one in your
    settings." was the first line of a terminal, for "SmolLM2 135M Instruct"."""
    spec = "hf.co/unsloth/Qwen3-14B-GGUF:Q4_K_M"
    with pytest.raises(model_choice.Unusable) as gone:
        model_choice.resolve(spec, {}, exact=True)
    assert str(gone.value) == "Qwen3 14B isn't installed."
    assert gone.value.outside == f"download it with: ollama pull {spec}"

    ollama.models.append(tag("hf.co/unsloth/Qwen3-14B-GGUF:Q8_0"))
    with pytest.raises(model_choice.Unusable) as gone:
        model_choice.resolve(spec, {}, exact=True)
    other = "Did you mean Qwen3 14B (Q8_0)?"
    assert str(gone.value) == f"Qwen3 14B (Q4_K_M) isn't installed. {other}"


def test_a_suggested_download_is_not_missing(ollama, hub, registry, answers, capsys) -> None:
    """ "! qwen3.5:4b isn't installed." was the answer to picking it from what can be downloaded."""
    answers("1")
    model_choice.prepare({}, ask=True)
    assert "isn't installed" not in capsys.readouterr().out


@pytest.mark.parametrize("word", ["quit", "Exit", "q", "/quit"])
def test_the_first_question_can_be_left(ollama, hub, registry, answers, monkeypatch, word) -> None:
    """ "quit" was looked up: "There is no quit to download", and then a list with
    "plan-quit-smoking" from Hugging Face."""
    monkeypatch.setattr(model_hub, "find", lambda *_a, **_kw: found("a/plan-quit-smoking-GGUF"))
    for models in ([], [tag("qwen3:8b"), tag("llama3.2:3b")]):
        ollama.models = models
        answers(word)
        with pytest.raises(KeyboardInterrupt):
            model_choice.prepare({}, ask=True)


def test_a_question_before_the_chat_names_none_of_its_commands(ollama, answers, capsys) -> None:
    """ "/models shows what there is", where typing that is an answer to the question: it was
    looked up as a model, too."""
    embeds = tag(EMBED, capabilities=["embedding"])
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b"), embeds]
    answers("9", EMBED, "/models", "1")
    assert model_choice.prepare({}, ask=True) == ("qwen3:8b", True)
    said = " ".join(capsys.readouterr().out.split())
    assert "There is no number 9 in the list: it has 2." in said
    assert "/models shows" not in said
    assert "/models isn't installed" not in said
    assert "/models is a command, not a model" in said


def test_pull_without_ollama_says_what_to_do(chat, hub, ollama, registry, answers) -> None:
    """It waited for one to appear, for ever, on a computer that has none."""
    ollama.down = OllamaUnreachableError("no")
    asked = answers()
    said, _ = chat("/pull qwen3:8b", "/pull", model="openai:gpt-5.6", client=object())
    assert said.count("Ollama isn't installed on this computer.") == 2
    assert said.count("get it at https://ollama.com/download") == 2
    assert asked == [] and len(registry.steps) == 2


def test_pull_alone_suggests_what_suits_this_computer(chat, hub, ollama, answers) -> None:
    answers("1")
    said, _ = chat("/pull")
    assert "Suggested for this computer (32 GB memory, 16 GB graphics memory)" in said
    assert "The most capable model that runs well on this computer" in said
    assert len(ollama.models) == 1 and "is ready" in said


# -- typing while something runs ---------------------------------------------------------------


@pytest.fixture()
def keyboard(monkeypatch):
    """Types into a real terminal, which is this process's keyboard. Answers what it echoed."""
    if os.name == "nt":
        pytest.skip("Windows shows a key only when a prompt reads it")
    import pty

    ours, theirs = pty.openpty()
    os.set_blocking(ours, False)

    def press(keys: str) -> str:
        os.write(ours, keys.encode())
        time.sleep(0.05)
        try:
            return os.read(ours, 1000).decode()
        except BlockingIOError:
            return ""

    with open(theirs, encoding="utf-8") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        yield press
    os.close(ours)


def test_what_is_typed_during_a_download_stays_out_of_its_line(keyboard) -> None:
    """The keys stood behind the numbers, and each Enter left a copy of the line behind. What was
    typed is not lost: it is the next message."""
    assert keyboard("a") == "a"
    with terminal_models.busy("loading Qwen3-8B into memory"):
        assert keyboard("what is this\n") == ""
    assert keyboard("b") == "b"
    assert sys.stdin.readline() == "awhat is this\n"


def test_an_enter_from_before_a_question_is_not_its_answer(keyboard, monkeypatch) -> None:
    """ "Delete it? [Y/n]" came at the end of a download, and an Enter pressed while that ran
    deleted the model."""

    def reads(_question: str, _default: str) -> str:
        keyboard("n\n")
        return sys.stdin.readline().rstrip("\n")

    monkeypatch.setattr(ui, "input_prompt", reads)
    keyboard("\n")
    assert not terminal_models._yes("Delete it?", enter=True)


# -- in memory ---------------------------------------------------------------------------------


@pytest.fixture()
def waits(monkeypatch) -> list[str]:
    """What the line that waits has said, each once."""
    said: list[str] = []

    class Line:
        def __init__(self, label: str = "", **_kw) -> None:
            self.set_label(label)

        def set_label(self, label: str) -> None:
            if label not in said:
                said.append(label)

        def start(self, *_exc) -> None:
            pass

        def __enter__(self) -> Line:
            return self

        __exit__ = stop = start

    monkeypatch.setattr(ui, "Spinner", Line)
    return said


def test_load_puts_a_model_in_memory_and_unload_frees_it(chat, ollama, waits) -> None:
    """The app has both, the terminal had neither: 36 GB stayed taken until it was closed."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b", 2.0)]
    said, _ = chat("/load", "/load llama", "/models", "/unload qwen", "/unload", "/unload")
    assert "Qwen3 8B is in memory (1 GB)." in said
    assert "Llama 3.2 3B is in memory (1 GB). · /model llama3.2:3b switches to it" in said
    assert "loading Qwen3 8B into memory" in waits
    assert said.count("· in memory") == 2
    assert "Qwen3 8B is unloaded, which frees 1 GB." in said
    assert "Llama 3.2 3B is unloaded, which frees 1 GB." in said
    assert said.endswith("There is no model in memory.")
    assert ollama.inside == []


@pytest.mark.parametrize("command", ["/load", "/unload openai:gpt-5.6"])
def test_a_cloud_model_is_in_nobodys_memory(chat, ollama, command) -> None:
    said, _ = chat(command, model="openai:gpt-5.6", client=object())
    assert "GPT-5.6 runs in the cloud, so it takes up no memory here." in said


def test_unload_goes_by_what_is_in_memory(chat, ollama, waits) -> None:
    """Also an embedding model, that is in no list to choose from. And it never downloads."""
    ollama.models = [tag("qwen3:8b"), tag("nomic-embed-text:latest", capabilities=["embedding"])]
    ollama.inside = ["qwen3:8b", "nomic-embed-text:latest"]
    said, _ = chat("/unload gemma4:e4b", "/unload nomic")
    assert "gemma4:e4b isn't in memory. · in memory: Qwen3 8B, Nomic Embed Text" in said
    assert ollama.inside == ["qwen3:8b"]


def test_a_model_that_does_not_load_says_why(chat, ollama, waits) -> None:
    ollama.models = [tag("qwen3:8b")]
    ollama.load_fails = OllamaError(
        "This model ran out of memory: it needs 21 GB and 15 GB is free."
    )
    said, _ = chat("/load")
    assert "it needs 21 GB and 15 GB is free." in said
    assert "is in memory" not in said


def test_ctrl_c_stops_a_load(chat, ollama, monkeypatch) -> None:
    ollama.models, ollama.slow = [tag("qwen3:8b")], True

    def interrupted(_seconds) -> None:
        if ollama.loading:
            raise KeyboardInterrupt

    monkeypatch.setattr(terminal_models.time, "sleep", interrupted)
    said, _ = chat("/load")
    assert "Stopped loading Qwen3 8B." in said
    assert ollama.loading[0].ended


def test_a_model_that_another_program_uses_stays(chat, ollama, waits) -> None:
    ollama.models, ollama.inside, ollama.held = [tag("qwen3:8b")], ["qwen3:8b"], {"qwen3:8b"}
    # Ollama forgets that it was to free a model when another request for it comes in first.
    later = "2999-01-01T00:00:00Z"
    ollama.loaded = lambda: [{"name": "qwen3:8b", "size": GB, "expires_at": later}]
    said, _ = chat("/unload")
    assert "Another program is using this model, so it stays in memory." in said
    assert "is unloaded" not in said


class Talker(OllamaClient):
    """An Ollama that answers a message with one word."""

    def __init__(self, ollama: Ollama) -> None:
        super().__init__()
        self.asked: list[list[str]] = []  # what was in memory at each message
        self._ollama = ollama

    def chat_stream_assembled(self, model, messages, **_kw):
        self.asked.append(list(self._ollama.inside))
        self.use_briefly(model)
        yield "delta", "Hello."
        yield "done", {"message": {"role": "assistant", "content": "Hello."}}

    def facts(self, _model: str) -> dict:
        return {"can": ["completion", "tools"], "context": 32768}


def test_the_first_message_says_that_the_model_is_loaded(chat, ollama, waits) -> None:
    """It said "thinking" for the minutes that 36 GB take, and nothing of what it waited for."""
    ollama.models = [tag("qwen3:8b")]
    talker = Talker(ollama)
    said, _ = chat("hello", "again", client=talker)
    assert said.count("Hello.") == 2
    assert talker.asked == [["qwen3:8b"], ["qwen3:8b"]]
    assert "loading Qwen3 8B into memory" in waits
    assert len(ollama.loading) == 1


@pytest.mark.parametrize("form", ["json", "stream-json"])
def test_a_program_that_asks_reads_why_there_is_no_answer(ollama, capsys, form) -> None:
    """The events sent a script to "Settings > Tuning", and `--format json` had an "error" for a
    model that isn't here, but none for one that doesn't load."""
    ollama.models = [tag("qwen3:8b")]
    why = "This model ran out of memory. Lower the context length%s, or use a smaller model."
    ollama.load_fails = OllamaError(why % " in Settings > Tuning")
    assert cli.main(["-m", "qwen3:8b", "-p", "hi", "--format", form]) == 1
    out = capsys.readouterr().out
    said = json.loads(out if form == "json" else out.splitlines()[-1])
    assert said["error" if form == "json" else "text"] == why % " (/set ollama.num_ctx 16384)"


def test_a_load_waits_for_the_memory_of_one_that_was_called_off(ollama, monkeypatch) -> None:
    """Ctrl+C takes a load of Magnitude's off the list at once, but its memory comes back later. The
    app waits for that; here Ollama fitted the next model into what was free before."""
    monkeypatch.setattr(magnitude, "executable", lambda: "magnitude")
    engines = terminal_models.engines({})
    still = [True, True, False]
    monkeypatch.setattr(engines.big_memory, "rows", lambda: [])
    monkeypatch.setattr(engines.big_memory, "leaving", lambda: still.pop(0))
    waited: list[str] = []
    engines._make_room(engines.big_memory, lambda why: waited.append(why) or True)
    assert waited == ["", "room", "room"]


def test_a_message_whose_model_does_not_load_says_why_once(chat, ollama, waits) -> None:
    ollama.models = [tag("qwen3:8b")]
    ollama.load_fails = OllamaError("This model ran out of memory.")
    talker = Talker(ollama)
    said, _ = chat("hello", client=talker)
    assert said.count("This model ran out of memory.") == 1
    assert talker.asked == []


def test_unload_right_away_does(chat, ollama, waits) -> None:
    """Settings > Tuning has it, and in the terminal the model stayed for minutes all the same."""
    ollama.models = [tag("qwen3:8b")]
    talker = Talker(ollama)
    talker.keep_alive = 0
    chat("hello", client=talker)
    end = time.monotonic() + 5
    while ollama.inside and time.monotonic() < end:  # nothing in the chat waits for that
        time.sleep(0.01)
    assert ollama.inside == []


def test_a_changed_stay_holds_for_the_model_in_memory(chat, ollama, waits) -> None:
    """It said "applied live", and the model stayed for the half hour it was loaded with."""
    ollama.models = [tag("qwen3:8b")]
    talker = Talker(ollama)
    ollama_client._LAST_ASKED[talker.host, "qwen3:8b"] = {}  # as the real one notes with a load
    chat("hello", "/set ollama.keep_alive 0", client=talker)
    end = time.monotonic() + 5
    while ollama.inside and time.monotonic() < end:
        time.sleep(0.01)
    assert ollama.inside == []


# -- what went wrong ---------------------------------------------------------------------------


def sentences(module: str) -> list[str]:
    """Every text in the source of *module* that isn't a comment on it, "X" for what is put in."""
    tree = ast.parse((Path(cli.__file__).parent / module).read_text(encoding="utf-8"))
    beside = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    whole = [n for n in ast.walk(tree) if isinstance(n, ast.JoinedStr)]
    beside |= {id(part) for n in whole for part in ast.walk(n) if part is not n}
    said = [
        "".join(p.value if isinstance(p, ast.Constant) else "X" for p in n.values) for n in whole
    ]
    return said + [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in beside
    ]


def test_no_failure_in_the_app_says_what_to_type_in_a_terminal() -> None:
    """ "Set one, for example with /set ollama.num_predict 4096" and "or in a terminal with: ollama
    pull …" stood in a window that has a box and a button for both."""
    shared = "ollama_client openai_client anthropic_client magnitude magnitude_client model_hub"
    shared += " model_memory ollama_support providers local_models hardware pull_repair"
    typed = re.compile(r"/(?:set|host|pull|load|unload|model) |ollama pull|in the terminal|the app")
    found = [s for name in shared.split() for s in sentences(f"{name}.py") if typed.search(s)]
    # This one is never shown: `model_hub` and the memory go by it, and say it in other words.
    assert [s for s in found if not s.startswith("nothing is listening")] == []


def test_no_failure_sends_somebody_in_a_terminal_to_a_page_of_the_app(capsys) -> None:
    """ "Lower the context length in Settings > Tuning", "Check it in Settings > Models": the app
    and the terminal share these sentences, and a terminal has no settings to open."""
    pages = ("Settings >", "under Models")
    shared = "ollama_client openai_client anthropic_client magnitude magnitude_client engine"
    shared += " model_memory model_hub ollama_support desktop providers local_models hardware"
    found = [s for name in shared.split() for s in sentences(f"{name}.py")]
    found = [s for s in found if any(page in s for page in pages) and "in the terminal)" not in s]
    assert len(found) > 10
    for sentence in found:
        ui.error(sentence.replace("raise the X", "raise the longest reply"))
        said = " ".join(capsys.readouterr().err.split())
        assert not any(page in said for page in pages), said


@pytest.mark.parametrize(
    ("said", "here"),
    [
        (
            "This model ran out of memory: it needs 21 GB and 15 GB is free. Unload other models, "
            "lower the context length in Settings > Tuning, or use a smaller model.",
            "This model ran out of memory: it needs 21 GB and 15 GB is free. Unload other models "
            "(/unload), lower the context length (/set ollama.num_ctx 16384), or use a smaller "
            "model.",
        ),
        (
            "notes is switched off. Settings > Tools > MCP servers has its switch.",
            'notes is switched off. To use it, take "enabled": false or "disabled": true out of '
            "the file that /config names.",
        ),
        (
            "OpenAI refused the API key. Check it in Settings > Models.",
            "OpenAI refused the API key. Put it in again: /login openai.",
        ),
        (
            "Nothing answers at localhost:1234. Start the program that runs there, or change the "
            "address in Settings > Models.",
            "Nothing answers at localhost:1234. Start the program that runs there, or change the "
            "address: /set providers.openai.base_url.",
        ),
        (
            "Nothing answers at http://pc:11434. Check that Ollama is running there, or change the "
            "address in Settings > Models.",
            "Nothing answers at http://pc:11434. Check that Ollama is running there, or change the "
            "address: /host.",
        ),
        (
            '"qwen3:8b" isn\'t installed. Download it under Models, or pick another one.',
            '"qwen3:8b" isn\'t installed. /pull qwen3:8b downloads it, /model picks another.',
        ),
        (
            '"hf:a/b/c.gguf" isn\'t installed. Download it under Models, or pick another one.',
            '"hf:a/b/c.gguf" isn\'t installed. /pull downloads it, /model picks another.',
        ),
        (
            "This cloud model needs a limit on how long a reply can be. Set “Longest reply” in "
            "Settings > Tuning.",
            "This cloud model needs a limit on how long a reply can be. Set one: /set "
            "ollama.num_predict 4096.",
        ),
        (
            "Cancelled here. Another Cagentic, such as one in a terminal, is still downloading it.",
            "Cancelled here. The app, or another terminal, is still downloading it.",
        ),
    ],
)
def test_a_failure_says_what_to_type(capsys, said: str, here: str) -> None:
    ui.error(said)
    assert " ".join(capsys.readouterr().err.split()) == f"× {here}"


# -- models that can't chat --------------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    [
        tag(EMBED, 0.084, "137M", capabilities=["embedding"]),
        # Older Ollamas don't say what a model can do.
        tag("nomic-embed-text:latest", 0.3, "137M", capabilities=None, details={"family": "bert"}),
        tag("qwen3-embedding:0.6b", 0.6, "0.6B", capabilities=None),
    ],
)
def test_an_embedding_model_is_not_offered(chat, ollama, row) -> None:
    """It was number 1 in the first question ever asked, and every message to it failed with
    "does not support chat"."""
    ollama.models = [row, tag("qwen3:8b")]
    said, agent = chat("/models", "/model embed", "/model 1", model="qwen3:8b")
    assert "● 1 Qwen3 8B" in said
    assert "embeddings" in said
    assert agent.model == "qwen3:8b"
    assert config.load()["model"] == "qwen3:8b"


@pytest.mark.parametrize("name", ["hf.co/nvidia/Dory-GGUF:Q4_K_M", "dory9:7b"])
def test_a_model_this_ollama_cannot_run_is_not_offered(chat, ollama, monkeypatch, name) -> None:
    """One from Ollama's own library was: only those from Hugging Face were looked up, though its
    download had just ended in "it can't be used"."""
    ollama.models = [tag(name, digest="dory"), tag(QWEN)]
    monkeypatch.setattr(
        ollama_support,
        "installed_problem",
        # The digest tells a newer file under the same name from the one that failed.
        lambda _client, _name, _family, digest, **_kw: CANT_RUN if digest == "dory" else "",
    )
    said, agent = chat("/models", "/model dory", model=QWEN)
    assert "● 1 Qwen3 0.6B" in said
    assert said.count(CANT_RUN) == 2
    assert agent.model == QWEN


@pytest.mark.parametrize(
    ("name", "question"),
    [
        ("nomic-embed-text", "Download it anyway?"),
        ("mxbai-embed-large", None),  # not among those the app knows, so it is found out after
    ],
)
def test_a_downloaded_model_that_cannot_chat_is_not_one_to_switch_to(
    chat, ollama, registry, answers, name, question
) -> None:
    """ "nomic-embed-text is ready. /model nomic-embed-text switches to it", which it refuses."""
    registry.row = {"capabilities": ["embedding"]}
    asked = answers("y")
    said, _ = chat(f"/pull {name}")
    assert [label for label, _default in asked] == ([question] if question else [])
    assert ollama.models[-1]["name"] == name
    assert said.count("only makes embeddings") == 1
    assert "switches to it" not in said


def test_a_model_that_cannot_chat_is_not_downloaded_for_a_chat(
    chat, ollama, registry, answers
) -> None:
    ollama.models = [tag("llama3.2:3b")]
    asked = answers("y")
    said, agent = chat("/model nomic-embed-text", model="llama3.2:3b")
    assert "only makes embeddings" in said
    assert asked == []
    assert agent.model == "llama3.2:3b"
    assert len(ollama.models) == 1


def test_a_first_model_that_cannot_chat_leads_back_to_the_question(
    ollama, registry, answers, capsys
) -> None:
    """The program ended with "mxbai-embed-large can't be used here", downloaded and all."""
    registry.row = {"capabilities": ["embedding"]}
    ollama.models = [tag("llama3.2:3b"), tag("qwen3:8b")]
    answers("mxbai-embed-large:latest", "y", "llama")
    assert model_choice.prepare({}, ask=True) == ("llama3.2:3b", True)
    assert "only makes embeddings" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("answer", ["", "n"])
def test_a_download_that_turns_out_useless_can_go_again(
    chat, ollama, registry, answers, monkeypatch, answer
) -> None:
    """The app offers Delete there. The terminal left 36 GB behind and had no way to remove them."""
    gone = []
    monkeypatch.setattr(OllamaClient, "delete_model", lambda _self, name: gone.append(name))
    registry.problem = CANT_RUN
    asked = answers(answer)
    said, _ = chat("/pull qwen3:8b")
    assert f"Qwen3 8B is here, but it can't be used. {CANT_RUN}" in said
    assert asked == [("Delete it?", "Y/n")]
    assert gone == ([] if answer else ["qwen3:8b"])
    assert ("Deleted Qwen3 8B." in said) is not bool(answer)
    assert "switches to it" not in said


def test_a_short_name_skips_what_cannot_chat(ollama) -> None:
    ollama.models = [tag("qwen3-embedding:0.6b", capabilities=["embedding"]), tag("qwen3:8b")]
    assert model_choice.resolve("qwen", {}).spec == "qwen3:8b"


# -- what is saved ----------------------------------------------------------------------------


def test_a_model_for_one_run_is_not_saved_with_something_else(chat, ollama) -> None:
    """`cagentic -m llama3.2:3b --host X`, then `/effort high`: the settings held llama3.2:3b and
    X from then on, because every command saved everything this run was using."""
    config.save({**config.load(), "model": "qwen3:8b", "host": "http://localhost:11434"})
    cfg = {**config.load(), "model": "llama3.2:3b", "host": "http://10.0.0.9:11434"}
    chat("/effort high", "/stream off", "/name Ada", cfg=cfg, model="llama3.2:3b")
    saved = config.load()
    assert (saved["effort"], saved["ollama"]["stream"], saved["user_name"]) == (
        "high",
        False,
        "Ada",
    )
    assert (saved["model"], saved["host"]) == ("qwen3:8b", "http://localhost:11434")


def test_a_second_window_keeps_what_the_first_one_saved(chat, ollama) -> None:
    """A model chosen in the app was gone after the next `/name` in a terminal that had been open
    since before."""
    config.save({**config.load(), "model": "qwen3:8b"})
    cfg = config.load()
    config.save({**config.load(), "model": "llama3.2:3b", "yolo": True})
    chat("/name Ada", cfg=cfg)
    saved = config.load()
    assert (saved["user_name"], saved["model"], saved["yolo"]) == ("Ada", "llama3.2:3b", True)


def test_the_saved_effort_is_used_the_next_time(ollama, tmp_path) -> None:
    """`/effort high` said it was saved, and every new terminal started at medium again. Only the
    app read it back."""
    agent = Agent(OllamaClient(), "qwen3:8b", tmp_path, config={"effort": "high"})
    cli._apply_automation_options(agent, cli.RuntimeOptions(mode="chat"))
    assert agent.state.effort == "high"
    assert "EFFORT LEVEL: HIGH" in agent.messages[0]["content"]


class Meanwhile(Lines):
    """Types its lines, and does what is no line: what happens in the app in between."""

    def ask(self, _prefix: str, default: str = "") -> str:
        while callable(step := next(self._lines)):
            step()
        return step


def test_what_the_app_changes_counts_in_an_open_terminal(ollama, chat, monkeypatch) -> None:
    """A key put in there: "there is no OpenAI key yet", until the next start. And after another
    address or context length, each of the two had its own idea of where the models are and how
    they are loaded, so a large one was loaded again with every change between them."""

    def in_the_app(**changes) -> None:
        saved = config.load()
        for key, value in changes.items():
            config.set_value(saved, key.replace("__", "."), value)
        config.save(saved)

    monkeypatch.setattr(sys.modules[__name__], "Lines", Meanwhile)
    monkeypatch.setattr(OpenAIClient, "list_models", lambda _self: ["openai:gpt-5.6"])
    ollama.models = [tag("qwen3:8b")]
    key = {"providers__openai__api_key": "sk-new"}
    said, agent = chat(
        lambda: in_the_app(**key),
        "/model openai:gpt-5.6",
        "/model qwen3:8b",
        "/set ollama.num_predict 500",
        lambda: in_the_app(host="http://10.0.0.7:11434", ollama__num_ctx=8192),
        "/help",
        cfg=config.load(),
    )
    assert "there is no OpenAI key yet" not in said and "switched to GPT-5.6" in said
    assert "Ollama's address is http://10.0.0.7:11434 now" in said
    assert (agent.client.host, agent.client.num_ctx) == ("http://10.0.0.7:11434", 8192)
    assert agent.client.num_predict == 500  # and what was changed here stays

    # What is meant for this run only isn't undone by whatever else the app saves.
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.9:11434")
    said, agent = chat(lambda: in_the_app(host="http://10.0.0.8:11434"), "/host", cfg=config.load())
    assert "Ollama's address is http://10.0.0.9:11434" in said and "10.0.0.8" not in said

    # The key goes from an open chat, too.
    said, agent = chat(
        lambda: in_the_app(providers__openai__api_key=None),
        "/help",
        cfg=config.load(),
        model="openai:gpt-5.6",
        client=providers.build_client(config.load(), "openai"),
    )
    assert "the OpenAI key was removed" in said and not agent.client.api_key


# ------------------------------------------------------- /set, the setup and the doctor ----


def test_a_model_or_an_address_that_is_set_is_looked_at_first(chat, ollama) -> None:
    """`/set model qwen3-0.7b` answered "set" and saved it: the next start was the first to say
    that there is no such model. `/model` and `/host` have always looked."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b")]
    config.save(config.load() | {"model": "qwen3:8b"})
    said, agent = chat("/set model qwen3-0.7b")
    assert "qwen3-0.7b isn't installed." in said and config.load()["model"] == "qwen3:8b"
    said, agent = chat("/set host http://nonsense:99999999")
    assert cli._NOT_AN_ADDRESS.split()[0] in said and "nonsense" not in str(config.load()["host"])
    said, agent = chat("/set model llama3.2:3b")
    assert "switched to Llama 3.2 3B, and saved" in said
    assert agent.model == config.load()["model"] == "llama3.2:3b"


@pytest.mark.parametrize(
    ("typed", "said"),
    [
        ("/set num_ctx 8192", "There is no setting num_ctx. Did you mean ollama.num_ctx?"),
        ("/set olama.num_ctx 8192", "no setting olama.num_ctx. Did you mean ollama.num_ctx?"),
        ("/set ollama.num_ctx", "ollama.num_ctx isn't set"),
        ("/set temperature", "temperature isn't set"),
        ("/set ollama.num_thread 400", "This computer runs 8 threads at once."),
        ("/set context.max_steps 40", "set context.max_steps = 40"),
        ("/set hooks {}", "set hooks = {} → saved for the next start"),
    ],
)
def test_set_says_what_a_setting_is_and_what_it_is_called(
    chat, ollama, monkeypatch, typed, said
) -> None:
    """`num_ctx` was "set", in a place where nothing reads it, and so was a number of threads with
    which no model ever finishes loading."""
    ollama.models = [tag("qwen3:8b")]
    monkeypatch.setattr(providers, "most_threads", lambda _cfg: 8)
    cfg = config.load() | {"model": "qwen3:8b"}
    shown, _ = chat(typed, cfg=cfg)
    assert said in shown
    assert "num_ctx" not in cfg and not cfg["ollama"].get("num_thread")


def test_a_setup_by_a_script_looks_at_the_model_too(ollama, capsys) -> None:
    """`cagentic setup --model "Qwen3 0.6B"` saved those words, and the next start answered "Qwen3
    0.6B isn't installed. Did you mean Qwen3 0.6B?". A model that only makes embeddings was saved
    as well. One that isn't here yet is: a computer can be set up before its models are there."""
    ollama.models = [tag(QWEN, 0.397, "0.6B"), tag("nomic-embed-text", capabilities=["embedding"])]

    def setup(name: str) -> tuple[int, dict, object]:
        code = cli.main(["setup", "--model", name, "--format", "json"])
        return code, json.loads(capsys.readouterr().out), config.load()["model"]

    code, said, saved = setup("Qwen3 0.6B")
    assert (code, saved) == (0, QWEN) and "warning" not in said
    code, said, saved = setup("nomic-embed-text")
    assert (code, saved) == (1, QWEN) and "can't chat" in said["error"]
    code, said, saved = setup("qwen3:14b")
    assert (code, saved) == (0, "qwen3:14b")
    assert said["warning"].startswith("qwen3:14b isn't installed. Download it with: ollama pull")


def test_the_setup_asks_for_the_model_like_a_first_start(ollama, answers, monkeypatch) -> None:
    """Its first line took any text for a model, and saved it."""
    ollama.models = [tag("smollm2:135m", 0.1), tag("qwen3:8b")]
    asked = answers("qwen9:1b-nothing", "smol", "Mia", "")
    monkeypatch.setattr(model_choice, "fetch", lambda *_a, **_kw: "")
    assert cli.main(["--setup"]) == 0
    assert config.load()["model"] == "smollm2:135m" and config.load()["user_name"] == "Mia"
    assert [label for label, _ in asked][:2] == ["Number or name"] * 2


def test_the_setup_goes_on_without_an_ollama(ollama, answers, capsys) -> None:
    ollama.down = OllamaUnreachableError("connection refused")
    answers("Mia", "")
    assert cli.main(["--setup"]) == 0
    assert "Ollama isn't installed on this computer." in " ".join(capsys.readouterr().out.split())
    assert config.load()["user_name"] == "Mia" and not config.load()["model"]


@pytest.mark.parametrize(
    ("model", "ok", "says"),
    [
        ("qwen3:8b", True, "Qwen3 8B is installed"),
        ("gone:7b", False, "gone:7b isn't installed. Download it with: ollama pull gone:7b"),
        ("openai:gpt-5.6", False, "there is no OpenAI key yet. Add one with: cagentic --login"),
        ("", False, "No model is chosen yet. Choose one with: cagentic --setup"),
    ],
)
def test_the_doctor_looks_at_the_chosen_model(ollama, model, ok, says) -> None:
    """ "gone:7b; 7 model(s) visible", with a tick: that Ollama answers was all it looked at."""
    from cagentic import diagnostics

    ollama.models = [tag("qwen3:8b")]
    report = diagnostics.run(config.load() | {"model": model})
    check = next(c for c in report["checks"] if c["name"] == "provider")
    assert check["ok"] is ok and says in check["detail"], check


@pytest.mark.parametrize("backend", ["none", "bwrap"])
def test_the_doctor_says_that_the_network_is_kept_only_where_it_is(monkeypatch, backend) -> None:
    """It read "none; network deny" where commands can go anywhere."""
    from cagentic import diagnostics, sandbox

    monkeypatch.setattr(sandbox, "backend", lambda config=None: backend)
    said = {c["name"]: c["detail"] for c in diagnostics.run({})["checks"]}["shell_sandbox"]
    assert said.endswith("; network deny") == (backend != "none")


def test_enter_takes_the_model_that_was_meant(ollama, answers) -> None:
    """After "Did you mean Qwen3-0.6B?" Enter still took the one that is suggested first."""
    ollama.models = [tag("qwen3:8b"), tag("llama3.2:3b")]
    asked = answers("llama32-3b", "")
    assert model_choice.choose({}, current="qwen3:8b").spec == "llama3.2:3b"
    assert [default for _, default in asked] == ["1", "2"]
    asked = answers("")  # the same after `cagentic -m`
    assert model_choice.prepare({}, named="llama32-3b", ask=True)[0] == "llama3.2:3b"


def test_a_saved_cloud_model_without_a_key_says_how_to_add_one(ollama, answers, capsys) -> None:
    """ "there is no Claude key yet", and then a list of other models. How to add the key was only
    told to who couldn't be asked anything."""
    ollama.models = [tag("qwen3:8b")]
    answers("")
    assert model_choice.prepare({"model": "anthropic:claude-opus-5-6"}, ask=True)[0] == "qwen3:8b"
    assert "cagentic --login anthropic" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("address", "step"),
    [
        ("http://localhost:11434", "Get it at https://ollama.com/download, then try again"),
        ("http://127.0.0.1:1", "Is http://127.0.0.1:1 the right address? /host changes it"),
    ],
)
def test_a_message_without_an_ollama_says_what_to_do(ollama, monkeypatch, address, step) -> None:
    """ "Ollama isn't installed on this computer.", after `/host` with a typo in it."""
    monkeypatch.setattr(desktop, "_is_a_service", lambda _host: False)
    ollama.down = OllamaUnreachableError("connection refused")
    said = terminal_models.Engines({"host": address})._wake_ollama()
    assert said.startswith("Ollama isn't") and said.endswith(step)
