"""The model picker: one grouped, searchable menu instead of a flat list of raw tags.

The header menu used to print every provider's models in one column exactly as the provider spells
them, so `hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M` sat beside `openai:gpt-4o` with nothing
to say which runs on this computer or how big it is. The catalog behind the new menu has a few
rules worth pinning: the model in use is always listed, Ollama being down is a state and not an
error, and a Hugging Face tag is shown by its repository name with the owner beside it.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from cagentic import config as _config
from cagentic import gateway as gateway_module
from cagentic import model_names, ollama_support, providers, sessions
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import CANT_RUN, OllamaClient, OllamaError, OllamaUnreachableError

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")

_LOCAL = [
    {
        "name": "qwen3:8b",
        "size": 5_200_000_000,
        "modified_at": "2026-12-01T00:00:00Z",
        "details": {"parameter_size": "8.2B", "quantization_level": "Q4_K_M"},
    },
    {
        "name": "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q5_K_M",
        "size": 5_400_000_000,
        "modified_at": "2026-12-10T00:00:00Z",
        "details": {"parameter_size": "7.6B", "quantization_level": "Q5_K_M"},
    },
]


def _gateway(
    tmp_path, monkeypatch, *, model="qwen3:8b", cloud=None, local=_LOCAL, config=None
) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    listed = {"ollama": [m["name"] for m in (local or [])], **(cloud or {})}
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: listed)
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    if local is None:

        def down(self):
            raise OllamaUnreachableError("nothing is listening")

        monkeypatch.setattr(OllamaClient, "list_models_detailed", down)
    else:
        monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda self: list(local))
    (tmp_path / "root").mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), model, tmp_path / "root")
    return Gateway(agent, config or {"gateway": {"port": 19515}}, port=19515)


def _group(catalog: dict, group_id: str) -> dict:
    return next(g for g in catalog["groups"] if g["id"] == group_id)


# -- the catalog ------------------------------------------------------------------------------


def test_models_are_grouped_by_where_they_run(tmp_path, monkeypatch) -> None:
    gw = _gateway(
        tmp_path,
        monkeypatch,
        cloud={"openai": ["openai:gpt-4o"], "anthropic": ["anthropic:claude-sonnet-4-5"]},
    )
    catalog = gw.model_catalog()
    assert [(g["id"], g["label"]) for g in catalog["groups"]] == [
        ("local", "On this computer"),
        ("openai", "OpenAI"),
        ("anthropic", "Anthropic"),
    ]
    assert [m["spec"] for m in _group(catalog, "openai")["models"]] == ["openai:gpt-4o"]
    assert _group(catalog, "openai")["models"][0]["name"] == "GPT-4o"


def test_models_on_another_computer_are_not_on_this_one(tmp_path, monkeypatch) -> None:
    """ "On this computer" stood over them in the menu and in Settings, beside the address of the
    other computer, while the tip of the same row said that they run there."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    config = {"gateway": {"port": 19515}, "host": "http://192.168.1.50:11434"}
    gw = _gateway(tmp_path, monkeypatch, config=config)
    assert _group(gw.model_catalog(), "local")["label"] == "On another computer"
    assert gw.installed_models()["where"] == "On another computer"
    assert gw.get_settings()["providers"]["ollama"]["elsewhere"] is True

    big = {"name": "magnitude:hf:a/big-GGUF/big.gguf", "title": "Big", "size": 1}
    both = providers.on_this_computer(gw.config)._replace(magnitude=[big])
    monkeypatch.setattr(gateway_module, "_on_this_computer", lambda *_a, **_kw: both)
    assert (
        _group(gw.model_catalog(), "local")["label"] == "On your computers"
    )  # Magnitude's is here

    gw.config["host"] = "http://localhost:11434"
    assert _group(gw.model_catalog(), "local")["label"] == "On this computer"
    assert gw.get_settings()["providers"]["ollama"]["elsewhere"] is False


def test_the_newest_cloud_model_comes_first(tmp_path, monkeypatch) -> None:
    """The alphabet put GPT-5.2 first, and the first one is what Enter picks right after the key."""
    named = "gpt-4.1 gpt-4o gpt-4o-mini gpt-5.2 gpt-5.5 gpt-5.5-mini o3 o4-mini".split()
    gw = _gateway(tmp_path, monkeypatch, cloud={"openai": [f"openai:{name}" for name in named]})
    order = [
        m["spec"].removeprefix("openai:") for m in _group(gw.model_catalog(), "openai")["models"]
    ]
    assert order == "gpt-5.5 gpt-5.5-mini gpt-5.2 gpt-4.1 gpt-4o gpt-4o-mini o4-mini o3".split()


def test_a_local_model_says_how_big_it_is(tmp_path, monkeypatch) -> None:
    catalog = _gateway(tmp_path, monkeypatch).model_catalog()
    row = next(m for m in _group(catalog, "local")["models"] if m["spec"] == "qwen3:8b")
    assert row["name"] == "Qwen3 8B"
    assert (row["params"], row["quant"], row["size"]) == ("8.2B", "Q4_K_M", 5_200_000_000)
    assert row["source"] == "ollama"


def test_a_hugging_face_tag_is_named_by_its_repository(tmp_path, monkeypatch) -> None:
    catalog = _gateway(tmp_path, monkeypatch).model_catalog()
    row = next(m for m in _group(catalog, "local")["models"] if m["source"] == "huggingface")
    # The spec that is switched to stays the full tag; only what is shown is shortened.
    assert row["spec"] == "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q5_K_M"
    assert row["name"] == "Qwen2.5 7B Instruct"
    assert row["owner"] == "bartowski"


def test_the_model_in_use_is_listed_even_when_no_provider_reports_it(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch, model="openai:gpt-4.1", local=[])
    catalog = gw.model_catalog()
    assert catalog["active"] == "openai:gpt-4.1"
    assert [m["spec"] for m in _group(catalog, "openai")["models"]] == ["openai:gpt-4.1"]


def test_ollama_being_down_is_a_state_not_an_error(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch, cloud={"openai": ["openai:gpt-4o"]}, local=None)
    catalog = gw.model_catalog()
    # api() in the page treats an `error` key as a failed request, which would blank the menu.
    assert "error" not in catalog
    assert catalog["local_available"] is False
    assert catalog["local_problem"] == "Ollama isn't running."
    assert [m["spec"] for m in _group(catalog, "openai")["models"]] == ["openai:gpt-4o"]


def test_a_slow_ollama_does_not_hold_up_the_menu(tmp_path, monkeypatch) -> None:
    # Dec 2026: with a disk or a computer out of breath the menu had nothing but names for as
    # long as Ollama took, up to ten seconds, and then said that it wasn't running.
    monkeypatch.setattr(providers, "PATIENCE", 0.05)
    # What a start asks by itself is not what this counts.
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    gw = _gateway(tmp_path, monkeypatch)
    before = gw.model_catalog()
    assert before["local_available"] and before["local_problem"] == ""
    awake, asked = threading.Event(), []

    def slow(_self):
        asked.append(1)
        awake.wait(5)
        return [*_LOCAL, {"name": "new:1b"}]

    monkeypatch.setattr(OllamaClient, "list_models_detailed", slow)
    began = time.monotonic()
    looks = [gw.model_catalog() for _ in range(3)]
    assert time.monotonic() - began < 2
    assert len(asked) == 1, "a slow Ollama was asked again before it had answered"
    for look in looks:
        assert look["groups"] == before["groups"]
        # It runs, so the page mustn't say otherwise; it can say that this list may be old.
        assert look["local_available"] and "taking long" in look["local_problem"]
    awake.set()
    monkeypatch.setattr(providers, "PATIENCE", 5)  # a thread alone can take 50 ms to start
    # Whoever needs to know waits for it, whatever has been asked before.
    assert [m["name"] for m in gw.installed_models()["models"]][-1] == "new:1b"
    assert gw.model_catalog()["local_problem"] == ""


def test_the_first_menu_waits_for_the_question_of_the_start(tmp_path, monkeypatch) -> None:
    # The app asks for the models as it starts. With an Ollama that took seconds for it, a page
    # opened meanwhile waited for that answer, and then for one to the same question again.
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr("cagentic.local_models.installed", lambda *_a, **_k: [])
    asked, answers = [], threading.Event()

    def slow(_self):
        asked.append(1)
        answers.wait(5)
        return list(_LOCAL)

    monkeypatch.setattr(OllamaClient, "list_models_detailed", slow)
    start = threading.Thread(target=providers.on_this_computer, args=({},))
    start.start()
    while not asked:
        time.sleep(0.001)
    threading.Timer(0.1, answers.set).start()
    found = providers.on_this_computer({}, hurry=True)
    start.join(5)
    assert [m["name"] for m in found.ollama] == [m["name"] for m in _LOCAL]
    assert found.problem == "" and len(asked) == 1


def test_an_ollama_that_went_away_stays_away_while_it_is_asked(tmp_path, monkeypatch) -> None:
    # Windows takes seconds to say that nothing listens on a port.
    monkeypatch.setattr(providers, "PATIENCE", 0.05)
    gw = _gateway(tmp_path, monkeypatch, local=None)
    assert gw.model_catalog()["local_problem"] == "Ollama isn't running."
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: time.sleep(1))
    catalog = gw.model_catalog()
    assert catalog["local_problem"] == "Ollama isn't running." and not catalog["local_available"]


def test_what_is_wrong_with_the_local_models_is_said_in_plain_words(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch, local=None)
    gw.config["host"] = "192.168.1.20"
    problem = gw.model_catalog()["local_problem"]
    assert problem == "Ollama can't be reached at http://192.168.1.20:11434."
    assert gw.installed_models()["reason"] == problem

    def other(_self):
        raise OllamaError("Something answers at http://localhost:11434, but it isn't Ollama.")

    monkeypatch.setattr(OllamaClient, "list_models_detailed", other)
    catalog = gw.model_catalog()
    assert "it isn't Ollama" in catalog["local_problem"] and not catalog["local_available"]


def test_a_chosen_model_that_is_gone_says_so(tmp_path, monkeypatch) -> None:
    # Dec 2026: started with a model that wasn't installed, the menu listed it under "On this
    # computer" like the others, and the first message was what found out.
    rows = _group(_gateway(tmp_path, monkeypatch, model="smol:latest").model_catalog(), "local")
    missing = {m["spec"]: m["missing"] for m in rows["models"]}
    assert missing.pop("smol:latest") is True
    assert missing and not any(missing.values())


def test_a_chosen_model_is_not_called_gone_while_ollama_is_off(tmp_path, monkeypatch) -> None:
    catalog = _gateway(tmp_path, monkeypatch, model="qwen3:8b", local=None).model_catalog()
    assert [(m["spec"], m["missing"]) for m in _group(catalog, "local")["models"]] == [
        ("qwen3:8b", False)
    ]


def test_a_cloud_model_nobody_lists_is_not_called_gone(tmp_path, monkeypatch) -> None:
    # OpenAI's list falls back to a few built-in names, so it proves nothing about a model.
    catalog = _gateway(tmp_path, monkeypatch, model="openai:gpt-4.1", local=[]).model_catalog()
    assert _group(catalog, "openai")["models"][0]["missing"] is False


# What can't hold a conversation, as Ollama 0.40 lists it and as older versions did.
_CANNOT_CHAT = [
    {"name": "nomic-embed-text:latest", "capabilities": ["embedding"]},
    {"name": "x/z-image-turbo:latest", "capabilities": ["image"]},
    {"name": "bge-m3:latest", "details": {"family": "bert"}},
    {"name": "qwen3-embedding:0.6b", "details": {"family": "qwen3"}, "capabilities": []},
]
_CAN_CHAT = [
    {"name": "qwen3:8b", "capabilities": ["completion", "tools"], "details": {"family": "qwen3"}},
    {"name": "llama3.2:3b", "details": {"family": "llama"}},
    # Owners are called all sorts of things, and a word in a name is not what a model is.
    {"name": "hf.co/robertson/embedded-7b-GGUF:Q4_K_M", "details": {"family": "llama"}},
    {"name": "my-embed-mix:7b", "capabilities": ["completion"], "details": {"family": "llama"}},
]


def test_only_models_that_can_chat_are_offered_for_a_chat(tmp_path, monkeypatch) -> None:
    # Dec 2026: nomic-embed-text sat in the menu like any other, and answered with an error.
    gw = _gateway(tmp_path, monkeypatch, local=_CANNOT_CHAT + _CAN_CHAT)
    offered = [m["spec"] for m in _group(gw.model_catalog(), "local")["models"]]
    assert offered == [m["name"] for m in _CAN_CHAT]
    # The names every other list and `/models` go by, as the cloud clients give theirs.
    assert OllamaClient().list_models() == offered
    # They are on the disk all the same, so the list to delete them from has them, and says so.
    rows = {m["name"]: m["can_chat"] for m in gw.installed_models()["models"]}
    assert rows == {m["name"]: m in _CAN_CHAT for m in _CANNOT_CHAT + _CAN_CHAT}


def test_the_list_says_which_models_see_pictures(tmp_path, monkeypatch) -> None:
    eyes = {**_CAN_CHAT[0], "name": "eyes:4b", "capabilities": ["completion", "vision"]}
    blind = {**_CAN_CHAT[0], "name": "blind:4b", "capabilities": ["completion", "tools"]}
    # An Ollama from before it said so. Nothing is claimed about its models.
    unknown = {k: v for k, v in {**eyes, "name": "old:4b"}.items() if k != "capabilities"}
    gw = _gateway(tmp_path, monkeypatch, model="eyes:4b", local=[eyes, blind, unknown])
    told = {m["spec"]: m["sees"] for m in _group(gw.model_catalog(), "local")["models"]}
    assert told == {"eyes:4b": True, "blind:4b": False, "old:4b": None}


def test_the_model_in_use_keeps_its_row_whatever_it_is(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch, model="bge-m3:latest", local=_CANNOT_CHAT + _CAN_CHAT)
    rows = {m["spec"]: m for m in _group(gw.model_catalog(), "local")["models"]}
    assert rows["bge-m3:latest"]["missing"] is False
    assert "nomic-embed-text:latest" not in rows


def test_a_model_has_one_row_however_its_name_is_written(tmp_path, monkeypatch) -> None:
    # "smollm2" in the settings file or in an old chat is "smollm2:latest" in Ollama's list. The
    # menu had both, with the tick on the one that isn't in the list.
    local = [{"name": "smollm2:latest", "size": 105_456_113}, *_LOCAL]
    gw = _gateway(tmp_path, monkeypatch, model="smollm2", local=local)
    catalog = gw.model_catalog()
    rows = [m["spec"] for m in _group(catalog, "local")["models"]]
    assert rows == [m["name"] for m in local]
    assert catalog["active"] == gw.installed_models()["active"] == "smollm2:latest"
    settings = gw.get_settings()
    assert settings["model"] == settings["default_model"] == "smollm2:latest"
    assert settings["models"] == rows
    # And from the first moment, once the list is known.
    assert gw.set_model("ollama:SmolLM2")["model"] == "smollm2:latest"
    assert gw.new_chat()["model"] == _config.load()["model"] == "smollm2:latest"


def test_an_empty_provider_has_no_heading(tmp_path, monkeypatch) -> None:
    catalog = _gateway(tmp_path, monkeypatch).model_catalog()
    assert [g["id"] for g in catalog["groups"]] == ["local"]


def test_the_catalog_carries_the_effort_level(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch)
    assert gw.set_effort("high").get("ok")
    assert gw.model_catalog()["effort"] == "high"


# -- choosing -----------------------------------------------------------------------------------


class _Client:
    """Whoever answers says so: which client was asked, and for which model."""

    def __init__(self, provider: str, asked: list, during=None) -> None:
        self.provider, self.asked, self.during = provider, asked, during

    def chat_stream_assembled(self, *, model, **_kw):
        self.asked.append((self.provider, model))
        if len(self.asked) == 1 and self.during:
            self.during()
            call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
            yield "done", {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}
        else:
            yield "done", {"message": {"role": "assistant", "content": "Here you are."}}


def test_a_model_chosen_during_a_reply_answers_from_the_next_one(tmp_path, monkeypatch) -> None:
    # Dec 2026: the reply went on with the new model after its next tool call, and what the first
    # one couldn't do (tool calls, say) was noted down about the second.
    gw = _gateway(tmp_path, monkeypatch, cloud={"openai": ["openai:gpt-4o"]})
    asked: list = []
    chosen = {}

    def choose():
        # It shows right away, but the reply keeps what it started with.
        chosen.update(gw.set_model("openai:gpt-4o"), saved=gw.config["model"])
        chosen["replying"] = gw.engine.state.active_model_spec

    first = _Client("ollama", asked, during=choose)
    gw._open.client = gw.engine.client = first
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, p: _Client(p, asked))
    gw.session["title"] = "Named already"
    events: list = []
    gw.run_turn("what is here?", lambda kind, data: events.append((kind, data)))

    assert asked == [("ollama", "qwen3:8b")] * 2, events
    assert chosen["model"] == chosen["saved"] == "openai:gpt-4o"
    assert chosen["replying"] == "qwen3:8b" and chosen["after_reply"]
    gw.run_turn("and now?", lambda *_: None)
    assert asked[-1] == ("openai", "gpt-4o")
    assert gw.engine.state.active_model_spec == "openai:gpt-4o"


def test_two_windows_choosing_at_once_leave_one_whole_choice(tmp_path, monkeypatch) -> None:
    gw = _gateway(tmp_path, monkeypatch)
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, p: _Client(p, []))
    halfway, second_done = threading.Event(), threading.Event()

    class Terminal:
        """The other engine a choice goes to, here so that the first one is caught halfway."""

        def __setattr__(self, name, value):
            if name == "client" and value.provider == "openai":
                halfway.set()
                second_done.wait(0.3)
            object.__setattr__(self, name, value)

        def refresh_system_prompt(self):
            pass

    gw.agent.engine = Terminal()
    first = threading.Thread(target=gw.set_model, args=("openai:gpt-4o",))
    first.start()
    assert halfway.wait(5)
    gw.set_model("anthropic:claude-sonnet-4-5")
    second_done.set()
    first.join(5)
    assert {
        gw._model_spec,
        gw.config["model"],
        gw.engine.state.active_model_spec,
        f"{gw.engine.client.provider}:{gw.engine.model}",
        f"{gw.agent.client.provider}:{gw.agent.model}",
    } == {"anthropic:claude-sonnet-4-5"}


def test_a_model_that_cannot_answer_is_refused_in_a_sentence(tmp_path, monkeypatch) -> None:
    # Dec 2026: a model that had been deleted was "now in use", with a green dot in the header, and
    # the next message was what found out. An embedding model refused to chat, one built in a new
    # way failed to load.
    kinds = [
        *_LOCAL,
        {"name": "bge-m3:latest", "size": 1, "capabilities": ["embedding"]},
        {"name": "dory9:7b", "size": 1, "digest": "sha256:d"},
    ]
    gw = _gateway(tmp_path, monkeypatch, local=kinds)
    monkeypatch.setattr(OllamaClient, "version", lambda _self: (0, 40, 25))
    why = f"{CANT_RUN}: it is built in a new way."
    ollama_support.remember_failure(OllamaClient(), "dory9:7b", why)
    gone = "isn't on this computer. Download it under Models, or choose another one."

    for spec, said in {
        "phi4:14b": f"Phi 4 14B {gone}",
        "hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M": f"Gemma 3 4B {gone}",
        "bge-m3": "BGE M3 is made for searching texts, so it can't chat.",
        "dory9:7b": why,
        "magnitude:hf:a/b-GGUF/b-Q4_K_M.gguf": f"B {gone}",
        "openai:gpt-4o": "OpenAI needs an API key. Add it in Settings > Models.",
    }.items():
        assert gw.set_model(spec) == {"error": said, "model": "qwen3:8b"}
        assert gw.update_settings({"default_model": spec})["error"] == said
        assert not _config.load()["model"]
    assert gw.set_model("QWEN3:8B")["model"] == "qwen3:8b"


def test_only_what_is_certain_stands_in_the_way_of_a_choice(tmp_path, monkeypatch) -> None:
    # While Ollama is off or slow its models are still on the disk, and a click isn't held up.
    gw = _gateway(tmp_path, monkeypatch, local=None)
    assert gw.set_model("phi4:14b") == {"model": "phi4:14b"}
    release = threading.Event()
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: release.wait(5) or [])
    began = time.monotonic()
    assert gw.set_model("gemma3:4b") == {"model": "gemma3:4b"}
    assert time.monotonic() - began < 1
    release.set()


# -- the model of new chats, and the model of the open one ------------------------------------

_HUB = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q5_K_M"


def _saved_chat(model: str, said: str = "hi") -> str:
    chat = sessions.make(model)
    chat["messages"] = [
        {"role": "user", "content": said},
        {"role": "assistant", "content": "Hello."},
    ]
    sessions.save(chat)
    return str(chat["id"])


def test_a_new_chat_has_the_model_the_person_chose_last(tmp_path, monkeypatch) -> None:
    # Dec 2026: opening an old chat of another model gave every new chat that model, and the
    # settings called it the default.
    gw = _gateway(tmp_path, monkeypatch)
    gw.set_model("qwen3:8b")
    old = _saved_chat(_HUB)

    assert gw.load_chat(old)["model"] == _HUB  # an opened chat goes on with its own
    settings = gw.get_settings()
    assert (settings["model"], settings["default_model"]) == (_HUB, "qwen3:8b")
    assert gw.new_chat()["model"] == "qwen3:8b"
    assert gw.engine.model == gw.engine.state.active_model_spec == "qwen3:8b"

    # Choosing one in an open chat is a choice like any other.
    gw.load_chat(old)
    gw.set_model("qwen3:8b")
    gw.set_model(_HUB)
    assert gw.new_chat()["model"] == gw.get_settings()["default_model"] == _HUB
    assert _config.load()["model"] == _HUB  # and after a restart


def test_a_model_chosen_in_a_terminal_is_the_choice_here_too(tmp_path, monkeypatch) -> None:
    # Both keep the choice in one file, but the open app went on with what it had read at its
    # start: Settings said one model, and after a restart it was the other.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    _config.save({"model": "qwen3:8b"})
    gw = _gateway(tmp_path, monkeypatch, config=_config.load())
    terminal = _config.load()
    terminal["model"] = _HUB
    _config.save(terminal)

    assert gw.get_settings()["default_model"] == _HUB
    assert gw.get_settings()["model"] == "qwen3:8b"  # nobody touched the open chat
    assert gw.new_chat()["model"] == _HUB
    # Saving something else keeps it, and a later choice in here is the last one again, also
    # when it is the one this app has had all along.
    gw.update_settings({"user_name": "Ada"})
    assert _config.load()["model"] == _HUB
    gw.set_model("qwen3:8b")
    _config.save({**_config.load(), "model": _HUB})
    gw.set_model("qwen3:8b")
    assert gw.default_model == _config.load()["model"] == "qwen3:8b"


def test_a_model_for_one_run_stays_the_default_of_that_run(tmp_path, monkeypatch) -> None:
    # CAGENTIC_MODEL, or `cagentic -m`: the file says another one, but nobody chose that since.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    _config.save({"model": _HUB})
    settings = _config.load()
    _config.set_for_this_run(settings, "model", "qwen3:8b")
    gw = _gateway(tmp_path, monkeypatch, config=settings)
    assert gw.default_model == gw.new_chat()["model"] == "qwen3:8b"
    gw.update_settings({"user_name": "Ada"})
    assert _config.load()["model"] == _HUB
    gw.set_model("qwen3:8b")  # now somebody did choose it
    assert _config.load()["model"] == "qwen3:8b"


def test_looking_at_an_old_chat_leaves_its_model_alone(tmp_path, monkeypatch) -> None:
    # The chat's model was written with whatever was selected when the chat was stored.
    gw = _gateway(tmp_path, monkeypatch)
    first, second = _saved_chat(_HUB), _saved_chat("qwen3:8b")
    gw.load_chat(first)
    gw.list_chats()
    gw.load_chat(second)
    gw.new_chat()
    assert sessions.load(first)["model"] == _HUB
    assert sessions.load(second)["model"] == "qwen3:8b"
    # A choice made in it is kept, without a message and without a new date.
    before = sessions.load(first)["updated_at"]
    gw.load_chat(first)
    gw.set_model("qwen3:8b")
    gw.new_chat()
    assert sessions.load(first)["model"] == "qwen3:8b"
    assert sessions.load(first)["updated_at"] == before


@pytest.mark.parametrize(
    ("spec", "name", "owner"),
    [
        ("llama3.2:3b", "Llama 3.2 3B", ""),
        ("ollama:llama3.2:latest", "Llama 3.2", ""),
        ("anthropic:claude-sonnet-4-5", "Claude Sonnet 4.5", ""),
        ("hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M", "Gemma 3 4B", "unsloth"),
        ("openai:qwen/qwen3-8b", "Qwen3 8B", "qwen"),
    ],
)
def test_display_names(spec: str, name: str, owner: str) -> None:
    # The page names models by the same rules: test_using_a_model.py runs both.
    assert model_names.parts(spec)[:2] == (name, owner)


# -- the menu ---------------------------------------------------------------------------------


def test_the_menu_can_be_searched() -> None:
    assert 'id="mmSearch"' in _HTML and 'id="mmList"' in _HTML
    assert "function modelMenuFilter(" in _JS
    # A name that isn't here leads on to finding it, instead of ending at "No models match".
    assert "Not on this computer" in _JS and "data-mm-find" in _JS


def test_the_menu_reads_the_catalog_and_falls_back_to_plain_names() -> None:
    assert "/api/models/catalog" in _JS
    # Opening must not wait on the request: the last known list is drawn first.
    opening = _JS[_JS.index("function toggleModelMenu(") : _JS.index("function closeModelMenu()")]
    assert opening.index("renderModelMenu()") < opening.index("loadModelCatalog()")
    assert "function fallbackCatalog()" in _JS


def test_effort_sits_in_the_menu() -> None:
    assert 'id="mmEffort"' in _HTML
    for level in ("low", "medium", "high"):
        assert f'data-effort="{level}"' in _HTML
    assert "api('/api/effort',{effort:" in _JS


def test_the_menu_leads_on_to_downloads_and_provider_setup() -> None:
    assert 'id="mmBrowse"' in _HTML and 'id="mmProviders"' in _HTML
    assert "openSettings('models',{focus:'#stProviders'})" in _JS


def test_the_menu_is_styled_from_tokens() -> None:
    for rule in (".mm-search", ".mm-group", ".mm-facts", ".mm-foot", ".mm-effort"):
        assert rule in _CSS
