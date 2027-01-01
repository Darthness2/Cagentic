"""The settings system: sections, settings that apply as they change, and what backs them.

Settings used to be one form posted whole on Save. Each control now sends only its own field, so
the gateway has to accept a partial update without disturbing the rest, and the new panes (provider
keys, tool groups, response style, data controls) each have a rule worth pinning: a key is never
sent back, deleting everything needs an explicit confirmation, and "default" style adds nothing to
the prompt an untouched install sends.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import requests

from cagentic import config as _config
from cagentic import gateway as gateway_module
from cagentic import providers, sessions
from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.providers import build_client

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")

PANES = (
    "general",
    "appearance",
    "personalization",
    "models",
    "tools",
    "voice",
    "notifications",
    "devices",
    "shortcuts",
    "data",
    "about",
)


_MODELS = [{"name": "first:1b", "size": 1}, {"name": "second:1b", "size": 1}]


def _offline(*_args, **_kw):
    raise requests.ConnectionError("offline")


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    # Saving a provider setting asks that provider for its models. No network in tests.
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
    monkeypatch.setattr(OllamaClient, "list_models_detailed", _offline)
    monkeypatch.setattr(providers, "_OLLAMA_LIST", ("", None))
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(providers, "_LOOKED_AT", {})
    monkeypatch.setattr(requests.Session, "get", _offline)
    monkeypatch.setattr(requests, "get", _offline)
    (tmp_path / "root").mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19514}}, port=19514)


# -- the page ---------------------------------------------------------------------------------


def test_every_section_has_a_tab_and_a_pane() -> None:
    for pane in PANES:
        assert f'id="stTab-{pane}"' in _HTML
        assert f'id="stPane-{pane}"' in _HTML
        assert f"{pane}:'" in _JS  # its title in ST_PANES


def test_settings_apply_as_they_change_with_no_save_button() -> None:
    assert 'id="saveSettings"' not in _HTML
    # A failed save puts the control back to what the gateway last confirmed.
    failure = _JS[_JS.index("async function saveSetting(") : _JS.index("function stAfterSave")]
    assert "Couldn’t save your settings" in failure
    assert "stFill()" in failure


def test_appearance_is_kept_on_the_device_and_drives_tokens() -> None:
    assert "keepLook('cagentic_prefs'" in _JS
    for attribute in ("data-text", "data-width", "data-density", "data-codewrap", "data-motion"):
        assert f":root[{attribute}=" in _CSS
    assert ':root[data-width="wide"] { --content-w:' in _CSS


def test_the_send_key_is_a_choice() -> None:
    assert "prefs.sendKey==='mod'?(e.ctrlKey||e.metaKey):!e.shiftKey" in _JS
    # An IME commits a composition with Enter; that must not send a half-written message.
    assert "e.isComposing" in _JS


def test_an_api_key_field_never_keeps_its_value() -> None:
    handler = _JS[_JS.index("$('#stProviders').addEventListener('click'") :]
    handler = handler[: handler.index("$('#stBrowseModels')")]
    assert "key.value=''" in handler
    assert 'type="password"' in _HTML


def test_the_updates_row_has_a_home_in_about() -> None:
    assert 'id="stUpdatesHost"' in _HTML
    script = (_ROOT / "cagentic" / "desktop_assets" / "update.js").read_text(encoding="utf-8")
    assert "getElementById('stUpdatesHost')" in script


# -- what backs it ----------------------------------------------------------------------------


def test_one_field_can_change_without_touching_the_others(gw) -> None:
    before = gw.get_settings()

    after = gw.update_settings({"user_name": "Mete"})

    assert after["user_name"] == "Mete"
    for key in ("model", "temperature", "stream", "yolo", "panels", "effort", "response_style"):
        assert after[key] == before[key]


def test_what_a_terminal_sets_counts_in_the_app_too(gw) -> None:
    # The app reads the file when it starts, and it stays in the tray for weeks. "Learning from
    # chats is off", said a terminal, and the app went on learning.
    gw.config = _config.load()
    assert gw.get_settings()["memory_learn"]
    terminal = _config.load()
    _config.set_value(terminal, "user_name", "Nora")
    _config.set_value(terminal, "tool_groups", ["files", "web"])
    _config.set_value(terminal, "memory.learn", False)
    _config.set_value(terminal, "mcpServers", {"notes": {"command": "notes"}})
    _config.set_value(terminal, "permissions.deny", ["run_bash(git push *)"])
    _config.set_value(terminal, "github.token", "ghp_from_the_terminal")
    _config.save(terminal)

    seen = gw.get_settings()

    assert seen["user_name"] == "Nora" and not seen["memory_learn"]
    assert [e["key"] for e in seen["approvals"]] == ["run_bash(git push *)"]
    assert gw.engine.state.permission_rules["deny"] == ["run_bash(git push *)"]
    assert gw.engine.state.github_token == "ghp_from_the_terminal"
    assert {g["name"] for g in seen["tool_groups"] if g["enabled"]} == {"files", "web"}
    assert gw.agent.state.user_name == "Nora"
    # Whoever looks at the servers in the file next must not find it "looked at already".
    _config.reread(gw.config, "mcp", "mcpServers")
    assert "notes" in gw.config["mcpServers"]
    # What is changed here goes on top, and takes nothing back.
    gw.update_settings({"user_name": "Mia"})
    saved = _config.load()
    assert saved["user_name"] == "Mia" and saved["tool_groups"] == ["files", "web"]
    assert saved["memory"]["learn"] is False


def test_the_model_in_the_settings_is_switched_like_in_the_menu(gw, monkeypatch) -> None:
    # Settings had a way of its own, without what the menu's does: from Magnitude to Ollama the
    # model left behind stayed in memory, and the next one was sized to what was over.
    asked = []

    def switch(model):
        asked.append(model)
        return {"error": "That model is gone.", "model": "test"} if model == "gone" else {}

    monkeypatch.setattr(gw, "set_model", switch)

    assert "error" not in gw.update_settings({"model": "other"})
    refused = gw.update_settings({"model": "gone"})

    assert asked == ["other", "gone"]
    assert refused["error"] == "That model is gone." and refused["model"] == "test"


def test_the_default_model_is_for_new_chats_only(gw, monkeypatch) -> None:
    # Dec 2026: "Default model: used for new chats" showed the model of the open chat, and
    # changing it there switched that chat in the middle.
    _config.save(gw.config)
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: _MODELS)
    gw.set_model("first:1b")
    chat = sessions.make("first:1b")
    chat["messages"] = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    sessions.save(chat)
    gw.load_chat(chat["id"])

    after = gw.update_settings({"default_model": "second:1b"})

    assert "error" not in after
    assert (after["model"], after["default_model"]) == ("first:1b", "second:1b")
    assert _config.load()["model"] == "second:1b"
    assert gw.engine.model == "first:1b"
    # A chat nothing was said in yet is a new one.
    assert gw.new_chat()["model"] == "second:1b"
    after = gw.update_settings({"default_model": "first:1b"})
    assert (after["model"], after["default_model"]) == ("first:1b", "first:1b")


def test_a_setting_that_could_not_be_saved_says_so(gw, monkeypatch) -> None:
    # A full disk or a read-only folder was logged and answered with "Saved".
    def full(_cfg):
        raise OSError(28, "No space left on device", "/home/me/.config.x.tmp")

    monkeypatch.setattr(gateway_module._config, "save", full)

    result = gw.update_settings({"user_name": "Mete", "effort": "high"})

    assert result["error"] == (
        "Not saved (No space left on device). The change lasts until you close Cagentic."
    )
    assert result["user_name"] == "Mete", "it is still applied, so the page must show it"


def test_a_port_that_cannot_work_is_refused_out_loud(gw) -> None:
    for port in (0, 70000, "x", True, None):
        assert "port" in gw.update_settings({"gateway_port": port})["error"]
    assert gw.config["gateway"]["port"] == 19514


def test_a_saved_key_is_never_sent_back(gw) -> None:
    secret = "sk-test-0123456789abcdefWXYZ"

    result = gw.update_settings({"openai_api_key": secret})

    assert secret not in json.dumps(result)
    assert secret not in json.dumps(gw.bootstrap())
    assert result["providers"]["openai"] == {
        "name": "OpenAI",
        "configured": True,
        "has_key": True,
        "key_hint": "WXYZ",
        "from_env": False,
        "models": 0,
        "status": "unreachable",
        "problem": "OpenAI can't be reached right now, so this key hasn't been checked yet. "
        "Check your internet connection.",
        "problem_field": "",
        "base_url": "https://api.openai.com/v1",
        "at_home": False,
    }
    assert gw.config["providers"]["openai"]["api_key"] == secret


def test_an_empty_key_removes_it(gw) -> None:
    gw.update_settings({"anthropic_api_key": "sk-ant-0123456789abcdef"})

    result = gw.update_settings({"anthropic_api_key": ""})

    assert result["providers"]["anthropic"]["configured"] is False
    assert gw.config["providers"]["anthropic"]["api_key"] is None


def test_a_key_from_the_environment_is_reported_as_such(gw, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-0123456789abcdefQRST")

    provider = gw.get_settings()["providers"]["openai"]

    assert provider["configured"] and provider["from_env"]


@pytest.mark.parametrize(
    "pasted",
    [
        "  sk-0123456789abcdef\n",
        '"sk-0123456789abcdef"',
        "\u201csk-0123456789abcdef\u201d",
        "\u200bsk-0123456789abcdef",
        "OPENAI_API_KEY=sk-0123456789abcdef",
        "export OPENAI_API_KEY='sk-0123456789abcdef'",
        '$env:OPENAI_API_KEY = "sk-0123456789abcdef"',
        'setx OPENAI_API_KEY "sk-0123456789abcdef"',
        "OPENAI_API_KEY: sk-0123456789abcdef",
        "Bearer sk-0123456789abcdef",
        "Authorization: Bearer sk-0123456789abcdef",
    ],
)
def test_the_key_is_found_in_what_was_pasted(gw, pasted) -> None:
    # Quotes and a whole line of a .env file were saved as part of the key, which the provider
    # then refused.
    assert "error" not in gw.update_settings({"openai_api_key": pasted})
    assert gw.config["providers"]["openai"]["api_key"] == "sk-0123456789abcdef"


def test_a_key_that_only_looks_wrapped_is_left_alone(gw) -> None:
    for key in ("QUJDREVGR0hJSg==", "local_KEY-1=2"):
        gw.update_settings({"openai_api_key": key})
        assert gw.config["providers"]["openai"]["api_key"] == key


def test_something_that_is_not_a_key_is_refused(gw) -> None:
    result = gw.update_settings({"openai_api_key": "two words"})

    assert "API key" in result["error"]
    assert result["providers"]["openai"]["configured"] is False


def test_a_corrected_key_reaches_the_model_in_use(gw) -> None:
    # Dec 2026: its client kept the mistyped key, so every message was still refused after the
    # right one had been saved, until the app was restarted.
    gw.update_settings({"openai_api_key": "sk-mistyped-0123456789"})
    assert "error" not in gw.set_model("openai:gpt-4o")
    gw.update_settings({"openai_api_key": "sk-right-0123456789"})
    assert gw.engine.client.api_key == gw.agent.client.api_key == "sk-right-0123456789"
    gw.update_settings({"openai_base_url": "http://localhost:1234/v1"})
    assert gw.engine.client.base_url == "http://localhost:1234/v1"
    assert gw._model_spec == gw.config["model"] == "openai:gpt-4o"


def test_a_removed_key_is_not_used_again(gw, monkeypatch) -> None:
    gw.update_settings({"anthropic_api_key": "sk-ant-0123456789abcdef"})
    gw.update_settings({"openai_api_key": "sk-openai-0123456789"})
    gw.set_model("openai:gpt-4o")
    here = [{"name": "nomic-embed-text:latest"}, {"name": "qwen3:8b"}]
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: here)
    # On to a model on this computer, and not to the other company's.
    assert gw.update_settings({"openai_api_key": ""})["model"] == "qwen3:8b"
    assert isinstance(gw.engine.client, OllamaClient) and gw.engine.model == "qwen3:8b"
    assert gw.config["model"] == "qwen3:8b"

    gw.set_model("anthropic:claude-sonnet-4-6")
    here.clear()
    assert gw.update_settings({"anthropic_api_key": ""})["model"] == ""
    assert gw.engine.model == gw.config["model"] == ""


def test_a_model_without_a_key_says_where_to_add_one(gw) -> None:
    # It used to be told in commands for a terminal.
    for spec, name in (("openai:gpt-4o", "OpenAI"), ("anthropic:claude-opus-4-8", "Anthropic")):
        result = gw.set_model(spec)
        assert result == {
            "error": f"{name} needs an API key. Add it in Settings > Models.",
            "model": "test",
        }


class _Answer:
    def __init__(self, status: int, data: object) -> None:
        self.status_code, self.data, self.ok = status, data, status < 400
        self.text = data if isinstance(data, str) else json.dumps(data)

    def json(self):
        return json.loads(self.text)


def _list(*names: str) -> _Answer:
    return _Answer(200, {"object": "list", "data": [{"id": name} for name in names]})


_REFUSED = _Answer(401, {"error": {"message": "Incorrect API key provided: sk-*"}})


@pytest.fixture
def cloud(monkeypatch):
    """What OpenAI, Anthropic and other services answer, by address and key ("" for any key and
    for none). Whatever isn't in it can't be reached. `asked` is who was sent which key."""

    class Service(dict):
        asked: list[tuple[str, str]] = []

        def get(self, url, headers):
            sent = headers.get("x-api-key") or headers.get("Authorization", "")
            key = sent.removeprefix("Bearer ")
            self.asked.append((url, key))
            here = self.get_at(url.split("?")[0])
            if here is None:
                raise requests.ConnectionError("offline")
            return here.get(key) or here.get("") or _REFUSED

        def get_at(self, url):
            return dict.get(self, url)

    service = Service()
    service.asked = []
    monkeypatch.setattr(
        requests.Session, "get", lambda session, url, **_kw: service.get(url, session.headers)
    )
    return service


OPENAI, CLAUDE = "https://api.openai.com/v1/models", "https://api.anthropic.com/v1/models"


@pytest.mark.parametrize(("provider", "url"), [("openai", OPENAI), ("anthropic", CLAUDE)])
def test_a_provider_says_only_what_is_known_about_its_key(gw, cloud, provider, url) -> None:
    # Any made-up key said "Connected, 7 models" without internet: seven names Cagentic knew by
    # heart. With internet, "Not working" and "Check that you copied all of it" was said of a
    # key that was right and of one that wasn't.
    name = {"openai": "OpenAI", "anthropic": "Anthropic"}[provider]
    key = {"openai": "sk-", "anthropic": "sk-ant-"}[provider]

    def saved(ending: str) -> tuple[str, str, int]:
        result = gw.update_settings({f"{provider}_api_key": key + ending})
        assert "error" not in result
        row = result["providers"][provider]
        assert bool(row["problem"]) == (row["status"] != "works")
        for word in ("export ", "cagentic --login", "HTTP", "Client Error"):
            assert word not in row["problem"]
        return row["status"], row["problem_field"], row["models"]

    assert saved("no-internet") == ("unreachable", "", 0)
    cloud[url] = {
        key + "good": _list(
            *("next-big-one", "text-embedding-3-small", "whisper-1", "gpt-9-pro", "gpt-live-1.2"),
            *("gpt-realtime-2.1", "gpt-image-2", "gpt-audio-1.5", "gpt-live-transcribe"),
        ),
        key + "may-not-look": _Answer(403, "Missing scopes: api.model.read"),
        key + "elsewhere": _Answer(403, "Country, region, or territory not supported"),
        key + "unpaid": _Answer(429, "You exceeded your current quota, check your billing details"),
        key + "too-fast": _Answer(429, "Rate limit reached for requests"),
        key + "their-fault": _Answer(503, "<html>Service unavailable</html>"),
    }
    assert saved("mistyped") == ("refused", "key", 0)
    # What it has now, and only what one can chat with here.
    assert saved("good") == ("works", "", 1)
    assert providers.list_all_models(gw.config, cached_only=True)[provider] == [
        f"{provider}:next-big-one"
    ]
    assert saved("may-not-look")[0] == "refused"
    assert "allowed to see" in gw.get_settings()["providers"][provider]["problem"]
    assert saved("elsewhere") == ("refused", "", 0)
    assert "where you are" in gw.get_settings()["providers"][provider]["problem"]
    assert saved("unpaid")[0] == "no_credit"
    assert saved("too-fast") == saved("their-fault") == ("unreachable", "", 0)
    assert name in gw.get_settings()["providers"][provider]["problem"]


def test_how_much_a_model_reads_is_what_its_service_says(gw, cloud) -> None:
    # A model that Cagentic doesn't know by heart counted as 128,000 tokens: OpenRouter's with a
    # million had long documents cut, and a vLLM with 32,000 refused what was sent.
    def reads(address: str, **said: object) -> int:
        cloud[f"{address}/models"] = {"": _Answer(200, {"data": [{"id": "maker/new", **said}]})}
        gw.update_settings({"openai_base_url": address, "openai_api_key": "key"})
        return providers.context_window_for("openai:maker/new", gw.config)

    assert reads("https://openrouter.ai/api/v1", context_length=1_000_000) == 1_000_000
    assert reads("https://api.groq.com/openai/v1", context_window=262_144) == 262_144
    assert reads("https://api.mistral.ai/v1", max_context_length=256_000) == 256_000
    assert reads("http://localhost:8000/v1", max_model_len=32_768) == 32_768
    assert reads("https://says.nothing/v1", context_length=None) == 128_000
    # Without an answer, what it said last still counts.
    assert reads("https://openrouter.ai/api/v1", context_length=1_000_000) == 1_000_000
    del cloud["https://openrouter.ai/api/v1/models"]
    gw.check_provider("openai")
    assert providers.context_window_for("openai:maker/new", gw.config) == 1_000_000


def test_a_key_is_checked_again_and_keeps_its_models_meanwhile(gw, cloud) -> None:
    gw.update_settings({"openai_api_key": "sk-good"})  # at a start without a network
    assert gw.get_settings()["providers"]["openai"]["status"] == "unreachable"
    cloud[OPENAI] = {"sk-good": _list("gpt-5.6", "gpt-5.6-2026-09-01", "gpt-4-0613")}
    row = gw.check_provider("openai")["providers"]["openai"]
    # Dated copies of a model that is there anyway made three rows of four.
    assert (row["status"], row["models"]) == ("works", 2)
    del cloud[OPENAI]
    row = gw.check_provider("openai")["providers"]["openai"]
    assert (row["status"], row["models"]) == ("unreachable", 2)
    assert "error" in gw.check_provider("magnitude")
    # Another key is another matter.
    assert gw.update_settings({"openai_api_key": "sk-other"})["providers"]["openai"]["models"] == 0


def test_a_key_saved_while_the_old_one_is_asked_has_its_models_in_the_menu(
    gw, cloud, monkeypatch
) -> None:
    # The look at start was still asking with the old key, and what came of it replaced the new
    # one's models: "Connected, 2 models" in Settings, and none of them in the menu until a restart.
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: [])
    cloud[OPENAI] = {"sk-good": _list("gpt-5.6", "gpt-5.6-mini")}
    gw.update_settings({"openai_api_key": "sk-old"})
    check = providers.check_cloud

    def meanwhile(cfg, provider):
        found = check(cfg, provider)
        gw.update_settings({"openai_api_key": "sk-good"})
        return found

    monkeypatch.setattr(providers, "check_cloud", meanwhile)
    providers.list_all_models(gw.config, max_age=0)
    offered = providers.list_all_models(gw.config, cached_only=True)
    assert gw.get_settings()["providers"]["openai"]["models"] == 2
    assert offered["openai"] == ["openai:gpt-5.6", "openai:gpt-5.6-mini"]


def test_a_key_that_was_just_checked_is_not_asked_about_again(gw, monkeypatch) -> None:
    # The list of models that is read after a check looked at the key once more by itself.
    asked: list[str] = []

    def ask(_client, provider, base):
        asked.append(provider)
        return providers._not_reached("OpenAI", base, Exception())

    monkeypatch.setattr(providers, "_ask_cloud", ask)
    gw.update_settings({"openai_api_key": "sk-good"})
    before = set(threading.enumerate())
    providers.look_again(gw.config)
    for looking in set(threading.enumerate()) - before:
        looking.join(5)
    assert asked == ["openai"]


def test_what_a_message_found_out_about_the_key_is_what_settings_says(gw, cloud) -> None:
    cloud[OPENAI] = {"sk-mine": _list("gpt-5.6")}
    gw.update_settings({"openai_api_key": "sk-mine"})
    client = build_client(gw.config, "openai")

    def reply(status: int, text: str = "") -> str:
        """An answer to a message, as `requests` hands it to whoever listens."""
        r = requests.Response()
        r.status_code, r._content = status, text.encode()
        r.request = requests.Request("POST", "https://api.openai.com/v1/chat/completions").prepare()
        for hook in client._session.hooks["response"]:
            hook(r)
        return gw.get_settings()["providers"]["openai"]["status"]

    # It was right when it was saved, and was withdrawn since.
    assert reply(200) == "works"
    assert reply(500) == "works"
    assert reply(401, "Incorrect API key provided") == "refused"
    assert reply(200) == "works"
    # The list comes without credit as well, so asking again proves nothing.
    assert reply(429, '{"code": "insufficient_quota"}') == "no_credit"
    assert gw.check_provider("openai")["providers"]["openai"]["status"] == "no_credit"
    assert gw.check_provider("openai")["providers"]["openai"]["models"] == 1
    assert reply(200) == "works"
    # DeepSeek's words for it, "Payment Required" by its number.
    assert reply(402, '{"error": {"message": "Insufficient Balance"}}') == "no_credit"
    assert reply(200) == "works"


def test_a_service_of_its_own_gets_its_own_key_and_no_other(gw, cloud) -> None:
    cloud[OPENAI] = {"sk-of-openai": _list("gpt-5.6")}
    router = "https://router.example/v1"
    cloud[f"{router}/models"] = {"": _list("Qwen/Qwen4-35B-A3B")}  # it lists them to anybody
    gw.update_settings({"openai_api_key": "sk-of-openai"})

    # Both in one go: saved one after the other, a key went to the company it isn't for.
    cloud.asked.clear()
    row = gw.update_settings({"openai_base_url": router, "openai_api_key": "key-of-router"})
    assert ("sk-of-openai" not in {key for _, key in cloud.asked}) and row["providers"]["openai"][
        "status"
    ] == "listed"
    # Refused together as well.
    cloud.asked.clear()
    row = gw.update_settings({"openai_base_url": "", "openai_api_key": "sk-ant-0123456789"})
    assert "from Anthropic" in row["error"] and cloud.asked == []
    assert row["providers"]["openai"]["base_url"] == router
    assert "sk-ant-" in gw.update_settings({"anthropic_api_key": "sk-0123456789"})["error"]
    assert cloud.asked == []


def test_a_key_brings_the_address_of_its_service_along(gw, cloud) -> None:
    # There is one box for it, under OpenAI. OpenRouter's key went to OpenAI, which refused it,
    # and the page said to copy it again.
    router = "https://openrouter.ai/api/v1"
    cloud[f"{router}/models"] = {"sk-or-v1-abc": _list("anthropic/claude-opus-5-6")}
    cloud[OPENAI] = {"sk-proj-abc": _list("gpt-6.2-sol")}

    row = gw.update_settings({"openai_api_key": "sk-or-v1-abc"})["providers"]["openai"]
    assert (row["status"], row["name"], row["base_url"]) == ("works", "openrouter.ai", router)
    assert {url for url, _ in cloud.asked} == {f"{router}/models"}
    # And back.
    cloud.asked.clear()
    row = gw.update_settings({"openai_api_key": "sk-proj-abc"})["providers"]["openai"]
    assert (row["status"], row["name"]) == ("works", "OpenAI")
    assert cloud.asked == [(OPENAI, "sk-proj-abc")]
    # Under Anthropic it is told whose it is, and nobody gets to see it.
    cloud.asked.clear()
    said = gw.update_settings({"anthropic_api_key": "gsk_abc"})["error"]
    assert said == "This is a key from Groq. Paste it under OpenAI, above." and cloud.asked == []
    # What can't be told by its key: OpenAI refuses it, and that is not where it ends.
    row = gw.update_settings({"openai_api_key": "xai-abc"})["providers"]["openai"]
    assert "from another service" in row["problem"]


def test_a_command_in_the_chat_sets_a_key_and_an_address_as_the_page_does(gw, cloud) -> None:
    cloud["http://localhost:1234/v1/models"] = {"": _list("qwen/qwen3-8b")}
    said = gw._handle_cmd("set", "providers.openai.base_url", "localhost:1234/v1")
    assert said == {"ok": True, "text": "localhost:1234: saved"}
    assert gw.get_settings()["providers"]["openai"]["models"] == 1
    said = gw._handle_cmd("set", "providers.openai.base_url", "ftp://nowhere")
    assert said["ok"] is False and "address can't be used" in said["text"]
    said = gw._handle_cmd("set", "providers.anthropic.api_key", "sk-or-v1-abc")
    assert said["ok"] is False and "from OpenRouter" in said["text"]


def test_a_key_goes_to_nobody_but_the_service_it_was_given_for(gw, cloud, monkeypatch) -> None:
    router = "https://router.example/v1"
    openais = "sk-proj-abc" + "T3BlbkFJ" + "def"  # in one piece GitHub takes it for a real one
    cloud[OPENAI] = {openais: _list("gpt-5.6")}
    cloud[f"{router}/models"] = {"key-of-router": _list("some/model")}

    def row(**changes: str) -> dict:
        cloud.asked.clear()
        return gw.update_settings(changes)["providers"]["openai"]

    assert row(openai_api_key=openais)["status"] == "works"
    # Only the address was changed, and the key for OpenAI went along to another company.
    there = row(openai_base_url=router)
    assert cloud.asked == [] and there["configured"] is False
    assert "paste its key" in there["problem"]
    assert row(openai_base_url="")["status"] == "works"  # it is still OpenAI's
    assert row(openai_base_url=router, openai_api_key="key-of-router")["status"] == "works"
    assert row(openai_base_url="")["configured"] is False  # nor the other way round
    assert cloud.asked == []
    # A key saved in a terminal is for the address there is.
    gw.config["providers"]["openai"]["api_key"] = openais
    assert gw.check_provider("openai")["providers"]["openai"]["status"] == "works"

    # The variable of a developer's computer went to every service in OpenAI's place, instead of
    # the key that was saved for it, and the box for that was locked.
    monkeypatch.setenv("OPENAI_API_KEY", openais)
    there = row(openai_base_url=router, openai_api_key="key-of-router")
    assert (there["status"], there["from_env"]) == ("works", False)
    assert openais not in {key for _, key in cloud.asked}
    assert row(openai_base_url="")["from_env"] is True
    monkeypatch.setenv("OPENAI_API_KEY", "key-of-router")  # one that isn't OpenAI's is meant for it
    assert row(openai_base_url=router)["from_env"] is True


def test_a_program_of_ones_own_needs_no_key(gw, cloud) -> None:
    # LM Studio, llama.cpp's server and vLLM take none. With only their address saved, the row
    # said "Not connected" and nobody had been asked anything.
    lm_studio = "http://localhost:1234"
    cloud[f"{lm_studio}/models"] = {"": _Answer(200, {"error": "Unexpected endpoint or method."})}
    cloud[f"{lm_studio}/v1/models"] = {"": _list("qwen/qwen3-8b", "text-embedding-nomic-v1.5")}
    row = gw.update_settings({"openai_base_url": "localhost:1234"})["providers"]["openai"]
    assert (row["configured"], row["has_key"], row["base_url"]) == (True, False, f"{lm_studio}/v1")
    assert (row["status"], row["models"], row["problem"]) == ("works", 1, "")
    assert "error" not in gw.set_model("openai:qwen/qwen3-8b")
    assert "Authorization" not in gw.agent.client._session.headers

    cloud["http://localhost:8000/v1/models"] = {"sk-mine": _list("mine")}
    row = gw.update_settings({"openai_base_url": "localhost:8000/v1"})["providers"]["openai"]
    assert (row["status"], row["problem_field"]) == ("refused", "key")
    assert row["problem"] == "localhost:8000 needs a key, and none is saved."
    # A service on the internet does, also when it names its models to anybody.
    cloud["https://router.example/v1/models"] = {"": _list("some/model")}
    cloud.asked.clear()
    row = gw.update_settings({"openai_base_url": "https://router.example/v1"})["providers"]
    assert (row["openai"]["configured"], row["openai"]["models"], cloud.asked) == (False, 0, [])
    assert "To use router.example, paste its key above" in row["openai"]["problem"]

    row = gw.update_settings({"openai_base_url": ""})["providers"]["openai"]
    assert (row["configured"], row["problem"], row["models"]) == (False, "", 0)


def test_a_service_in_openais_place_goes_by_its_own_name(gw, cloud) -> None:
    # An LM Studio on the same desk was "OpenAI" in the menu, and its messages were "sent to
    # OpenAI". A service whose key was missing said that OpenAI needed one.
    def says(**address: str) -> tuple[str, bool, list[str]]:
        row = gw.update_settings(address)["providers"]["openai"]
        gw.set_model("openai:qwen/qwen3-8b")
        groups = {g["id"]: g["label"] for g in gw.model_catalog()["groups"]}
        assert groups.get("openai") in (row["name"], None)
        return row["name"], row["at_home"], sorted(groups)

    cloud["http://localhost:1234/v1/models"] = {"": _list("qwen/qwen3-8b")}
    assert says(openai_base_url="localhost:1234/v1")[:2] == ("localhost:1234", True)
    assert "openai" in says(openai_base_url="localhost:1234/v1")[2]
    assert says(openai_base_url="https://router.example/v1")[:2] == ("router.example", False)
    refused = gw.set_model("openai:qwen/qwen3-8b")["error"]
    assert refused == "router.example needs an API key. Add it in Settings > Models."
    assert says(openai_base_url="")[:2] == ("OpenAI", False)
    assert gw.set_model("openai:gpt-5.6")["error"].startswith("OpenAI needs an API key.")


@pytest.mark.parametrize(
    ("typed", "kept"),
    [
        ("https://router.example", "https://router.example/v1"),
        ("router.example/v1/", "https://router.example/v1"),
        ('"https://router.example/v1/chat/completions"', "https://router.example/v1"),
        ("localhost:1234", "http://localhost:1234/v1"),
        ("192.168.1.20:8000/v1", "http://192.168.1.20:8000/v1"),
        ("http://api.openai.com", "https://api.openai.com/v1"),
        ("https://no-list.example/api", "https://no-list.example/api"),
        ("", "https://api.openai.com/v1"),
    ],
)
def test_the_address_of_a_service_is_found_from_what_was_typed(gw, cloud, typed, kept) -> None:
    for base in ("https://router.example", "http://localhost:1234", "http://192.168.1.20:8000"):
        cloud[f"{base}/models"] = {"": _Answer(404, "404 page not found")}
        cloud[f"{base}/v1/models"] = {"sk-good": _list("some-model")}
    for url in ("https://no-list.example/api/models", "https://no-list.example/api/v1/models"):
        cloud[url] = {"": _Answer(200, "<html>Welcome</html>")}
    cloud[OPENAI] = {"sk-good": _list("gpt-5.6")}

    row = gw.update_settings({"openai_api_key": "sk-good", "openai_base_url": typed})

    assert "error" not in row
    row = row["providers"]["openai"]
    assert row["base_url"] == kept == _config.load()["providers"]["openai"]["base_url"]
    if "no-list" in typed:
        assert (row["status"], row["problem_field"]) == ("unsuitable", "address")
    else:
        assert (row["status"], row["models"], row["problem"]) == ("works", 1, "")
        assert build_client(gw.config, "openai").base_url == kept


def test_a_program_without_a_model_is_not_at_a_wrong_address(gw, cloud, monkeypatch) -> None:
    # LM Studio before its first model: "Wrong address", in red around the right one.
    there = "http://localhost:1234/v1"
    cloud["http://localhost:1234/models"] = {"": _Answer(200, {"error": "Unexpected endpoint"})}
    cloud[f"{there}/models"] = {"": _list()}
    row = gw.update_settings({"openai_base_url": "localhost:1234"})["providers"]["openai"]
    assert (row["status"], row["problem_field"], row["base_url"]) == ("empty", "", there)
    assert row["problem"].endswith("Load or download one there, then check again.")
    # Once it has one, the menu finds it by itself.
    cloud[f"{there}/models"] = {"": _list("qwen/qwen3-8b")}
    monkeypatch.setattr(providers, "_LOOKED_AT", {})
    providers.look_again(gw.config)
    for _ in range(100):
        if providers.cloud_status(gw.config, "openai").status == "works":
            break
        time.sleep(0.02)
    assert providers.cloud_status(gw.config, "openai").models == ("openai:qwen/qwen3-8b",)


def test_an_address_corrected_while_it_was_asked_stays_corrected(gw, cloud, monkeypatch) -> None:
    # The finding that the first one has to end in /v1 was saved over the second one.
    cloud["http://localhost:1234/models"] = {"": _Answer(404, "404 page not found")}
    cloud["http://localhost:1234/v1/models"] = {"": _list("old")}
    cloud["http://localhost:8000/v1/models"] = {"": _list("new")}
    check, corrected = gateway_module.check_cloud, []

    def take_a_while(cfg, provider):
        found = check(cfg, provider)
        if not corrected:
            corrected.append(True)
            gw.update_settings({"openai_base_url": "localhost:8000/v1"})
        return found

    monkeypatch.setattr(gateway_module, "check_cloud", take_a_while)
    row = gw.update_settings({"openai_base_url": "localhost:1234"})["providers"]["openai"]
    assert row["base_url"] == "http://localhost:8000/v1"
    assert _config.load()["providers"]["openai"]["base_url"] == "http://localhost:8000/v1"


def test_an_address_that_gives_the_key_away_says_so(gw, cloud) -> None:
    cloud["http://far.example/v1/models"] = {"sk-good": _list("some-model")}
    row = gw.update_settings(
        {"openai_api_key": "sk-good", "openai_base_url": "http://far.example/v1"}
    )["providers"]["openai"]
    assert row["status"] == "works" and row["problem_field"] == "address"
    assert "isn't encrypted" in row["problem"]
    for nonsense in ("ftp://router.example", "http://", "my server", "http://localhost:99999"):
        result = gw.update_settings({"openai_base_url": nonsense})
        assert "https://api.openai.com/v1" in result["error"]  # what one looks like
        assert result["providers"]["openai"]["base_url"] == "http://far.example/v1"


def test_new_chats_do_not_begin_with_a_model_whose_key_was_removed(gw, cloud, monkeypatch) -> None:
    cloud[OPENAI] = {"sk-good": _list("gpt-5.6")}
    here = [{"name": "qwen3:8b", "size": 1}]
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: here)
    gw.update_settings({"openai_api_key": "sk-good"})
    assert "error" not in gw.set_model("openai:gpt-5.6")
    gw._activate_model("qwen3:8b")  # an old chat is open
    result = gw.update_settings({"openai_api_key": ""})
    assert result["default_model"] == gw.default_model == "qwen3:8b"


def test_the_openai_address_can_point_at_a_compatible_service(gw) -> None:
    result = gw.update_settings({"openai_base_url": "https://router.huggingface.co/v1/"})

    assert result["providers"]["openai"]["base_url"] == "https://router.huggingface.co/v1"


def test_the_ollama_address_is_validated_and_applied_to_the_live_client(gw) -> None:
    result = gw.update_settings({"ollama_host": "localhost:11500"})

    assert "error" not in result
    assert gw.agent.client.host == "http://localhost:11500"
    assert gw.config["host"] == "http://localhost:11500"
    assert "error" in gw.update_settings({"ollama_host": "ftp://nope"})


@pytest.mark.parametrize(
    "address",
    ["http://localhost:99999", "http://[::1", "http://", "my computer", "http://localhost:abc"],
)
def test_an_ollama_address_that_cant_be_used_is_never_kept(gw, address) -> None:
    # It said "couldn't be used" and wrote it to config.json all the same. No client could be
    # built from that file any more, so the app didn't start again, and Settings was out of reach.
    gw.update_settings({"ollama_host": "http://localhost:11500"})

    result = gw.update_settings({"ollama_host": address})

    assert "http://localhost:11434" in result["error"]  # what one looks like
    assert result["providers"]["ollama"]["host"] == "http://localhost:11500"
    assert gw.agent.client.host == "http://localhost:11500"
    saved = _config.load()
    assert saved["host"] == "http://localhost:11500"
    build_client(saved, "ollama")


@pytest.mark.parametrize(
    ("typed", "kept"),
    [
        (" http://localhost:11434/ ", "http://localhost:11434"),
        ('"http://192.168.1.20:11434"', "http://192.168.1.20:11434"),
        ("192.168.1.20", "http://192.168.1.20:11434"),
        # Ollama's own pages, copied from its documentation or another program's settings.
        ("http://localhost:11434/api", "http://localhost:11434"),
        ("localhost:11434/api/tags", "http://localhost:11434"),
        ("http://localhost:11434/v1", "http://localhost:11434"),
        ("http://localhost:11434/v1/chat/completions?x=1#y", "http://localhost:11434"),
        # A proxy may have a path of its own, and https means its usual port.
        ("https://box.example/ollama/", "https://box.example/ollama"),
        ("https://box.example/ollama/api/tags", "https://box.example/ollama"),
        ("https://box.example", "https://box.example:443"),
        ("", "http://localhost:11434"),
    ],
)
def test_an_ollama_address_is_kept_as_the_server_it_names(gw, typed, kept) -> None:
    result = gw.update_settings({"ollama_host": typed})

    assert "error" not in result
    assert (gw.config["host"], gw.agent.client.host) == (kept, kept)


def test_the_environment_wins_over_a_saved_ollama_address(gw, monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://elsewhere:11434")

    result = gw.update_settings({"ollama_host": "http://localhost:11500"})

    assert "OLLAMA_HOST" in result["error"]
    assert result["providers"]["ollama"]["host_from_env"] is True


def test_tool_groups_switch_on_and_off(gw) -> None:
    listed = {group["name"]: group for group in gw.get_settings()["tool_groups"]}
    assert listed["files"]["enabled"] and not listed["notes"]["enabled"]
    assert listed["files"]["label"] == "Files" and listed["files"]["hint"]

    result = gw.update_settings({"tool_groups": {"notes": True, "web": False}})

    now = {group["name"]: group["enabled"] for group in result["tool_groups"]}
    assert now["notes"] and not now["web"] and now["files"]
    assert "notes" in gw.agent.state.tool_groups and "web" not in gw.agent.state.tool_groups
    assert "notes" in gw.config["tool_groups"]


def test_every_tool_off_means_none_not_the_defaults(gw) -> None:
    # Six places read an empty set as "nothing chosen": the prompt went on describing files, web
    # and memory, and the gate let those tools run if the model named one anyway.
    from cagentic.permissions import can_use_tool

    names = [group["name"] for group in gw.get_settings()["tool_groups"]]
    result = gw.update_settings({"tool_groups": dict.fromkeys(names, False)})

    assert not any(group["enabled"] for group in result["tool_groups"])
    prompt = gw.engine.messages[0]["content"]
    assert "**Files**" not in prompt and "WHAT YOU REMEMBER" not in prompt
    assert "Tools you have" not in prompt
    assert "looking things up" in prompt.partition("Switched off right now:")[2]
    allowed, reason = can_use_tool("read_file", {"path": "a.txt"}, gw.agent.state)
    assert not allowed and "not in an enabled tool group" in reason
    assert not gw.engine.learning_allowed()

    chat = _save_chat("own engine")
    assert gw._find_chat(chat).engine.state.tool_groups == set()


def test_charts_have_one_switch_and_it_does_both_halves(gw, monkeypatch) -> None:
    # There were two, a setting and a tool group, on the same page. Group off: the model was
    # still told to draw. Setting off: the group said "on" and its tool was held back.
    monkeypatch.setattr(gw.engine, "context_window", lambda ask=True: 65536)  # room for them all
    gw._refresh_shared_prompts()

    def drawing() -> tuple[bool, bool, bool]:
        row = next(g for g in gw.get_settings()["tool_groups"] if g["name"] == "widgets")
        offered = {s["function"]["name"] for s in gw.engine._tool_schemas()}
        told = "Cards in your reply" in gw.engine.messages[0]["content"]
        return row["enabled"], "show_widget" in offered, told

    assert drawing() == (True, True, True)
    gw.update_settings({"tool_groups": {"widgets": False}})
    assert drawing() == (False, False, False)
    gw.update_settings({"tool_groups": {"widgets": True}})
    assert drawing() == (True, True, True)
    # The older field, and what someone's config already says, end up in the same place.
    gw.update_settings({"panels": False})
    assert drawing() == (False, False, False)
    assert gw.handle_cmd("groups", "enable", "widgets")["ok"]
    assert drawing() == (True, True, True)
    assert gw.config["gateway"]["panels"] is True and "widgets" in gw.config["tool_groups"]


def test_an_unknown_tool_group_changes_nothing(gw) -> None:
    before = set(gw.get_settings()["tool_groups"][0])

    result = gw.update_settings({"tool_groups": {"not-a-group": True}})

    assert "unknown tool group" in result["error"]
    assert set(result["tool_groups"][0]) == before
    assert gw.agent.state.tool_groups is None or "not-a-group" not in gw.agent.state.tool_groups


def test_response_style_reaches_the_prompt_and_default_adds_nothing(gw) -> None:
    untouched = gw._composed_suffix()
    assert "Response style" not in untouched

    gw.update_settings({"response_style": "concise"})

    assert "Response style: concise" in gw._composed_suffix()
    assert gw.config["response_style"] == "concise"

    gw.update_settings({"response_style": "default"})
    assert gw._composed_suffix() == untouched
    assert "error" in gw.update_settings({"response_style": "shouty"})


def test_effort_is_a_setting(gw) -> None:
    result = gw.update_settings({"effort": "high"})

    assert result["effort"] == "high"
    assert gw.agent.state.effort == "high"


def test_network_access_cannot_be_turned_on_from_the_page(gw) -> None:
    """It's plain HTTP, so the key would cross the Wi-Fi readable (audit gap 3)."""
    result = gw.update_settings({"lan": True})

    assert "error" in result
    assert gw.get_settings()["lan"] is False
    assert gw.bind == "127.0.0.1"


def test_network_access_can_still_be_turned_off(gw) -> None:
    from cagentic import config as _config

    _config.set_value(gw.config, "gateway.lan", True)
    result = gw.update_settings({"lan": False})

    assert "error" not in result
    assert result["lan"] is False


def _save_chat(title: str) -> str:
    session = sessions.make("test")
    session["title"] = title
    session["messages"] = [
        {"role": "system", "content": "internal"},
        {"role": "user", "content": f"question about {title}"},
        {"role": "assistant", "content": "an answer"},
    ]
    sessions.save(session)
    return session["id"]


def test_export_holds_every_chat_and_only_what_was_said(gw) -> None:
    _save_chat("alpha")
    _save_chat("beta")

    exported = gw.export_chats()

    titles = {chat["title"] for chat in exported["chats"]}
    assert {"alpha", "beta"} <= titles
    alpha = next(chat for chat in exported["chats"] if chat["title"] == "alpha")
    assert [m["role"] for m in alpha["messages"]] == ["user", "assistant"]
    json.dumps(exported)  # it is a file the page writes, so it has to serialise


def test_delete_all_removes_every_chat_and_leaves_a_fresh_one(gw) -> None:
    _save_chat("alpha")
    _save_chat("beta")

    result = gw.delete_all_chats()

    assert result["removed"] >= 2
    assert all(chat["title"] not in ("alpha", "beta") for chat in result["chats"])
    assert result["current"]["messages"] == []
    assert not any(s["title"] in ("alpha", "beta") for s in sessions.list_all())


def test_delete_all_needs_an_explicit_confirmation() -> None:
    source = (_ROOT / "cagentic" / "gateway.py").read_text(encoding="utf-8")
    route = source[source.index('if path == "/api/chats/delete-all"') :]
    route = route[: route.index('if path == "/api/chats/rename"')]
    assert 'get("confirm") is not True' in route
    assert "api('/api/chats/delete-all',{confirm:true})" in _JS
    assert "showConfirm(" in _JS[_JS.index("$('#stDeleteAll').onclick") :]


def test_memory_switches_apply_alone_and_memory_is_a_tool_group(gw) -> None:
    assert gw.get_settings()["memory_enabled"] is True
    assert gw.get_settings()["memory_learn"] is True

    off = gw.update_settings({"memory_enabled": False})
    assert off["memory_enabled"] is False
    assert "memory" not in gw.agent.state.tool_groups
    assert "WHAT YOU REMEMBER" not in gw.engine.messages[0]["content"]

    learn = gw.update_settings({"memory_learn": False})
    assert learn["memory_learn"] is False
    assert learn["memory_enabled"] is False  # untouched by the other switch
    assert gw.config["memory"]["learn"] is False

    assert gw.update_settings({"memory_learn": "yes"}).get("error")
    assert 'data-setting="memory_enabled"' in _HTML
    assert 'data-setting="memory_learn"' in _HTML
    # stFill only sets the switches it names; a missing one shows "off" while it is on.
    assert "check('setMemory',s.memory_enabled!==false)" in _JS
    assert "check('setMemoryLearn',s.memory_learn!==false)" in _JS


def test_the_windows_sandbox_is_an_opt_in_setting(gw) -> None:
    """Off by default: user-installed tools can't run inside it (audit gap 2)."""
    assert gw.get_settings()["windows_sandbox"] is False

    result = gw.update_settings({"windows_sandbox": True})
    assert "error" not in result and result["windows_sandbox"] is True
    assert gw.config["shell"]["windows_sandbox"] == "appcontainer"

    assert gw.update_settings({"windows_sandbox": False})["windows_sandbox"] is False


def test_a_search_service_is_tried_when_it_is_chosen(gw, monkeypatch) -> None:
    """A key with a letter missing showed only as searches that found as little as before."""
    said = {"now": ""}
    tried: list[str] = []

    def check(found, verify=True):
        tried.append(found.service.id)
        return said["now"]

    monkeypatch.setattr("cagentic.search_services.check", check)
    web = gw.get_settings()["connections"]["web"]
    assert web["service"] == "" and [s["id"] for s in web["services"]][0] == "ollama"

    web = gw.update_settings({"search_service": "tavily"})["connections"]["web"]
    assert web["service"] == "tavily" and not web["has"] and not tried  # nothing to try it with

    saved = gw.update_settings({"search_key": " TAVILY_API_KEY=tvly-0123456789abcdef "})
    web = saved["connections"]["web"]
    assert gw.config["search"]["tavily_api_key"] == "tvly-0123456789abcdef"
    assert web["works"] and web["hint"] == "cdef" and tried == ["tavily"]
    assert "0123456789" not in json.dumps(saved)

    said["now"] = "Ollama isn’t signed in."
    web = gw.update_settings({"search_service": "ollama"})["connections"]["web"]
    assert web["problem"] == said["now"] and not web["works"]
    assert gw.update_settings({"search_key": "x"})["error"] == "Choose a search service first."

    gw.update_settings({"search_service": "searxng"})
    assert "address" in gw.update_settings({"search_key": "ftp://x"})["error"]
    web = gw.update_settings({"search_key": "localhost:8080"})["connections"]["web"]
    assert web["address"] == "http://localhost:8080"
    assert gw.update_settings({"search_service": "altavista"})["error"]
    gw.update_settings({"search_service": "tavily"})
    assert gw.update_settings({"search_key": ""})["connections"]["web"]["has"] is False
    assert gw.update_settings({"search_service": ""})["connections"]["web"]["service"] == ""
