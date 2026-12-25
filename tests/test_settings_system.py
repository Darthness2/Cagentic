"""The settings system: sections, settings that apply as they change, and what backs them.

Settings used to be one form posted whole on Save. Each control now sends only its own field, so
the gateway has to accept a partial update without disturbing the rest, and the new panes (provider
keys, tool groups, response style, data controls) each have a rule worth pinning: a key is never
sent back, deleting everything needs an explicit confirmation, and "default" style adds nothing to
the prompt an untouched install sends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from cagentic import config as _config
from cagentic import gateway as gateway_module
from cagentic import sessions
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


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    # Saving a provider setting asks every provider for its models again. No network in tests.
    monkeypatch.setattr(gateway_module, "_all_models", lambda cfg, **kwargs: {"ollama": []})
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
    assert "async function saveSetting(patch)" in _JS
    # A failed save puts the control back to what the gateway last confirmed.
    failure = _JS[
        _JS.index("async function saveSetting(patch)") : _JS.index("function stAfterSave")
    ]
    assert "Settings could not be saved" in failure
    assert "stFill()" in failure


def test_appearance_is_kept_on_the_device_and_drives_tokens() -> None:
    assert "localStorage.setItem('cagentic_prefs'" in _JS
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
        "configured": True,
        "key_hint": "WXYZ",
        "from_env": False,
        "models": 0,
        "base_url": "https://api.openai.com/v1",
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
        "Bearer sk-0123456789abcdef",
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

    def json(self):
        return self.data


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_refused_key_has_no_models(provider, monkeypatch, tmp_path) -> None:
    # Its models came from a list of well-known names, so a mistyped key said "Connected".
    from cagentic import providers

    answers = {
        "bad": _Answer(401, {"error": {"message": "Incorrect API key provided"}}),
        "good": _Answer(
            200,
            {
                "data": [
                    {"id": name}
                    for name in ("next-big-one", "text-embedding-3-small", "whisper-1", "tts-1")
                    + ("dall-e-3", "gpt-4o-realtime-preview", "omni-moderation-latest", "sora-2")
                ]
            },
        ),
        "no such page": _Answer(404, {}),
    }

    def get(session, url, **_kw):
        assert "/v1/models" in url
        headers = session.headers
        key = headers.get("x-api-key") or headers["Authorization"].removeprefix("Bearer ")
        if key not in answers:
            raise requests.ConnectionError("offline")
        return answers[key]

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(OllamaClient, "list_models_detailed", lambda _self: [])
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(providers, "_MODEL_CACHE", {})

    def models(key):
        cfg = {"providers": {provider: {"api_key": key}}}
        return providers.list_all_models(cfg, max_age=0)[provider]

    assert models("bad") == []
    # What it has now, and only what can hold a conversation.
    assert models("good") == [f"{provider}:next-big-one"]
    # Neither says anything about the key: a compatible service without a list, and no internet.
    assert len(models("no such page")) > 2 and len(models("offline")) > 2


def test_the_openai_address_can_point_at_a_compatible_service(gw) -> None:
    result = gw.update_settings({"openai_base_url": "https://router.huggingface.co/v1/"})

    assert result["providers"]["openai"]["base_url"] == "https://router.huggingface.co/v1"
    assert "error" in gw.update_settings({"openai_base_url": "router.huggingface.co"})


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
    assert listed["files"]["label"] == "Files" and listed["files"]["tools"] > 0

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
    assert "Tools you have" not in prompt and "Switched off right now: looking things up" in prompt
    allowed, reason = can_use_tool("read_file", {"path": "a.txt"}, gw.agent.state)
    assert not allowed and "not in an enabled tool group" in reason
    assert not gw.engine._learning_allowed()

    chat = _save_chat("own engine")
    assert gw._session_actor(chat)["engine"].state.tool_groups == set()


def test_charts_have_one_switch_and_it_does_both_halves(gw, monkeypatch) -> None:
    # There were two, a setting and a tool group, on the same page. Group off: the model was
    # still told to draw. Setting off: the group said "on" and its tool was held back.
    monkeypatch.setattr(gw.engine, "context_window", lambda ask=True: 65536)  # room for them all
    gw._refresh_shared_prompts()

    def drawing() -> tuple[bool, bool, bool]:
        row = next(g for g in gw.get_settings()["tool_groups"] if g["name"] == "widgets")
        offered = {s["function"]["name"] for s in gw.engine._tool_schemas()}
        told = "Visual workspace" in gw.engine.messages[0]["content"]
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
