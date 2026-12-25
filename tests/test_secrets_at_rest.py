"""Secrets are sealed on disk where the platform can (checklist audit, gap 6).

The sealing itself is DPAPI and only runs on Windows; these tests fake it
elsewhere, so the config round trip is checked on every platform and the real
DPAPI round trip runs on the Windows CI job.
"""

from __future__ import annotations

import base64
import json
import sys

import pytest

from cagentic import config, secret_store


@pytest.fixture
def fake_dpapi(monkeypatch):
    monkeypatch.setattr(secret_store, "available", lambda: True)
    monkeypatch.setattr(secret_store, "_seal", lambda data: data[::-1])
    monkeypatch.setattr(secret_store, "_open", lambda data: data[::-1])


def test_secrets_are_sealed_on_disk_and_plain_in_memory(tmp_path, monkeypatch, fake_dpapi):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = config.load()
    config.set_value(cfg, "providers.openai.api_key", "sk-live-123")
    config.set_value(cfg, "gateway.token", "tok-abc")
    config.set_value(cfg, "mcp.servers.x.env.SLACK_BOT_TOKEN", "xoxb-1")
    config.save(cfg)

    raw = config.config_path().read_text(encoding="utf-8")
    assert "sk-live-123" not in raw and "tok-abc" not in raw and "xoxb-1" not in raw
    on_disk = json.loads(raw)
    assert on_disk["providers"]["openai"]["api_key"].startswith("dpapi:")
    # The caller's dict is untouched: sealing is a property of the file only.
    assert cfg["providers"]["openai"]["api_key"] == "sk-live-123"

    loaded = config.load()
    assert loaded["providers"]["openai"]["api_key"] == "sk-live-123"
    assert loaded["gateway"]["token"] == "tok-abc"
    assert loaded["mcp"]["servers"]["x"]["env"]["SLACK_BOT_TOKEN"] == "xoxb-1"


def test_a_plain_value_from_an_older_version_still_loads(tmp_path, monkeypatch, fake_dpapi):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    config.config_dir().mkdir(parents=True, exist_ok=True)
    config.config_path().write_text(json.dumps({"github": {"token": "ghp_old"}}), encoding="utf-8")
    assert config.load()["github"]["token"] == "ghp_old"


def test_a_removed_key_is_gone_for_the_whole_run(tmp_path, monkeypatch):
    # The settings of a file without a "providers" section held the defaults' own dict, so the
    # key was written into the defaults, and every later load of the same run had it again.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    config.config_dir().mkdir(parents=True, exist_ok=True)
    config.config_path().write_text(json.dumps({"yolo": False}), encoding="utf-8")
    cfg = config.load()
    config.set_value(cfg, "providers.openai.api_key", "sk-live-123")
    assert config.load()["providers"]["openai"]["api_key"] is None
    config.config_path().unlink()
    assert config.load()["providers"]["openai"]["api_key"] is None


def test_a_value_sealed_elsewhere_comes_back_empty_not_as_base64(monkeypatch):
    monkeypatch.setattr(secret_store, "_open", lambda data: (_ for _ in ()).throw(OSError("x")))
    sealed = "dpapi:" + base64.b64encode(b"opaque").decode()
    assert secret_store.unprotect(sealed) == ""


def test_without_dpapi_values_are_stored_as_before(monkeypatch):
    monkeypatch.setattr(secret_store, "available", lambda: False)
    assert secret_store.protect("sk-1") == "sk-1"


def test_non_secret_settings_are_never_touched(tmp_path, monkeypatch, fake_dpapi):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = config.load()
    cfg["model"] = "qwen3:8b"
    config.save(cfg)
    assert json.loads(config.config_path().read_text(encoding="utf-8"))["model"] == "qwen3:8b"


def test_connector_passwords_are_sealed_in_the_database(tmp_path, monkeypatch, fake_dpapi):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from cagentic import integrations, storage

    made = integrations.create_connection(
        "Work", "caldav", "https://cal.example.com/dav", username="me", password="hunter2"
    )
    stored = storage.get(integrations._NS, made["id"])
    assert stored["password"].startswith("dpapi:")
    for f in (tmp_path / "cagentic").glob("state.sqlite3*"):
        assert b"hunter2" not in f.read_bytes()


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")
def test_real_dpapi_round_trip():
    sealed = secret_store.protect("sk-real-💡")
    assert isinstance(sealed, str) and sealed.startswith("dpapi:")
    assert secret_store.unprotect(sealed) == "sk-real-💡"
