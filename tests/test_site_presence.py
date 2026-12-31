"""The cagentic.vercel.app page may ask a visitor's gateway one question: are you here?

These defend the boundary of that exception — the presence answer is readable
by allowed sites, and nothing else on the gateway becomes reachable from them.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cagentic.agent import Agent
from cagentic.gateway import Gateway, _site_origins
from cagentic.ollama_client import OllamaClient


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch):
    def make(gw_cfg: dict | None = None) -> Gateway:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
        root = tmp_path / "root"
        root.mkdir(exist_ok=True)
        port = _free_port()
        agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", root)
        gw = Gateway(agent, {"gateway": {"port": port, **(gw_cfg or {})}}, port=port)
        assert gw.start()
        made.append(gw)
        return gw

    made: list[Gateway] = []
    yield make
    for gw in made:
        gw.stop()


def _get(gw: Gateway, path: str, headers: dict[str, str] | None = None):
    req = urllib.request.Request(f"http://127.0.0.1:{gw.port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def test_allowed_site_can_read_presence_without_a_token(gateway):
    gw = gateway()
    status, headers, body = _get(gw, "/api/presence", {"Origin": "https://cagentic.vercel.app"})
    assert status == 200
    assert headers.get("Access-Control-Allow-Origin") == "https://cagentic.vercel.app"
    assert "Origin" in headers.get("Vary", "")
    data = json.loads(body)
    assert data["app"] == "cagentic"
    assert data["ui"] == "/"
    assert isinstance(data["models"], list)


def test_presence_never_carries_the_token_or_private_state(gateway):
    gw = gateway()
    _, _, body = _get(gw, "/api/presence", {"Origin": "https://cagentic.vercel.app"})
    data = json.loads(body)
    assert set(data) == {"app", "version", "model", "models", "ui"}
    assert gw.token not in body.decode()


def test_unlisted_site_is_refused(gateway):
    gw = gateway()
    status, headers, _ = _get(gw, "/api/presence", {"Origin": "https://evil.example"})
    assert status == 403
    assert "Access-Control-Allow-Origin" not in headers


def test_allowed_site_still_cannot_reach_token_gated_routes(gateway):
    gw = gateway()
    # Even holding the token, the site's Origin is refused everywhere else:
    # the allowlist is for presence only.
    status, headers, _ = _get(
        gw,
        "/api/bootstrap",
        {"Origin": "https://cagentic.vercel.app", "X-Cagentic-Token": gw.token},
    )
    assert status == 403
    assert "Access-Control-Allow-Origin" not in headers
    status, _, _ = _get(gw, "/", {"Origin": "https://cagentic.vercel.app"})
    assert status == 403


def test_presence_keeps_the_anti_rebinding_host_check(gateway):
    gw = gateway()
    status, _, _ = _get(
        gw, "/api/presence", {"Origin": "https://cagentic.vercel.app", "Host": "attacker.example"}
    )
    assert status == 403


def test_empty_allowlist_turns_site_access_off(gateway):
    gw = gateway({"site_origins": []})
    status, _, _ = _get(gw, "/api/presence", {"Origin": "https://cagentic.vercel.app"})
    assert status == 403
    # A same-machine page (no Origin, or a localhost one) can still ask.
    assert _get(gw, "/api/presence")[0] == 200
    assert _get(gw, "/api/presence", {"Origin": "http://localhost:4173"})[0] == 200


def test_custom_origin_can_be_allowed(gateway):
    gw = gateway({"site_origins": ["https://preview.example.dev"]})
    status, headers, _ = _get(gw, "/api/presence", {"Origin": "https://preview.example.dev"})
    assert status == 200
    assert headers.get("Access-Control-Allow-Origin") == "https://preview.example.dev"
    assert _get(gw, "/api/presence", {"Origin": "https://cagentic.vercel.app"})[0] == 403


@pytest.mark.parametrize(
    "raw",
    [
        "http://cagentic.vercel.app",  # plain http: impersonable on the visitor's network
        "https://*.cagentic.vercel.app",  # wildcards would mean more than they say
        "https://cagentic.vercel.app/path",
        "cagentic.vercel.app",
        42,
        None,
    ],
)
def test_site_origins_rejects_loose_entries(raw):
    assert _site_origins([raw]) == frozenset()


def test_site_origins_normalises_case_and_trailing_slash():
    assert _site_origins(["https://Cagentic.Vercel.App/"]) == frozenset(
        {"https://cagentic.vercel.app"}
    )
    assert _site_origins("https://cagentic.vercel.app:8443") == frozenset(
        {"https://cagentic.vercel.app:8443"}
    )


def _post(gw: Gateway, path: str, headers: dict[str, str]) -> int:
    url = f"http://127.0.0.1:{gw.port}{path}"
    req = urllib.request.Request(url, data=b'{"code": "000000"}', headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


@pytest.mark.parametrize("origin", ["null", "file://", "http://", "chrome-extension://abc"])
def test_a_page_without_an_address_is_not_a_page_of_this_computer(gateway, origin: str) -> None:
    # Any website can put a sandboxed frame in its page. Its requests carry "Origin: null", and
    # that counted as local: the frame read which models are installed, and could try pairing codes.
    gw = gateway()
    status, headers, body = _get(gw, "/api/presence", {"Origin": origin})
    assert status == 403 and b"cagentic" not in body
    assert "Access-Control-Allow-Origin" not in headers
    assert _get(gw, "/", {"Origin": origin})[0] == 403
    gw.begin_pairing()
    assert _post(gw, "/api/pair", {"Origin": origin}) == 403
    assert _post(gw, "/api/pair", {"Host": "attacker.example"}) == 403
    assert gw.pairing_status()["attempts_left"] == gw.PAIR_MAX_TOTAL_ATTEMPTS


def test_another_site_can_not_load_anything_from_here(gateway) -> None:
    # The icon as a picture or the script as a script told any website that Cagentic is running.
    gw = gateway()
    for path in ("/", "/app.js", "/app.css", "/favicon.svg", "/api/presence", "/nothing"):
        assert _get(gw, path)[1].get("Cross-Origin-Resource-Policy") == "same-origin", path
    policy = _get(gw, "/")[1]["Content-Security-Policy"]
    assert "base-uri 'none'" in policy and "form-action 'none'" in policy
