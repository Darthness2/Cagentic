"""The iPhone app's way in: an encrypted listener, and a QR code that only works once."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import socket
import ssl
import subprocess
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from cagentic import gateway as gateway_module
from cagentic import paired_devices, phone_app, qr, self_signed, tailnet
from cagentic.agent import Agent
from cagentic.gateway import Gateway


class _NullClient:
    def chat(self, _model, _messages, **_kwargs):
        return {"content": ""}

    def chat_stream(self, _model, _messages, **_kwargs):
        yield ""

    def list_models(self):
        return []


@pytest.fixture
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(tailnet, "look", lambda: tailnet.Found("100.110.10.26"))
    monkeypatch.setattr(phone_app, "local_ipv4", lambda: "192.168.1.20")
    monkeypatch.setattr(phone_app.Door, "_advertise", lambda _self, _stop: None)
    agent = Agent(_NullClient(), "test-model", tmp_path, stream=True)
    gateway = Gateway(agent, {"gateway": {"port": 18962}}, port=18962)
    assert gateway.start()
    yield gateway
    gateway.stop()


def ask(gw, path, *, body=None, token="", plain=False, **headers):
    """One request as the app makes it. Returns (status, answer, fingerprint it was given)."""
    trusting = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    trusting.check_hostname, trusting.verify_mode = False, ssl.CERT_NONE
    call = http.client.HTTPSConnection("127.0.0.1", gw.phone_app.port, timeout=10, context=trusting)
    if plain:
        call = http.client.HTTPConnection("127.0.0.1", gw.phone_app.port, timeout=10)
    try:
        sent = {"X-Cagentic-Token": token, **headers} if token else headers
        data = None if body is None else json.dumps(body)
        call.request("GET" if body is None else "POST", path, data, sent)
        shown = b"" if plain else call.sock.getpeercert(binary_form=True)
        answer = call.getresponse()
        return answer.status, answer.read().decode("utf-8"), hashlib.sha256(shown).hexdigest()
    finally:
        call.close()


def scan(gw) -> dict[str, list[str]]:
    link = urlsplit(gw.begin_pairing()["link"])
    assert (link.scheme, link.netloc) == ("cagentic", "pair")
    return parse_qs(link.query)


def pair(gw) -> str:
    code = scan(gw)["c"][0]
    status, text, _ = ask(gw, "/api/pair", body={"code": code, "name": "Mete’s iPhone"})
    assert status == 200, text
    return json.loads(text)["token"]


def test_a_phone_scans_pairs_and_is_removed(gw):
    settings = gw.update_settings({"phone_app": True})
    assert settings["phone_app"] == {"on": True, "ready": True, "problem": ""}
    assert gw.config["gateway"]["phone_app"] is True
    said = scan(gw)
    assert said["a"] == ["192.168.1.20", "100.110.10.26"]
    assert said["p"] == [str(gw.phone_app.port)]
    body = {"code": said["c"][0], "name": "Mete’s iPhone"}
    status, text, fingerprint = ask(gw, "/api/pair", body=body)
    # What the camera read is what the connection shows.
    assert status == 200 and [fingerprint] == said["k"]
    assert ask(gw, "/api/pair", body=body)[0] == 409  # once
    token = json.loads(text)["token"]
    status, text, _ = ask(gw, "/api/bootstrap", token=token)
    assert status == 200 and json.loads(text)["current"]["messages"] == []
    assert json.loads(ask(gw, "/api/presence", token=token)[1])["app"] == "cagentic"
    device = paired_devices.list_devices()[0]
    assert device["name"] == "Mete’s iPhone"
    gw.remove_device({"id": device["id"]})
    assert ask(gw, "/api/bootstrap", token=token)[0] == 403


def test_nobody_else_gets_in(gw):
    gw.update_settings({"phone_app": True})
    token = pair(gw)
    assert ask(gw, "/api/bootstrap")[0] == 403
    assert ask(gw, "/api/presence")[0] == 403
    assert ask(gw, f"/api/bootstrap?token={token}")[0] == 403
    # The gateway's own key is for this computer, also for one who calls it "localhost".
    assert ask(gw, "/api/bootstrap", token=gw.token, Host="localhost")[0] == 403
    for path in ("/", "/app.js", "/pair.js"):
        status, text, _ = ask(gw, path, Host=f"localhost:{gw.port}")
        assert status == 403 and gw.token not in text
    # A browser, whichever page it has open.
    assert ask(gw, "/api/bootstrap", token=token, Origin="http://localhost")[0] == 403
    code = scan(gw)["c"][0]
    assert ask(gw, "/api/pair", body={"code": code}, Origin="http://localhost")[0] == 403
    with pytest.raises((OSError, http.client.HTTPException)):  # without encryption
        ask(gw, "/api/presence", plain=True)


def test_who_may_call():
    for address in ("192.168.1.9", "10.0.0.4", "100.101.5.5", "::ffff:192.168.1.9", "fe80::1%en0"):
        assert phone_app.may_call(address), address
    for address in ("8.8.8.8", "2606:4700::1111", "", "me"):
        assert not phone_app.may_call(address), address


def test_a_caller_that_says_nothing_keeps_nobody_out(gw):
    gw.update_settings({"phone_app": True})
    with socket.create_connection(("127.0.0.1", gw.phone_app.port)):
        began = time.monotonic()
        assert ask(gw, "/api/presence")[0] == 403
        assert time.monotonic() - began < 5


def test_switched_off_it_is_shut_at_once_and_on_again_it_is_the_same_computer(gw):
    gw.update_settings({"phone_app": True})
    token, known = pair(gw), scan(gw)["k"]
    port = gw.phone_app.port
    assert gw.update_settings({"phone_app": False})["phone_app"]["ready"] is False
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    assert gw.begin_pairing()["link"] == "" and gw.begin_pairing()["qr"] == []
    gw.update_settings({"phone_app": True})
    assert scan(gw)["k"] == known and ask(gw, "/api/presence", token=token)[0] == 200


def test_a_reply_is_followed_over_the_encrypted_connection(gw):
    """`gone()` looks whether the page is still there, which a TLS socket doesn't let it do the
    usual way."""
    gw.update_settings({"phone_app": True})
    token = pair(gw)
    status, text, _ = ask(
        gw,
        "/api/chat",
        token=token,
        body={"message": "hello", "reply": "one", "chat": gw.session["id"]},
    )
    assert status == 200 and '"kind": "end"' in text.splitlines()[-2]


def test_a_port_that_is_taken_is_passed_over(gw):
    with socket.socket() as taken:
        taken.bind(("0.0.0.0", phone_app.PORT))
        taken.listen()
        gw.update_settings({"phone_app": True})
        assert gw.phone_app.port in range(phone_app.PORT + 1, phone_app.PORT + 8)


def test_the_certificate_is_kept_and_a_broken_one_made_again(tmp_path):
    path = tmp_path / "deep" / "phone-app.pem"
    first = self_signed.kept(path)
    assert self_signed.kept(path) == first
    path.write_text(path.read_text()[:200])
    assert self_signed.kept(path) != first


def test_openssl_takes_the_certificate(tmp_path):
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("no openssl here")
    path = tmp_path / "phone-app.pem"
    self_signed.kept(path)
    done = subprocess.run(
        [openssl, "verify", "-CAfile", str(path), str(path)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_the_qr_code_is_the_one_that_readers_read():
    """Every length from 1 to 412 was read back with ZXing when this was written (Jan 2027). These
    are the sums of three of them: another one is right only if a reader says so again."""
    sums = {}
    for length in (10, 120, 300):
        rows = qr.make(("cagentic://pair?" * 30)[:length])
        assert all(len(row) == len(rows) for row in rows)
        sums[length] = hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]
    assert sums == {10: "449b5dda2b4183dd", 120: "4369a97c0b611cf5", 300: "800761f11804dca9"}
    with pytest.raises(ValueError):
        qr.make("x" * 413)
