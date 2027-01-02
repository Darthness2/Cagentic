"""The page on a phone, over Tailscale: who gets in, with which key, and where we listen."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import socket
import socketserver
import subprocess
import threading
import time

import pytest

from cagentic import gateway as gateway_module
from cagentic import paired_devices, tailnet
from cagentic.agent import Agent
from cagentic.gateway import Gateway

HERE = "127.0.0.2"  # stands in for this computer's Tailscale address
NAME = "my-pc.tail1234.ts.net"


class _NullClient:
    def chat(self, _model, _messages, **_kwargs):
        return {"content": ""}

    def chat_stream(self, _model, _messages, **_kwargs):
        yield ""

    def list_models(self):
        return []


def _status(**changes) -> str:
    own = {"DNSName": f"{NAME.title()}.", "TailscaleIPs": ["fd7a:115c::1", "100.110.10.26"]}
    return json.dumps({"BackendState": "Running", "Self": own, **changes})


@pytest.fixture
def tail(monkeypatch):
    """A Tailscale that is connected. Loopback stands in for its range of addresses."""
    with socket.socket() as probe:
        try:
            probe.bind((HERE, 0))
        except OSError:
            pytest.skip("only 127.0.0.1 is this computer here")
    found = {"now": tailnet.Found(HERE, (NAME, "my-pc"))}
    monkeypatch.setattr(tailnet, "look", lambda: found["now"])
    monkeypatch.setattr(tailnet, "in_range", lambda address: address.startswith("127."))
    return found


@pytest.fixture
def gw(tmp_path, monkeypatch, tail):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    agent = Agent(_NullClient(), "test-model", tmp_path, stream=True)
    gateway = Gateway(agent, {"gateway": {"port": 18972}}, port=18972)
    assert gateway.start()
    yield gateway
    gateway.stop()


def ask(gw, path, *, to=HERE, host=None, body=None, **headers):
    connection = http.client.HTTPConnection(to, gw.port, timeout=10)
    try:
        sent = {
            "Host": host or f"{to}:{gw.port}",
            **{k.replace("_", "-"): v for k, v in headers.items()},
        }
        data = None if body is None else json.dumps(body)
        connection.request("GET" if body is None else "POST", path, data, sent)
        answer = connection.getresponse()
        return answer.status, answer.read().decode("utf-8", "replace"), answer.headers
    finally:
        connection.close()


def pair(gw, **kw):
    code = gw.begin_pairing()["code"]
    kw.setdefault("Origin", f"http://{HERE}:{gw.port}")  # as every browser says
    status, text, headers = ask(gw, "/api/pair", body={"code": code, "name": "iPhone"}, **kw)
    assert status == 200, text
    return text, headers["Set-Cookie"]


# -- the person's other computers ----------------------------------------------


def _peer(address="100.64.0.9", **changes) -> dict:
    return {
        "UserID": 7,
        "Online": True,
        "OS": "macOS",
        "HostName": "MacBook",
        "TailscaleIPs": ["fd7a::9", address],
        **changes,
    }


def test_only_the_persons_own_computers_that_are_on_are_asked():
    peers = [
        _peer(),
        _peer("100.64.0.10", UserID=8),  # somebody invited into the network
        _peer("100.64.0.11", Online=False),
        _peer("100.64.0.12", ShareeNode=True),
        _peer("100.64.0.13", OS="iOS"),
        _peer("192.168.1.4"),
        None,
    ]
    said = {"Self": {"UserID": 7}, "Peer": {str(n): p for n, p in enumerate(peers)}}
    assert tailnet.read_peers(json.dumps(said)) == [("100.64.0.9", "MacBook")]
    for broken in ("", "[]", "{}", '{"Self": {"UserID": 7}, "Peer": null}'):
        assert tailnet.read_peers(broken) == []


def test_a_phone_hears_of_the_other_computers_and_they_only_say_their_name(gw, monkeypatch):
    gw.tailnet.open(wait=True)
    status, text, _ = ask(gw, "/api/presence")
    assert status == 200 and json.loads(text) == {"app": "cagentic", "name": gw.advertised_name()}
    assert ask(gw, "/api/presence", Origin="http://evil.example")[0] == 403
    assert ask(gw, "/api/computers")[0] == 403

    asked = []
    monkeypatch.setattr(
        tailnet, "peers", lambda: asked.append(1) or [(HERE, "x"), ("127.0.0.9", "off")]
    )
    token = json.loads(pair(gw, Origin="")[0])["token"]
    for _ in range(2):
        found = json.loads(ask(gw, "/api/computers", X_Cagentic_Token=token)[1])
        # This one stands in for another that has Cagentic; nothing answers on the second.
        other = {"name": gw.advertised_name(), "url": f"http://{HERE}:{gw.port}"}
        assert found == {"name": gw.advertised_name(), "others": [other]}
    assert asked == [1]


# -- what Tailscale says ------------------------------------------------------


def test_the_address_and_the_names_come_from_tailscale():
    found = tailnet.read_status(_status())
    assert found == tailnet.Found("100.110.10.26", (NAME, "my-pc"))


@pytest.mark.parametrize(
    ("said", "problem"),
    [
        (_status(BackendState="NeedsLogin"), tailnet.SIGNED_OUT),
        (_status(BackendState="Stopped"), tailnet.NOT_RUNNING),
        (_status(Self=None), tailnet.NO_ANSWER),
        # Never an address that isn't Tailscale's own, whoever names it.
        (_status(Self={"TailscaleIPs": ["192.168.1.4"]}), tailnet.NO_ANSWER),
        ("[]", tailnet.NO_ANSWER),
        ("failed to connect", tailnet.NO_ANSWER),
    ],
)
def test_no_address_without_a_reason(said, problem):
    assert tailnet.read_status(said) == tailnet.Found(problem=problem)


def test_a_missing_or_stuck_tailscale_is_told(monkeypatch):
    monkeypatch.setattr(tailnet, "program", lambda: None)
    assert tailnet.look().problem == tailnet.NOT_INSTALLED

    def stuck(*_args, **_kw):
        raise subprocess.TimeoutExpired("tailscale", 6)

    monkeypatch.setattr(tailnet, "program", lambda: "tailscale")
    monkeypatch.setattr(subprocess, "run", stuck)
    assert tailnet.look().problem == tailnet.NO_ANSWER


# -- where we listen ----------------------------------------------------------


def test_nothing_listens_there_until_it_is_switched_on(gw):
    with pytest.raises(OSError):
        ask(gw, "/")
    settings = gw.update_settings({"tailscale": True})
    assert settings["tailscale"] == {"on": True, "url": f"http://{HERE}:{gw.port}", "problem": ""}
    assert gw.config["gateway"]["tailscale"] is True
    assert gw.bind == "127.0.0.1"  # the first listener stays where it was
    assert ask(gw, "/")[0] == 200

    assert gw.update_settings({"tailscale": False})["tailscale"]["on"] is False
    with pytest.raises(OSError):
        ask(gw, "/")


def test_a_connection_that_was_kept_ends_with_the_switch(gw):
    gw.update_settings({"tailscale": True})
    _text, cookie = pair(gw)
    kept = http.client.HTTPConnection(HERE, gw.port, timeout=10)
    kept.request("GET", "/", headers={"Cookie": cookie.split(";")[0]})
    assert kept.getresponse().read()
    gw.update_settings({"tailscale": False})
    kept.request("GET", "/", headers={"Cookie": cookie.split(";")[0]})
    assert kept.getresponse().status == 403
    kept.close()


def test_tailscale_that_comes_later_or_leaves_is_noticed(gw, tail, monkeypatch):
    connected, tail["now"] = tail["now"], tailnet.Found(problem=tailnet.NOT_RUNNING)
    told = gw.update_settings({"tailscale": True})["tailscale"]
    assert told == {"on": True, "url": "", "problem": tailnet.NOT_RUNNING}

    tail["now"] = connected
    door = gw.tailnet
    door._check(door._stop)
    assert ask(gw, "/")[0] == 200

    tail["now"] = tailnet.Found(problem=tailnet.SIGNED_OUT)
    door._check(door._stop)
    assert door.address  # not asked again while the address is ours
    monkeypatch.setattr(tailnet, "_still_ours", lambda _address: False)
    door._check(door._stop)
    assert not door.address and door.problem == tailnet.SIGNED_OUT


# -- who gets in --------------------------------------------------------------


def test_a_phone_gets_the_app_only_after_it_was_paired(gw):
    gw.update_settings({"tailscale": True})
    _status, page, headers = ask(gw, "/")
    assert "Pair this device" in page and "cagentic-token" not in page
    assert headers["Cache-Control"] == "no-store"

    text, cookie = pair(gw)
    assert "token" not in json.loads(text)  # only the cookie holds it, and no script reads that
    assert "HttpOnly" in cookie
    key = cookie.split(";")[0].split("=")[1]

    _status, page, _headers = ask(gw, "/", Cookie=f"other=1; cagentic_device={key}")
    assert f'content="{key}"' in page
    assert gw.token not in page  # the app's own key stays on the computer
    assert ask(gw, "/api/settings", X_Cagentic_Token=key)[0] == 200
    # The cookie opens the page and nothing else, so no other website can use it.
    assert ask(gw, "/api/settings", Cookie=f"cagentic_device={key}")[0] == 403

    [device] = paired_devices.list_devices()
    assert device["name"] == "iPhone"
    gw.remove_device({"id": device["id"]})
    assert ask(gw, "/api/settings", X_Cagentic_Token=key)[0] == 403
    assert "Pair this device" in ask(gw, "/", Cookie=f"cagentic_device={key}")[1]


def test_calling_itself_localhost_gets_nobody_the_key(gw):
    """The window of the app gets the key with the page, and was known by that name alone."""
    gw.update_settings({"tailscale": True})
    for path in ("/", "/app.js", "/api/presence"):
        status, text, _headers = ask(gw, path, host=f"localhost:{gw.port}")
        assert status == 403 and gw.token not in text
    # With network access on, that listener takes calls from the whole network.
    assert gw.token in ask(gw, "/", to="127.0.0.1")[1]


def test_network_access_hands_the_key_to_this_computer_only(gw, monkeypatch):
    monkeypatch.setattr(gateway_module._Handler, "_caller_is_here", lambda _self: False)
    gw.lan = True
    status, text, _headers = ask(gw, "/", to="127.0.0.1", host="localhost")
    assert status == 403 and gw.token not in text


def test_other_names_and_other_pages_are_refused(gw):
    gw.update_settings({"tailscale": True})
    assert ask(gw, "/", host=f"{NAME}:{gw.port}")[0] == 200
    assert ask(gw, "/", host="my-pc")[0] == 200
    assert ask(gw, "/", host="evil.example")[0] == 403  # a name that was pointed at us
    code = gw.begin_pairing()["code"]
    for origin in ("http://evil.example", f"http://{HERE}:9999", "null"):
        assert ask(gw, "/api/pair", body={"code": code}, Origin=origin)[0] == 403
    assert ask(gw, "/api/pair", body={"code": code}, Origin=f"http://{HERE}:{gw.port}")[0] == 200


def test_a_caller_from_outside_the_tailscale_range_is_refused(gw, monkeypatch):
    gw.update_settings({"tailscale": True})
    monkeypatch.setattr(tailnet, "in_range", lambda _address: False)
    assert ask(gw, "/")[0] == 403


def test_tailscale_serve_works_too(gw):
    """It adds https and calls us on 127.0.0.1, by the computer's Tailscale name."""
    gw.update_settings({"tailscale": True})
    text = ask(gw, "/", to="127.0.0.1", host=NAME, Origin=f"https://{NAME}")[1]
    assert "Pair this device" in text and gw.token not in text


class _Serve(socketserver.ThreadingTCPServer):
    """`tailscale serve --tcp`: holds the port on the address and hands each call on."""

    allow_reuse_address, daemon_threads = True, True

    class RequestHandlerClass(socketserver.BaseRequestHandler):
        def handle(self):
            with socket.create_connection(("127.0.0.1", self.server.server_address[1])) as on:
                # Both ways at once, since a browser sends several requests over one connection.
                back = threading.Thread(target=self._pass, args=(on, self.request), daemon=True)
                back.start()
                self._pass(self.request, on)
                back.join(5)

        @staticmethod
        def _pass(given, to):
            with contextlib.suppress(OSError):
                while piece := given.recv(65536):
                    to.sendall(piece)
            with contextlib.suppress(OSError):
                to.shutdown(socket.SHUT_WR)

    def __init__(self, address):
        super().__init__(address, self.RequestHandlerClass)


def test_a_port_that_tailscale_serve_holds_already_is_used(gw):
    """It was set up like that on both computers of the first person to try this."""
    with _Serve((HERE, gw.port)) as serve:
        threading.Thread(target=serve.serve_forever, daemon=True).start()
        assert ask(gw, "/", Connection="close")[0] == 403  # not before the switch is on
        told = gw.update_settings({"tailscale": True})["tailscale"]
        assert told == {"on": True, "url": f"http://{HERE}:{gw.port}", "problem": ""}
        assert "Pair this device" in ask(gw, "/", Connection="close")[1]
        serve.shutdown()
    gw.tailnet._check(gw.tailnet._stop)  # it was turned off: now we listen ourselves
    assert gw.tailnet._server is not None
    assert ask(gw, "/")[0] == 200


def test_a_port_that_something_else_holds_is_told(gw):
    with socket.socket() as other:
        if os.name != "nt":  # what the tests before this one left behind doesn't count
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind((HERE, gw.port))
        other.listen()
        told = gw.update_settings({"tailscale": True})["tailscale"]
    assert told["url"] == "" and told["problem"] == tailnet.PORT_TAKEN


def test_a_program_gets_its_key_in_the_answer(gw):
    gw.update_settings({"tailscale": True})
    code = gw.begin_pairing()["code"]
    _status, text, headers = ask(gw, "/api/pair", body={"code": code, "name": "Muse Space"})
    assert paired_devices.token_is_paired(json.loads(text)["token"])
    assert headers["Set-Cookie"] is None


def test_what_only_this_screen_may_do_stays_here(gw):
    gw.update_settings({"tailscale": True})
    key = pair(gw)[1].split(";")[0].split("=")[1]
    for path in ("/api/accounts", "/api/files/show"):
        assert ask(gw, path, body={}, X_Cagentic_Token=key)[0] == 403


def test_the_token_command_says_what_to_open(gw):
    assert gw.handle_cmd("token")["text"] == gateway_module.LAN_PAUSED
    gw.update_settings({"tailscale": True})
    told = gw.handle_cmd("token")
    assert told["ok"] and f"open http://{HERE}:{gw.port} and enter the code" in told["text"]
    assert gw.pairing_status()["code"] in told["text"]


def test_it_is_back_after_a_restart(gw, tail):
    gw.update_settings({"tailscale": True})
    gw.stop()
    assert not gw.tailnet.wanted
    assert gw.start()
    for _ in range(100):
        if gw.tailnet.address:
            break
        time.sleep(0.05)
    assert ask(gw, "/")[0] == 200


# -- paired once --------------------------------------------------------------


def _phones(*addresses, **changes) -> str:
    peers = {
        str(n): _peer(address, OS="iOS", ID=f"node{n}", **changes)
        for n, address in enumerate(addresses)
    }
    return json.dumps({"Self": {"UserID": 7}, "Peer": peers})


def test_only_the_persons_own_phone_is_known_by_its_address():
    there = "100.64.0.9"
    assert tailnet.read_phone(_phones("100.64.0.8", there), there) == "node1"
    assert tailnet.read_phone(_phones("100.64.0.8"), there) == ""
    for other in ({"UserID": 8}, {"ShareeNode": True}):
        said = json.loads(_phones(there))
        said["Peer"]["0"].update(other)
        assert tailnet.read_phone(json.dumps(said), there) == ""
    said["Peer"]["0"] = _peer(there, ID="mac")  # any program on it could ask
    assert tailnet.read_phone(json.dumps(said), there) == ""
    for broken in ("", "[]", "{}"):
        assert tailnet.read_phone(broken, there) == ""


def again(gw, **body):
    status, text, headers = ask(
        gw, "/api/pair/again", body=body, Origin=f"http://{HERE}:{gw.port}", Connection="close"
    )
    assert status == 200
    return json.loads(text), (headers["Set-Cookie"] or "").split(";")[0]


def test_a_phone_that_lost_everything_needs_no_second_code(gw, monkeypatch):
    """Mete, Jan 2027: "it should be a one and done thing"."""
    gw.update_settings({"tailscale": True})
    assert again(gw)[0] == {"paired": False, "ask": ""}
    monkeypatch.setattr(tailnet, "phone_at", lambda _address: "phone")
    assert again(gw)[0]["paired"] is False  # the first time takes a code, whoever it is
    first = pair(gw)[1].split(";")[0]
    told, second = again(gw)
    assert told == {"paired": True} and second != first
    paired_devices.forget_cache()  # the app was restarted
    for cookie in (first, second):
        assert "cagentic-token" in ask(gw, "/", Cookie=cookie)[1]
    pair(gw)
    [device] = paired_devices.list_devices()  # one phone is one row, however often it came back

    monkeypatch.setattr(tailnet, "phone_at", lambda _address: "another")
    assert again(gw)[0]["paired"] is False
    monkeypatch.setattr(tailnet, "phone_at", lambda _address: "phone")
    gw.remove_device({"id": device["id"]})
    assert again(gw, key=second.split("=")[1])[0]["paired"] is False
    for cookie in (first, second):
        assert "Pair this device" in ask(gw, "/", Cookie=cookie)[1]


def test_the_key_a_page_kept_brings_the_cookie_back(gw):
    gw.update_settings({"tailscale": True})
    cookie = pair(gw)[1].split(";")[0]
    assert again(gw, key=cookie.split("=")[1]) == ({"paired": True}, cookie)
    assert again(gw, key="wrong")[0]["paired"] is False
    key = {"key": cookie.split("=")[1]}
    for origin in ("http://evil.example", ""):
        assert ask(gw, "/api/pair/again", body=key, Origin=origin)[0] == 403


def test_a_phone_is_known_behind_tailscale_serve(gw, monkeypatch):
    """Every call comes from 127.0.0.1 there, so the phone shows a ticket for its address."""
    monkeypatch.setattr(tailnet, "in_range", lambda a: a.startswith("127.") and a != "127.0.0.1")
    monkeypatch.setattr(tailnet, "phone_at", lambda a: "phone" if a == HERE else "")
    with _Serve((HERE, gw.port)) as serve:
        threading.Thread(target=serve.serve_forever, daemon=True).start()
        gw.update_settings({"tailscale": True})
        page = f"http://{HERE}:{gw.port}"

        def ticket(origin=page):
            beside = int(gw.tailnet.ticket_address.rsplit(":", 1)[1])
            call = http.client.HTTPConnection(HERE, beside, timeout=10, source_address=(HERE, 0))
            call.request("GET", "/ticket", headers={"Origin": origin})
            answer = call.getresponse()
            text = answer.read()
            call.close()
            return json.loads(text)["ticket"] if answer.status == 200 else None

        assert (
            gw.tailnet.ticket_address
            in ask(gw, "/", Connection="close")[2]["Content-Security-Policy"]
        )
        assert ticket("http://evil.example") is None
        code = gw.begin_pairing()["code"]
        body = {"code": code, "ticket": ticket()}
        assert ask(gw, "/api/pair", body=body, Origin=page, Connection="close")[0] == 200

        assert again(gw)[0] == {"paired": False, "ask": gw.tailnet.ticket_address}
        shown = ticket()
        assert again(gw, ticket=shown)[0] == {"paired": True}
        assert again(gw, ticket=shown)[0]["paired"] is False  # good for once
        serve.shutdown()
