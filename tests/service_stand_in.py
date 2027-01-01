"""A hosted service on this computer: an MCP server that one signs in to, and what signs people in.

It is as strict as the real ones: a code works once, with the proof that belongs to it; a token
works until it is renewed, and a renewal that was used already ends the whole sign-in.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import requests

LOOKS = {"readOnlyHint": True}
TOOLS = [
    {
        "name": "notion-search",
        "description": "Search the workspace.",
        "annotations": LOOKS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for"},
                "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            },
            "required": ["query"],
        },
    },
    {
        "name": "notion-create-page",
        "description": "Create a page.",
        "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}},
    },
]


class Service:
    def __init__(self) -> None:
        self.tools = [dict(one) for one in TOOLS]
        self.registers, self.says_who = True, True
        self.wants_secret = False  # as Supabase and Miro do
        self.issuer_told = ""  # instead of its own
        self.lasts = 3600
        self.codes: dict[str, dict] = {}
        self.valid: set[str] = set()
        self.renewals: dict[str, bool] = {}  # token: used already
        self.asked: list[tuple[str, dict]] = []  # every form and call, in order
        self.called: list[dict] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def _send(self, status: int, body=None, **headers) -> None:
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                at = urlsplit(self.path)
                if at.path == "/.well-known/oauth-protected-resource/mcp":
                    who = {"resource": service.url, "authorization_servers": [service.at]}
                    self._send(200, who)
                elif at.path == "/.well-known/oauth-authorization-server":
                    self._send(200, service.about())
                elif at.path == "/authorize":
                    asks = dict(parse_qsl(at.query))
                    code = secrets.token_hex(8)
                    service.codes[code] = asks
                    back = urlencode({"code": code, "state": asks["state"], "iss": service.at})
                    self._send(302, Location=f"{asks['redirect_uri']}?{back}")
                else:
                    self._send(404)

            def do_DELETE(self) -> None:  # noqa: N802
                self._send(200)

            def do_POST(self) -> None:  # noqa: N802
                text = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
                if self.path == "/mcp":
                    self._call(json.loads(text))
                elif self.path == "/register":
                    service.asked.append(("register", json.loads(text)))
                    made = {"client_id": "client-1"}
                    if service.wants_secret:
                        made["client_secret"] = "only-" + "ours"
                        made["token_endpoint_auth_method"] = "client_secret_post"
                    self._send(201, made)
                elif self.path == "/token":
                    form = {name: values[0] for name, values in parse_qs(text).items()}
                    service.asked.append(("token", form))
                    self._send(*service.token(form))
                else:
                    service.asked.append((self.path, dict(parse_qsl(text))))
                    self._send(200, {})

            def _call(self, message: dict) -> None:
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                if token not in service.valid:
                    where = f"{service.at}/.well-known/oauth-protected-resource/mcp"
                    says = f'Bearer resource_metadata="{where}"' if service.says_who else "Basic"
                    self._send(401, {"error": "invalid_token"}, WWW_Authenticate=says)
                    return
                if "id" not in message:
                    self._send(202)
                    return
                result: dict = {}
                if message["method"] == "initialize":
                    version = message["params"]["protocolVersion"]
                    result = {"protocolVersion": version, "capabilities": {"tools": {}}}
                elif message["method"] == "tools/list":
                    result = {"tools": service.tools}
                elif message["method"] == "tools/call":
                    service.called.append(message["params"])
                    result = {"content": [{"type": "text", "text": "Roadmap 2027"}]}
                self._send(200, {"jsonrpc": "2.0", "id": message["id"], "result": result})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        self.at = f"http://127.0.0.1:{self._server.server_port}"
        self.url = f"{self.at}/mcp"

    def about(self) -> dict:
        about = {
            "issuer": self.issuer_told or self.at,
            "authorization_endpoint": f"{self.at}/authorize",
            "token_endpoint": f"{self.at}/token",
            "revocation_endpoint": f"{self.at}/revoke",
            "code_challenge_methods_supported": ["S256"],
        }
        if self.wants_secret:
            about["token_endpoint_auth_methods_supported"] = [
                "client_secret_basic",
                "client_secret_post",
            ]
        return (
            {**about, "registration_endpoint": f"{self.at}/register"} if self.registers else about
        )

    def token(self, form: dict) -> tuple[int, dict]:
        if form["grant_type"] == "authorization_code":
            asked = self.codes.pop(form["code"], None)
            proof = hashlib.sha256(form["code_verifier"].encode()).digest()
            fits = base64.urlsafe_b64encode(proof).rstrip(b"=").decode()
            if not asked or asked["code_challenge"] != fits or form["resource"] != self.url:
                return 400, {"error": "invalid_grant"}
        else:
            used = self.renewals.get(form["refresh_token"])
            if used is not False:
                self.end()
                return 400, {"error": "invalid_grant"}
            self.renewals[form["refresh_token"]] = True
            self.valid.clear()
        access, renewal = secrets.token_hex(8), secrets.token_hex(8)
        self.valid.add(access)
        self.renewals[renewal] = False
        return 200, {"access_token": access, "refresh_token": renewal, "expires_in": self.lasts}

    def end(self) -> None:
        """As when somebody takes the access back on the service's own page."""
        self.valid.clear()
        self.renewals.clear()

    def person(self, address: str) -> None:
        """A browser in which somebody says yes."""
        threading.Thread(target=requests.get, args=(address,), daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def wait_for(what, seconds: float = 10.0) -> None:
    until = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < until, "it didn't happen"
        time.sleep(0.02)
