"""Signing in to a hosted MCP server: the person does it in their browser, on the service's own page.

Notion, Linear and the like take no key that could be pasted. They answer 401 and say where one
signs in (OAuth 2.1, https://modelcontextprotocol.io/specification/latest/basic/authorization).
Cagentic told people to put a key under "headers", which none of these services give out, so the
best-known ones couldn't be connected at all without a second program (mcp-remote, and Node.js).

How it goes:

1. Ask the server without a key. Its refusal names a document that says who signs people in.
2. Introduce Cagentic there (dynamic registration). A service that no longer does that reads
   `site/oauth/client.json` instead, whose address is then our name.
3. Open its page in the browser, and wait on a port of this computer for the browser to come back.
4. Trade the code it brings for a token, and renew that whenever it runs out.

What it is careful about:

- A token goes to the one address it was made for, and is kept under that address.
- The page that is opened has to be https. The address comes from the server, and "open this" with
  something else in it has started programs in other clients.
- What comes back to our port counts only with the random word we sent along (`state`), and from
  the service we sent the person to (`iss`). Any page in a browser can call that port.
- A renewal retires the old token, and using that one again ends the whole sign-in with some
  services. The app and a terminal share one, so only one of them may renew at a time (`_claim`).

Tokens are in SQLite, sealed like the other keys (see secret_store), and never in an export.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import html
import json
import logging
import re
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import parse_qs, parse_qsl, quote, urlencode, urlsplit, urlunsplit

import requests

from . import __version__, hang_up, loopback, secret_store, storage, web

_log = logging.getLogger(__name__)

NAMESPACE = "mcp_sign_ins"
# What a service reads about us that doesn't let programs introduce themselves. Served from site/.
CLIENT_DOCUMENT = "https://cagentic.vercel.app/oauth/client.json"
# The browser comes back to one of these. They are fixed because that document has to list them.
PORTS = (47821, 47822, 47823, 47824, 47825)
PATIENCE = 600.0  # for the person, who may have to find a password first
_SECONDS = 20.0  # for one answer
_EARLY = 300.0  # how long before it runs out a token is renewed
_CLAIM = 40.0  # how long a renewal may take before another process tries
_BIGGEST = 1_000_000


class SignInError(RuntimeError):
    """Why it didn't work, in words for the person."""


class _Gone(SignInError):
    """The service doesn't accept the sign-in any more: it ran out, or was taken back there."""


# ------------------------------------------------------------------------ what is kept ----


def _key(url: str) -> str:
    """The address a token belongs to, written one way."""
    at = urlsplit(url.strip())
    return urlunsplit((at.scheme.lower(), at.netloc.lower(), at.path.rstrip("/"), at.query, ""))


def store_is_there() -> bool:
    """Looking something up must not make a database where there was none."""
    return storage.database_path().exists()


def _stored(url: str) -> dict:
    found = storage.get(NAMESPACE, _key(url)) if store_is_there() else None
    return found if isinstance(found, dict) else {}


def signed_in(url: str) -> bool:
    return bool(_stored(url).get("access_token"))


def forget(url: str) -> None:
    """Delete a sign-in, and tell the service, which otherwise keeps it until it runs out."""
    known = _stored(url)
    storage.delete(NAMESPACE, _key(url))
    at = known.get("revocation_endpoint")
    token = _open(known, "refresh_token") or _open(known, "access_token")
    if at and token:

        def tell() -> None:
            with contextlib.suppress(SignInError):
                _post_form(at, {"token": token}, known)

        threading.Thread(target=tell, daemon=True, name="mcp-sign-out").start()


def _open(known: dict, name: str) -> str:
    return str(secret_store.unprotect(known.get(name)) or "")


def _with_tokens(known: dict, answer: dict) -> dict:
    """*known* with what the service has just handed out."""
    if not isinstance(token := answer.get("access_token"), str) or not token.isascii():
        raise SignInError("The service signed you in, but sent no key.")
    try:
        lasts = float(answer.get("expires_in") or 0)
    except (TypeError, ValueError):
        lasts = 0.0
    new = {
        **known,
        "access_token": secret_store.protect(token),
        # Some hand out a new one each time, and some only the first time.
        "refresh_token": secret_store.protect(answer["refresh_token"])
        if answer.get("refresh_token")
        else known.get("refresh_token") or "",
        "expires_at": time.time() + lasts if lasts > 0 else 0,
        "scope": str(answer.get("scope") or known.get("scope") or ""),
    }
    new.pop("renewing", None)
    return new


# -------------------------------------------------------------------- using a sign-in ----


class SignIn:
    """The token for one server, as `mcp_transports.Http` asks for it with every request."""

    def __init__(self, url: str, verify: Callable[[], bool] = lambda: True) -> None:
        self.url, self._verify = url, verify
        self._lock = threading.Lock()
        self.last = ""  # so that it can be kept out of what is shown

    def token(self) -> str:
        """One that is valid as far as we know, or "" when nobody has signed in."""
        known = _stored(self.url)
        runs_out = known.get("expires_at") or 0
        token = _open(known, "access_token")
        if token and runs_out and time.time() > runs_out - _EARLY:
            token = self.another(token, patient=time.time() > runs_out) or token
        self.last = token
        return token

    def another(self, refused: str, patient: bool = True) -> str:
        """A token in place of one that ran out or was refused, or "" when it takes the person.

        *patient*: wait for the other process, if that is renewing it already."""
        with self._lock:
            until = time.monotonic() + _CLAIM + 5
            while time.monotonic() < until and not hang_up.stopped():
                known, mine = _claim(self.url, refused)
                token = _open(known, "access_token")
                if token and token != refused:
                    self.last = token  # the other process, or another request, was faster
                    return token
                if mine:
                    return self._renew(known)
                if not known.get("refresh_token") or not patient:
                    return ""
                time.sleep(0.2)
        return ""

    def _renew(self, known: dict) -> str:
        asks = {"grant_type": "refresh_token", "refresh_token": _open(known, "refresh_token")}
        try:
            answer = _post_form(known["token_endpoint"], asks, known, self._verify())
            new = _with_tokens(known, answer)
        except _Gone as exc:
            _log.info("the sign-in at %s is over: %s", urlsplit(self.url).hostname, exc)
            gone = ("access_token", "refresh_token", "renewing")
            storage.amend(NAMESPACE, _key(self.url), {}, forget=gone)
            self.last = ""
            return ""
        except SignInError as exc:  # no internet, say: the sign-in itself may be fine
            _log.warning("could not renew the sign-in at %s: %s", urlsplit(self.url).hostname, exc)
            storage.amend(NAMESPACE, _key(self.url), {}, forget=("renewing",))
            return ""
        # Unless it was disconnected meanwhile.
        if storage.amend(NAMESPACE, _key(self.url), new, forget=("renewing",)) is None:
            return ""
        self.last = _open(new, "access_token")
        return self.last


def _claim(url: str, refused: str) -> tuple[dict, bool]:
    """What is stored, and whether it is ours to renew it now."""
    found: list[tuple[dict, bool]] = []

    def look(stored: str | None) -> list[tuple[str, str, float]]:
        found.clear()
        known = json.loads(stored) if stored else {}
        now = time.time()
        mine = (
            bool(known.get("refresh_token"))
            and _open(known, "access_token") == refused
            and not 0 <= now - float(known.get("renewing") or 0) < _CLAIM
        )
        found.append((known, mine))
        if not mine:
            return []
        return [(_key(url), json.dumps({**known, "renewing": now}, ensure_ascii=False), now)]

    storage.edit(NAMESPACE, _key(url), look)
    return found[0]


# -------------------------------------------------------------------- asking a service ----


def _allowed(url: Any, server: str) -> str:
    """*url*, if it is one that may be asked or opened: https, or this computer for a server here."""
    url = str(url or "").strip()
    try:
        at = urlsplit(url)
        host = at.hostname or ""
        _ = at.port
    except ValueError:
        at, host = urlsplit(""), ""
    here = loopback.is_this_computer(host) and loopback.is_this_computer(
        urlsplit(server).hostname or ""
    )
    if not host or at.username or not (at.scheme == "https" or (at.scheme == "http" and here)):
        raise SignInError("It names a page to sign in on that isn't a secure address (https).")
    if not url.isprintable() or re.search(r"[\s\"'<>\\^`{|}]", url):
        raise SignInError("It names a page to sign in on whose address is broken.")
    return url


def _ask(method: str, url: str, verify: bool = True, **more: Any) -> requests.Response:
    """One request, all of its answer with it. Never on to another address: there may be a key in it."""
    call = hang_up.current() or web.new_call(verify)  # so that Stop, or Cancel, reaches it
    headers = {
        "User-Agent": f"Cagentic/{__version__}",
        "Accept": "application/json",
        **more.pop("headers", {}),
    }
    session = requests.Session()
    hang_up.listen(session)
    try:
        with hang_up.on(call):
            response = session.request(
                method,
                url,
                headers=headers,
                timeout=(10, _SECONDS),
                verify=verify,
                allow_redirects=False,
                stream=True,
                **more,
            )
            # Of a stream of events only the head matters here, and it has no end.
            body = b""
            if "event-stream" not in response.headers.get("Content-Type", ""):
                for block in response.iter_content(65_536):
                    body += block
                    if len(body) > _BIGGEST:
                        break
            response._content = body
            return response
    except (requests.RequestException, OSError, ValueError) as exc:
        if call.ended:
            raise SignInError("It was stopped.") from None
        raise SignInError(web.describe_request_error(exc, url).removeprefix("ERROR: ")) from None
    finally:
        session.close()


def _object(response: requests.Response) -> dict:
    try:
        found = json.loads(response.content.decode("utf-8", "replace") or "null")
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def _post_form(url: str, fields: dict, client: dict, verify: bool = True) -> dict:
    """Ask for a token as *client*. Raises `_Gone` when signing in again is the only way."""
    fields = {**fields, "client_id": client["client_id"]}
    if fields.get("grant_type") and client.get("resource"):
        fields["resource"] = client["resource"]
    secret, auth = _open(client, "client_secret"), None
    if secret and client.get("auth_method") == "client_secret_basic":
        auth = (quote(client["client_id"], safe=""), quote(secret, safe=""))
        del fields["client_id"]
    elif secret:
        fields["client_secret"] = secret
    response = _ask("POST", url, verify, data=fields, auth=auth)
    said = _object(response)
    if response.status_code < 300 and not said.get("error"):
        return said
    code = str(said.get("error") or "")
    if code in ("invalid_grant", "invalid_client", "unauthorized_client"):
        raise _Gone(f"The service says: {_words(said.get('error_description') or code)}")
    raise SignInError(
        f"The service refused it ({_words(said.get('error_description') or code)})."
        if code
        else f"The service refused it (error {response.status_code})."
    )


def _words(text: Any) -> str:
    return " ".join(str(text).split())[:200]


# ------------------------------------------------------------- who signs people in there ----


def _challenge(header: str) -> dict[str, str]:
    """What stands in WWW-Authenticate: resource_metadata, scope, error."""
    found = re.findall(r'([\w-]+)\s*=\s*(?:"((?:\\.|[^"\\])*)"|([^\s,"]+))', header or "")
    return {name.lower(): quoted or plain for name, quoted, plain in found}


def _well_known(origin: str, name: str, path: str) -> list[str]:
    path = path.rstrip("/")
    places = [f"{origin}/.well-known/{name}{path}"]
    if path and name == "openid-configuration":
        places.append(f"{origin}{path}/.well-known/{name}")
    return [*places, *([f"{origin}/.well-known/{name}"] if path else [])]


def look_up(url: str, verify: bool = True) -> dict | None:
    """Who signs people in for the server at *url*, or None when it takes anybody.

    {"issuer", "authorization_endpoint", "token_endpoint", "resource", "scope", …}
    """
    hello = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "cagentic", "version": __version__},
        },
    }
    first = _ask(
        "POST", url, verify, json=hello, headers={"Accept": "application/json, text/event-stream"}
    )
    if first.status_code < 300:
        return None
    asks = _challenge(first.headers.get("WWW-Authenticate", ""))
    at = urlsplit(url)
    origin = f"{at.scheme}://{at.netloc}"
    about: dict = {}
    named = [asks["resource_metadata"]] if asks.get("resource_metadata") else []
    for place in [*named, *_well_known(origin, "oauth-protected-resource", at.path)]:
        response = _ask("GET", _allowed(place, url), verify)
        if response.status_code == 200 and (about := _object(response)):
            break
    resource = str(about.get("resource") or "")
    if resource and urlsplit(resource)[:2] != at[:2]:
        # It would have us fetch a key for somebody else's server and hand it over here.
        raise SignInError(f"It says that it is {urlsplit(resource).hostname}, which it isn't.")
    servers = about.get("authorization_servers")
    issuers = [str(one) for one in servers] if isinstance(servers, list) and servers else [origin]
    found = _metadata(issuers[0], url, verify)
    if not found:
        if first.status_code not in (401, 403):
            raise SignInError(f"It answered with error {first.status_code}.")
        raise SignInError("It has no page to sign in on. It may want a key, which its page names.")
    methods = found.get("code_challenge_methods_supported")
    if isinstance(methods, list) and "S256" not in methods:
        raise SignInError("Its way of signing in isn't a safe one for a program like this.")
    scope = asks.get("scope") or ""
    if not scope and isinstance(about.get("scopes_supported"), list):
        scope = " ".join(map(str, about["scopes_supported"]))
    offered = found.get("scopes_supported")
    if scope and isinstance(offered, list) and "offline_access" in offered:
        # Or the sign-in is over in an hour.
        scope += "" if "offline_access" in scope.split() else " offline_access"
    return {**found, "resource": resource or _key(url), "scope": scope}


def _metadata(issuer: str, server: str, verify: bool) -> dict:
    at = urlsplit(_allowed(issuer, server))
    origin = f"{at.scheme}://{at.netloc}"
    for name in ("oauth-authorization-server", "openid-configuration"):
        for place in _well_known(origin, name, at.path):
            response = _ask("GET", place, verify)
            found = _object(response) if response.status_code == 200 else {}
            if not (found.get("authorization_endpoint") and found.get("token_endpoint")):
                continue
            # A document that speaks for somebody else could send the code to them.
            if str(found.get("issuer") or "").rstrip("/") != issuer.rstrip("/"):
                _log.warning("%s calls itself %s", issuer, found.get("issuer"))
                continue
            for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint"):
                if found.get(key):
                    _allowed(found[key], server)
            if found.get("revocation_endpoint"):
                try:
                    _allowed(found["revocation_endpoint"], server)
                except SignInError:
                    del found["revocation_endpoint"]
            return found
    return {}


def _introduce(found: dict, back_to: str, verify: bool) -> dict:
    """Who we are to this service: {"client_id", "client_secret", "auth_method"}."""
    at, why = found.get("registration_endpoint"), ""
    if at:
        # A program on somebody's computer can't keep a secret, and says so where it may. Supabase
        # and Miro want everybody to have one.
        takes = found.get("token_endpoint_auth_methods_supported")
        takes = takes if isinstance(takes, list) else ["none"]
        ways = ("none", "client_secret_post", "client_secret_basic")
        about = {
            "client_name": "Cagentic",
            "client_uri": "https://cagentic.vercel.app",
            "redirect_uris": [back_to],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": next((way for way in ways if way in takes), "none"),
            "application_type": "native",
        }
        if found["scope"]:
            about["scope"] = found["scope"]
        response = _ask("POST", at, verify, json=about)
        said = _object(response)
        if response.status_code < 300 and said.get("client_id"):
            secret = said.get("client_secret") or ""
            return {
                "client_id": str(said["client_id"]),
                "client_secret": secret_store.protect(secret),
                "auth_method": str(said.get("token_endpoint_auth_method") or "client_secret_basic")
                if secret
                else "none",
            }
        why = _words(said.get("error_description") or said.get("error") or "")
        _log.warning("could not register: %s %s", response.status_code, why)
    if found.get("client_id_metadata_document_supported"):
        return {"client_id": CLIENT_DOCUMENT, "client_secret": "", "auth_method": "none"}
    raise SignInError(
        "It only lets in programs that it has approved, and Cagentic isn't one of them yet."
        + (f" It says: {why}" if why else "")
    )


# ------------------------------------------------------------------------- signing in ----


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Cagentic</title>
<meta name="viewport" content="width=device-width"><style>
:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;display:grid;place-items:center;
min-height:90vh;margin:0;text-align:center}h1{font-size:22px;margin:0 0 6px}p{margin:0;opacity:.7}
</style><main><h1>%s</h1><p>%s</p></main></html>"""


class Attempt:
    """One try at signing in, from the click to the token. `done` is set when it is over."""

    def __init__(
        self,
        name: str,
        url: str,
        verify: bool = True,
        show: Callable[[str], Any] | None = None,
        then: Callable[["Attempt"], None] = lambda attempt: None,
    ) -> None:
        self.name, self.url, self.error = name, url, ""
        self.address = ""  # the page to sign in on, for a browser that didn't open by itself
        self.cancelled = False
        self.done = threading.Event()
        self._verify, self._show, self._then = verify, show or webbrowser.open, then
        self._call = hang_up.Call()
        self._came: dict[str, str] = {}
        self._back = threading.Event()
        threading.Thread(target=self._run, daemon=True, name=f"mcp-sign-in-{name}").start()

    def cancel(self) -> None:
        self.cancelled = True
        self._back.set()
        self._call.hang_up()

    def _run(self) -> None:
        try:
            with hang_up.on(self._call):
                self._sign_in()
        except SignInError as exc:
            self.error = str(exc)
        except Exception as exc:
            _log.warning("signing in to '%s' failed", self.name, exc_info=True)
            self.error = f"Signing in didn't work: {type(exc).__name__}."
        if self.cancelled:
            self.error = "You cancelled it."
        try:
            self._then(self)
        except Exception:
            _log.warning("could not go on after signing in to '%s'", self.name, exc_info=True)
        finally:
            self.done.set()

    def _sign_in(self) -> None:
        found = look_up(self.url, self._verify)
        if found is None:
            return
        state, proof = secrets.token_urlsafe(32), secrets.token_urlsafe(64)
        with self._waiting_for_the_browser(state, found) as back_to:
            client = _introduce(found, back_to, self._verify)
            challenge = hashlib.sha256(proof.encode()).digest()
            asks = {
                "response_type": "code",
                "client_id": client["client_id"],
                "redirect_uri": back_to,
                "state": state,
                "code_challenge": base64.urlsafe_b64encode(challenge).rstrip(b"=").decode(),
                "code_challenge_method": "S256",
                "resource": found["resource"],
            }
            if found["scope"]:
                asks["scope"] = found["scope"]
            if "offline_access" in found["scope"].split():
                asks["prompt"] = "consent"  # OpenID servers hand out nothing lasting without it
            at = urlsplit(found["authorization_endpoint"])
            query = urlencode([*parse_qsl(at.query), *asks.items()])
            if self.cancelled:
                return
            self.address = _allowed(urlunsplit((*at[:3], query, "")), self.url)
            try:
                self._show(self.address)
            except Exception:  # then it is opened by hand
                _log.warning("could not open the browser", exc_info=True)
            if not self._back.wait(PATIENCE):
                raise SignInError("Nobody signed in within ten minutes. Try again.")
        self.address = ""
        if self.cancelled:
            return
        if problem := self._came.get("error"):
            said = _words(self._came.get("error_description") or problem)
            raise SignInError(
                "You didn't allow it there."
                if problem == "access_denied"
                else f"The service says: {said}"
            )
        known = {
            "url": _key(self.url),
            "issuer": found.get("issuer") or "",
            "token_endpoint": found["token_endpoint"],
            "revocation_endpoint": found.get("revocation_endpoint") or "",
            "resource": found["resource"],
            "scope": found["scope"],
            "signed_in_at": time.time(),
            **client,
        }
        trade = {
            "grant_type": "authorization_code",
            "code": self._came["code"],
            "redirect_uri": back_to,
            "code_verifier": proof,
        }
        answer = _post_form(found["token_endpoint"], trade, known, self._verify)
        if self.cancelled:
            return
        storage.put(NAMESPACE, _key(self.url), _with_tokens(known, answer), time.time())

    @contextlib.contextmanager
    def _waiting_for_the_browser(self, state: str, found: dict):
        """Listen on this computer for as long as it takes. Yields the address to come back to."""
        attempt = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                at = urlsplit(self.path)
                came = {name: values[0] for name, values in parse_qs(at.query).items()}
                ours = at.path == "/callback" and hmac.compare_digest(
                    came.get("state", "").encode(), state.encode()
                )
                if not ours or attempt._back.is_set() or not (came.keys() & {"code", "error"}):
                    self._say(404, "Nothing to see here", "Go back to Cagentic.")
                    return
                issuer, said = str(found.get("issuer") or ""), came.get("iss")
                if (said or "").rstrip("/") != issuer.rstrip("/") and (
                    said or found.get("authorization_response_iss_parameter_supported")
                ):
                    came = {"error": "it", "error_description": "the answer came from elsewhere"}
                attempt._came = came
                if "error" in came:
                    self._say(200, "Not connected", "You can close this page.")
                else:
                    self._say(200, "You\u2019re signed in", "Go back to Cagentic.")
                attempt._back.set()

            def _say(self, status: int, title: str, text: str) -> None:
                body = (_PAGE % (html.escape(title), html.escape(text))).encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(body)

        server = None
        for port in PORTS:
            with contextlib.suppress(OSError):
                server = loopback.Server(("127.0.0.1", port), Handler)
                break
        if server is None:
            raise SignInError("Cagentic is already waiting for other sign-ins. Finish those first.")
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/callback"
        finally:
            server.shutdown()
            server.server_close()
