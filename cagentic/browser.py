"""Bridge between Cagentic and the companion Chrome extension.

Cagentic runs a tiny HTTP server bound to localhost. The Chrome extension
(in the `extension/` directory) long-polls it for commands, runs them in
the browser via Chrome's own APIs, and posts the results back. This lets
the assistant see and act on whatever the user has open — read a page,
open tabs, click links, fill forms.

Wire protocol (JSON, server bound to 127.0.0.1 only):

    GET  /next     extension long-polls; receives {"command": {...}|null}
    POST /result   extension posts {"id", "ok", "result"}
    GET  /ping     tells anyone who asks that this is Cagentic's bridge
    GET  /status   live status for the extension popup (model, activity, …)
    POST /sites    the popup's per-site rules
    POST /use      the popup's "Use this browser", for whoever has the extension in two
    POST /release  another Cagentic on this computer is asked for something in the browser

"Connected" means that a poll is open, or was a moment ago: only then is a command picked up. The
popup's own requests don't count, because it can ask while the worker behind it is gone.

The app stays in the tray while terminals come and go, and each of them can be asked for something
in the browser. So each has a bridge, on a port of its own when the usual one is taken, and the one
that was asked last has Chrome: it writes its port into the file the extension reads before every
poll, and tells the one before it to end the poll that is open.

Security model: even though the server only binds to 127.0.0.1, any web page
the user visits can issue requests to localhost and any other local process can
talk to it. So the bridge is *not* trusted to its bind address alone:

  * A shared secret token is generated on start() and written to
    ~/.config/cagentic/browser_token (0600), and into the folder Chrome loads
    the extension from. The extension sends it (X-Cagentic-Token header, or a
    ?token= query param for GETs) on every request. Everything but /ping
    requires a valid token; mismatches get 403.
  * The Host header must be localhost / 127.0.0.1 (anti DNS-rebinding — stops a
    page on attacker.com that resolves to 127.0.0.1 from driving the bridge).
  * There is no permissive CORS header, so a cross-origin page's fetch can't
    read the responses even if it somehow learned the token.

Every mutating browser action still goes through Cagentic's normal approval
prompt before it's queued.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import http.client
import json
import logging
import os
import secrets
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from . import config, hang_up, loopback
from .config import _write as _replace_file
from .config import config_dir

_log = logging.getLogger(__name__)

DEFAULT_PORT = 8765
# How long /next is held open waiting for a command before returning empty. Chrome ends the
# extension's worker when an answer takes longer than 30 seconds to begin.
_LONGPOLL_SECONDS = 25
# Between two polls the extension is away for a moment, and still connected.
_JUST_SEEN = 5.0
# Chrome restarts the extension's worker now and then, and its alarm brings it back within this.
_LATELY = 60.0
# A file of 25 MB, the most the extension downloads, is a third longer as text. The limit used to
# be 64 KB for everything, so a long page, a screenshot and a download never arrived, and the
# assistant waited half a minute to hear that the browser had not answered.
_LARGEST_RESULT = 48 * 1024 * 1024
_LARGEST_OTHER = 64 * 1024

NOT_CONNECTED = "Chrome isn't connected to Cagentic"
# Neither is helped by the round arrow on chrome://extensions, unless its folder is the right one.
OUTDATED = (
    "The Cagentic extension in Chrome is from an older version. Remove it there, and add it again."
)
OLD_KEY = (
    "The Cagentic extension in Chrome has an old key and can't connect. Remove it there, and add "
    "it again."
)
ELSEWHERE = "Another Cagentic window is using it. It comes here when you ask for something."
MISSING = (
    "The extension's files are missing, or they can't be written into Cagentic's settings folder. "
    "Installing Cagentic again may help."
)
_SERVICE = "cagentic-browser-bridge"
# Shortest gap between two "invalid token" warnings. A client presenting a bad
# token gets a 403 immediately — it never reaches the long poll — so an
# unpaired extension can retry as fast as the network stack allows.
_AUTH_WARN_INTERVAL = 60.0

# Hosts we accept in the Host header (anti DNS-rebinding). Port is stripped
# before comparison.
_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]", "::1"})

# The extension's files, beside the package: in the source tree, and in the installed app as well.
_SHIPPED = Path(__file__).resolve().parent.parent / "extension"
# The file in its folder that says where Cagentic is, and with which key.
_CONNECTION = Path("connection.json")


def _token_path() -> str:
    """Path to the persisted shared-secret token file."""
    return str(config_dir() / "browser_token")


def extension_folder() -> Path:
    """Where Chrome loads the extension from (see `BrowserBridge.place_extension`)."""
    return config_dir() / "extension"


def _manifest() -> dict:
    """What the extension that belongs to this Cagentic says of itself, or {} when it came without."""
    try:
        return json.loads((_SHIPPED / "manifest.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def _shipped_version() -> str:
    return str(_manifest().get("version") or "")


def extension_origin() -> str:
    """Who the extension is to a web page, or "" when Cagentic came without. Chrome makes its id
    from the key in the manifest: 16 bytes of a hash, in the letters a to p."""
    key = _manifest().get("key")
    if not key:
        return ""
    name = hashlib.sha256(base64.b64decode(key)).hexdigest()[:32]
    return "chrome-extension://" + "".join(chr(ord("a") + int(digit, 16)) for digit in name)


def _write_private(path: str | Path, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Create with 0600 from the start (umask-safe via O_CREAT|0o600).
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(path, 0o600)
    except OSError:
        _log.warning("could not chmod %s", path, exc_info=True)


def _version() -> str:
    try:
        return __import__("cagentic").__version__
    except Exception:
        return "0.1.0"


def _clean_site_rules(raw: object) -> dict:
    """Normalise {"allow": [...], "deny": [...]} out of untrusted config."""
    out: dict[str, list[str]] = {"allow": [], "deny": []}
    if isinstance(raw, dict):
        for key in ("allow", "deny"):
            entries = raw.get(key)
            if isinstance(entries, list):
                out[key] = [e.strip().lower() for e in entries if isinstance(e, str) and e.strip()]
    return out


# Actions whose params name the site being acted on, so the bridge can decide
# without asking the extension where the tab currently is.
URL_ACTIONS = {"open", "navigate", "download"}


def host_allowed(url: str, rules: dict) -> tuple[bool, str]:
    """Is `url`'s host permitted by the site rules? Returns (ok, reason)."""
    import fnmatch
    from urllib.parse import urlparse

    allow = list((rules or {}).get("allow") or [])
    deny = list((rules or {}).get("deny") or [])
    if not allow and not deny:
        return True, ""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False, "unparseable URL"
    if not host:
        return (not allow), "no host in URL"

    def matches(patterns: list[str]) -> str | None:
        for pat in patterns:
            # "example.com" also covers its subdomains — what a user means when
            # they type a bare domain into a site list.
            if fnmatch.fnmatch(host, pat) or host == pat or host.endswith("." + pat):
                return pat
        return None

    hit = matches(deny)
    if hit:
        return False, f"{host} is blocked by site rule '{hit}'"
    if allow:
        hit = matches(allow)
        if not hit:
            return False, f"{host} is not in the allowed-sites list"
    return True, ""


def _outcome(ok: bool, result: object) -> dict:
    """What the extension answered, in the one shape `send` returns.

    It reports a failure either as `ok: false` with the reason as the result, or as a result that
    carries its own `ok: false`. The first came out as "ERROR: None", and the second was ticked off
    as done in the popup's list.
    """
    if ok and not (isinstance(result, dict) and result.get("ok") is False):
        return {"ok": True, "result": result}
    reason = result.get("error") if isinstance(result, dict) else result
    return {"ok": False, "error": str(reason or "the browser couldn't do that")}


def _ask_the_bridge_at(port: int, method: str, path: str, token: str = "") -> bytes:
    """What the bridge of another Cagentic answers, or nothing when there is none."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3 if token else 1)
    try:
        connection.request(method, path, headers={"X-Cagentic-Token": token} if token else {})
        return connection.getresponse().read(500)
    except (OSError, http.client.HTTPException):
        return b""
    finally:
        connection.close()


def _another_cagentic(port: int | None) -> dict:
    """What the Cagentic says that listens there, or {} when none does."""
    try:
        said = json.loads(_ask_the_bridge_at(port, "GET", "/ping")) if port else {}
    except ValueError:
        said = {}
    return said if isinstance(said, dict) and said.get("service") == _SERVICE else {}


class _Server(loopback.Server):
    def __init__(self, bridge: BrowserBridge, port: int) -> None:
        self.bridge = bridge
        super().__init__(("127.0.0.1", port), _Handler)


class BrowserBridge:
    """Localhost command channel to the Chrome extension."""

    def __init__(self, port: int = DEFAULT_PORT, site_rules: dict | None = None) -> None:
        self.port = port  # after start(), the one it really has
        self._usual = port
        # Per-site permissions: {"allow": [host glob, …], "deny": [...]}.
        # Empty allow means "any site not explicitly denied"; a non-empty allow
        # turns the bridge into an allow-list. Deny always wins.
        #
        # Enforced in two places on purpose: here for actions that name a URL
        # (open/navigate/download), and in the extension for actions that act
        # on the *current* tab — only the extension knows that tab's URL, and
        # asking for it first would cost a round trip on every single call.
        self.site_rules: dict = _clean_site_rules(site_rules)
        self._rules_read: int | None = None  # which state of the settings file they are from
        # Shared secret required on /next, /result and /status. Generated lazily
        # in start(); the user copies it from the token file into the extension.
        self.token: str = ""
        self._server: _Server | None = None
        self._started = float("-inf")  # monotonic time of start()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: list[dict] = []  # commands awaiting the extension
        self._results: dict[int, dict] = {}  # command id -> result
        self._pending: set[int] = set()  # command ids still awaited by send()
        # Command id -> when it was handed over, and to which browser.
        self._handed: dict[int, tuple[float, str]] = {}
        # Never used twice, not by the next run of the app and not by one in a terminal: the
        # extension remembers the ids it has seen, and after a restart it left out every command
        # until they were past those.
        self._next_id = time.time_ns() // 1_000
        # The browsers with the extension, by the name each made up for itself: how many polls
        # are open, and when the last one ended (monotonic).
        self._polls: dict[str, int] = {}
        self._seen: dict[str, float] = {}
        self._browser = ""  # the one that commands go to
        self._called_away = float("-inf")  # when another Cagentic asked for Chrome (monotonic)
        self._page_port = 0  # where the page is, when this is the app
        # The tab the assistant used last, and the reply it did that for.
        self.last_tab: tuple[object, int | None] = (None, None)
        self.last_state = 0  # whose reply that was, for `page_for`
        # Token rejections are throttled — see note_auth_failure().
        self._auth_warn_at = 0.0
        self._auth_warn_suppressed = 0
        # Wall-clock of the most recent token rejection, independent of the
        # warn throttle. /browser uses it to tell 'extension not installed'
        # apart from 'installed but mis-paired' — two problems whose fixes
        # have nothing in common.
        self._last_auth_failure = 0.0
        self.error: str | None = None  # set if start() failed
        # Live status surfaced to the extension popup.
        self.model: str | None = None  # the loaded Ollama model
        self.activity: str = "idle"  # what the assistant is doing
        self.activity_at: float = time.time()
        self._recent: list[dict] = []  # last browser actions, newest first

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> bool:
        """Start the localhost HTTP server. Returns False, and says why in `error`, when it can't.

        Another Cagentic has the usual port whenever a terminal is opened beside the app, and so
        may a program that has nothing to do with it: the add-on of Anki that others connect to
        listens on the same one. The browser was out of reach then, and the terminal opened with
        a warning about it every time. Any other port does as well, since the extension is told.
        """
        if self._server is not None:
            return True
        if (
            isinstance(self.port, bool)
            or not isinstance(self.port, int)
            or not 1 <= self.port <= 65535
        ):
            self.error = f"invalid browser bridge port {self.port!r}; expected 1-65535"
            return False
        self.token = self._load_or_create_token()
        try:
            try:
                server = _Server(self, self._usual)
            except OSError:
                server = _Server(self, 0)
        except OSError as e:
            self.error = f"this computer gives Cagentic no port for Chrome to connect to ({e})"
            return False
        self.error = None
        self.port = server.server_address[1]
        self._server = server
        self._started = time.monotonic()
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        if extension_folder().is_dir() and not self._other():
            self.place_extension()  # Cagentic may be newer than it, or have another port
        return True

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is None:
            return
        if self.port != self._usual and self._chrome_goes_to() == self.port:
            self._send_chrome_to(self._usual)
        with self._cv:
            self._cv.notify_all()  # whoever waits here has nothing to wait for any more
        try:
            server.shutdown()
            server.server_close()
        except OSError:
            _log.warning("error shutting down browser bridge", exc_info=True)

    # -- shared-secret token ------------------------------------------------

    def _load_or_create_token(self) -> str:
        """Return the persisted token, generating + persisting one if absent.

        Reuses an existing token (so a restart doesn't force the user to re-paste
        it into the extension) but regenerates if the file is unreadable/empty.
        Written with 0600 perms; the token value is never logged.
        """
        path = _token_path()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                existing = fh.read().strip()
            if existing:
                return existing
        except FileNotFoundError:
            pass
        except OSError:
            _log.warning("could not read browser token file", exc_info=True)

        token = secrets.token_urlsafe(32)
        try:
            _write_private(path, token)
        except OSError:
            # Couldn't persist; still enforce auth this session with an
            # in-memory token (the user just won't be able to read it from disk).
            _log.warning("could not persist browser token file", exc_info=True)
        return token

    def place_extension(self) -> Path | None:
        """Put the extension's files where Chrome can load them from, with the key they need.

        A folder among the settings, because the one inside the app is replaced by an update, and
        in a signed Mac app nothing may be added to it. The port and the key go into a file beside
        them, so that nobody has to find the key and paste it. Returns the folder, or None when
        there is nothing to put there or it can't be written.
        """
        if not self.token or not _shipped_version():
            return None
        folder = extension_folder()
        shipped = {p.relative_to(_SHIPPED): p for p in _SHIPPED.rglob("*") if p.is_file()}
        shipped.pop(_CONNECTION, None)
        try:
            for name, path in shipped.items():
                target, data = folder / name, path.read_bytes()
                if not target.is_file() or target.read_bytes() != data:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            for old in [p for p in folder.rglob("*") if p.is_file()]:
                if old.relative_to(folder) not in {*shipped, _CONNECTION}:
                    old.unlink()
        except OSError:
            _log.warning("could not put the browser extension into %s", folder, exc_info=True)
            return None
        return folder if self._send_chrome_to(self.port) else None

    # -- one Chrome, and more than one Cagentic ------------------------------

    def _told(self) -> dict:
        """What the extension reads before every poll, or {} when it isn't in place."""
        try:
            said = json.loads((extension_folder() / _CONNECTION).read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return said if isinstance(said, dict) else {}

    def _tell(self, **news: int) -> bool:
        file, before = extension_folder() / _CONNECTION, self._told()
        # The usual port as well: that is where the extension looks when nobody answers on the
        # other one, as after a terminal that was closed.
        told = {**before, **news, "usual": self._usual, "token": self.token}
        try:
            if told != before:
                # In one step: the extension reads it every few seconds, and half a file made it
                # take a break of three seconds, as if there were no Cagentic.
                _replace_file(file, json.dumps(told))
        except OSError:
            _log.warning("could not write %s", file, exc_info=True)
            return False
        return True

    def page_is_at(self, port: int) -> None:
        """The app's page, which the side panel shows, is on this port. It took the usual one for
        granted, and stayed empty when another program had that, or another was set."""
        self._page_port = port
        if self._told():
            self._tell(page=port)

    def _chrome_goes_to(self) -> int | None:
        """The port the extension is told to go to, or None when it isn't in place."""
        port = self._told().get("port")
        return port if isinstance(port, int) else None

    def _send_chrome_to(self, port: int) -> bool:
        return self._tell(port=port, **({"page": self._page_port} if self._page_port else {}))

    def _other(self) -> dict:
        """What the other Cagentic says that Chrome is told to go to, or {} when none runs."""
        port = self._chrome_goes_to()
        return {} if port == self.port else _another_cagentic(port)

    def at_hand(self) -> bool:
        """Whether something can be done in Chrome, here or by calling it back."""
        return self.is_connected() or bool(self._other().get("browser"))

    def call_chrome(self) -> None:
        """Have Chrome come here, if it is with another Cagentic."""
        port = self._chrome_goes_to()
        if self._server is None or port in (None, self.port):
            return
        here = self.is_connected()  # the other one was closed, and it came by itself
        if self.place_extension() is None or here:
            return
        self._started = time.monotonic()  # it needs a moment, as after the start
        self._called_away = float("-inf")
        if _another_cagentic(port):
            _ask_the_bridge_at(port, "POST", "/release", self.token)

    def let_go(self) -> None:
        """Another Cagentic calls Chrome: end the polls, and the extension goes there."""
        with self._cv:
            self._cv.wait_for(lambda: not self._queue, timeout=2)
            self._called_away = time.monotonic()
            # What the browser is doing for this one it does to the end, and the answer still
            # comes here. Without a name nobody takes it for a browser that was closed.
            self._handed = {command: (at, "") for command, (at, _) in self._handed.items()}
            self._cv.notify_all()

    def connect(self) -> bool:
        """Whether Chrome is connected, with a moment for it to come when it may be on its way."""
        self.call_chrome()
        with self._cv:
            return self._cv.wait_for(self.is_connected, _JUST_SEEN if self._may_come() else 0)

    def how_to_connect(self) -> dict:
        """What to tell somebody who asks about the browser: whether it is connected, a sentence
        if there is more to say, and the folder to load the extension from if that is to be done.
        """
        old = self.outdated()
        if self.is_connected() and not old:
            return {"connected": True, "note": "", "folder": ""}
        if self.error:
            return {"connected": False, "note": self.error, "folder": ""}
        if self._other().get("browser"):
            return {"connected": True, "note": ELSEWHERE, "folder": ""}
        folder = self.place_extension()
        if folder is None:
            return {"connected": False, "note": MISSING, "folder": ""}
        note = OUTDATED if old else OLD_KEY if self.auth_failing() else ""
        return {"connected": False, "note": note, "folder": str(folder)}

    def note_auth_failure(self) -> None:
        """Log a token rejection, at most once per `_AUTH_WARN_INTERVAL`.

        A stale token is one persistent condition, not N independent events.
        The extension polls continuously, so logging per request turns a single
        mis-pairing into an unbounded stream of identical warnings across the
        whole session — which is what the user sees. Throttling keeps the log
        readable no matter how fast a client retries, and the first line says
        how to fix it rather than only what went wrong.
        """
        now = time.monotonic()
        with self._lock:
            self._last_auth_failure = time.time()
            if now < self._auth_warn_at:
                self._auth_warn_suppressed += 1
                return
            suppressed = self._auth_warn_suppressed
            self._auth_warn_suppressed = 0
            self._auth_warn_at = now + _AUTH_WARN_INTERVAL
        # Never the key itself.
        _log.warning(
            "the Cagentic extension in Chrome has an old key, so it can't connect%s. "
            "/browser, or Settings > Tools > Browser in the app, says what to do",
            f" ({suppressed} more suppressed)" if suppressed else "",
        )

    def verify_token(self, presented: str | None) -> bool:
        """Constant-time comparison of a presented token against ours."""
        if not self.token or not presented:
            return False
        return hmac.compare_digest(self.token.encode(), presented.encode())

    def auth_failing(self, window: float = 90.0) -> bool:
        """Has a client been rejected for a bad token recently?

        True means something IS talking to the bridge — so the extension is
        installed and running — but presenting the wrong secret. That needs a
        re-paste, not the install instructions.
        """
        with self._lock:
            last = self._last_auth_failure
        return bool(last) and (time.time() - last) < window

    @property
    def running(self) -> bool:
        return self._server is not None

    def is_connected(self) -> bool:
        """Whether a browser is there that would pick a command up now."""
        with self._lock:
            return self.running and any(self._around(browser) for browser in self._seen)

    def _around(self, browser: str) -> bool:
        if self._polls.get(browser):
            return True
        return time.monotonic() - self._seen.get(browser, float("-inf")) < _JUST_SEEN

    def outdated(self) -> bool:
        """Whether the extension is one that doesn't give the browser a name yet, and doesn't load
        itself anew when Cagentic was updated. It answers in ways that nothing here reads."""
        with self._lock:
            return self.running and self._around("") and self._serves("")

    def _may_come(self) -> bool:
        """Whether a browser that isn't there is likely to be in a moment: Cagentic has only just
        started, or one was there a minute ago and Chrome is restarting the extension's worker."""
        now = time.monotonic()
        lately = max(self._seen.values(), default=float("-inf"))
        return now - self._started < _JUST_SEEN or now - lately < _LATELY

    def _serves(self, browser: str) -> bool:
        """Whether commands go to this browser.

        To one, for as long as it is there. With the extension in Chrome and in Edge each command
        went to whichever asked first, so a page was opened in the one and read in the other.
        """
        if browser != self._browser and not self._around(self._browser):
            self._browser = browser
        return browser == self._browser

    def use(self, browser: str) -> None:
        """Send commands to this browser from now on: "Use this browser" in its popup."""
        with self._cv:
            self._browser = browser
            self._cv.notify_all()

    # -- live status (for the extension popup) ------------------------------

    def set_status(self, *, model: str | None = None, activity: str | None = None) -> None:
        """Update what the popup shows — the loaded model and current activity."""
        with self._lock:
            if model is not None:
                self.model = model
            if activity is not None and activity != self.activity:
                self.activity = activity
                self.activity_at = time.time()

    def _record(self, action: str, summary: str, ok: bool) -> None:
        with self._lock:
            self._recent.insert(
                0,
                {
                    "action": action,
                    "summary": summary,
                    "ok": ok,
                    "ts": time.time(),
                },
            )
            del self._recent[8:]

    def set_site_rules(self, raw: object) -> dict:
        """Replace the per-site rules and persist them to config."""
        rules = _clean_site_rules(raw)
        with self._lock:
            self.site_rules = rules
        try:
            cfg = config.load()
            config.set_value(cfg, "browser.sites", rules)
            config.save(cfg)
        except Exception:
            # A failed save must not lose the in-memory change for this
            # session; the user just has to re-set it next launch.
            _log.warning("could not persist browser.sites", exc_info=True)
            return {"ok": True, "sites": rules, "persisted": False}
        return {"ok": True, "sites": rules, "persisted": True}

    def _read_site_rules(self) -> None:
        """Take over the rules that were stored since.

        The popup gives a new one to whichever Cagentic has Chrome at that moment. A site that was
        blocked while a terminal had it stayed open to the app.
        """
        try:
            state = config.config_path().stat().st_mtime_ns
        except OSError:
            return
        if state == self._rules_read:
            return
        stored = config.get_value(config.load(), "browser.sites")
        with self._lock:
            self._rules_read = state
            if isinstance(stored, dict):
                self.site_rules = _clean_site_rules(stored)

    def status(self, browser: str = "") -> dict:
        self._read_site_rules()
        with self._lock:
            return {
                "ok": True,
                "service": _SERVICE,
                # Whether the worker behind this popup is there, and whether it is the one used.
                "connected": self._around(browser),
                "in_use": self._browser == browser or not self._around(self._browser),
                "version": _version(),
                "model": self.model,
                "activity": self.activity,
                "activity_at": self.activity_at,
                "recent": list(self._recent),
                # Surfaced so the popup can show what the agent may touch.
                "sites": dict(self.site_rules),
            }

    # -- agent side ---------------------------------------------------------

    def page_for(self, state: Any, tab_id: object = None) -> str:
        """Title and address of the page an action would happen on, or "".

        Asked for the moment before somebody says yes: "Click: Send" named no page, and the tab
        can have gone on to another one since the assistant looked at it.
        """
        if not self.is_connected():
            return ""
        answer = self.send("tabs", timeout=3.0)
        tabs = answer.get("result") if answer.get("ok") else None
        if not isinstance(tabs, list):
            return ""
        reply, last = self.last_tab
        if tab_id is None and isinstance(reply, tuple) and self.last_state == id(state):
            tab_id = last if reply[1] == getattr(state, "turn_index", 0) else None
        by_id = [t for t in tabs if tab_id is not None and str(t.get("id")) == str(tab_id)]
        # Without a tab, or when it has been closed, the extension takes the one being looked at.
        for tab in by_id or [t for t in tabs if t.get("active")]:
            title, url = (" ".join(str(tab.get(k) or "").split()) for k in ("title", "url"))
            # The address first and by itself: a page can call itself whatever it likes.
            return f"{url[:300]} ({title[:80]})" if title and url else url[:300]
        return ""

    def send(self, action: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        """Have the browser do something, and wait for what came of it.

        Returns {"ok": True, "result": …} or {"ok": False, "error": …}. `timeout` counts from the
        moment the browser has the command. Stop ends the wait at once.
        """
        params = params or {}
        summary = _command_summary(action, params)
        if self._server is None:
            return {"ok": False, "error": self.error or "browser bridge is not running"}
        self.call_chrome()
        if self.outdated():
            return {"ok": False, "error": OUTDATED}
        self._read_site_rules()
        if action in URL_ACTIONS:
            ok, why = host_allowed(str(params.get("url") or ""), self.site_rules)
            if not ok:
                self._record(action, summary, False)
                return {"ok": False, "error": f"blocked: {why}"}
        with self._cv:
            cmd_id = self._next_id
            self._next_id += 1
            self._pending.add(cmd_id)
            # Ship the rules with the command so the extension can enforce them
            # on the tab it resolves, without a second request per action.
            self._queue.append(
                {"id": cmd_id, "action": action, "params": params, "sites": dict(self.site_rules)}
            )
            self._cv.notify_all()
            try:
                outcome = self._wait_for(cmd_id, action, timeout)
            finally:
                # Whatever came of it, Ctrl-C included: the browser must not do it later, when
                # nobody waits for it, and a late answer isn't kept.
                self._queue = [c for c in self._queue if c["id"] != cmd_id]
                self._pending.discard(cmd_id)
                self._handed.pop(cmd_id, None)
                self._results.pop(cmd_id, None)
        self._record(action, summary, outcome["ok"])
        return outcome

    def _wait_for(self, cmd_id: int, action: str, timeout: float) -> dict:
        begun = time.monotonic()
        while cmd_id not in self._results:
            now = time.monotonic()
            handed, browser = self._handed.get(cmd_id, (None, ""))
            if hang_up.stopped():
                return {"ok": False, "error": "stopped"}
            if self._server is None:
                return {"ok": False, "error": "Cagentic is closing"}
            if handed is None and not self.is_connected():
                # Half a minute for nothing, with every tool the model tried, when all it took to
                # know was that no browser had asked for anything.
                if now - begun >= min(timeout, _JUST_SEEN) or not self._may_come():
                    return {"ok": False, "error": NOT_CONNECTED}
            if handed is not None and browser and not self._around(browser):
                return {"ok": False, "error": "the browser was closed before it was done"}
            if now - (begun if handed is None else handed) >= timeout:
                return {
                    "ok": False,
                    "error": f"the browser took longer than {timeout:g} seconds ({action})",
                }
            self._cv.wait(0.2)
        return self._results[cmd_id]

    # -- extension side (called by the HTTP handler) ------------------------

    def _take_command(
        self, browser: str = "", gone: Callable[[], bool] = lambda: False
    ) -> dict | None:
        """The next command for this browser, or None when there was none for a while.

        `gone` says whether whoever asked has hung up. Nothing is handed to a poll that nobody
        listens to any more: Chrome had ended the worker, and the command was lost with it.
        """
        with self._cv:
            self._polls[browser] = self._polls.get(browser, 0) + 1
            self._seen[browser] = time.monotonic()
            self._cv.notify_all()
            begun, left_us = time.monotonic(), False
            until = begun + _LONGPOLL_SECONDS
            try:
                while self._server is not None:
                    # A poll that begins just after Chrome was called away belongs there too: the
                    # extension had read where to go a moment before that changed.
                    if left_us := gone() or self._called_away > begun - 0.5:
                        break
                    if self._serves(browser) and self._queue:
                        command = self._queue.pop(0)
                        self._handed[command["id"]] = (time.monotonic(), browser)
                        return command
                    left = until - time.monotonic()
                    if left <= 0:
                        break
                    self._cv.wait(min(left, 1.0))
                return None
            finally:
                self._polls[browser] -= 1
                # One that hung up is not between two polls. It is closed, or with another Cagentic.
                self._seen[browser] = time.monotonic() - (_JUST_SEEN if left_us else 0)

    def _give_back(self, command: dict) -> None:
        """The browser hung up just as it was handed this: the next poll gets it."""
        with self._cv:
            if command["id"] in self._pending:
                self._handed.pop(command["id"], None)
                self._queue.insert(0, command)
                self._cv.notify_all()

    def _deliver_result(self, cmd_id: int, ok: bool, result) -> None:
        with self._cv:
            if cmd_id not in self._pending:
                return
            self._results[cmd_id] = _outcome(ok, result)
            self._cv.notify_all()


def bridge_of(state, config: dict | None) -> BrowserBridge:
    """The bridge of this run, started when there is none yet. See its `error` for whether it runs."""
    if state.browser is None:
        settings = (config or {}).get("browser")
        settings = settings if isinstance(settings, dict) else {}
        port = settings.get("port")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            port = DEFAULT_PORT
        bridge = BrowserBridge(port=port, site_rules=settings.get("sites"))
        if not bridge.start():
            return bridge
        state.update(browser=bridge)
    return state.browser


def _command_summary(action: str, params: dict) -> str:
    """A short human label for a browser command, for the recent-actions list."""
    if action in ("open", "navigate", "download"):
        return str(params.get("url", ""))
    if action == "click":
        return str(params.get("selector") or params.get("text") or "")
    if action == "click_at":
        return f"({params.get('x')}, {params.get('y')})"
    if action == "fill":
        return str(params.get("selector", ""))
    if action == "eval":
        code = str(params.get("code", ""))
        return code if len(code) < 44 else code[:41] + "…"
    if action == "read":
        tid = params.get("tab_id")
        return f"tab {tid}" if tid else "active tab"
    if action == "close":
        return f"tab {params.get('tab_id', '')}"
    return ""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # Silence the default per-request stderr logging.
    def log_message(self, *args) -> None:  # noqa: D102
        pass

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # Windows often aborts connections when the browser navigates away
            # or cancels a request.  Silently ignore rather than printing a traceback.
            self.close_connection = True

    def _bridge(self) -> BrowserBridge:
        return self.server.bridge  # type: ignore[attr-defined]

    def _browser(self) -> str:
        """The name this browser made up for itself, to tell two of them apart."""
        return (self.headers.get("X-Cagentic-Browser") or "")[:64]

    def _hung_up(self) -> bool:
        """Whether the other end is gone. A poll waits without reading, so nothing else tells."""
        limit = self.connection.gettimeout()
        self.connection.setblocking(False)
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True
        finally:
            with contextlib.suppress(OSError):
                self.connection.settimeout(limit)

    def _send_json(self, obj, status: int = 200) -> bool:
        """False when nobody was there to take it."""
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            # Chrome keeps a connection for its next poll, and that poll then went to a bridge
            # that had been stopped, while the new one on the same port heard nothing.
            self.send_header("Connection", "close")
            # No Access-Control-Allow-Origin: the extension's service worker
            # fetches this as a same-origin/no-CORS-needed request, so we never
            # opt cross-origin web pages into reading these responses.
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            # The Chrome extension closed its long-poll mid-response — common
            # on Windows (ConnectionAbortedError / WinError 10053) when the
            # SW restarts, the popup opens/closes, or the tab reloads.
            # Nothing actionable; the next poll will reconnect.
            _log.debug("client closed connection mid-response", exc_info=True)
            return False
        return True

    def _host_ok(self) -> bool:
        """Reject requests whose Host header isn't localhost (anti DNS-rebinding)."""
        host = (self.headers.get("Host") or "").strip()
        # Strip the port (but keep IPv6 brackets intact, e.g. "[::1]:8765").
        if host.startswith("["):
            hostname = host.split("]")[0] + "]"
        else:
            hostname = host.split(":")[0]
        return hostname.lower() in _ALLOWED_HOSTS

    def _presented_token(self) -> str | None:
        """Token from the X-Cagentic-Token header or a ?token= query param."""
        tok = self.headers.get("X-Cagentic-Token")
        if tok:
            return tok
        _, _, query = self.path.partition("?")
        for part in query.split("&"):
            key, _, val = part.partition("=")
            if key == "token" and val:
                from urllib.parse import unquote

                return unquote(val)
        return None

    def _authed(self) -> bool:
        """Enforce Host check + shared-secret token; emits the failure response."""
        if not self._host_ok():
            self._send_json({"error": "forbidden host"}, status=403)
            return False
        if not self._bridge().verify_token(self._presented_token()):
            self._bridge().note_auth_failure()
            self._send_json({"error": "forbidden"}, status=403)
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/ping":
            # No secrets, no activity — left unauthenticated so that a second
            # Cagentic can tell who has the port.
            if not self._host_ok():
                self._send_json({"error": "forbidden host"}, status=403)
                return
            there = self._bridge().is_connected()
            self._send_json({"ok": True, "service": _SERVICE, "browser": there})
            return
        if path not in ("/next", "/status"):
            self._send_json({"error": "not found"}, status=404)
            return
        if not self._authed():
            return
        bridge = self._bridge()
        if path == "/status":  # gated so we don't leak model/activity/history
            self._send_json(bridge.status(self._browser()))
            return
        command = bridge._take_command(self._browser(), self._hung_up)
        # The version lets an extension that is older than this Cagentic load itself anew.
        answer = {"command": command, "extension": _shipped_version()}
        if not self._send_json(answer) and command:
            bridge._give_back(command)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path not in ("/result", "/sites", "/use", "/release"):
            self._send_json({"error": "not found"}, status=404)
            return
        if not self._authed():
            return
        try:
            length = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError:
            length = 0
        if length > (_LARGEST_RESULT if path == "/result" else _LARGEST_OTHER):
            self._send_json({"error": "body too large"}, status=413)
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            self._send_json({"error": "bad json"}, status=400)
            return
        if path == "/sites":
            # The popup is the user's own UI, and the token gates it, so a
            # change here is a user decision — persist it rather than losing it
            # on restart.
            self._send_json(self._bridge().set_site_rules(data))
            return
        if path in ("/use", "/release"):
            if path == "/use":
                self._bridge().use(self._browser())
            else:
                self._bridge().let_go()
            self._send_json({"ok": True})
            return
        try:
            cmd_id = int(data.get("id") or 0)
        except (TypeError, ValueError):
            cmd_id = 0
        self._bridge()._deliver_result(cmd_id, bool(data.get("ok", True)), data.get("result"))
        self._send_json({"ok": True})
