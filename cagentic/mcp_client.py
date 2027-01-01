"""Model Context Protocol (MCP) client: what Cagentic says to a server, and what it makes of it.

How a server is reached is in `mcp_transports`, what its entry in the settings looks like in
`mcp_config`. The protocol is documented at https://modelcontextprotocol.io. This is the part of it
that a personal assistant needs:

    initialize          handshake
    tools/list          discover what the server exposes
    tools/call          run one
    resources/list      list URI-addressable resources
    resources/read      fetch one
    prompts/list        discover server-authored prompt templates
    prompts/get         render one

A server is started when it is first needed, stays for the life of the Cagentic process, and is
shut down on exit. All chats share it, and it answers them side by side.

What people ran into, and what holds now:

- The first start of `npx -y …` fetches the server, for longer than the twenty seconds it had. It
  gets three minutes, on a thread of its own, so Stop leaves the wait and not the start.
- A server can ask, too. One that sent a `ping` before it answered was never heard again.
- Stop reaches a call: the server is told, and nobody waits for the answer.
- A server that ends says why with its last words, not with a time-out.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from . import __version__, hang_up, mcp_auth, mcp_catalog, mcp_config, mcp_text, storage
from .config import is_secret_key, looks_like_key, reread
from .mcp_transports import Http, MCPError, NeedsSignIn, Program, SessionOver
from .steps import STOPPED

logger = logging.getLogger(__name__)


# The revision we ask for. Servers answer `initialize` with the revision they
# actually speak, and that answer is what we use from then on — so asking for a
# newer one costs nothing against an older server. FALLBACK exists for the
# stricter servers that error on an unknown revision rather than negotiating.
PROTOCOL_VERSION = "2025-06-18"
FALLBACK_PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "cagentic", "version": __version__}

# The namespace for what each server could do when it was last asked. A chat is told its tools before
# the server has been started, and in the same words every time.
KNOWN = "mcp_tools"

# npx, uvx and docker fetch the server first, the first time.
START_SECONDS = 180.0
REACH_SECONDS = 30.0  # for one at an address
LOOK_SECONDS = 60.0
# For a tool, since the last sign that it is at work. Stop is there for a person who can't wait.
CALL_SECONDS = 300.0

Stopping = Callable[[], bool]


def _never() -> bool:
    return False


class Refused(MCPError):
    """The server answered a request with an error of the protocol."""


class Stopped(MCPError):
    """The person pressed Stop meanwhile."""

    def __init__(self) -> None:
        super().__init__(STOPPED)


class _Waiting:
    """A request that waits for its answer."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.answer: dict = {}
        self.error: MCPError | None = None
        self.heard = time.monotonic()  # the last sign that the server is at it


class _Start:
    """One attempt to start a server, for everybody who needs it meanwhile."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error = ""
        self.sign_in = False  # that is what it takes
        self.over = False  # somebody stopped the server while it was starting


@dataclass
class MCPServer:
    name: str
    # Exactly one of these decides the transport: a command to launch, or a URL
    # to POST to. A hosted server has no command line to run, which is why
    # stdio-only could not reach one at all.
    command: list[str] = field(default_factory=list)
    url: str = ""
    sse: bool = False  # it says that it talks the way servers did before March 2025
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    verify: Callable[[], bool] = lambda: True  # its certificate
    # Why it couldn't be started the last time, until it could.
    problem: str = ""
    wants_sign_in: bool = False  # which is what the problem is
    _program: Program | None = None
    _http: Http | None = None
    _start: _Start | None = None
    _ready: bool = False
    _protocol_version: str = PROTOCOL_VERSION
    tools: list[dict] | None = None  # as far as it has been asked for them
    known: list[dict] = field(default_factory=list)  # the same from the last time, see KNOWN
    can: list[str] | None = None  # "prompts", "resources": what it said the last time
    # What the server said it can do at initialize; empty for older ones.
    _capabilities: dict = field(default_factory=dict)
    _waiting: dict[str, _Waiting] = field(default_factory=dict)
    _ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"

    @property
    def _link(self) -> "Program | Http | None":
        return self._program or self._http

    @property
    def running(self) -> bool:
        return self._ready and self._link is not None and self._link.running

    @property
    def starting(self) -> bool:
        return self._start is not None and not self._start.done.is_set()

    # ---- starting and stopping ----------------------------------------------

    def start(self, stopping: Stopping = _never) -> None:
        """Connected once this returns. Everybody who needs the server meanwhile shares one start,
        and it goes on when they leave: what npx has fetched by then would be lost."""
        with self._lock:
            if self.running:
                return
            start = self._start
            if start is None or start.done.is_set():
                start = self._start = _Start()
                threading.Thread(
                    target=self._connect, args=(start,), daemon=True, name=f"mcp-{self.name}-start"
                ).start()
        while not start.done.wait(0.1):
            if stopping():
                raise Stopped()
        if start.error:
            raise (NeedsSignIn if start.sign_in else MCPError)(start.error)

    def _connect(self, start: _Start) -> None:
        self._close()  # what is left of the one before
        try:
            if self.url:
                self._reach(start)
            else:
                self._launch(start)
            start.error = ""
        except MCPError as exc:
            start.error = self._clean(str(exc))
            start.sign_in = isinstance(exc, NeedsSignIn)
        except Exception as exc:
            logger.warning("mcp server '%s' could not be started", self.name, exc_info=True)
            start.error = self._clean(f"{self.name} couldn't be started: {exc}")
        if start.error:
            self._close()
        self.problem = "" if start.over else start.error
        self.wants_sign_in = start.sign_in and not start.over
        start.done.set()

    def _launch(self, start: _Start) -> None:
        self._program = Program(
            self.name, self.command, self.env, self.cwd, self._hear, self._give_up_on
        )
        self._shake_hands(self._program, START_SECONDS, start)

    def _reach(self, start: _Start) -> None:
        link = self._http = Http(
            self.name, self.url, self.headers, self._hear, self._give_up_on, self.verify
        )
        first: MCPError | None = None
        # The address doesn't tell which of the two ways a server talks, only how it refuses.
        for old in (self.sse, not self.sse):
            try:
                if old:
                    link.listen(REACH_SECONDS)
                self._shake_hands(link, REACH_SECONDS, start)
                return
            except MCPError as exc:
                if first is not None:
                    raise first from None
                if exc.status not in (400, 404, 405):
                    raise
                first = exc

    def _shake_hands(self, link: "Program | Http", seconds: float, start: _Start) -> None:
        """initialize → initialized, agreeing a protocol revision on the way.

        A server that refuses the revision we asked for gets one more try at
        the older one. That is cheaper than pinning ourselves to 2024-11-05
        forever, which is what the client did before and what kept it from
        speaking to anything newer.
        """
        for version in (PROTOCOL_VERSION, FALLBACK_PROTOCOL_VERSION):
            asked = {"protocolVersion": version, "capabilities": {}, "clientInfo": CLIENT_INFO}
            try:
                said = self._ask("initialize", asked, seconds, lambda: start.over)
                break
            except Refused:
                if version == FALLBACK_PROTOCOL_VERSION:
                    raise
        # The server's answer wins: it names the revision it will speak.
        self._protocol_version = str(said.get("protocolVersion") or version)
        can = said.get("capabilities")
        self._capabilities = can if isinstance(can, dict) else {}
        if isinstance(link, Http):
            link.protocol_version = self._protocol_version
        link.deliver({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._ready = True

    def stop(self) -> None:
        with self._lock:
            if self._start is not None:
                self._start.over = True
        self._close()

    def _close(self) -> None:
        link, self._program, self._http = self._link, None, None
        self._ready, self.tools = False, None
        if link is not None:
            link.close()
            self._give_up_on(None, MCPError(f"{self.name} was stopped."))

    # ---- messages -----------------------------------------------------------

    def _request(
        self, method: str, params: dict, seconds: float = LOOK_SECONDS, stopping: Stopping = _never
    ) -> dict:
        """What the server answers, once it is there. Raises MCPError."""
        self.start(stopping)
        try:
            return self._ask(method, params, seconds, stopping)
        except SessionOver:
            # It was started anew, and answered every call with that until Cagentic was, too.
            self._ready = False
            self.start(stopping)
            return self._ask(method, params, seconds, stopping)

    def _ask(self, method: str, params: dict, seconds: float, stopping: Stopping) -> dict:
        link = self._link
        if link is None:
            raise MCPError(f"{self.name} isn't running.")
        key = next(self._ids)
        waiting = self._waiting[str(key)] = _Waiting()
        if method == "tools/call":
            # So that it can say how far it is, which counts as a sign of life.
            params = {**params, "_meta": {"progressToken": key}}
        try:
            link.send({"jsonrpc": "2.0", "id": key, "method": method, "params": params})
            looked = waiting.heard
            while not waiting.done.wait(0.1):
                if stopping():
                    raise Stopped()
                if not link.running and not waiting.done.wait(3):  # its last words take a moment
                    raise MCPError(f"{self.name} has ended.")
                before, looked = looked, time.monotonic()
                if looked - before > hang_up.SLEPT:
                    waiting.heard += looked - before  # the server slept as well, and goes on
                if looked - waiting.heard > seconds:
                    raise MCPError(self._too_long(method, seconds, link))
        finally:
            self._waiting.pop(str(key), None)
            if not waiting.done.is_set():  # Stop, Ctrl-C, or it took too long
                self._forget(link, key, method)
        if waiting.error is not None:
            error = type(waiting.error)(self._clean(str(waiting.error)))
            error.status = waiting.error.status
            if isinstance(error, NeedsSignIn):
                self.problem, self.wants_sign_in = str(error), True
            raise error
        if "error" in waiting.answer:
            raise Refused(self._clean(_protocol_error(waiting.answer["error"])))
        result = waiting.answer.get("result")
        return result if isinstance(result, dict) else {}

    def _forget(self, link: "Program | Http", key: int, method: str) -> None:
        """Nobody waits for this answer any more, so the server needn't go on with it."""
        link.drop(str(key))
        if method != "initialize":  # which can't be taken back
            about = {"requestId": key, "reason": "the person stopped it"}
            link.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": about})

    def _too_long(self, method: str, seconds: float, link: "Program | Http") -> str:
        within = (
            f"within {seconds / 60:g} minutes" if seconds > 60 else f"within {seconds:g} seconds"
        )
        if method == "initialize":
            said = link.last_words() if isinstance(link, Program) else ""
            return f"{self.name} didn't answer {within} after it was started." + _quote(said)
        if method == "tools/call":
            return f"{self.name} didn't answer {within}. It may have done what it was asked anyway."
        return f"{self.name} didn't answer {within}."

    def _hear(self, message: Any) -> None:
        """Something came from the server. Runs on the link's own thread."""
        for one in message if isinstance(message, list) else [message]:
            if not isinstance(one, dict):
                continue
            if "method" in one:
                self._hear_from_it(one)
            elif waiting := self._waiting.get(str(one.get("id"))):
                waiting.answer = one
                waiting.done.set()

    def _hear_from_it(self, message: dict) -> None:
        method, params = message["method"], message.get("params")
        params = params if isinstance(params, dict) else {}
        if "id" in message:
            answer: dict = {"jsonrpc": "2.0", "id": message["id"]}
            if method == "ping":
                answer["result"] = {}
            else:
                answer["error"] = {"code": -32601, "message": f"Cagentic doesn't do {method}"}
            if link := self._link:
                link.send(answer)
        elif method == "notifications/tools/list_changed":
            self.tools = None
        elif method == "notifications/progress":
            if waiting := self._waiting.get(str(params.get("progressToken"))):
                waiting.heard = time.monotonic()

    def _give_up_on(self, key: str | None, error: MCPError) -> None:
        """An answer that won't come, or none of them when *key* is None: the server is gone."""
        if key is None and self._program is not None:
            when = "while it was at work" if self._ready else "right after it was started"
            error = MCPError(f"{self.name} stopped {when}." + _quote(str(error)))
        for waiting in list(self._waiting.values()) if key is None else [self._waiting.get(key)]:
            if waiting is not None:
                waiting.error = error
                waiting.done.set()

    def _clean(self, text: str) -> str:
        """*text* without the keys this server was given, which it can quote back."""
        keys = [
            value
            for name, value in self.env.items()
            if is_secret_key(name) or looks_like_key(value)
        ]
        keys += [part for value in self.headers.values() for part in value.split()]
        if self._http is not None and self._http.sign_in is not None:
            keys.append(self._http.sign_in.last)
        keys += [part for part in re.split(r"[/?&=#]", self.url) if looks_like_key(part)]
        for key in sorted(keys, key=len, reverse=True):
            if len(key) >= 6 and key.lower() not in ("bearer", "basic"):
                text = text.replace(key, "••••")
        return text

    # ---- public surface ---------------------------------------------------

    def list_tools(self, *, force: bool = False, stopping: Stopping = _never) -> list[dict]:
        if self.tools is None or force:
            try:
                self.tools = self._all("tools/list", "tools", stopping)
            except Stopped:
                raise
            except MCPError as exc:
                self.problem, self.wants_sign_in = str(exc), isinstance(exc, NeedsSignIn)
                raise
            self.problem, self.wants_sign_in = "", False
            self._note()
        return self.tools or []

    def _note(self) -> None:
        """Keep what it can do for the next start."""
        can = [what for what in ("prompts", "resources") if self._supports(what)]
        if self.tools == self.known and can == self.can:
            return
        self.known, self.can = list(self.tools or []), can
        try:
            # Under what it is started with: another server of the same name has other tools.
            told = {"from": self._start_with(), "tools": self.known, "can": can}
            storage.put(KNOWN, self.name, told, time.time())
        except Exception:  # then it is asked again the next time
            logger.warning("could not note the tools of '%s'", self.name, exc_info=True)

    def remember(self) -> None:
        """What was noted the last time. Without a word when there is nothing."""
        with contextlib.suppress(Exception):
            told = storage.get(KNOWN, self.name) if mcp_auth.store_is_there() else None
            if isinstance(told, dict) and told.get("from") == self._start_with():
                self.known = [one for one in told.get("tools") or [] if isinstance(one, dict)]
                self.can = told.get("can")

    def _start_with(self) -> str:
        """Its program or address as a fingerprint: there can be a key in it."""
        return hashlib.sha256(json.dumps([self.url, self.command]).encode()).hexdigest()

    def call_tool(self, name: str, arguments: dict, *, stopping: Stopping = _never) -> dict:
        return self._request(
            "tools/call", {"name": name, "arguments": arguments}, CALL_SECONDS, stopping
        )

    def list_resources(self, *, stopping: Stopping = _never) -> list[dict]:
        return self._all("resources/list", "resources", stopping)

    def read_resource(self, uri: str, *, stopping: Stopping = _never) -> dict:
        return self._request("resources/read", {"uri": uri}, stopping=stopping)

    def list_prompts(self, *, stopping: Stopping = _never) -> list[dict]:
        """Server-authored prompt templates. Empty when the server has none.

        Servers that do not implement prompts answer with a method-not-found
        error rather than an empty list, which is not worth surfacing as a
        failure — the honest answer to "what prompts does this have" is none.
        """
        self.start(stopping)
        if not self._supports("prompts"):
            return []
        try:
            return self._all("prompts/list", "prompts", stopping)
        except Refused:
            return []

    def get_prompt(
        self, name: str, arguments: dict | None = None, *, stopping: Stopping = _never
    ) -> dict:
        about = {"name": name, "arguments": arguments or {}}
        return self._request("prompts/get", about, stopping=stopping)

    def _all(self, method: str, key: str, stopping: Stopping) -> list[dict]:
        """Every page of a list. Only the first was read, so a server with many tools had few."""
        found: list[dict] = []
        cursors: list[Any] = [None]
        while True:
            params = {} if cursors[-1] is None else {"cursor": cursors[-1]}
            answer = self._request(method, params, stopping=stopping)
            page = answer.get(key)
            found += [one for one in page if isinstance(one, dict)] if page else []
            cursor = answer.get("nextCursor")
            if not cursor or cursor in cursors or len(cursors) > 200:  # or it goes in circles
                return found
            cursors.append(cursor)

    def _supports(self, capability: str) -> bool:
        """Whether the server advertised a capability at initialize.

        Absent capabilities means an older server that did not report any, so
        the honest default is to try rather than to refuse.
        """
        return not self._capabilities or capability in self._capabilities


def _quote(said: str) -> str:
    return f" It said: {said}" if said else ""


def _protocol_error(error: Any) -> str:
    if not isinstance(error, dict):
        return str(error)
    text = str(error.get("message") or "it didn't say why")
    # Which argument is wrong stands here, for servers that check them.
    if data := error.get("data"):
        text += "\n" + (data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
    return text[:2000]


class MCPManager:
    """Holds one MCPServer per configured server. Lazy-starts on first use."""

    def __init__(self, config: dict | None = None) -> None:
        self.config = {} if config is None else config
        self.servers: dict[str, MCPServer] = {}
        # Those whose entry can't be used, with the reason.
        self.problems: dict[str, str] = {}
        self.file_problem = ""  # the settings file itself can't be read
        self._made_from: dict[str, Any] = {}
        self._checking: set[str] = set()
        self.attempts: dict[str, mcp_auth.Attempt] = {}  # people who are signing in right now
        self.refused: dict[str, str] = {}  # why the last one of each came to nothing
        self._lock = threading.Lock()
        self.refresh()

    def refresh(self) -> None:
        """Go by the settings as they are now, also by what somebody has just written into the file.

        It took a restart, and closing the window isn't one: the app stays in the tray.
        """
        with self._lock:
            self.file_problem = reread(self.config, "mcp", "mcpServers")
            entries = mcp_config.servers_in(self.config)
            entries = {name: it for name, it in entries.items() if mcp_config.switched_on(it)}
            for name, made_from in list(self._made_from.items()):
                if name not in entries or entries[name] != made_from:
                    del self._made_from[name]
                    self.problems.pop(name, None)
                    if server := self.servers.pop(name, None):
                        threading.Thread(target=server.stop, daemon=True).start()
            for name, entry in entries.items():
                if name not in self._made_from:
                    self._made_from[name] = copy.deepcopy(entry)
                    self._make(name, entry)

    def _make(self, name: str, entry: Any) -> None:
        try:
            server = MCPServer(name=name, **mcp_config.read(entry))
        except mcp_config.Unusable as exc:
            self.problems[name] = str(exc)
            logger.warning("mcp server '%s' can't be used: %s", name, exc)
            return
        server.verify = self._checks_certificates
        server.remember()
        self.servers[name] = server

    def _checks_certificates(self) -> bool:
        return not self.config.get("insecure_ssl")

    def names(self) -> list[str]:
        """Every server that is switched on, also one that can't be used: asking for it says why."""
        self.refresh()
        return sorted([*self.servers, *self.problems])

    def get(self, name: str) -> MCPServer:
        """The server of that name, which starts when it is first asked something."""
        # Whether it is "notion" or "Notion", a model doesn't always remember.
        known = [*self.names(), *mcp_config.servers_in(self.config)]
        name = next((one for one in known if one.lower() == name.strip().lower()), name)
        if name in self.problems:
            raise MCPError(f"{name} can't be started. {self.problems[name]}")
        if name in known and name not in self.servers:
            raise MCPError(f"{name} is switched off. Settings > Connections has its switch.")
        if name not in self.servers:
            there = ", ".join(self.names())
            raise MCPError(
                f"There is no MCP server called {name}. "
                + (f"There are: {there}. " if there else "None is set up yet. ")
                + self.file_problem
            )
        return self.servers[name]

    def list_tools(self, server: str) -> list[dict]:
        """What a server has now, for a person who asks."""
        return self.get(server).list_tools(force=True)

    def overview(self) -> list[dict]:
        """Every server in the settings, and how it is doing: {name, state, said, tools}.

        `state` is "ready", "starting", "idle" (it starts when it is needed), "failed", or "off".
        """
        self.refresh()
        rows = []
        for name in sorted({*mcp_config.servers_in(self.config), *self.servers}, key=str.lower):
            server = self.servers.get(name)
            tools: int | None = None
            if server is None:
                wrong = self.problems.get(name, "")
                state, said = ("failed", wrong) if wrong else ("off", "Switched off")
            elif server.starting or (name in self._checking and not server.running):
                state, said = "starting", "Starting… The first time can take a few minutes."
            elif server.wants_sign_in:
                # It didn't work, and why, is worth more than that it is still needed.
                state, said = "sign-in", self.refused.get(name) or server.problem
            elif server.problem:
                state, said = "failed", server.problem
            elif server.running:
                tools = None if server.tools is None else len(server.tools)
                state, said = "ready", "Running"
                if tools is not None:
                    said = f"{tools} tool{'' if tools == 1 else 's'}"
            else:
                state, said = "idle", "Starts when it is needed"
            row = {"name": name, "state": state, "said": said, "tools": tools}
            if (attempt := self.attempts.get(name)) and not attempt.done.is_set():
                row |= {"state": "waiting", "said": "Waiting for you in your browser…"}
                row["open"] = attempt.address
            rows.append(row)
        return rows

    # ---- services one signs in to -------------------------------------------

    def called(self, service: mcp_catalog.Service) -> str:
        """The name under which this service is set up here, or "". It may have another one."""
        for name, entry in mcp_config.servers_in(self.config).items():
            urls = (
                [str(entry.get(k) or "") for k in mcp_config.URL_KEYS]
                if isinstance(entry, dict)
                else []
            )
            if any(mcp_catalog.of_address(url) is service for url in urls):
                return name
        return ""

    def add_service(self, service: mcp_catalog.Service) -> str:
        """Put a service into the settings, if it isn't there, and say under which name."""
        name = self.called(service)
        if not name:
            taken = {one.lower() for one in mcp_config.servers_in(self.config)}
            name = service.id if service.id not in taken else f"{service.id}-online"
            mcp_config.put(self.config, name, {"url": service.url, "type": "http"})
        mcp_config.switch(self.config, name, True)
        return name

    def sign_in(
        self,
        name: str,
        show: Callable[[str], Any] | None = None,
        then: Callable[[mcp_auth.Attempt], None] = lambda attempt: None,
    ) -> mcp_auth.Attempt:
        """Open the page where the person signs in to a server. Goes on by itself after that."""
        server = self.get(name)
        if not server.url:
            raise MCPError(f"{name} is a program on this computer. There is no signing in to it.")
        running = self.attempts.get(server.name)
        if running is not None and not running.done.is_set():
            return running

        def over(attempt: mcp_auth.Attempt) -> None:
            self.refused.pop(server.name, None)
            if attempt.error:
                if not attempt.cancelled:
                    self.refused[server.name] = attempt.error
                if not server.running:
                    server.wants_sign_in = True
                    server.problem = server.problem or "Not signed in."
            else:
                server.stop()  # it was asked without the key
                with contextlib.suppress(MCPError):
                    server.list_tools(force=True)  # what goes wrong is in `server.problem`
            then(attempt)

        about = mcp_catalog.of_address(server.url)
        attempt = mcp_auth.Attempt(
            about.name if about else server.name,
            server.url,
            self._checks_certificates(),
            show=show,
            then=over,
        )
        self.attempts[server.name] = attempt
        return attempt

    def forget(self, name: str) -> None:
        """Before a server is removed: sign out of it, and forget its tools."""
        if attempt := self.attempts.pop(name, None):
            attempt.cancel()
        self.refused.pop(name, None)
        if (server := self.servers.get(name)) and server.url:
            mcp_auth.forget(server.url)
        storage.delete(KNOWN, name)

    def check(self, *names: str) -> None:
        """Start servers to see whether they work. `overview` tells: this waits only a moment, which
        is enough for most of them, and for a program that isn't there."""

        def look(server: MCPServer) -> None:
            try:
                server.list_tools(force=True)
            except MCPError:
                pass  # it is in `server.problem`
            finally:
                self._checking.discard(server.name)

        looks = []
        for name in names:
            if (server := self.servers.get(name)) and name not in self._checking:
                self._checking.add(name)
                looks.append(threading.Thread(target=look, args=(server,), daemon=True))
                looks[-1].start()
        until = time.monotonic() + 1
        for one in looks:
            one.join(max(0.0, until - time.monotonic()))

    def find_tool(self, called: str) -> tuple[str, str] | None:
        """The (server, tool) that a call by this name can only mean, or None.

        Either the tool's own name, or one made of both, as other programs have it:
        "mcp__notes__search".
        """

        def plain(name: str) -> str:
            return re.sub(r"[\W_]+", "_", name.lower()).strip("_")

        fitting = {
            (server.name, name)
            for server in self.servers.values()
            for name in (str(tool.get("name")) for tool in server.tools or server.known)
            if plain(called)
            in (
                plain(name),
                plain(f"{server.name}_{name}"),
                plain(f"mcp_{server.name}_{name}"),
                plain(mcp_text.own_name(server.name, name)),
            )
        }
        if not fitting and (parts := re.fullmatch(r"mcp__(.+?)__(.+)", called)):
            # Nobody has asked that server for its tools yet.
            fitting = {(s, parts[2]) for s in self.servers if plain(s) == plain(parts[1])}
        return fitting.pop() if len(fitting) == 1 else None

    def about(self, server: str, tool: str) -> str:
        """What a server says one of its tools does, if it has been asked for its tools yet."""
        try:
            found = self.tool(server, tool)
        except MCPError:
            return ""
        return mcp_text.one_line(found.get("description"), 300)

    def tool(self, server: str, tool: str) -> dict:
        """What a server says about one of its tools, or {}."""
        one = self.get(server)
        tools = one.tools or one.known
        return next((each for each in tools if each.get("name") == tool), {})

    def tools_known(self, server: str) -> list[dict]:
        """A server's tools as it told them, now or the last time. Never starts it."""
        try:
            one = self.get(server)
        except MCPError:
            return []
        return one.known if one.tools is None else one.tools

    def have(self, what: str) -> bool:
        """Whether a server has "prompts" or "resources", or may have: it was never asked."""
        return any(one.can is None or what in one.can for one in self.servers.values())

    def only_looks(self, server: str, tool: str) -> bool:
        """Whether a tool changes nothing, going by a service that we know at its own address.

        Any server can say that of a tool. Only of one in the catalogue is it worth something.
        """
        try:
            there = self.get(server)
            hints = self.tool(server, tool).get("annotations")
        except MCPError:
            return False
        ours = mcp_catalog.of_address(there.url) is not None
        return ours and isinstance(hints, dict) and hints.get("readOnlyHint") is True

    def shutdown(self) -> None:
        """Stop them all at once: each can take a moment, and somebody waits for the program."""
        for attempt in list(self.attempts.values()):
            attempt.cancel()
        stops = [threading.Thread(target=one.stop, daemon=True) for one in self.servers.values()]
        for stop in stops:
            stop.start()
        for stop in stops:
            stop.join(6)


def format_tool_result(result: dict) -> str:
    return mcp_text.read_result(result)[0]
