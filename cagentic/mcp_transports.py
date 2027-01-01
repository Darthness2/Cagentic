"""The two ways to an MCP server: a program on this computer, or an address on the web.

A link carries JSON messages and knows nothing of what they say. `send()` never waits. What comes
back goes to *hear*, and what will never come goes to *fail*, with the reason in words for the
person: under the id of the request, or under None when it is the end of all of them.

A program (`Program`):

- It is looked for where a terminal opened now would look (`processes.path_of_a_new_terminal`).
- npx is a batch file on Windows. Only cmd.exe runs those, and it reads the line before the batch
  file does: an `&` in an address started a second command (`through_cmd`).
- It can be deaf, chatty or dying. Writing to it has a thread of its own, both its outputs are
  always read, and the last lines are kept: "NOTION_TOKEN is not set" stands nowhere else.

An address (`Http`):

- Every message is a POST. The answer is JSON or a stream of events, whichever the server likes,
  and always UTF-8, which servers rarely say and `requests` took for Latin-1.
- Servers from before March 2025 answer over one long GET instead (`listen`).
- Each request has a `hang_up.Call` of its own, so that one can be given up and the rest go on.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import IO, Any
from urllib.parse import urljoin, urlsplit

import requests
import urllib3

from . import __version__, hang_up, loopback, mcp_auth, processes, web

_log = logging.getLogger(__name__)

Hear = Callable[[Any], None]
Fail = Callable[["str | None", "MCPError"], None]


class MCPError(RuntimeError):
    """What went wrong with a server, in words a person can act on."""

    status = 0  # what an address answered with, if that was it


class NeedsSignIn(MCPError):
    """The person has to sign in on the service's own page, for the first time or again."""


class SessionOver(MCPError):
    """The server was started anew and doesn't know us any more. The request wasn't looked at."""


# --------------------------------------------------------------------- a program ----

# How long it may take to end by itself once nobody talks to it any more.
_GOODBYE = 1.5

_COMES_WITH = {
    **dict.fromkeys(("npx", "npm", "node"), "Node.js, from nodejs.org"),
    **dict.fromkeys(("uvx", "uv"), "uv, from docs.astral.sh/uv"),
    **dict.fromkeys(("python", "python3", "py"), "Python, from python.org"),
    **dict.fromkeys(("bunx", "bun"), "Bun, from bun.sh"),
    "docker": "Docker Desktop, from docker.com",
    "deno": "Deno, from deno.com",
}


class Program:
    """A server that runs on this computer: one message a line, over its input and output."""

    def __init__(
        self, name: str, command: list[str], env: dict[str, str], cwd: str, hear: Hear, fail: Fail
    ) -> None:
        self.name = name
        self._hear, self._fail = hear, fail
        if cwd and not os.path.isdir(cwd):
            raise MCPError(f"{name} can't be started, because its folder {cwd} isn't there.")
        try:
            line, environment = _to_launch(command, env)
            self.proc = subprocess.Popen(
                line,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd or None,
                env=environment,
                **processes.own_group(),
            )
        except FileNotFoundError as exc:
            raise MCPError(f"{name} can't be started: {exc}") from None
        except (OSError, ValueError) as exc:
            _log.warning("mcp server '%s' could not be started", name, exc_info=True)
            why = getattr(exc, "strerror", None) or exc
            raise MCPError(f"{name} can't be started. The system says: {why}") from exc
        self.running = True
        self._closing = False
        self._said: deque[str] = deque(maxlen=60)
        self._outbox: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._stderr = self._thread(self._keep, self.proc.stderr)
        self._stdout = self._thread(self._read, self.proc.stdout)
        self._thread(self._write, self.proc.stdin)

    def _thread(self, work: Callable[..., None], pipe: Any) -> threading.Thread:
        thread = threading.Thread(target=work, args=(pipe,), daemon=True, name=f"mcp-{self.name}")
        thread.start()
        return thread

    def send(self, message: dict) -> None:
        # Escapes for everything but ASCII, so it doesn't matter in which code page it is read.
        self._outbox.put(json.dumps(message).encode() + b"\n")

    deliver = send  # they are written one after the other

    def drop(self, key: str) -> None:
        """Nobody waits for this answer any more. One that comes is passed over."""

    def _write(self, pipe: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):  # it has ended, which `_read` notices
            while (line := self._outbox.get()) is not None:
                pipe.write(line)
                pipe.flush()
        with contextlib.suppress(OSError, ValueError):
            pipe.close()

    def _read(self, pipe: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError), pipe:
            for line in pipe:
                message = _parsed(line)
                if isinstance(message, list) or "method" in message or "id" in message:
                    self._hear(message)
                else:  # a greeting, or its log: both belong on the other output
                    self._said.append(line.decode("utf-8", "replace"))
        self.running = False
        if self._closing:
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(1)
        self._stderr.join(1)
        self._fail(None, MCPError(self.last_words()))
        processes.kill_tree(self.proc)  # it can go on without an output, and with children

    def _keep(self, pipe: IO[bytes]) -> None:
        # All of it, always: a server whose log nobody reads stops at the 64th kilobyte.
        with contextlib.suppress(OSError, ValueError), pipe:
            for line in pipe:
                self._said.append(line[:2000].decode("utf-8", "replace"))

    def last_words(self) -> str:
        """What it said about its trouble, or ""."""
        return telling_line(list(self._said))

    def close(self) -> None:
        self._closing = True
        self._outbox.put(None)
        # It ends by itself when its input does, as a rule, and can still save something. Its
        # output tells: that stays open for as long as anything it has started is there.
        self._stdout.join(_GOODBYE)
        self.running = False
        processes.kill_tree(self.proc)


def _to_launch(command: list[str], own: dict[str, str]) -> tuple[list[str] | str, dict[str, str]]:
    env = processes.child_environment()
    for key, value in own.items():
        # Windows has PATH and Path as one name. A program that is given both picks either.
        env[key.upper() if os.name == "nt" else key] = value
    env["PATH"] = processes.path_of_a_new_terminal(env.get("PATH", ""))
    program, args = command[0], command[1:]
    found = shutil.which(program, path=env["PATH"])
    if found and not os.path.isabs(found) and not re.search(r"[\\/]", program):
        # Windows finds one in the folder we stand in first. At the terminal that is the project,
        # and its own npx.cmd is not the one that was meant.
        places = env["PATH"].split(os.pathsep)
        tries = (shutil.which(os.path.join(place, program)) for place in places if place)
        found = next((path for path in tries if path), None)
    if found is None:
        raise FileNotFoundError(_missing(program))
    if os.name == "nt" and found.lower().endswith((".cmd", ".bat")):
        return through_cmd(found, args, env.get("COMSPEC", "cmd.exe")), env
    return [found, *args], env


def _missing(program: str) -> str:
    if re.search(r"[\\/]", program):
        return f"there is no program {program}."
    about = f"{program} isn't installed on this computer."
    if comes_with := _COMES_WITH.get(program.lower().removesuffix(".exe").removesuffix(".cmd")):
        about += f" It comes with {comes_with}. Install that and try again."
    return about


_CMDS_OWN = re.compile(r'([()\][%!^"`<>&|;, *?])')


def through_cmd(program: str, args: list[str], cmd: str = "cmd.exe") -> str:
    """The command line that runs a batch file with exactly these arguments.

    The way npm's cross-spawn does it, which the other MCP clients go through.
    """

    def quoted(arg: str) -> str:
        if "\n" in arg or "\r" in arg:
            raise ValueError("an argument has a line break in it")  # cmd would stop reading there
        arg = re.sub(r'(\\*)"', r'\1\1\\"', arg)
        arg = re.sub(r"(\\+)$", r"\1\1", arg)
        return _CMDS_OWN.sub(r"^\1", f'"{arg}"')

    line = " ".join([_CMDS_OWN.sub(r"^\1", program), *map(quoted, args)])
    return f'"{cmd}" /d /s /c "{line}"'


# Which line of what a dying program printed says why, the clearest sign first.
_TELLING = (
    re.compile(r"^(?:\w+\.)*\w*(?:Error|Exception)\b[^:]*:\s*\S"),
    re.compile(r"^npm (?:error|ERR!) (?!code|errno|A complete|This is)\S+.*\s\S"),
    re.compile(
        r"\b(?:error|fatal|cannot|can't|could not|unable|failed|missing|required|must|denied|"
        r"refused|invalid|not (?:found|set|installed|recognized|running))\b",
        re.IGNORECASE,
    ),
)
_PLACE_IN_CODE = re.compile(r"\s+(?:at |File \")")


def telling_line(printed: list[str]) -> str:
    """The one line that says what the trouble is, out of a page of it."""
    lines = [
        " ".join(processes.readable(line.encode()).split())
        for line in printed
        if line.strip() and not _PLACE_IN_CODE.match(line)
    ]
    for sign in _TELLING:
        if found := [line for line in lines if sign.search(line)]:
            # Python puts what came of it last, Node.js first.
            line = found[-1] if any("Traceback (most recent" in one for one in lines) else found[0]
            break
    else:
        line = lines[-1] if lines else ""
    return line if len(line) <= 300 else line[:299] + "…"


# -------------------------------------------------------------------- an address ----

# To get through to it, and then between two pieces of what it sends. Whoever waits for an answer
# has a limit of its own and gives the request up; this one is for when nobody is left to do it.
_PATIENCE = (10.0, 900.0)
_TROUBLE = (requests.RequestException, urllib3.exceptions.HTTPError, OSError, ValueError)


class Http:
    """A server at an address."""

    def __init__(
        self,
        name: str,
        url: str,
        headers: dict[str, str],
        hear: Hear,
        fail: Fail,
        verify: Callable[[], bool] = lambda: True,
    ) -> None:
        self.name, self.url = name, url
        self.session_id: str | None = None
        self.protocol_version = ""
        self.running = True
        self._own_headers = headers
        # Unless its settings hold a key already.
        self.sign_in = None if headers else mcp_auth.SignIn(url, verify)
        self._hear, self._fail, self._verify = hear, fail, verify
        self._post_to = url
        self._session = requests.Session()  # for the cookies: some hosts find us again by one
        hang_up.listen(self._session)
        self._free: list[hang_up.Call] = []  # an open connection each
        self._busy: dict[str, hang_up.Call] = {}
        self._stream: hang_up.Call | None = None

    # ---- messages ----

    def send(self, message: dict) -> None:
        threading.Thread(
            target=self.deliver, args=(message,), daemon=True, name=f"mcp-{self.name}"
        ).start()

    def deliver(self, message: dict) -> None:
        """The same, but back only once the server has it."""
        key = str(message["id"]) if "method" in message and "id" in message else None
        call = self._line()
        if key is not None:
            self._busy[key] = call
        try:
            with hang_up.on(call):
                self._exchange(message, key)
            self._free.append(call)
        except (MCPError, *_TROUBLE) as exc:
            error = exc if isinstance(exc, MCPError) else MCPError(self._unreachable(exc))
            if key is None:
                _log.debug("mcp server '%s' didn't take a message: %s", self.name, error)
            elif not call.ended:  # by whoever gave the request up
                self._fail(key, error)
        finally:
            if key is not None:
                self._busy.pop(key, None)

    def drop(self, key: str) -> None:
        """Give up a request. The connection goes with it, so the server knows as well."""
        if call := self._busy.pop(key, None):
            call.hang_up()

    def _exchange(self, message: dict, key: str | None) -> None:
        # An answer can take as long as whoever waits for it lets it. To take note doesn't.
        patience = _PATIENCE if key is not None else (_PATIENCE[0], 30.0)
        response = self._ask("POST", self._post_to, json.dumps(message).encode(), patience)
        with contextlib.closing(response):
            if response.status_code >= 400:
                raise self._refusal(response)
            # Told at the first answer, and wanted with everything after that.
            self.session_id = response.headers.get("Mcp-Session-Id") or self.session_id
            answered = False
            kind = _kind(response)
            if kind == "text/event-stream":
                for _event, data in _events(_blocks(response)):
                    answered = self._take(data, key) or answered
                    if answered and key is not None:
                        break  # the server may leave the stream open
            elif kind == "text/html":
                raise self._no_mcp()
            elif response.status_code != 202 and (body := response.content.strip()):
                answered = self._take(body.decode("utf-8", "replace"), key)
        if key is not None and not answered and self._stream is None:
            raise MCPError(f"{self.name} closed the connection without an answer.")

    def _take(self, text: str, key: str | None = None) -> bool:
        """Pass on what the server sent. Whether the answer to *key* was in it."""
        message = _parsed(text)
        if not message:
            return False
        self._hear(message)
        return any(
            isinstance(one, dict) and "method" not in one and str(one.get("id")) == key
            for one in (message if isinstance(message, list) else [message])
        )

    def listen(self, seconds: float) -> None:
        """Talk the way servers did before March 2025.

        One GET stays open for all the answers, and the first thing it says is where the messages
        go.
        """
        call = self._stream = self._line()
        settled = threading.Event()
        problem: list[MCPError] = []

        def follow() -> None:
            end = MCPError(f"{self.name} closed the connection.")
            try:
                with (
                    hang_up.on(call),
                    contextlib.closing(self._ask("GET", self.url, None)) as response,
                ):
                    if response.status_code >= 400:
                        raise self._refusal(response)
                    if _kind(response) != "text/event-stream":
                        raise self._no_mcp()
                    for event, data in _events(_blocks(response)):
                        if event == "endpoint":
                            self._post_to = self._here(data)
                            settled.set()
                        else:
                            self._take(data)
            except (MCPError, *_TROUBLE) as exc:
                end = exc if isinstance(exc, MCPError) else MCPError(self._unreachable(exc))
            self.running = False
            problem.append(end)
            if not call.ended:
                self._fail(None, end)
            settled.set()

        threading.Thread(target=follow, daemon=True, name=f"mcp-{self.name}").start()
        if not settled.wait(seconds):
            raise MCPError(f"{self.name} doesn't answer.")
        if problem:
            raise problem[0]

    def close(self) -> None:
        self.running = False
        if self.session_id and self._stream is None:
            with contextlib.suppress(MCPError, *_TROUBLE), hang_up.on(call := self._line()):
                self._ask("DELETE", self.url, None, patience=2).close()
                self._free.append(call)
        for line in [*self._free, *self._busy.values(), self._stream]:
            if line is not None:
                line.hang_up()
        self._session.close()

    # ---- requests ----

    def _line(self) -> hang_up.Call:
        with contextlib.suppress(IndexError):
            return self._free.pop()
        return web.new_call(self._verify())

    def _ask(
        self, method: str, url: str, body: bytes | None, patience: Any = _PATIENCE
    ) -> requests.Response:
        """One request, and on to where a server on the same host sends it.

        `requests` would turn the POST into a GET on the way, and take a key in a header of its own
        along to whichever host it is sent to.
        """
        if method == "GET":
            patience = (_PATIENCE[0], None)  # silent for as long as there is nothing to say
        token, renewed = self.sign_in.token() if self.sign_in else "", False
        for _ in range(5):
            response = self._session.request(
                method,
                url,
                data=body,
                headers=self._headers(method, token),
                timeout=patience,
                verify=self._verify(),
                stream=True,
                allow_redirects=False,
            )
            if response.status_code == 401 and token and self.sign_in and not renewed:
                # It ran out early, or the other Cagentic on this computer has renewed it.
                renewed = True
                if another := self.sign_in.another(token):
                    response.close()
                    token = another
                    continue
            if not response.is_redirect:
                return response
            response.close()
            old, url = urlsplit(url), urljoin(url, response.headers["Location"])
            new = urlsplit(url)
            if new.hostname != old.hostname or (old.scheme, new.scheme) == ("https", "http"):
                raise MCPError(
                    f"{self.name} has moved to {new.hostname}. Change its address if you trust that."
                )
        raise MCPError(f"{self.name} sends us round in circles.")

    def _headers(self, method: str, token: str = "") -> dict[str, str]:
        headers = {
            # `requests` calls itself python-requests, which many sites keep out as a bot.
            "User-Agent": f"Cagentic/{__version__}",
            # The server chooses which of the two it answers with.
            "Accept": "application/json, text/event-stream",
        }
        if method == "POST":
            headers["Content-Type"] = "application/json"
        elif method == "GET":
            headers["Accept"] = "text/event-stream"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return {**headers, **self._own_headers}

    def _here(self, address: str) -> str:
        """Where messages go, which the server can't make another computer."""
        url = urljoin(self.url, address.strip())
        if urlsplit(url)[:2] != urlsplit(self.url)[:2]:
            raise MCPError(f"{self.name} wants its messages sent to another computer.")
        return url

    # ---- what went wrong ----

    def _unreachable(self, exc: Exception) -> str:
        place = urlsplit(self.url)
        if loopback.is_this_computer(place.hostname or "") and isinstance(
            exc, requests.ConnectionError
        ):
            return (
                f"{self.name} isn't running: nothing answers at {place.netloc.split('@')[-1]} on "
                "this computer. Start it first."
            )
        why = web.describe_request_error(exc, self.url).removeprefix("ERROR: ")
        return f"{self.name} can't be reached. {why[:1].upper()}{why[1:]}"

    def _no_mcp(self) -> MCPError:
        return MCPError(
            f"{self.name} answered with a web page. Its address should be the one for MCP, which "
            "often ends in /mcp or /sse."
        )

    def _refusal(self, response: requests.Response) -> MCPError:
        code, said = response.status_code, _said(response)
        if self.session_id and (code == 404 or (code == 400 and "session" in said.lower())):
            self.session_id = None
            return SessionOver(f"{self.name} was started anew.")
        quote = f' It says: "{said}"' if said else ""
        asks = response.headers.get("WWW-Authenticate") or ""
        if self.sign_in and (code == 401 or "insufficient_scope" in asks):
            if code == 401 and not asks.lower().startswith("bearer"):
                about = (
                    f'{self.name} wants a key. Put it into its settings as "headers": '
                    '{"Authorization": "Bearer …"}. If it has a page to sign in on, press Sign in.'
                )
            else:
                again = " again" if self.sign_in.last else ""
                about = (
                    f"{self.name} wants you to sign in{again}: Settings > Connections in the app, "
                    f"/mcp connect {self.name} in the terminal."
                )
            error: MCPError = NeedsSignIn(about)
            error.status = code
            return error
        if code == 403 and self.sign_in and self.sign_in.last:
            about = f"{self.name} doesn't let your account do that.{quote}"
        elif code in (401, 403):
            about = f'{self.name} doesn\'t accept the key under its "headers".{quote}'
        elif code == 404:
            about = f"{self.name} has nothing at this address (404).{quote}"
        elif code == 429:
            about = f"{self.name} gets too many requests. Try again in a while.{quote}"
        elif code >= 500:
            about = f"{self.name} has a problem of its own (error {code}).{quote}"
        else:
            about = f"{self.name} refused the request (error {code}).{quote}"
        error = MCPError(about)
        error.status = code
        return error


def _kind(response: requests.Response) -> str:
    return (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()


def _parsed(text: "str | bytes") -> Any:
    """The JSON in it, or {} if that isn't what it is."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    try:
        message = json.loads(text.strip().removeprefix("\ufeff"))
    except ValueError:
        return {}
    return message if isinstance(message, (dict, list)) else {}


def _blocks(response: requests.Response) -> Iterator[bytes]:
    """The body as it arrives. `requests` waits for a full block of it, or for the end."""
    read = getattr(response.raw, "read1", None)
    if read is None:  # an older urllib3
        yield from response.iter_content(1)
        return
    while block := read(65_536, decode_content=True):
        yield block


def _events(blocks: Iterable[bytes]) -> Iterator[tuple[str, str]]:
    """(kind, data) of every server-sent event, as soon as it is complete."""
    rest, kind, data = b"", "", []
    for block in itertools.chain(blocks, (b"\n\n",)):  # the end completes the last one, too
        *lines, rest = (rest + block).split(b"\n")
        for raw in lines:
            line = raw.rstrip(b"\r").decode("utf-8", "replace")
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
            elif field == "event":
                kind = value.strip()
            elif not line:
                if data:
                    yield kind, "\n".join(data)
                kind, data = "", []


def _said(response: requests.Response) -> str:
    """What an answer that is an error says about it, in one line."""
    try:
        text = next(response.iter_content(4000), b"").decode("utf-8", "replace").strip()
    except _TROUBLE:
        return ""
    body = _parsed(text)
    if isinstance(body, dict) and body:
        inner = body.get("error")
        inner = inner if isinstance(inner, dict) else {}
        words = (inner.get("message"), *(body.get(k) for k in _ERROR_KEYS))
        text = next((word for word in words if isinstance(word, str) and word.strip()), "")
    elif text.startswith("<"):
        return ""
    text = " ".join(text.split())
    return text if len(text) <= 200 else text[:199] + "…"


_ERROR_KEYS = ("error_description", "message", "detail", "error")
