"""MCP servers as they are: slow, chatty, dying, restarted, behind a sign-in, or not even there.

Each case is something a person ran into and could read only as "timeout waiting for 'initialize'",
"HTTP 400" or a page of urllib3. The servers are real ones, a program and an address, that do one
odd thing each when they are told to.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from cagentic import mcp_client, mcp_transports, processes
from cagentic.mcp_client import (
    MCPError,
    MCPManager,
    MCPServer,
    Stopped,
    format_tool_result,
)
from cagentic.state import AppState
from cagentic.steps import told
from cagentic.tools import ToolContext, dispatch

PROGRAM = r"""
import json, os, subprocess, sys, time

how, log = sys.argv[1], open(sys.argv[2], "a", encoding="utf-8", buffering=1)
log.write(f"started {os.getpid()}\n")


def send(message):
    sys.stdout.buffer.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def read():
    line = sys.stdin.buffer.readline()
    if not line:
        if how == "waits for its child":
            child.wait()
        sys.exit(0)
    log.write(line.decode("utf-8"))
    return json.loads(line)


if how == "dies":
    sys.exit("Error: the key " + os.environ.get("NOTION_TOKEN", "") + " is not valid")
if how == "slow":
    time.sleep(1.0)
if how == "greets":
    print("Welcome!\n\nlistening on stdio", flush=True)
if how == "deaf":
    time.sleep(3600)
if how.endswith(" its child"):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    log.write(f"child {child.pid}\n")
while True:
    asked = read()
    if "id" not in asked:
        continue
    method, answer = asked["method"], {"jsonrpc": "2.0", "id": asked["id"], "result": {}}
    if method == "initialize":
        answer["result"] = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif method == "tools/list" and how == "asks first":
        send({"jsonrpc": "2.0", "id": "from the server", "method": "ping"})
        while read().get("id") != "from the server":
            pass
        answer["result"] = {"tools": [{"name": "one"}]}
    elif method == "tools/list":
        at = int(asked["params"].get("cursor") or 0)
        answer["result"] = {"tools": [{"name": f"tool{n}"} for n in range(at, at + 50)]}
        if at < 100:
            answer["result"]["nextCursor"] = str(at + 50)
    elif method == "tools/call" and how == "dies at work":
        sys.exit("Traceback (most recent call last):\n  File \"x.py\", line 3\nValueError: no disk")
    elif method == "tools/call" and how == "hangs":
        read()
        continue
    elif method == "tools/call" and how == "takes its time":
        for step in range(8):
            time.sleep(0.2)
            token = asked["params"]["_meta"]["progressToken"]
            about = {"progressToken": token, "progress": step}
            send({"jsonrpc": "2.0", "method": "notifications/progress", "params": about})
        answer["result"] = {"content": [{"type": "text", "text": "done"}]}
    elif method == "tools/call":
        if how == "thinks first":
            time.sleep(0.6)
        said = "başlık: " + json.dumps(asked["params"]["arguments"], ensure_ascii=False)
        answer["result"] = {"content": [{"type": "text", "text": said}]}
    send(answer)
"""


@pytest.fixture()
def program(tmp_path):
    """program("slow") → (the server, the file in which it notes what it is told)."""
    made: list[MCPServer] = []
    script = tmp_path / "server.py"
    script.write_text(PROGRAM, encoding="utf-8")

    def make(how: str, **settings) -> tuple[MCPServer, "Log"]:
        log = Log(tmp_path / f"{how}.log")
        command = [sys.executable, str(script), how, str(log.path)]
        made.append(MCPServer(name="notes", command=command, **settings))
        return made[-1], log

    yield make
    for server in made:
        server.stop()


class Log:
    def __init__(self, path):
        self.path = path

    def lines(self) -> list[str]:
        return self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []

    def started(self) -> int:
        return sum(line.startswith("started") for line in self.lines())

    def wait_for(self, text: str) -> str:
        until = time.monotonic() + 10
        while time.monotonic() < until:
            for line in self.lines():
                if text in line:
                    return line
            time.sleep(0.02)
        raise AssertionError(f"{text!r} never came: {self.lines()}")


def alive(pid: int) -> bool:
    if os.name == "nt":
        listed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        )
        return str(pid) in listed.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # One that is dead still has its number until it is collected, and nobody waits for that here.
    listed = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(listed.stdout.strip()) and not listed.stdout.lstrip().startswith("Z")


def after(seconds: float):
    """A Stop button that is pressed after *seconds*."""
    until = time.monotonic() + seconds
    return lambda: time.monotonic() > until


# -------------------------------------------------------------- starting it ----


def test_stop_leaves_the_wait_for_a_start_and_the_start_goes_on(program):
    """The first `npx -y …` takes a minute to fetch the server. Stop did nothing meanwhile, and
    the fetching was given up after twenty seconds, to begin again with the next message."""
    server, log = program("slow")
    began = time.monotonic()
    with pytest.raises(Stopped):
        server.list_tools(stopping=after(0.2))
    assert time.monotonic() - began < 0.8
    assert server.starting
    assert len(server.list_tools()) == 150
    assert log.started() == 1


def test_everybody_who_needs_a_server_waits_for_one_start(program):
    server, log = program("slow")
    found: list[int] = []
    others = [
        threading.Thread(target=lambda: found.append(len(server.list_tools()))) for _ in range(4)
    ]
    for other in others:
        other.start()
    for other in others:
        other.join(20)
    assert found == [150] * 4 and log.started() == 1


def test_a_server_that_ends_at_once_says_why_and_keeps_its_key(program):
    """It took twenty seconds to say "timeout waiting for 'initialize'", without the reason."""
    key = "ntn_0123456789abcdef"
    server, _log = program("dies", env={"NOTION_TOKEN": key})
    began = time.monotonic()
    with pytest.raises(MCPError) as error:
        server.start()
    assert time.monotonic() - began < 5
    assert str(error.value) == (
        "notes stopped right after it was started. It said: Error: the key •••• is not valid"
    )
    assert server.problem == str(error.value)


def test_a_server_that_never_answers_is_given_up_and_ended(program, monkeypatch):
    monkeypatch.setattr(mcp_client, "START_SECONDS", 1.0)
    server, log = program("deaf")
    with pytest.raises(MCPError, match="didn't answer within 1 second"):
        server.start()
    assert not alive(int(log.wait_for("started").split()[1]))


def test_a_program_that_isnt_there_is_named_with_where_to_get_it(monkeypatch):
    """It was "[Errno 2] No such file or directory: 'npx'", on Windows "[WinError 2]" alone."""
    monkeypatch.setattr(processes, "_places_of_a_new_terminal", lambda: [])
    server = MCPServer(name="notion", command=["npx", "-y", "x"], env={"PATH": "nowhere"})
    with pytest.raises(MCPError) as error:
        server.list_tools()
    assert str(error.value) == (
        "notion can't be started: npx isn't installed on this computer. It comes with Node.js, "
        "from nodejs.org. Install that and try again."
    )


@pytest.mark.skipif(os.name == "nt", reason="the file would have to be an .exe")
def test_a_program_that_only_a_new_terminal_would_find_is_found(program, monkeypatch, tmp_path):
    """An app that was started before Node.js was installed, or from the Dock of a Mac, has a PATH
    without it."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "my-npx").symlink_to(sys.executable)
    monkeypatch.setattr(processes, "_places_of_a_new_terminal", lambda: [str(folder)])
    server, _log = program("plain")
    server.command[0] = "my-npx"
    assert len(server.list_tools()) == 150


def test_a_folder_that_isnt_there_is_not_a_missing_program(program, tmp_path):
    server, _log = program("plain", cwd=str(tmp_path / "gone"))
    with pytest.raises(MCPError, match="its folder .+gone isn't there"):
        server.start()


# -------------------------------------------------------------- talking to it ----


def test_a_greeting_and_other_letters_do_no_harm(program):
    server, _log = program("greets")
    said = format_tool_result(server.call_tool("x", {"q": "şğı 😀"}))
    assert said == 'başlık: {"q": "şğı 😀"}'


def test_every_page_of_the_tools_is_read(program):
    server, _log = program("plain")
    assert [tool["name"] for tool in server.list_tools()] == [f"tool{n}" for n in range(150)]


def test_a_server_may_ask_something_first(program):
    """A `ping` wasn't answered, so a server that wanted to know whether we are there waited, and
    so did we."""
    server, log = program("asks first")
    assert [tool["name"] for tool in server.list_tools()] == ["one"]
    assert json.loads(log.wait_for('"from the server"'))["result"] == {}


def test_stop_ends_a_call_and_tells_the_server(program):
    server, log = program("hangs")
    server.start()
    began = time.monotonic()
    with pytest.raises(Stopped):
        server.call_tool("x", {}, stopping=after(0.2))
    assert time.monotonic() - began < 2
    told = json.loads(log.wait_for("notifications/cancelled"))
    call = json.loads(log.wait_for("tools/call"))
    assert told["params"]["requestId"] == call["id"]


def test_a_call_that_takes_too_long_is_given_up(program, monkeypatch):
    monkeypatch.setattr(mcp_client, "CALL_SECONDS", 0.5)
    server, log = program("hangs")
    with pytest.raises(MCPError, match="It may have done what it was asked anyway"):
        server.call_tool("x", {})
    log.wait_for("notifications/cancelled")


def test_a_server_that_says_how_far_it_is_gets_the_time_it_needs(program, monkeypatch):
    monkeypatch.setattr(mcp_client, "CALL_SECONDS", 0.8)
    server, _log = program("takes its time")
    assert format_tool_result(server.call_tool("x", {})) == "done"


def test_a_call_goes_on_after_the_computer_has_slept(program, monkeypatch):
    # Windows counts the hours in which the lid was closed: "notes didn't answer within 5 minutes",
    # as soon as it was opened.
    slept, awake = [0.0], time.monotonic
    clock = SimpleNamespace(monotonic=lambda: awake() + slept[0])
    monkeypatch.setattr(mcp_client, "time", clock)
    server, log = program("thinks first")
    server.start()
    lid = threading.Thread(target=lambda: log.wait_for("tools/call") and slept.insert(0, 8 * 3600))
    lid.start()
    assert format_tool_result(server.call_tool("x", {})) == "başlık: {}"
    lid.join()
    assert slept[0]


def test_a_server_that_dies_at_work_says_why_and_comes_back(program):
    server, log = program("dies at work")
    server.start()
    with pytest.raises(MCPError) as error:
        server.call_tool("x", {})
    assert str(error.value) == ("notes stopped while it was at work. It said: ValueError: no disk")
    assert len(server.list_tools()) == 150  # the next question starts it again
    assert log.started() == 2


@pytest.mark.parametrize(
    "how",
    [
        "waits for its child",  # npx
        pytest.param(
            "forgets its child",
            marks=pytest.mark.skipif(os.name == "nt", reason="stays there, see kill_tree"),
        ),
    ],
)
def test_nothing_stays_behind(program, how):
    server, log = program(how)
    server.start()
    pids = [int(log.wait_for(who).split()[1]) for who in ("started", "child")]
    assert all(map(alive, pids))
    server.stop()
    until = time.monotonic() + 5  # Windows ends them after it has said so
    while any(map(alive, pids)) and time.monotonic() < until:
        time.sleep(0.05)
    assert not any(map(alive, pids))


# ------------------------------------------------------------------- at an address ----


class Site:
    """An MCP server at an address that does one odd thing."""

    def __init__(self, how: str) -> None:
        self.how = how
        self.seen: list[tuple[str, str, dict, dict]] = []
        self.sessions: set[str] = set()
        self.streams: list[queue.Queue] = []
        site = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def reply(self, code: int, body: str = "", kind="application/json", **headers):
                data = body.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(data)

            def stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

            def event(self, text: str):
                self.wfile.write(text.encode("utf-8"))
                self.wfile.flush()

            def note(self, body: dict | None = None):
                site.seen.append((self.command, self.path, dict(self.headers), body or {}))

            def do_DELETE(self):
                self.note()
                self.reply(200)

            def do_GET(self):
                self.note()
                if site.how != "old" or self.path != "/mcp":
                    return self.reply(405)
                site.streams.append(queue.Queue())
                self.stream()
                self.event("event: endpoint\r\ndata: /messages?session=1\r\n\r\n")
                with contextlib.suppress(OSError):
                    while (message := site.streams[-1].get()) is not None:
                        # Over several lines, as the format allows.
                        lines = json.dumps(message, ensure_ascii=False, indent=1).split("\n")
                        self.event("".join(f"data: {line}\n" for line in lines) + "\n")

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                asked = json.loads(self.rfile.read(size) or b"{}")
                self.note(asked)
                method = asked.get("method")
                if site.how == "needs a key" and self.headers.get("X-Key") != "right-key-123":
                    body = {"error": f"unknown key {self.headers.get('X-Key')}"}
                    return self.reply(401, json.dumps(body))
                if site.how == "web page":
                    return self.reply(200, "<html><body>Hello</body></html>", "text/html")
                if site.how == "moved" and self.path == "/mcp":
                    return self.reply(301, Location="/new")
                if site.how == "moved away":
                    return self.reply(307, Location=f"http://localhost:{site.port}/mcp")
                if site.how == "old":
                    if self.path == "/mcp":
                        return self.reply(405)
                    self.reply(202, "Accepted", "text/plain")
                    if "id" in asked:
                        site.streams[-1].put(site.answer(asked))
                    return None
                if method == "initialize":
                    session = f"s{len(site.sessions) + len(site.seen)}"
                    site.sessions.add(session)
                    return self.reply(200, json.dumps(site.answer(asked)), Mcp_Session_Id=session)
                if (
                    site.how == "forgets"
                    and self.headers.get("Mcp-Session-Id") not in site.sessions
                ):
                    # What the examples of the official kit answer. Others say 404.
                    said = {"code": -32000, "message": "Bad Request: No valid session ID provided"}
                    return self.reply(400, json.dumps({"jsonrpc": "2.0", "error": said}))
                if "id" not in asked:
                    return self.reply(202)
                if site.how == "hangs" and method == "tools/call":
                    self.stream()
                    with contextlib.suppress(OSError):
                        while True:
                            self.event(": still here\n\n")
                            time.sleep(0.05)
                    site.hung_up.set()
                    return None
                self.stream()
                return self.event(f"event: message\ndata: {json_line(site.answer(asked))}\n\n")

        self.hung_up = threading.Event()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.handle_error = lambda *_args: None  # a client that hangs up is no surprise
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    @staticmethod
    def answer(asked: dict) -> dict:
        results = {
            "initialize": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}},
            "tools/list": {"tools": [{"name": "ara", "description": "Notlarda ara: şğı"}]},
            "tools/call": {"content": [{"type": "text", "text": "şeftali 😀"}]},
        }
        return {"jsonrpc": "2.0", "id": asked["id"], "result": results[asked["method"]]}

    def close(self) -> None:
        for stream in self.streams:
            stream.put(None)
        self.httpd.shutdown()
        self.httpd.server_close()


def json_line(message: dict) -> str:
    return json.dumps(message, ensure_ascii=False)


@pytest.fixture()
def site():
    made: list = []

    def make(how: str, **settings) -> tuple[MCPServer, Site]:
        place = Site(how)
        server = MCPServer(name="notes", url=place.url, **settings)
        made.extend((server.stop, place.close))
        return server, place

    yield make
    for end in made:
        end()


def said(server: MCPServer) -> str:
    return format_tool_result(server.call_tool("ara", {"q": "x"}))


def test_an_answer_that_names_no_encoding_is_read_as_what_it_is(site):
    """Turkish came out as "Åeftali": a stream doesn't say that it is UTF-8, it always is."""
    server, _place = site("plain")
    assert said(server) == "şeftali 😀"


def test_a_server_that_was_started_anew_is_met_anew(site):
    """After a restart of the server every call failed with "HTTP 400", until Cagentic was
    restarted as well."""
    server, place = site("forgets")
    assert said(server) == "şeftali 😀"
    place.sessions.clear()
    assert said(server) == "şeftali 😀"


def test_a_server_is_told_when_we_leave(site):
    server, place = site("plain")
    server.start()
    session = next(iter(place.sessions))
    server.stop()
    method, _path, headers, _body = place.seen[-1]
    assert (method, headers["Mcp-Session-Id"]) == ("DELETE", session)


@pytest.mark.parametrize("sse", [True, False])
def test_the_older_way_works_too(site, sse):
    """Servers from before March 2025 answered "HTTP 405"."""
    server, place = site("old", sse=sse)
    assert said(server) == "şeftali 😀"
    assert place.seen[-1][1] == "/messages?session=1"


def test_a_stream_that_breaks_off_is_opened_again(site):
    server, place = site("old")
    assert said(server) == "şeftali 😀"
    place.streams[-1].put(None)
    until = time.monotonic() + 5
    while server.running and time.monotonic() < until:
        time.sleep(0.02)
    assert said(server) == "şeftali 😀"
    assert len(place.streams) == 2


def test_stop_ends_a_call_over_the_web(site):
    server, place = site("hangs")
    server.start()
    with pytest.raises(Stopped):
        server.call_tool("ara", {}, stopping=after(0.2))
    assert place.hung_up.wait(5)
    until = time.monotonic() + 5
    while not any(b.get("method") == "notifications/cancelled" for *_, b in place.seen):
        assert time.monotonic() < until
        time.sleep(0.02)


def test_a_server_that_wants_a_key_says_where_it_goes(site):
    server, _place = site("needs a key")
    with pytest.raises(MCPError, match='notes wants a key. Put it into its settings as "headers"'):
        server.start()


def test_a_wrong_key_is_not_repeated(site):
    server, _place = site("needs a key", headers={"X-Key": "wrong-key-456"})
    with pytest.raises(MCPError) as error:
        server.start()
    assert "doesn't accept the key" in str(error.value)
    assert "wrong-key-456" not in str(error.value) and "••••" in str(error.value)


def test_a_web_page_is_not_an_mcp_server(site):
    server, _place = site("web page")
    with pytest.raises(MCPError, match="answered with a web page"):
        server.start()


def test_a_server_that_moved_on_its_own_host_is_followed(site):
    """`requests` makes a GET of a POST that is sent elsewhere, which can't work."""
    server, place = site("moved")
    assert said(server) == "şeftali 😀"
    assert {path for method, path, *_ in place.seen if method == "POST"} == {"/mcp", "/new"}


def test_a_key_isnt_taken_along_to_another_computer(site):
    server, place = site("moved away", headers={"X-Key": "right-key-123"})
    with pytest.raises(MCPError, match="notes has moved to localhost"):
        server.start()
    assert len(place.seen) == 1


def test_a_server_that_isnt_running_is_said_to_be_that(site):
    server, place = site("plain")
    place.close()
    with pytest.raises(MCPError) as error:
        server.start()
    assert str(error.value) == (
        f"notes isn't running: nothing answers at 127.0.0.1:{place.port} on this computer. "
        "Start it first."
    )


# ----------------------------------------------------------------------- on Windows ----


def test_a_batch_file_gets_its_arguments_unread():
    """cmd.exe reads the line first. An `&` in an address began a second command there."""
    line = mcp_transports.through_cmd(
        r"C:\Program Files\nodejs\npx.CMD",
        ["-y", "https://x.example/mcp?a=1&b=%TEMP%", 'say "hi"\\'],
    )
    assert line == (
        '"cmd.exe" /d /s /c "C:\\Program^ Files\\nodejs\\npx.CMD ^"-y^" '
        '^"https://x.example/mcp^?a=1^&b=^%TEMP^%^" ^"say^ \\^"hi\\^"\\\\^""'
    )
    with pytest.raises(ValueError):
        mcp_transports.through_cmd("npx.cmd", ["a\nb"])


@pytest.mark.skipif(os.name != "nt", reason="batch files are run by Windows")
def test_a_server_that_a_batch_file_starts_works(program, tmp_path):
    server, _log = program("plain")
    folder = tmp_path / "my npx & co"
    folder.mkdir()
    (folder / "npx.cmd").write_text(f'@echo off\r\n"{sys.executable}" %*\r\n')
    server.command[0] = str(folder / "npx")
    assert format_tool_result(server.call_tool("x", {"q": "ş"})) == 'başlık: {"q": "ş"}'


# ----------------------------------------------------------------------- its last words ----


@pytest.mark.parametrize(
    "printed, telling",
    [
        (
            "/app/index.js:12\n    throw new Error('x')\n    ^\n\nError: NOTION_TOKEN is not set\n"
            "    at Object.<anonymous> (/app/index.js:12:11)\n\nNode.js v22.1.0",
            "Error: NOTION_TOKEN is not set",
        ),
        (
            "npm error code E404\nnpm error 404 Not Found - GET https://registry.npmjs.org/x\n"
            "npm error A complete log of this run can be found in: /home/me/x.log",
            "npm error 404 Not Found - GET https://registry.npmjs.org/x",
        ),
        (
            'Traceback (most recent call last):\n  File "a.py", line 1, in <module>\n'
            "KeyError: 'A'\n\nDuring handling of the above exception, another exception occurred:\n"
            "ModuleNotFoundError: No module named 'mcp'",
            "ModuleNotFoundError: No module named 'mcp'",
        ),
        (
            "\x1b[31mCannot connect to the Docker daemon. Is the docker daemon running?\x1b[0m\n"
            "See 'docker run --help'.",
            "Cannot connect to the Docker daemon. Is the docker daemon running?",
        ),
        ("bye", "bye"),
        ("", ""),
    ],
)
def test_the_line_that_says_why_is_found(printed, telling):
    assert mcp_transports.telling_line(printed.splitlines()) == telling


# --------------------------------------------------------------------- as a tool ----


def test_a_stopped_call_reads_the_same_in_a_reopened_chat(program, tmp_path):
    """Live it said "Stopped", and "Couldn't use … Stopped by the user" once the chat was opened
    again."""
    server, _log = program("hangs")
    manager = MCPManager({})
    manager.servers["notes"] = server
    server.start()
    state = AppState(workspace=tmp_path, home=tmp_path, mcp=manager)
    engine = SimpleNamespace(stopping=after(0.2), config={})
    ctx = ToolContext(root=tmp_path, state=state, engine=engine)
    call = {"server": "notes", "tool": "tool1", "arguments": {}}
    step = told("mcp_call", call, dispatch("mcp_call", call, ctx), "notes/tool1")
    assert (step["step"], step["outcome"]) == ("Use a connected tool", "Stopped")
