"""MCP over stdio and Streamable HTTP.

The client spoke stdio only and pinned itself to protocol revision 2024-11-05,
which ruled out every hosted MCP server: a hosted server has no command line to
launch, so there was nothing for a subprocess transport to do.

These run real servers — a subprocess for stdio, a threaded HTTPServer for HTTP
— because the things worth testing are the wire details a mock would simply
assert back at itself: that the session id is echoed on later calls, that a
JSON body and an SSE stream are both accepted for the same request, and that a
server which refuses the newer revision gets offered the older one.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cagentic import config as settings
from cagentic import mcp_config
from cagentic.mcp_client import (
    FALLBACK_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    MCPError,
    MCPManager,
    MCPServer,
    format_tool_result,
)

RESULTS = {
    "tools/list": {"tools": [{"name": "echo", "description": "echo it"}]},
    "tools/call": {"content": [{"type": "text", "text": "echoed!"}]},
    "resources/list": {"resources": [{"uri": "file://x", "name": "x"}]},
    "prompts/list": {"prompts": [{"name": "review", "description": "review code"}]},
    "prompts/get": {"messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}]},
}


class FakeServer:
    """A Streamable HTTP MCP server, configurable per test."""

    def __init__(self, *, sse: bool = False, oldest_only: bool = False, session: str = "sess-1"):
        self.sse = sse
        self.oldest_only = oldest_only
        self.session = session
        self.seen: list[dict] = []
        self.versions_asked: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _body(self, payload: str, content_type: str, extra: dict | None = None):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                if content_type != "text/event-stream":
                    self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload.encode())
                self.wfile.flush()

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
                request = json.loads(raw or b"{}")
                outer.seen.append(dict(self.headers))
                req_id = request.get("id")
                if req_id is None:
                    self.send_response(202)
                    self.end_headers()
                    return

                method = request["method"]
                if method == "initialize":
                    asked = request["params"]["protocolVersion"]
                    outer.versions_asked.append(asked)
                    if outer.oldest_only and asked != FALLBACK_PROTOCOL_VERSION:
                        self._body(
                            json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": {"code": -32602, "message": "unsupported version"},
                                }
                            ),
                            "application/json",
                        )
                        return
                    agreed = FALLBACK_PROTOCOL_VERSION if outer.oldest_only else asked
                    result = {
                        "protocolVersion": agreed,
                        "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                    }
                    self._body(
                        json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}),
                        "application/json",
                        {"Mcp-Session-Id": outer.session} if outer.session else None,
                    )
                    return

                message = json.dumps(
                    {"jsonrpc": "2.0", "id": req_id, "result": RESULTS.get(method, {})}
                )
                if outer.sse:
                    # A server-initiated frame first: the client must skip past
                    # anything that is not the answer to its own id.
                    self._body(
                        'data: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
                        f"data: {message}\n\n",
                        "text/event-stream",
                    )
                else:
                    self._body(message, "application/json")

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def http_server():
    made: list[FakeServer] = []

    def make(**kw) -> FakeServer:
        server = FakeServer(**kw)
        made.append(server)
        return server

    yield make
    for server in made:
        server.close()


STDIO_SCRIPT = """
import json, sys
for line in sys.stdin:
    try:
        req = json.loads(line)
    except Exception:
        continue
    if req.get("id") is None:
        continue
    results = {
        "initialize": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}},
        "tools/list": {"tools": [{"name": "ping"}]},
        "tools/call": {"content": [{"type": "text", "text": "pong"}]},
    }
    sys.stdout.write(
        json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": results.get(req["method"], {})})
        + "\\n"
    )
    sys.stdout.flush()
"""


@pytest.fixture()
def stdio_server(tmp_path):
    path = tmp_path / "server.py"
    path.write_text(STDIO_SCRIPT)
    server = MCPServer(name="local", command=[sys.executable, str(path)])
    yield server
    server.stop()


# ------------------------------------------------------------------ stdio --


def test_stdio_still_works(stdio_server):
    """The transport split must not have cost the one that already worked."""
    stdio_server.start()
    assert stdio_server.transport == "stdio"
    assert [t["name"] for t in stdio_server.list_tools()] == ["ping"]
    assert format_tool_result(stdio_server.call_tool("ping", {})) == "pong"


def test_stdio_negotiates_down_to_what_the_server_speaks(stdio_server):
    stdio_server.start()
    assert stdio_server._protocol_version == "2024-11-05"


# ------------------------------------------------------------------- http --


def test_http_completes_the_handshake(http_server):
    server = MCPServer(name="hosted", url=http_server().url)
    server.start()
    try:
        assert server.transport == "http"
        assert server._protocol_version == PROTOCOL_VERSION
    finally:
        server.stop()


def test_the_session_id_is_captured_and_echoed(http_server):
    """A stateful server treats a call without its session id as a new,
    uninitialised client and rejects it."""
    fake = http_server()
    server = MCPServer(name="hosted", url=fake.url)
    server.start()
    try:
        server.list_tools()
        assert fake.seen[-1].get("Mcp-Session-Id") == "sess-1"
        assert fake.seen[-1].get("MCP-Protocol-Version") == PROTOCOL_VERSION
    finally:
        server.stop()


@pytest.mark.parametrize("sse", [False, True], ids=["json-body", "sse-stream"])
def test_both_response_shapes_are_accepted(http_server, sse):
    """The server picks per request, so the client reads Content-Type rather
    than assuming one."""
    server = MCPServer(name="hosted", url=http_server(sse=sse).url)
    server.start()
    try:
        assert [t["name"] for t in server.list_tools()] == ["echo"]
        assert format_tool_result(server.call_tool("echo", {"m": "hi"})) == "echoed!"
        assert [r["uri"] for r in server.list_resources()] == ["file://x"]
    finally:
        server.stop()


def test_an_sse_stream_skips_server_initiated_messages(http_server):
    # The fake emits a notifications/progress frame before the real answer.
    server = MCPServer(name="hosted", url=http_server(sse=True).url)
    server.start()
    try:
        assert [t["name"] for t in server.list_tools()] == ["echo"]
    finally:
        server.stop()


def test_a_server_without_a_session_id_still_works(http_server):
    server = MCPServer(name="hosted", url=http_server(session="").url)
    server.start()
    try:
        assert server._http.session_id is None
        assert server.list_tools()
    finally:
        server.stop()


def test_an_old_server_gets_offered_the_old_revision(http_server):
    """Asking for a newer revision must not lock out servers that predate it."""
    fake = http_server(oldest_only=True)
    server = MCPServer(name="old", url=fake.url)
    server.start()
    try:
        assert fake.versions_asked == [PROTOCOL_VERSION, FALLBACK_PROTOCOL_VERSION]
        assert server._protocol_version == FALLBACK_PROTOCOL_VERSION
        assert server.list_tools()
    finally:
        server.stop()


def test_an_unreachable_server_fails_cleanly():
    server = MCPServer(name="dead", url="http://127.0.0.1:9/mcp")
    with pytest.raises(MCPError):
        server.start()


def test_stopping_releases_the_session(http_server):
    server = MCPServer(name="hosted", url=http_server().url)
    server.start()
    assert server._http is not None
    server.stop()
    assert server._http is None


# ---------------------------------------------------------------- prompts --


def test_prompts_are_reachable(http_server):
    server = MCPServer(name="hosted", url=http_server().url)
    server.start()
    try:
        assert [p["name"] for p in server.list_prompts()] == ["review"]
        assert server.get_prompt("review")["messages"]
    finally:
        server.stop()


def test_a_server_without_prompts_reports_none_rather_than_failing(stdio_server):
    """Its capabilities name tools only, so "what prompts does this have" has
    an honest answer, and it is not an error."""
    stdio_server.start()
    assert stdio_server.list_prompts() == []


# ----------------------------------------------------------------- config --


def test_a_url_server_is_configured_without_a_command():
    manager = MCPManager({"mcp": {"servers": {"hosted": {"url": "https://example.com/mcp"}}}})
    assert manager.servers["hosted"].transport == "http"


def test_headers_are_carried_through():
    manager = MCPManager(
        {
            "mcp": {
                "servers": {
                    "hosted": {
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer x"},
                    }
                }
            }
        }
    )
    assert manager.servers["hosted"].headers["Authorization"] == "Bearer x"


@pytest.mark.parametrize("url", ["ftp://nope", "file:///etc/passwd", "notaurl"])
def test_a_non_http_url_is_refused(url):
    """Handing an arbitrary scheme to the HTTP stack is not a guess worth
    making — it is a config mistake, and a silent one is worse."""
    manager = MCPManager({"mcp": {"servers": {"bad": {"url": url}}}})
    assert "bad" not in manager.servers


def test_stdio_and_http_servers_coexist():
    manager = MCPManager(
        {
            "mcp": {
                "servers": {
                    "local": {"command": ["some-server"]},
                    "hosted": {"url": "https://example.com/mcp"},
                }
            }
        }
    )
    assert manager.servers["local"].transport == "stdio"
    assert manager.servers["hosted"].transport == "http"


def servers(block: dict) -> dict[str, MCPServer]:
    manager = MCPManager(block)
    assert manager.problems == {}
    return manager.servers


NOTION = {
    "command": "npx",
    "args": ["-y", "@notionhq/notion-mcp-server"],
    "env": {"NOTION_TOKEN": "secret_x"},
}


@pytest.mark.parametrize(
    "block",
    [
        {"mcpServers": {"notion": NOTION}},  # Claude Desktop, Cursor, and most servers' own pages
        {"mcp": {"mcpServers": {"notion": NOTION}}},
        {"mcp": {"servers": {"notion": NOTION}}},
        {"mcp": {"servers": {"mcpServers": {"notion": NOTION}}}},  # the block pasted into ours
    ],
)
def test_the_block_from_a_servers_own_page_works(block):
    """It was passed over in silence, and started without its arguments when the outer name was
    put right: npx on its own waits for input, so all there was to see was a time-out."""
    server = servers(block)["notion"]
    assert server.command == ["npx", "-y", "@notionhq/notion-mcp-server"]
    assert server.env == {"NOTION_TOKEN": "secret_x"}


def test_our_own_entry_wins_over_a_copied_one():
    block = {
        "mcp": {"servers": {"notion": {"command": ["mine"]}}},
        "mcpServers": {"notion": NOTION, "other": {"command": "other"}},
    }
    found = servers(block)
    assert found["notion"].command == ["mine"]
    assert found["other"].command == ["other"]


@pytest.mark.parametrize("key", ["url", "serverUrl", "httpUrl"])
def test_the_address_has_more_than_one_name(key):
    block = {"mcpServers": {"hosted": {"type": "http", key: " https://example.com/mcp "}}}
    assert servers(block)["hosted"].url == "https://example.com/mcp"


def test_a_program_with_a_space_in_its_path_stays_in_one_piece(tmp_path):
    folder = tmp_path / "Program Files"
    folder.mkdir()
    program = folder / ("server.exe" if os.name == "nt" else "server")
    program.write_text("")
    program.chmod(0o755)
    block = {
        "mcpServers": {
            "alone": {"command": str(program)},
            "with_args": {"command": str(program), "args": ["--port", 3]},
            "one_line": {"command": f"{program} --port 3"},
            "gone": {"command": str(folder / "gone.exe"), "args": []},
        }
    }
    found = {name: server.command for name, server in servers(block).items()}
    assert found["alone"] == [str(program)]
    assert found["with_args"] == found["one_line"] == [str(program), "--port", "3"]
    assert found["gone"] == [str(folder / "gone.exe")]


def test_a_command_line_is_parted_the_way_the_system_does():
    """On Windows a backslash is part of a path, and ' is a letter like any other."""
    line = r""" "C:\Program Files\nodejs\npx.cmd" -y it's --in="C:\My Notes" """
    parted = [r"C:\Program Files\nodejs\npx.cmd", "-y", "it's", r"--in=C:\My Notes"]
    assert mcp_config.split_command(line, windows=True) == parted
    parted = ["npx", "-y", "two words"]
    assert mcp_config.split_command("npx -y 'two words'", windows=False) == parted


def test_numbers_and_switches_reach_the_server_as_text():
    """A port in "env" made the start fail with "expected str, bytes or os.PathLike object"."""
    env = {"PORT": 8080, "DEBUG": True, "UNSET": None}
    block = {"mcpServers": {"x": {"command": "x", "args": ["--port", 8080], "env": env}}}
    server = servers(block)["x"]
    assert server.env == {"PORT": "8080", "DEBUG": "true"}
    assert server.command == ["x", "--port", "8080"]


def test_a_variable_is_filled_in(monkeypatch):
    monkeypatch.setenv("CAGENTIC_TEST_TOKEN", "abc")
    monkeypatch.delenv("CAGENTIC_TEST_GONE", raising=False)
    entry = {
        "url": "https://example.com/${CAGENTIC_TEST_GONE:-mcp}",
        "headers": {"Authorization": "Bearer ${env:CAGENTIC_TEST_TOKEN}"},
    }
    server = servers({"mcpServers": {"x": entry}})["x"]
    assert server.url == "https://example.com/mcp"
    assert server.headers == {"Authorization": "Bearer abc"}


@pytest.mark.parametrize(
    "entry, said",
    [
        ({"command": 'npx -y "foo'}, "quotation mark"),
        ({"command": "npx", "env": {"KEY": "${CAGENTIC_TEST_GONE}"}}, "CAGENTIC_TEST_GONE"),
        ({"command": "npx", "env": {"KEY": "${input:key}"}}, "Put the value itself there"),
        ({"command": "npx", "args": ["${workspaceFolder}"]}, "only an editor"),
        ({"command": "npx", "env": ["KEY=1"]}, '"env"'),
        ({"url": "example.com/mcp"}, "https://"),
        ({"url": "https://example.com", "headers": {"X-Key": "a\nsecret"}}, "X-Key"),
        ({"args": ["-y"]}, '"command"'),
        ("npx -y foo", "{ }"),
        ({}, '"command"'),
    ],
)
def test_an_entry_that_cant_work_says_why_and_costs_nothing_else(entry, said, monkeypatch):
    """Most of these were passed over in silence. The first one, a quotation mark that is never
    closed, kept the whole app from opening."""
    monkeypatch.delenv("CAGENTIC_TEST_GONE", raising=False)
    manager = MCPManager({"mcpServers": {"wrong": entry, "good": {"command": "x"}}})
    assert list(manager.servers) == ["good"]
    assert manager.names() == ["good", "wrong"]
    with pytest.raises(MCPError) as error:
        manager.list_tools("wrong")
    assert said in str(error.value) and "wrong can't be started" in str(error.value)
    assert "a\nsecret" not in str(error.value) and "secret" not in str(error.value)


def test_a_disabled_server_is_skipped():
    manager = MCPManager(
        {
            "mcp": {"servers": {"off": {"url": "https://example.com/mcp", "enabled": False}}},
            "mcpServers": {"off too": {"command": "npx 'broken", "disabled": True}},
        }
    )
    assert manager.servers == {} and manager.names() == []


# ------------------------------------------------------- added in Settings, or by hand ----


FRAGMENT = '"notion": {"command": "npx", "args": ["-y", "x"]}'


@pytest.mark.parametrize(
    "text",
    [
        '{"mcpServers": {%s}}' % FRAGMENT,
        '{"mcp": {"servers": {%s}}}' % FRAGMENT,
        '{"servers": {%s}, "inputs": []}' % FRAGMENT,  # .vscode/mcp.json
        "{%s}" % FRAGMENT,
        FRAGMENT,
        FRAGMENT + ",\n",
        "```json\n{%s}\n```" % FRAGMENT,
        '{\n  // your servers\n  "mcpServers": {%s,},\n}' % FRAGMENT,
        "{%s}" % FRAGMENT.replace('"notion"', "\u201cnotion\u201d"),
        "\ufeff{%s}" % FRAGMENT,
        "{%s} // and that is it" % FRAGMENT.replace('"-y"', '/* no questions */ "-y"'),
    ],
)
def test_a_block_is_taken_the_way_its_page_shows_it(text):
    assert mcp_config.pasted(text) == {"notion": {"command": "npx", "args": ["-y", "x"]}}


def test_the_address_of_a_hosted_server_is_enough():
    assert mcp_config.pasted(" https://mcp.notion.com/mcp\n") == {
        "notion": {"url": "https://mcp.notion.com/mcp"}
    }
    assert list(mcp_config.pasted("http://127.0.0.1:8000/mcp")) == ["127.0.0.1"]
    assert list(mcp_config.pasted("http://localhost:8000/mcp")) == ["localhost"]


_NOTION = {"command": "npx", "args": ["-y", "@notionhq/notion-mcp-server"]}
_HOSTED = {"url": "https://mcp.notion.com/mcp", "type": "http"}


@pytest.mark.parametrize(
    "line, server",
    [
        ("claude mcp add notion -- npx -y @notionhq/notion-mcp-server", _NOTION),
        ("claude mcp add notion npx -y @notionhq/notion-mcp-server", _NOTION),
        ("$ npx -y @notionhq/notion-mcp-server", _NOTION),
        (
            "claude mcp add --env KEY=abc --transport stdio notion \\\n"
            "  -- npx -y @notionhq/notion-mcp-server",
            _NOTION | {"env": {"KEY": "abc"}},
        ),
        ("KEY=abc npx -y @notionhq/notion-mcp-server", _NOTION | {"env": {"KEY": "abc"}}),
        ("claude mcp add --transport http notion https://mcp.notion.com/mcp", _HOSTED),
        ("codex mcp add notion --url https://mcp.notion.com/mcp", _HOSTED),
        (
            "claude mcp add -s user -t http notion https://mcp.notion.com/mcp "
            '--header "Authorization: Bearer abc"',
            _HOSTED | {"headers": {"Authorization": "Bearer abc"}},
        ),
        ("claude mcp add-json notion '%s'" % json.dumps(_HOSTED), _HOSTED),
    ],
)
def test_the_command_that_its_page_shows_is_enough(line, server):
    """Many pages show only that one. "This isn't a whole block. Copy all of it, from the first {
    to the last }" was the answer, and there was no { on the page."""
    assert mcp_config.pasted(line) == {"notion": server}


def test_a_server_without_a_name_gets_one_from_its_command():
    for command, name in {
        "npx -y @modelcontextprotocol/server-filesystem C:/notes": "filesystem",
        "npx @playwright/mcp@latest": "playwright",
        "npx -y mcp-remote https://mcp.linear.app/sse": "linear",
        "uvx mcp-server-git --repository work": "git",
        "docker run -i --rm -e TOKEN ghcr.io/github/github-mcp-server": "github",
        "python tools/my_notes.py --port 3": "my_notes",
    }.items():
        assert list(mcp_config.pasted(command)) == [name]


def test_a_path_on_windows_is_taken_as_it_is_written():
    text = r'{"mcpServers": {"notes": {"command": "C:\tools\new notes\server.exe"}}}'
    assert mcp_config.pasted(text)["notes"]["command"] == r"C:\tools\new notes\server.exe"


@pytest.mark.parametrize(
    "text, said",
    [
        ("", "Paste the block"),
        ("npm install @notionhq/notion-mcp-server", "There is no server in this"),
        ("claude mcp add notion", "There is no server in this"),
        ('{"mcpServers": {"notion": {"command": "npx"', "isn't a whole block"),
        ('{"command": "npx"}', "has no name"),
        ('{"name": "notion"}', "There is no server in this"),
        ('{"notion": {"command": "npx", "env": {"KEY": "${input:key}"}}}', "notion: "),
        ("[1, 2]", "isn't a whole block"),
    ],
)
def test_what_isnt_a_block_is_answered_with_what_to_copy(text, said):
    with pytest.raises(mcp_config.Unusable, match=said):
        mcp_config.pasted(text)


def test_a_server_is_put_switched_and_removed_wherever_it_stands():
    config = {"mcpServers": {"a": {"command": "old"}, "b": {"command": "b", "disabled": True}}}
    mcp_config.put(config, "a", {"command": "new"})
    assert mcp_config.servers_in(config)["a"] == {"command": "new"}
    mcp_config.switch(config, "b", True)
    assert mcp_config.servers_in(config)["b"] == {"command": "b"}
    mcp_config.switch(config, "a", False)
    assert not mcp_config.switched_on(mcp_config.servers_in(config)["a"])
    for name in "ab":
        mcp_config.remove(config, name)
    assert mcp_config.servers_in(config) == {}


def test_a_server_written_into_the_file_is_there_without_a_restart(tmp_path, monkeypatch):
    """Closing the window doesn't end the app, so the restart that it took had to be looked for."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    settings.save({"mcpServers": {"a": {"command": "a"}}})
    loaded = settings.load()
    manager = MCPManager(loaded)
    first = manager.servers["a"]

    def write(text: str) -> None:
        settings.config_path().write_text(text, encoding="utf-8")
        loaded.stamps.clear()  # two edits within the same tick of the file system's clock

    write('{"mcpServers": {"a": {"command": "a"}, "b": {"command": "b"}}}')
    assert manager.names() == ["a", "b"] and manager.servers["a"] is first
    write('{"mcpServers": {"b": {"command": "corrected"}}}')
    assert manager.names() == ["b"] and manager.servers["b"].command == ["corrected"]
    write('{"mcpServers": {"b": {"command": "corrected"},}')
    assert manager.names() == ["b"] and "mistake near line 1" in manager.file_problem
    # What the program saves next still leaves the hand edit alone.
    write('{"mcpServers": {"c": {"command": "c"}}}')
    assert manager.names() == ["c"] and manager.file_problem == ""
    loaded["user_name"] = "Sam"
    write('{"mcpServers": {"c": {"command": "c"}, "d": {"command": "d"}}}')
    settings.save(loaded)
    assert manager.names() == ["c", "d"]


def test_how_a_server_is_doing_is_told_in_one_place(stdio_server):
    manager = MCPManager(
        {
            "mcpServers": {
                "bad": {"command": 'npx "x'},
                "good": {"command": stdio_server.command},
                "gone": {"command": "no-such-program-here"},
                "off": {"command": "x", "disabled": True},
            }
        }
    )
    try:
        states = {one["name"]: one["state"] for one in manager.overview()}
        assert states == {"bad": "failed", "good": "idle", "gone": "idle", "off": "off"}
        manager.check("good", "gone", "bad")
        rows = {one["name"]: one for one in manager.overview()}
        assert (rows["good"]["state"], rows["good"]["said"]) == ("ready", "1 tool")
        assert rows["gone"]["state"] == "failed" and "isn't installed" in rows["gone"]["said"]
        with pytest.raises(MCPError, match="off is switched off"):
            manager.get("Off")
    finally:
        manager.shutdown()
