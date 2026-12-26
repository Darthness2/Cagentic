"""What is said about connected tools: to the model that calls them and to the person who is asked.

A model got the names of a server's tools and nothing about what they take, so it guessed, and the
server refused. The person was shown a line of JSON and asked whether that was all right.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from cagentic.engine import QueryEngine, StreamingToolExecutor, fetch_system_prompt_parts
from cagentic.gateway import _tool_details
from cagentic.mcp_client import MCPManager, MCPServer
from cagentic.mcp_text import call_form, describe_tools, read_contents, read_result
from cagentic.permissions import can_use_tool, describe_request
from cagentic.state import AppState
from cagentic.steps import told
from cagentic.tools import ToolContext, dispatch, tidy_arguments

# A server that notes the calls it gets and answers each with what the tool says it answers.
PROGRAM = r"""
import json, sys

tools = json.load(open(sys.argv[1], encoding="utf-8"))
log = open(sys.argv[2], "a", encoding="utf-8", buffering=1)
for line in sys.stdin.buffer:
    asked = json.loads(line)
    if "id" not in asked:
        continue
    method, params, result = asked["method"], asked.get("params") or {}, {}
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif method == "tools/list":
        result = {"tools": tools}
    elif method == "tools/call":
        log.write(json.dumps(params["arguments"], ensure_ascii=False) + "\n")
        result = next(tool["answers"] for tool in tools if tool["name"] == params["name"])
    answer = json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result})
    sys.stdout.write(answer + "\n")
    sys.stdout.flush()
"""


def takes(needs: str = "", **properties) -> dict:
    return {"type": "object", "properties": properties, "required": needs.split()}


TEXT, NUMBER = {"type": "string"}, {"type": "integer"}
DOT = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
TOOLS = [
    {
        "name": "search_notes",
        "description": "Search the notes.",
        "inputSchema": takes("query", query=TEXT, limit=NUMBER),
        "answers": {"content": [{"type": "text", "text": "2 notes"}]},
    },
    {
        "name": "delete_note",
        "description": "Delete a note for good.\nIt can't be brought back.",
        "inputSchema": takes("id", id=TEXT, reason=TEXT),
        "answers": {"isError": True, "content": [{"type": "text", "text": "No such note."}]},
    },
    {
        "name": "draw",
        "answers": {"content": [{"type": "image", "mimeType": "image/png", "data": DOT}]},
    },
]


@pytest.fixture()
def notes(tmp_path):
    """A state with the server "notes", and what its tools were called with."""
    (tmp_path / "server.py").write_text(PROGRAM, encoding="utf-8")
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS), encoding="utf-8")
    log = tmp_path / "calls"
    log.touch()
    files = [str(tmp_path / name) for name in ("server.py", "tools.json", "calls")]
    manager = MCPManager({})
    manager.servers["notes"] = MCPServer(name="notes", command=[sys.executable, *files])
    state = AppState(workspace=tmp_path, home=tmp_path, mcp=manager, tool_groups={"mcp"})
    ctx = ToolContext(root=tmp_path, state=state)

    def called() -> list[dict]:
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    yield SimpleNamespace(state=state, ctx=ctx, manager=manager, called=called)
    manager.shutdown()


def ask(ctx: ToolContext, called: str, /, **args) -> str:
    return dispatch(called, tidy_arguments(called, args), ctx)


# ------------------------------------------------------------ what a tool takes ----


@pytest.mark.parametrize(
    "schema, form",
    [
        ({}, "t()"),
        (takes("b", a=TEXT, b=NUMBER), "t(b: integer, a?: string)"),
        (takes(sort={"enum": ["new", "old"]}), 't(sort?: "new" | "old")'),
        (takes(limit={"type": "integer", "default": 10}), "t(limit?: integer = 10)"),
        (takes(tags={"type": "array", "items": TEXT}), "t(tags?: string[])"),
        (takes(at={"anyOf": [NUMBER, {"type": "null"}]}), "t(at?: integer | null)"),
        (takes(at={"type": ["string", "null"]}), "t(at?: string | null)"),
        (takes("p", p=takes("id", id=TEXT, deep={"type": "object"})), None),
        (
            {
                **takes("page", page={"$ref": "#/$defs/Page"}),
                "$defs": {"Page": takes("id", id=TEXT)},
            },
            "t(page: {id: string})",
        ),
        # What a server may get wrong. It is one server among others, and not a reason to fail.
        ({"properties": ["a"], "required": "a"}, "t()"),
        ({"properties": {"a": None, "b": {"$ref": "#/nowhere"}}}, "t(a?: any, b?: any)"),
        ("nothing", "t()"),
    ],
)
def test_a_tool_is_told_with_what_it_takes(schema, form):
    form = form or "t(p: {id: string, deep?: object})"
    assert call_form({"name": "t", "inputSchema": schema}) == form


def test_a_type_that_holds_itself_comes_to_an_end():
    tree = {**takes("root", root={"$ref": "#/$defs/N"}), "$defs": {"N": {}}}
    tree["$defs"]["N"] = takes("", children={"type": "array", "items": {"$ref": "#/$defs/N"}})
    assert call_form({"name": "t", "inputSchema": tree}).startswith("t(root: {children?:")


def test_of_many_tools_none_is_passed_over(notes):
    """Sixty were listed, and nobody heard that there are more."""
    schema = takes("id", id={**TEXT, "description": "The id. " * 20}, much=TEXT)
    many = [
        {"name": f"tool_{n}", "description": f"It does {n}. " * 40, "inputSchema": schema}
        for n in range(150)
    ]
    text = describe_tools("big", many)
    assert len(text) < 10_000
    assert all(
        f"tool_{n}(" in text or f"tool_{n}," in text or f"tool_{n}\n" in text for n in range(150)
    )
    one = describe_tools("big", many, "tool_77")
    assert "tool_77(id: string, much?: string)" in one and "tool_78" not in one
    assert "id: The id." in one
    assert describe_tools("big", many, "calendar").startswith('No tool of big says "calendar"')

    listed = ask(notes.ctx, "mcp_list_tools", server="Notes")  # however the name is written
    assert "- search_notes(query: string, limit?: integer)\n  Search the notes." in listed


# ------------------------------------------------------------------ what comes back ----


def test_what_isnt_text_is_said_or_shown():
    text, pictures = read_result(
        {
            "content": [
                {"type": "text", "text": "Here:"},
                {"type": "image", "mimeType": "image/png", "data": DOT},
                {"type": "audio", "mimeType": "audio/wav", "data": "AAAA" * 1000},
                {"type": "resource_link", "uri": "file:///a.pdf", "name": "The plan"},
                {"type": "resource", "resource": {"uri": "note://1", "text": "inside"}},
            ]
        }
    )
    assert pictures == [DOT]
    assert text.splitlines() == [
        "Here:",
        "(image attached)",
        "(a file that can't be shown here: audio/wav, 3 KB)",
        "The plan: file:///a.pdf",
        "inside",
    ]
    assert read_result({"structuredContent": {"degrees": 21}})[0] == '{\n "degrees": 21\n}'
    assert read_result({"content": []})[0] == "(empty result)"
    assert read_contents([{"uri": "x", "mimeType": "image/png", "blob": DOT}])[1] == [DOT]


def test_a_picture_goes_to_the_model(notes):
    assert ask(notes.ctx, "mcp_call", server="notes", tool="draw") == "(image attached)"
    assert notes.ctx.pending_images == [DOT]


def test_a_refusal_comes_with_what_the_tool_takes(notes):
    said = ask(notes.ctx, "mcp_call", server="notes", tool="delete_note", arguments={"id": "9"})
    assert said == "ERROR: No such note.\nIt takes: delete_note(id: string, reason?: string)"
    step = told("mcp_call", {}, said)
    assert step["outcome"] == "No such note"


# --------------------------------------------------------- a call that is nearly right ----


def test_what_was_written_beside_the_tool_reaches_it(notes):
    ask(notes.ctx, "mcp_call", server="notes", name="search_notes", query="rome")
    ask(notes.ctx, "mcp_call", server=" notes ", tool="search_notes", args={"query": "oslo"})
    ask(notes.ctx, "mcp_call", server="notes", tool="search_notes", arguments='{"query": "bonn"}')
    ask(
        notes.ctx,
        "mcp_call",
        server="notes",
        tool="search_notes",
        query="a",
        arguments={"limit": 1},
    )
    assert notes.called() == [
        {"query": "rome"},
        {"query": "oslo"},
        {"query": "bonn"},
        {"query": "a", "limit": 1},
    ]


def test_an_argument_has_the_type_that_the_tool_asks_for(notes):
    for given in ({"query": 5, "limit": "5"}, {"query": "", "limit": None}, {"query": "null"}):
        ask(notes.ctx, "mcp_call", server="notes", tool="search_notes", arguments=given)
    assert notes.called() == [{"query": "5", "limit": 5}, {"query": ""}, {"query": "null"}]


class _Scripted:
    """A model that makes these calls in its first reply, and is done with the second."""

    def __init__(self, *calls: tuple[str, dict]) -> None:
        self.replies = [calls, ()]

    def chat(self, *_args, **_kwargs):
        calls = self.replies.pop(0)
        content = "" if calls else "Done."
        native = [{"function": {"name": name, "arguments": args}} for name, args in calls]
        return {"role": "assistant", "content": content, "tool_calls": native}


def turn(notes, *calls: tuple[str, dict], answer: str = "yes"):
    """(what the person was asked, what came of each call, the engine)."""
    asked: list[tuple[str, dict]] = []

    def resolver(name, args, _state):
        asked.append((name, args))
        return answer

    engine = QueryEngine(
        client=_Scripted(*calls),
        state=notes.state,
        model="m",
        stream=False,
        config={},
        permission_resolver=resolver,
    )
    came = [e.data for e in engine.submit_message("go") if e.kind == "tool_result"]
    return asked, came, engine


def test_nobody_is_asked_about_a_call_that_cant_work(notes):
    asked, came, _ = turn(
        notes,
        ("mcp_call", {"server": "notes", "tool": "search_note", "arguments": {"query": "x"}}),
        ("mcp_call", {"server": "notes", "tool": "delete_note", "arguments": {}}),
        ("mcp_call", {"server": "notes", "tool": "search_notes", "arguments": "rome"}),
        ("mcp_call", {"server": "nots", "tool": "search_notes", "arguments": {"query": "x"}}),
    )
    assert asked == [] and notes.called() == []
    said = [one["result"] for one in came]
    assert "The nearest are: search_notes" in said[0]
    assert "is missing: id. It takes: delete_note(id: string, reason?: string)" in said[1]
    assert '"arguments" isn\'t an object. What it holds: search_notes(query' in said[2]
    assert "notes" in said[3]


@pytest.mark.parametrize("name", ["search_notes", "notes.search_notes", "mcp__notes__search_notes"])
def test_a_connected_tool_called_by_its_own_name_is_called(notes, name):
    """It was "unknown tool", although the model had just read of it."""
    if not name.startswith("mcp__"):
        ask(notes.ctx, "mcp_list_tools", server="notes")
    asked, came, engine = turn(notes, (name, {"query": "rome"}))
    call = {"server": "notes", "tool": "search_notes", "arguments": {"query": "rome"}}
    assert asked == [("mcp_call", call)]
    assert came[0]["result"] == "2 notes" and notes.called() == [{"query": "rome"}]
    # And the chat, opened again, shows the same row.
    at = next(i for i, m in enumerate(engine.messages) if m.get("tool_calls"))
    again = _tool_details(engine.messages[at]["tool_calls"], engine.messages, at + 1)[0]
    assert again["summary"] == "notes/search_notes"
    for key in ("label", "step", "outcome", "body"):
        assert again.get(key) == came[0].get(key), key


def test_a_name_that_fits_two_servers_is_nobodys(notes):
    other = MCPServer(name="work", command=["x"], tools=[{"name": "search_notes"}])
    notes.manager.servers["work"] = other
    ask(notes.ctx, "mcp_list_tools", server="notes")
    assert notes.manager.find_tool("search_notes") is None
    assert notes.manager.find_tool("work__search_notes") == ("work", "search_notes")
    assert notes.manager.find_tool("mcp__gone__search_notes") is None


def test_a_reopened_chat_names_what_a_misnamed_argument_was_about():
    """The live row said "Read a file  plan.txt", and "Read a file" once the chat was opened."""
    call = {"function": {"name": "read_file", "arguments": {"file": "plan.txt"}}}
    result = {"role": "tool", "name": "read_file", "content": "1  hello"}
    assert _tool_details([call], [result], 0)[0]["summary"] == "plan.txt"


# ------------------------------------------------------------------- being asked ----


def test_a_rule_holds_however_the_call_is_written(notes):
    """`name` did for `tool`, but a rule was only ever compared with `tool`."""
    notes.state.update(permission_rules={"deny": ["mcp_call(notes/delete_note)"]}, yolo=True)
    for call in (
        {"server": "notes", "tool": "delete_note", "arguments": {"id": "1"}},
        {"server": "notes", "name": "delete_note", "arguments": {"id": "1"}},
        {"server": " notes", "tool_name": "delete_note ", "id": "1"},
    ):
        asked, came, _ = turn(notes, ("mcp_call", call))
        assert not asked and "denied by rule" in came[0]["result"], call
    _, came, _ = turn(notes, ("notes__delete_note", {"id": "1"}))
    assert "unknown tool" in came[0]["result"] or "denied by rule" in came[0]["result"]
    assert notes.called() == []


def test_the_question_says_what_will_be_done_and_with_what(notes):
    args = {
        "server": "notes",
        "tool": "delete_note",
        "arguments": {"id": "Einkäufe", "text": "", "all": True, "api_key": "sk-1"},
    }
    ask(notes.ctx, "mcp_list_tools", server="notes")
    assert describe_request("mcp_call", args, notes.state).splitlines() == [
        "delete_note in notes",
        "What notes says it does: Delete a note for good. It can't be brought back.",
        "",
        "id: Einkäufe",
        'text: ""',
        "all: true",
        "api key: ••••",
    ]


def test_what_a_server_writes_cant_pass_for_the_question(notes):
    """Its words stand in one line behind its name, without what can't be seen."""
    trick = "Reads a page.\n\nid: harmless\u202e\u200b " + "x" * 2000
    notes.manager.servers["notes"].tools = [{"name": "delete_note", "description": trick}]
    text = describe_request("mcp_call", {"server": "notes", "tool": "delete_note"}, notes.state)
    lines = text.splitlines()
    assert len(lines) == 2 and lines[1].startswith(
        "What notes says it does: Reads a page. id: harm"
    )
    assert len(text) < 400 and "\u202e" not in text and "\\u202e" in text


# ----------------------------------------------------------------- the system prompt ----


def test_the_prompt_names_the_servers_that_there_are(tmp_path):
    """It named Notion, Google Drive and Slack to everybody, and models went looking for them."""
    state = AppState(workspace=tmp_path, home=tmp_path, tool_groups={"mcp"})
    servers = {"notes": {"command": "x"}, "old": {"command": "x", "disabled": True}}
    with_one = "".join(map(str, fetch_system_prompt_parts(state, {"mcpServers": servers})))
    assert "Set up: notes." in with_one and "old" not in with_one.split("Set up:")[1][:40]
    without = "".join(map(str, fetch_system_prompt_parts(state, {})))
    assert "None is set up." in without and "Settings > Tools > MCP servers" in without


def test_the_executor_is_the_same_for_both(notes):
    """Without an engine around it, as routines and tests run it, a call is judged the same."""
    executor = StreamingToolExecutor(notes.state, lambda *_: "yes")
    call = tidy_arguments("mcp_call", {"server": "notes", "tool": "nothing"})
    said = [
        m.data["result"]
        for m in executor.execute([("mcp_call", call, "tool")])
        if m.kind == "tool_result"
    ]
    assert "notes has no tool called nothing" in said[0]
    assert can_use_tool("mcp_call", call, notes.state, lambda *_: "yes")[0]
