"""While a model writes what a step is to do, the person reads that it does.

Nothing of a tool call can be shown before it is complete, and a whole file takes a local model a
minute or more. Until then there was one sentence on the screen with a dot behind it, or "Thinking
12s" that didn't count on, and both looked stuck. The services and Magnitude say what is coming.
Ollama says nothing at all: the page goes by the silence (see tests/e2e/test_transcript.py).
"""

from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout

import pytest
from cloud_services import CloudServices, call, say

from cagentic import agent, calls_in_words, engine, gateway, reasoning, tool_labels
from cagentic.engine import Message, QueryEngine
from cagentic.magnitude_client import MagnitudeClient
from cagentic.ollama_client import OllamaClient
from cagentic.state import AppState

PAGE = "<h1>Tea</h1>\n<p class=\"warm\">Steam</p>\nprint('a\\\\n')\n"
FILE = json.dumps({"path": "notes/tea.html", "content": PAGE})


@pytest.fixture(autouse=True)
def home_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def follow(name: str, text: str, size: int) -> calls_in_words.Underway:
    call = calls_in_words.Underway()
    for at in range(0, len(text), size):
        call.add(1, name, text[at : at + size])
    return call


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
@pytest.mark.parametrize(
    "name, text",
    [
        ("write_file", FILE),
        ("write_file", json.dumps({"path": "notes/tea.html", "content": PAGE}, indent=1)[:-3]),
        ("", '<tool>{"name": "write_file", "arguments": ' + FILE + "}</tool>"),
        ("", '{"name": "write_file", "parameters": ' + FILE),
        ("", "write_file(path='notes/tea.html', content='" + PAGE.replace("'", "\\'")),
    ],
)
def test_what_is_known_of_a_call_on_its_way(name, text, size) -> None:
    known = follow(name, text, size)
    assert known.name == "write_file" and known.args["path"] == "notes/tea.html"
    assert known.lines >= 3


def test_the_lines_of_a_file_are_counted_and_not_its_backslashes() -> None:
    assert [follow("write_file", FILE, size).lines for size in (1, 2, 5, 999)] == [3, 3, 3, 3]


def test_a_name_is_read_to_its_end() -> None:
    """`skill` is a tool and `skill_save` is another."""
    call = calls_in_words.Underway()
    assert not call.add(1, "", '{"name": "skill')
    assert call.name == ""
    assert call.add(1, "", '_save"') and call.name == "skill_save"
    assert call.add(2, "", '{"name": "read_file"') and call.name == "read_file"  # the next one
    assert not call.add(2, "", " ")


class Pieces:
    """A client whose reply is these pieces, one by one."""

    def __init__(self, *pieces) -> None:
        self.pieces = pieces

    def list_models(self):
        return [{"name": "m"}]

    def chat(self, **_kw):
        return {"role": "assistant", "content": "A title"}

    def chat_stream_assembled(self, messages=(), **_kw):
        said, calls = {"delta": "", "thinking": ""}, []
        again = "tool" in str(messages[-1]["role"]) or "Tool result" in str(messages[-1]["content"])
        for kind, value in (("delta", "Done."),) if again else self.pieces:
            if kind == "calls":
                calls = value
                continue
            if kind in said:
                said[kind] += value
            yield kind, value
        message = {"role": "assistant", "content": said["delta"], "tool_calls": calls}
        message["thinking"] = said["thinking"]
        yield "done", {"message": message, "eval_count": 9, "prompt_eval_count": 5}


def turn(tmp_path, client, native: bool = True) -> list[Message]:
    (tmp_path / "notes.txt").write_text("one\n")
    state = AppState(workspace=tmp_path, home=tmp_path)
    state.update(tools_enabled=native)
    return list(QueryEngine(client, state, "m").submit_message("Go"))


def kinds(events: list[Message]) -> list[str]:
    seen = [e.kind for e in events if e.kind in ("delta", "writing", "tool_call", "thinking")]
    return [kind for at, kind in enumerate(seen) if at == 0 or seen[at - 1] != kind]


READ = {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}


def test_the_engine_says_what_is_being_written(tmp_path) -> None:
    pieces = [("call", (0, "write_file", FILE[at : at + 4])) for at in range(0, len(FILE), 4)]
    client = Pieces(("delta", "I'll write it."), *pieces, ("calls", [READ]))
    events = turn(tmp_path, client)
    assert kinds(events) == ["delta", "writing", "tool_call", "delta"]
    writing = [e.data for e in events if e.kind == "writing"]
    # When the tool is known, when the file is, and then once a second at most.
    assert [(d["name"], d["summary"]) for d in writing] == [
        ("write_file", ""),
        ("write_file", "notes/tea.html"),
    ]
    assert writing[-1]["doing"] == "Writing a file"


def test_the_lines_come_once_a_second(tmp_path, monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr(engine.time, "monotonic", lambda: now[0])
    told = engine._Announced()
    assert told.take(0, "write_file", '{"path": "a.md", "content": "').data["lines"] == 0
    seen = []
    for _ in range(16):
        now[0] += 0.25
        seen.append(told.take(0, "write_file", "one\\n"))
    assert [e.data["lines"] for e in seen if e] == [4, 8, 12, 16]


def test_a_call_that_is_written_as_text_is_said_too(tmp_path) -> None:
    text = "I'll write it.\n<tool>" + '{"name": "write_file", "arguments": ' + FILE + "}</tool>"
    pieces = [("delta", text[at : at + 5]) for at in range(0, len(text), 5)]
    events = turn(tmp_path, Pieces(*pieces), native=False)
    assert kinds(events)[:3] == ["delta", "writing", "tool_call"]
    assert [e.data["summary"] for e in events if e.kind == "writing"] == ["", "notes/tea.html"]


@pytest.mark.parametrize(
    "text",
    [
        "Paris is the capital of France.",
        "It ends with a brace: {",
        "<plan>\n1. write_file the page\n2. read_file it\n</plan>\nOn it.",
        '{"name": "Ada", "age": 36}',
    ],
)
@pytest.mark.parametrize("native", [True, False])
def test_an_answer_is_no_call(tmp_path, text, native) -> None:
    pieces = [("delta", text[at : at + 3]) for at in range(0, len(text), 3)]
    assert "writing" not in kinds(turn(tmp_path, Pieces(*pieces), native=native))


@pytest.mark.parametrize("service", ["anthropic", "openai", "compatible"])
def test_the_services_say_what_is_coming(service, tmp_path) -> None:
    with CloudServices() as cloud:
        first = call("write_file", path="a.html", content=PAGE)
        cloud.replies = [[say("I'll write two."), first, call("read_file", path="b.txt")]]
        client = getattr(cloud, service)()
        model = {"anthropic": "claude-sonnet-5-6"}.get(service, "gpt-6.1-terra")
        tools = QueryEngine(client, AppState(tmp_path, tmp_path), model)._tool_schemas()
        asked = [{"role": "user", "content": "Go"}]
        pieces = list(client.chat_stream_assembled(model, asked, tools))
    told = [value for kind, value in pieces if kind == "call"]
    whole: dict[object, list] = {}
    for number, name, piece in told:
        entry = whole.setdefault(number, [name, ""])
        assert entry[0] == name
        entry[1] += piece
    assert [(name, json.loads(text)["path"]) for name, text in whole.values()] == [
        ("write_file", "a.html"),
        ("read_file", "b.txt"),
    ]
    assert pieces[-1][0] == "done" and len(pieces[-1][1]["message"]["tool_calls"]) == 2


def test_magnitude_says_what_is_coming(monkeypatch) -> None:
    """As the real 0.3.51 does: the name at once, then one argument after the other."""
    parts = [{"name": "write_file"}, *({"arguments": a} for a in ('{"path":', '"a.md"', "}"))]
    lines = [
        "data: "
        + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": part}]}}]})
        for part in parts
    ]

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def iter_lines(self):
            return iter([line.encode() for line in (*lines, "data: [DONE]")])

    client = MagnitudeClient.__new__(MagnitudeClient)
    monkeypatch.setattr(client, "_body", lambda *_a: {}, raising=False)
    monkeypatch.setattr(client, "_post", lambda *_a, **_k: Answer(), raising=False)
    pieces = [v for k, v in client.chat_stream_assembled("m", []) if k == "call"]
    assert [name for _, name, _ in pieces] == ["write_file"] * 4
    assert "".join(piece for *_, piece in pieces) == '{"path":"a.md"}'


def test_every_tool_that_writes_has_words_for_it() -> None:
    assert tool_labels.writing_label("write_file") == "Writing a file"
    # It isn't running yet: the person may still say no to it.
    assert tool_labels.writing_label("run_bash") == "Writing a command"
    assert tool_labels.writing_label("web_search") == "Preparing the next step"
    from cagentic.tools import _all_tools

    assert set(tool_labels._WRITING) <= set(_all_tools())


def test_the_model_is_still_being_asked_meanwhile() -> None:
    """Or another chat's message would go in between, and wait for this one's model."""
    assert "writing" in gateway._WHILE_ASKED


def test_the_terminal_says_it_in_its_own_line(tmp_path, monkeypatch) -> None:
    lines: list[str] = []
    monkeypatch.setattr(engine.ui.Spinner, "start", lambda self: lines.append(self.label))
    pieces = [("call", (0, "write_file", '{"path": "tea.html", "content": "'))]
    turn(tmp_path, Pieces(("delta", "I'll write it."), *pieces, ("calls", [READ])))
    assert "writing a file tea.html" in lines
    long = {"doing": "Writing a file", "summary": "tea.html", "lines": 84}
    assert engine._in_the_making(long) == "writing a file tea.html, 84 lines"
    out, shown = io.StringIO(), agent._RenderState()
    with redirect_stdout(out):
        agent.render_event(Message("writing", long), shown)
    assert out.getvalue() == ""


def test_thinking_ends_where_the_call_begins(monkeypatch) -> None:
    """A model thought for 20 s and wrote a file for a minute: "Thought for 1m 20s"."""
    now = [0.0]
    monkeypatch.setattr(reasoning.time, "monotonic", lambda: now[0])

    def thought(silent: bool, *steps: tuple[float, str]) -> int:
        clock, now[0] = reasoning.Clock(silent), 0.0
        for seconds, kind in steps:
            now[0] += seconds
            clock.note(kind) if kind else None
        return clock.stop() // 1000

    long = ((0, reasoning.THINKING), (20, reasoning.THINKING), (60, ""))
    assert thought(True, *long) == 20
    assert thought(False, *long) == 80  # a service that hides its thoughts goes on with them
    # A pause between two thoughts belongs to them, and so does the breath before the answer.
    steps = ((0, reasoning.THINKING), (9, reasoning.THINKING), (2, reasoning.TEXT))
    assert thought(True, *steps) == 11
    assert OllamaClient.silent_calls and not hasattr(MagnitudeClient, "silent_calls")


def test_a_service_that_says_so_ends_the_thinking_at_once(tmp_path) -> None:
    pieces = [("thinking", "Hm."), ("call", (0, "read_file", '{"path": ')), ("calls", [READ])]

    class Slow(Pieces):
        def chat_stream_assembled(self, messages=(), **kw):
            for kind, value in super().chat_stream_assembled(messages, **kw):
                yield kind, value
                if kind == "call":
                    time.sleep(0.4)

    state = AppState(workspace=tmp_path, home=tmp_path)
    chat = QueryEngine(Slow(*pieces), state, "m")
    list(chat.submit_message("Go"))
    assert next(m for m in chat.messages if m.get("thinking"))["thinking_ms"] < 300
