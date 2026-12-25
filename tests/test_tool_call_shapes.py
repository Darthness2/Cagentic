"""Tool calls as models really send them: badly shaped, unknown, in pieces, or only written about.

A 7B model calling a tool with a list instead of an object did not just fail that call. The turn
died with "AttributeError: 'list' object has no attribute 'get'", the call was saved with the
chat, and from then on opening the app ended in "Could not open the workspace".
"""

from __future__ import annotations

from typing import Any

import pytest

from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.engine import QueryEngine, _summarize_args
from cagentic.gateway import Gateway
from cagentic.state import AppState


class ScriptedClient:
    """Answers each request with the next scripted reply: a list of stream events."""

    host = "http://test"

    def __init__(self, *replies: list[tuple[str, Any]]) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def chat_stream_assembled(self, model=None, messages=(), tools=None, options=None):
        self.requests.append([dict(m) for m in messages])
        content = thinking = ""
        calls: list[dict] = []
        for kind, data in self.replies.pop(0) if self.replies else []:
            if kind == "call":
                name, arguments = data
                calls.append({"function": {"name": name, "arguments": arguments}})
                continue
            if kind == "delta":
                content += data
            elif kind == "thinking":
                thinking += data
            yield kind, data
        message = {"role": "assistant", "content": content, "tool_calls": calls}
        yield "done", {"message": {**message, "thinking": thinking}}

    def list_models(self) -> list[str]:
        return ["m"]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("one\n", encoding="utf-8")
    state = AppState(workspace=workspace, home=tmp_path)
    made = QueryEngine(ScriptedClient(), state, "m", stream=True)
    made.learning = False
    return made


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    agent = Agent(ScriptedClient(), "m", tmp_path / "root")
    made = Gateway(agent, {"gateway": {"port": 19522}}, port=19522)
    made.engine.learning = False
    return made


def run(engine: QueryEngine, message: str, *replies) -> list:
    engine.client = ScriptedClient(*replies)
    return list(engine.submit_message(message))


def results(engine: QueryEngine) -> list[str]:
    return [str(m["content"]) for m in engine.messages if m["role"] == "tool"]


# -- arguments ----------------------------------------------------------------


@pytest.mark.parametrize("arguments", [["."], "[1, 2]", '{"path": "no', 7, "just words"])
def test_arguments_that_are_no_object_are_answered_and_never_run(engine, arguments) -> None:
    events = run(
        engine, "look", [("call", ("list_dir", arguments))], [("delta", "That went wrong.")]
    )

    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["That went wrong."]
    (answer,) = results(engine)
    assert answer.startswith("ERROR: the arguments have to be one JSON object")
    # The model's next request has to be one every provider accepts.
    assert engine.messages[2]["tool_calls"][0]["function"]["arguments"] == {}


@pytest.mark.parametrize("arguments", [None, "", "null", "{}", []])
def test_a_tool_that_needs_nothing_can_be_called_with_nothing(engine, arguments) -> None:
    run(engine, "look", [("call", ("list_dir", arguments))], [("delta", "ok")])

    assert "notes.txt" in results(engine)[0]


def test_a_chat_saved_with_a_bad_call_still_opens(gw) -> None:
    saved = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "list_dir", "arguments": ["."]}}],
        },
    ]

    shown = gw.render_messages(saved)

    assert shown[-1]["tool_details"][0]["name"] == "list_dir"
    gw.engine.load_messages(saved)
    assert gw.engine.messages[-1]["tool_calls"][0]["function"]["arguments"] == {}
    assert _summarize_args("list_dir", ["."]) == ""  # type: ignore[arg-type]
    assert gateway_module._tool_details(saved[1]["tool_calls"], saved, 2)[0]["summary"] == ""


# -- names --------------------------------------------------------------------


def test_a_tool_that_does_not_exist_is_said_to_not_exist(engine) -> None:
    # It came back as "permission denied", so the model told the person they had refused it.
    asked: list[str] = []
    engine.executor.resolver = lambda name, *_: asked.append(name) or "no"

    run(engine, "coffee", [("call", ("raed_file", {"path": "a"}))], [("delta", "ok")])

    assert asked == []
    (answer,) = results(engine)
    assert "unknown tool 'raed_file'" in answer and "read_file" in answer
    assert "permission" not in answer


def test_a_template_marker_on_a_tool_name_is_not_part_of_it(engine) -> None:
    run(
        engine,
        "look",
        [("call", ("list_dir<|channel|>commentary", {"path": "."}))],
        [("delta", "ok")],
    )

    assert "notes.txt" in results(engine)[0]


# -- what a call is about -----------------------------------------------------


def test_every_tool_says_what_its_call_is_about() -> None:
    """ "Replaced lines" had no file beside it, and "Used a skill" no name."""
    said = {
        ("replace_lines", "path"): "notes.md",
        ("glob", "pattern"): "*.pdf",
        ("skill", "name"): "tidy-photos",
        ("agent_call", "prompt"): "Look for\n\n  duplicates",
        ("set_workspace", "path"): "~/work",
    }
    for (name, key), value in said.items():
        assert _summarize_args(name, {key: value}) == " ".join(value.split())
    assert _summarize_args("grep", {"pattern": "Milk"}) == "Milk"
    assert _summarize_args("grep", {"pattern": "Milk", "path": "src"}) == "Milk  in src"
    assert len(_summarize_args("agent_call", {"prompt": "x" * 500})) < 80


def test_the_time_of_a_reply_leaves_out_the_wait_for_a_yes(engine, monkeypatch) -> None:
    """Approving a command a minute later made a five-second reply "1m 5s"."""
    import cagentic.engine as engine_module

    now = [100.0]
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])

    def approve(name, args, state) -> str:
        now[0] += 60
        return "yes"

    engine.executor.resolver = approve
    call = ("call", ("write_file", {"path": "new.txt", "content": "hi"}))
    run(engine, "write it", [call], [("delta", "Written.")])

    assert (engine.state.workspace / "new.txt").read_text(encoding="utf-8") == "hi"
    assert engine._reply_stats()["seconds"] < 5
