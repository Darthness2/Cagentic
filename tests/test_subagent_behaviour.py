"""What a sub-agent shows, what it may touch, and when several may run at once.

Three things it did not do. It ran silently — whatever it read, ran or wrote was
invisible, and the only evidence was a paragraph of prose that might have been
made up. It got the parent's whole toolset regardless of the job. And every call
was serial, so three independent lookups cost three round trips in sequence.

The last two are the same question: a child restricted to groups that cannot
change anything is no riskier to fan out than three greps, while an unrestricted
one inherits the parent's write access and has to stay in line.

(Inheritance of the parent's *restrictions* is covered in
test_subagent_inheritance.py — that is a safety property, this is behaviour.)
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from cagentic import ui
from cagentic.agent import _RenderState, render_event
from cagentic.coding_tools import _requested_groups
from cagentic.engine import (
    Message,
    QueryEngine,
    StreamingToolExecutor,
    _call_is_concurrent_safe,
)
from cagentic.ollama_client import OllamaError
from cagentic.permissions import auto_deny_resolver, describe_request
from cagentic.providers import parse_model
from cagentic.state import AppState
from cagentic.subagent import (
    _model_for,
    fork_subagent,
    own_client,
    subagent_is_read_only,
)


class SlowClient:
    """A model that reads one file, then answers. No shared session."""

    def __init__(self, delay: float = 0.3):
        self.delay = delay

    def chat(self, model, messages, **_kw):
        time.sleep(self.delay)
        if not any(m.get("role") == "tool" for m in messages):
            return {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"path": "f0.txt"}}}
                ],
            }
        return {"content": "done reading"}

    def chat_stream_assembled(self, *a, **k):
        return self.chat(*a, **k)


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    for i in range(3):
        (tmp_path / f"f{i}.txt").write_text(f"content {i}\n")
    return tmp_path


@pytest.fixture()
def executor(workspace):
    state = AppState(workspace=workspace, home=workspace, yolo=True)
    parent = QueryEngine(client=SlowClient(), state=state, model="test", config={})
    return StreamingToolExecutor(state=state, resolver=auto_deny_resolver, engine=parent)


def results(events):
    return [e for e in events if e.kind == "tool_result"]


# ------------------------------------------------------- what it shows --


def test_the_answer_carries_a_trace_of_what_it_did(executor):
    events = list(executor.execute([("agent_call", {"prompt": "look"}, "tool")]))
    body = results(events)[0].data["result"]
    assert body.startswith("OK: the helper's answer:\ndone reading\n")
    assert "[What the helper did]\nRead f0.txt" in body, "the words every other renderer has"


def test_a_child_that_used_no_tools_gets_no_trace_section(workspace):
    class Chatty:
        def chat(self, *_a, **_k):
            return {"content": "just an opinion"}

        chat_stream_assembled = chat

    state = AppState(workspace=workspace, home=workspace, yolo=True)
    parent = QueryEngine(client=Chatty(), state=state, model="test", config={})
    ex = StreamingToolExecutor(state=state, resolver=auto_deny_resolver, engine=parent)

    body = results(list(ex.execute([("agent_call", {"prompt": "think"}, "tool")])))[0].data[
        "result"
    ]
    assert body == "OK: the helper's answer:\njust an opinion"


class Scripted:
    """A model whose replies are given one after the other: a text, the tools it calls, or an
    error to raise."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def chat(self, *_a, **_k):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return {"content": reply}
        calls = [{"function": {"name": name, "arguments": args}} for name, args in reply]
        return {"content": "", "tool_calls": calls}

    chat_stream_assembled = chat


def ask_a_helper(workspace: Path, *replies, **state) -> dict:
    """The step of a chat whose helper has these replies."""
    state = AppState(workspace=workspace, home=workspace, **state)
    parent = QueryEngine(client=Scripted(*replies), state=state, model="test", config={})
    state.permissions["agent_call"] = "always"
    ex = StreamingToolExecutor(state=state, resolver=auto_deny_resolver, engine=parent)
    [step] = results(list(ex.execute([("agent_call", {"prompt": "look"}, "tool")])))
    return step.data


def test_a_helper_that_failed_is_a_step_that_failed(workspace):
    """Its error came back as "[sub-agent answer] sub-agent error: ...": a step that had worked,
    and a model that told the person so."""
    error = "Ollama couldn't load this model: llama runner process has terminated. Try another."
    step = ask_a_helper(workspace, [("read_file", {"path": "f0.txt"})], OllamaError(error))
    assert step["ok"] is False and step["went"] == "bad"
    assert step["result"].startswith("ERROR: the helper ended without an answer: Ollama couldn't")
    assert step["outcome"] == (
        "Ollama couldn't load this model: llama runner process has terminated"
    )
    assert step["body"]["note"].startswith("What it did:\nRead f0.txt")


def test_a_helper_that_said_nothing_has_no_answer(workspace):
    step = ask_a_helper(workspace, "")
    assert step["ok"] is False
    assert step["result"].startswith("ERROR: the helper ended without an answer: ")


def test_an_answer_may_begin_like_an_error(workspace):
    step = ask_a_helper(workspace, "ERROR 1042 is in the log three times.")
    assert step["ok"] is True
    assert step["body"]["text"] == "ERROR 1042 is in the log three times."


def test_what_a_helper_was_not_allowed_to_do_was_not_done(workspace, capsys):
    """The list of what it did said "Wrote file  out.txt". There was no such file."""
    writes = ("write_file", {"path": "out.txt", "content": "x"})
    step = ask_a_helper(workspace, [writes], "I could not save it.")
    assert not (workspace / "out.txt").exists()
    undone = "Not done: write a file out.txt. Nobody could be asked for a yes."
    assert f"[What the helper did]\n{undone}\n[A helper can't ask" in step["result"]
    assert step["outcome"] == "1 step not done"
    assert step["body"] == {
        "prose": True,
        "markdown": True,
        "text": "I could not save it.",
        "note": f"What it did:\n{undone}",
    }
    render_event(Message("tool_result", step), _RenderState())
    row = "✓ Asked a helper  1 step not done · I could not save it.\n"
    assert capsys.readouterr().out.endswith(row)  # not "· 3 more lines", which are its steps


def test_sending_a_helper_is_not_a_question(workspace):
    """ "Start a helper for this?" allowed nothing that its chat may not do anyway, and with two
    helpers it came twice. Whoever wants to be asked about everything said yes to a refusal."""

    def send(resolver=auto_deny_resolver, **chat) -> dict:
        state = AppState(workspace=workspace, home=workspace, **chat)
        parent = QueryEngine(client=Scripted("Fine."), state=state, model="test", config={})
        ex = StreamingToolExecutor(state=state, resolver=resolver, engine=parent)
        [step] = results(list(ex.execute([("agent_call", {"prompt": "look"}, "tool")])))
        return step.data

    asked = []
    ask = lambda name, _args, _state: asked.append(name) or "yes"  # noqa: E731
    assert send()["result"] == "OK: the helper's answer:\nFine."
    assert "a helper can't ask" in send(ask, ask_all=True)["result"]
    assert asked == []
    assert send(permission_rules={"deny": ["agent_call"]})["ok"] is False
    assert send(plan_mode=True)["ok"] is False


def test_who_waits_for_a_helper_hears_what_it_is_at(workspace):
    """The line said "Asking a helper" for minutes, and never whether it got anywhere."""
    looks = [("list_dir", {}), ("read_file", {"path": "f0.txt"}), ("grep", {"pattern": "zebra"})]
    writes = ("write_file", {"path": "a.txt", "content": "x"})
    client = Scripted(*[[call] for call in (*looks, writes)], "Found it.")
    state = AppState(workspace=workspace, home=workspace, permissions={"agent_call": "always"})
    parent = QueryEngine(client=client, state=state, model="test", config={})
    ex = StreamingToolExecutor(state=state, resolver=auto_deny_resolver, engine=parent)
    heard = []
    ex.progress = lambda call_id, text: heard.append((call_id, text))
    events = list(ex.execute([("agent_call", {"prompt": "look"}, "tool")]))
    assert {call_id for call_id, _ in heard} == {results(events)[0].data["id"]}
    assert [text for _, text in heard] == [
        "Looking in a folder",
        f"Looked in {workspace.name}, 3 items",
        "Reading a file: f0.txt",
        "Read f0.txt, 1 line",
        "Searching in files: zebra",
        "Searched for zebra. Nothing found.",
        "Writing a file: a.txt",
        "Not done: write a file a.txt. Nobody could be asked for a yes.",
    ]


def test_a_helper_does_not_write_into_the_terminal_itself(workspace, monkeypatch):
    """Its "thinking..." stood over the reply of its chat, and over the prompt after that."""
    shown = []

    class Watched(list):
        def append(self, spinner):
            shown.append(spinner.label)
            super().append(spinner)

    monkeypatch.setattr(ui, "motion_enabled", lambda: True)
    monkeypatch.setattr(ui, "_active_spinners", Watched())
    ask_a_helper(workspace, [("read_file", {"path": "f0.txt"})], "Found it.")
    assert shown == ["Asking a helper  look"]


def test_a_long_list_of_steps_keeps_what_was_not_done(workspace):
    reads = [("read_file", {"path": f"f{i % 3}.txt", "start_line": i}) for i in range(1, 30)]
    writes = ("write_file", {"path": "out.txt", "content": "x"})
    told = ask_a_helper(workspace, [*reads, writes], "Read them.")["result"].splitlines()
    assert "Not done: write a file out.txt. Nobody could be asked for a yes." in told
    assert "\u2026 and 10 more steps" in told


def test_the_end_of_a_helper_is_not_the_end_of_the_reply(workspace, monkeypatch):
    """A Stop hook, a sound when the reply is there, went off for every helper on the way."""
    ended = []
    monkeypatch.setattr("cagentic.engine.hooks.emit", lambda event, *_: ended.append(event))
    state = AppState(workspace=workspace, home=workspace, permissions={"agent_call": "always"})
    call = ("agent_call", {"prompt": "look"})
    client = Scripted([call], "Found it.", "Here it is.")
    chat = QueryEngine(client, state, "test", config={}, stream=False)
    list(chat.submit_message("Have a helper look"))
    assert chat.messages[-1]["content"] == "Here it is."
    assert ended.count("Stop") == 1


def test_the_approval_shows_the_job_and_nothing_else():
    job = {"prompt": "Read a.txt and say\nwhat is wrong.", "title": "Check", "tools": ["files"]}
    for tool in ("agent_call", "agent_call_async"):
        assert describe_request(tool, job) == job["prompt"]
        assert "model: openai:gpt-5" in describe_request(tool, {**job, "model": "openai:gpt-5"})


# ------------------------------------------------- what it may touch --


@pytest.mark.parametrize(
    "raw,expected",
    [
        (["files", "web"], {"files", "web"}),
        ("files web", {"files", "web"}),
        ("files,web", {"files", "web"}),
        (["worktree"], {"workspace"}),  # renamed group still resolves
        ([], None),
        (None, None),
    ],
)
def test_the_tools_argument_is_read_forgivingly(raw, expected):
    assert _requested_groups({"tools": raw} if raw is not None else {}) == expected


@pytest.mark.parametrize("raw", [["not_a_group"], ["read-only"], ["file"], ["files", "typo"]])
def test_an_unrecognised_group_fails_closed(raw):
    """This used to drop unknown names and return None for "nothing left" —
    and None means *inherit everything*. So any plausible name a model invented
    silently granted the full toolset instead of narrowing it."""
    from cagentic.coding_tools import UnknownToolGroup

    with pytest.raises(UnknownToolGroup):
        _requested_groups({"tools": raw})


def test_a_restricted_child_only_gets_what_it_asked_for(workspace, monkeypatch):
    seen: dict = {}
    import cagentic.subagent as sub

    real = sub.fork_subagent

    def spy(parent, prompt, **kw):
        seen.update(kw)
        return "ok"

    monkeypatch.setattr(sub, "fork_subagent", spy)
    from cagentic.coding_tools import t_agent_call
    from cagentic.tools import ToolContext

    state = AppState(workspace=workspace, home=workspace)
    parent = QueryEngine(client=SlowClient(), state=state, model="test", config={})
    t_agent_call(
        {"prompt": "x", "tools": ["files"]},
        ToolContext(root=workspace, state=state, engine=parent),
    )
    assert seen["tool_groups"] == {"files"}
    assert real is not spy  # sanity: we patched the module attribute, not the import


# ------------------------------------------------------------ fan-out --


@pytest.mark.parametrize(
    "groups,parallel",
    [
        ({"web"}, True),
        ({"web", "interaction"}, True),
        # files writes, mcp calls arbitrary server tools, system has config_set.
        ({"files"}, False),
        ({"mcp"}, False),
        ({"system"}, False),
        ({"web", "files"}, False),
        ({"files", "shell"}, False),
        ({"git"}, False),
        (None, False),
        (set(), False),
    ],
)
def test_only_a_child_that_cannot_change_anything_runs_in_parallel(groups, parallel):
    assert subagent_is_read_only(groups) is parallel


def test_the_parallel_safe_set_is_derived_not_listed():
    """It was a hand-written literal containing three groups that write. Deriving
    it from CONCURRENT_SAFE means a tool added to a group cannot quietly
    re-introduce that — the group just stops qualifying."""
    from cagentic.permissions import CONCURRENT_SAFE
    from cagentic.subagent import parallel_safe_groups
    from cagentic.tools import TOOL_GROUPS

    for group in parallel_safe_groups():
        writers = [t for t in TOOL_GROUPS[group] if t not in CONCURRENT_SAFE]
        assert not writers, f"{group} is called parallel-safe but contains {writers}"


def test_the_executor_agrees():
    assert _call_is_concurrent_safe(("agent_call", {"tools": ["web"]}, "tool"))
    assert not _call_is_concurrent_safe(("agent_call", {"tools": ["files"]}, "tool"))
    assert not _call_is_concurrent_safe(("agent_call", {"tools": ["shell"]}, "tool"))
    # A malformed restriction is the tool's problem to report; serial is the
    # safe answer here either way.
    assert not _call_is_concurrent_safe(("agent_call", {"tools": ["nonsense"]}, "tool"))
    assert not _call_is_concurrent_safe(("agent_call", {}, "tool"))
    # Unchanged for everything else.
    assert _call_is_concurrent_safe(("read_file", {}, "tool"))
    assert not _call_is_concurrent_safe(("run_bash", {}, "tool"))


def test_read_only_children_actually_overlap(executor):
    """The point of the whole exercise: three independent lookups should not
    cost three round trips in sequence."""
    calls = [("agent_call", {"prompt": f"f{i}", "tools": ["web"]}, "tool") for i in range(3)]
    started = time.time()
    events = list(executor.execute(calls))
    elapsed = time.time() - started

    assert len(results(events)) == 3
    # Two round trips each at 0.3s: ~0.6s overlapped, ~1.8s in sequence.
    assert elapsed < 1.4, f"three read-only sub-agents took {elapsed:.1f}s — not overlapping"


def test_unrestricted_children_stay_in_line(executor):
    calls = [("agent_call", {"prompt": f"f{i}"}, "tool") for i in range(3)]
    started = time.time()
    list(executor.execute(calls))
    elapsed = time.time() - started
    assert elapsed > 1.4, "an unrestricted sub-agent can write; it must not overlap"


def test_every_call_still_gets_exactly_one_result(executor):
    calls = [("agent_call", {"prompt": f"f{i}", "tools": ["web"]}, "tool") for i in range(3)]
    assert len(results(list(executor.execute(calls)))) == 3


# ------------------------------------------------------------- client --


class _Parent:
    def __init__(self, client):
        self.client = client
        self.model = "test"
        self.config: dict = {}
        self.state = AppState(workspace=Path.cwd(), home=Path.home())


def test_an_injected_client_is_reused():
    """A caller that handed QueryEngine a particular client meant it — quietly
    building one from config instead would ignore that."""

    class Plain:
        pass

    client = Plain()
    assert own_client(_Parent(client)) is client


def test_a_client_with_a_shared_session_is_not_shared():
    """The cloud clients keep one requests.Session, which is not thread-safe,
    and the background executor already runs several sub-agents at once."""

    class Cloud:
        _session = object()

    client = Cloud()
    assert own_client(_Parent(client)) is not client


# ------------------------------------------- which model it works with --


@pytest.fixture()
def model_for(monkeypatch):
    """What a helper gets when the model of a chat with *own* asks for *wanted*."""
    monkeypatch.setattr("cagentic.local_models.in_memory", lambda _c, name: name != "asleep")

    def ask(own: str, wanted: str) -> tuple[str, str, str]:
        parent = _Parent(object())
        parent.config = {"providers": {p: {"api_key": "k"} for p in ("openai", "anthropic")}}
        parent.model = parse_model(own)[1]
        parent.state.update(active_model_spec=own)
        client, model, spec, instead = _model_for(parent, wanted)
        assert parse_model(spec)[1] == model
        provider = type(client).__name__.removesuffix("Client").lower()
        return provider if client is not parent.client else "", model, instead

    return ask


@pytest.mark.parametrize(
    "own, wanted, gets",
    [
        ("qwen3:8b", "", ("", "qwen3:8b")),
        ("qwen3:8b", "qwen3:8b", ("", "qwen3:8b")),
        ("qwen3:8b", "gemma3:4b", ("ollama", "gemma3:4b")),  # in memory as well
        ("openai:gpt-5", "gpt-5-mini", ("openai", "gpt-5-mini")),
        ("openai:gpt-5", "openai:gpt-5-mini", ("openai", "gpt-5-mini")),
        ("openai:gpt-5", "ollama:gemma3:4b", ("ollama", "gemma3:4b")),
    ],
)
def test_a_helper_can_work_with_another_model(model_for, own, wanted, gets):
    # "gpt-5-mini" was taken for one of Ollama's, and "openai:gpt-5-mini" was sent as the name.
    assert model_for(own, wanted) == (*gets, "")


@pytest.mark.parametrize(
    "own, wanted, why",
    [
        # A chat with a local model was sent to a company because the model made up a name.
        ("qwen3:8b", "openai:gpt-5", "this chat isn't sent to anybody else"),
        ("qwen3:8b", "gpt-oss:120b-cloud", "this chat isn't sent to anybody else"),
        ("openai:gpt-5", "anthropic:claude-sonnet-5", "this chat isn't sent to anybody else"),
        # And one that isn't in memory pushed out the model of the chat.
        ("qwen3:8b", "asleep", "it isn't in memory"),
    ],
)
def test_a_helper_does_not_get_every_model_a_model_asks_for(model_for, own, wanted, why):
    instead = f"{wanted} wasn't used: {why}. This is {own}."
    assert model_for(own, wanted) == ("", parse_model(own)[1], instead)


def test_the_answer_says_which_model_it_is_from_instead(workspace):
    state = AppState(workspace=workspace, home=workspace, active_model_spec="qwen3:8b")
    parent = QueryEngine(client=SlowClient(0), state=state, model="qwen3:8b", config={})
    answer = fork_subagent(parent, "look", model="openai:gpt-5")
    assert answer.startswith("(openai:gpt-5 wasn't used:") and answer.endswith("done reading")
