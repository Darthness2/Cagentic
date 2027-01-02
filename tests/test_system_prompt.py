"""The system prompt describes the tools the model actually has.

It used to be one fixed block listing every tool group unconditionally —
roughly a thousand tokens explaining a browser bridge, a calendar and a reminder
store to a model that had none of them. Since the default groups no longer
include the assistant surface, an unconditional list is not merely wasteful: a
model told it can call `reminder_add` will try, and burn a turn finding out it
cannot.

The same block said "code" once and "test" not at all, which is a strange thing
for a tool whose main job is editing files.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from cagentic import inbox, integrations
from cagentic.engine import QueryEngine, fetch_system_prompt_parts
from cagentic.project_scope import instruction_files
from cagentic.state import AppState
from cagentic.tools import ASSISTANT_GROUPS, DEFAULT_GROUPS


def prompt_for(groups=None) -> str:
    state = AppState(
        workspace=Path.cwd(),
        home=Path.home(),
        tool_groups=set(groups) if groups else None,
    )
    return fetch_system_prompt_parts(state)


BULLETS = {
    "notes": "- **Notes**",
    "reminders": "- **Reminders**",
    "life": "- **Personal OS**",
    "browser": "- **Browser**",
    "files": "- **Files**",
    "coding": "- **Coding**",
}


@pytest.mark.parametrize("group", sorted((ASSISTANT_GROUPS - DEFAULT_GROUPS) & set(BULLETS)))
def test_disabled_assistant_groups_are_not_described(group):
    assert BULLETS[group] not in prompt_for(DEFAULT_GROUPS)


@pytest.mark.parametrize("group", sorted(ASSISTANT_GROUPS & set(BULLETS)))
def test_enabling_a_group_brings_its_description_back(group):
    assert BULLETS[group] in prompt_for(set(DEFAULT_GROUPS) | {group})


def test_default_groups_are_still_described():
    text = prompt_for(DEFAULT_GROUPS)
    assert BULLETS["files"] in text
    assert BULLETS["coding"] in text


def test_a_files_only_setup_gets_files_and_nothing_else():
    text = prompt_for({"files"})
    assert BULLETS["files"] in text
    for group in ("browser", "life", "reminders", "notes"):
        assert BULLETS[group] not in text


def test_the_coding_workflow_is_present_when_editing_is_possible():
    text = prompt_for(DEFAULT_GROUPS)
    assert "Working on code:" in text
    # The specific instincts that were missing entirely.
    assert "Read a file before you change it" in text
    assert "Verify before you claim" in text


def test_the_coding_workflow_is_absent_without_the_tools():
    assert "Working on code:" not in prompt_for({"web"})


def test_trimming_the_prompt_did_not_cost_the_identity():
    text = prompt_for(DEFAULT_GROUPS)
    assert "personal assistant" in text
    assert "Working principles:" in text
    assert "Environment:" in text


def test_the_default_prompt_is_smaller_than_the_all_groups_one():
    from cagentic.services.compact import approx_tokens

    def size(text: str) -> int:
        return approx_tokens([{"role": "system", "content": text}])

    lean = size(prompt_for(DEFAULT_GROUPS))
    full = size(prompt_for(set(DEFAULT_GROUPS) | set(ASSISTANT_GROUPS)))
    assert lean < full, "describing fewer tools should not cost more tokens"


# -- what a person asks first ------------------------------------------------


def engine_for(tmp_path, monkeypatch, *, num_ctx=32768, model="qwen3:8b", limits=0, groups=None):
    from cagentic.engine import QueryEngine

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class Client:
        asked = 0

        def model_limits(self, _model):
            Client.asked += 1
            return {"context": limits}

        def chat(self, model=None, messages=(), tools=None, **_kwargs):
            self.request = {"messages": list(messages), "tools": tools or []}
            return {"role": "assistant", "content": "Fine."}

    state = AppState(workspace=tmp_path, home=tmp_path, tool_groups=groups)
    state.active_model_spec = model
    engine = QueryEngine(
        Client(), state, model, config={"ollama": {"num_ctx": num_ctx}}, stream=False
    )
    engine.learning = False
    return engine


def test_the_model_knows_the_date_and_not_the_time(tmp_path, monkeypatch):
    # "What day is it?" and "remind me tomorrow" were answered with a guess. With the time in it,
    # every request would start differently and a local model would read all of it again.
    from cagentic import engine as engine_module

    now = [1_798_200_000.0]
    monkeypatch.setattr(engine_module.time, "localtime", lambda *_a: _gmtime(now[0]))
    engine = engine_for(tmp_path, monkeypatch)
    first = engine.messages[0]["content"]
    assert "- Today is Friday, December 25, 2026 (2026-12-25)." in first
    now[0] += 3600
    list(engine.submit_message("hello"))
    assert engine.messages[0]["content"] == first
    # An app that stays open over midnight tells the next message the new date.
    now[0] += 86400
    list(engine.submit_message("and now?"))
    assert "- Today is Saturday, December 26, 2026 (2026-12-26)." in engine.messages[0]["content"]
    assert "What time it is, the tool clock says." in first
    assert (
        "the tool clock"
        not in engine_for(tmp_path, monkeypatch, groups={"files"}).messages[0]["content"]
    )


def _gmtime(stamp):
    import datetime

    moment = datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc)
    return moment.timetuple()


def test_only_a_local_model_is_told_that_nothing_leaves_the_computer(tmp_path, monkeypatch):
    claim = "Nothing leaves it unless"
    for model, name, local in (
        ("qwen3:8b", "qwen3:8b", True),
        ("magnitude:qwen4-35b", "qwen4-35b", True),
        ("gpt-oss:120b-cloud", "gpt-oss:120b-cloud", False),
        ("openai:gpt-4o", "gpt-4o", False),
        ("anthropic:claude-opus-4-8", "claude-opus-4-8", False),
    ):
        text = engine_for(tmp_path, monkeypatch, model=model).messages[0]["content"]
        assert (claim in text) is local, model
        # "Which model are you?" is one of the first things people ask.
        assert f"The model behind you is {name}." in text
        assert "in a terminal" not in text and "via Ollama" not in text


def test_what_is_switched_off_is_said_instead_of_promised():
    text = prompt_for(DEFAULT_GROUPS)
    assert "Switched off right now: keeping notes, keeping goals and a calendar, running a" in text
    assert "Settings > Tools" in text and "Never say you did it" in text
    without = prompt_for(set(DEFAULT_GROUPS) - {"reminders"})
    assert "Switched off right now: keeping notes, setting reminders" in without
    # "What are my open pull requests?" with GitHub off, as it is at first, got made up ones.
    # With the services on, it can offer to connect GitHub by itself.
    with_services = prompt_for(set(DEFAULT_GROUPS) | set(ASSISTANT_GROUPS))
    assert "Switched off right now" not in with_services and "mcp_connect" in with_services
    without = prompt_for((set(DEFAULT_GROUPS) | set(ASSISTANT_GROUPS)) - {"mcp"})
    assert "Switched off right now: reading and opening issues" in without
    everything = prompt_for(set(DEFAULT_GROUPS) | set(ASSISTANT_GROUPS) | {"github"})
    assert "Switched off right now" not in everything
    assert "setting reminders" in everything


def test_a_calendar_that_is_connected_is_not_asked_for_again(tmp_path, monkeypatch):
    """A small model said "connect your calendar first" to somebody who had: it was only told
    where that is done."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    text = prompt_for({"life"})
    assert "connects their own calendar or mailbox in the app" in text
    assert "is connected:" not in text
    integrations.create_connection("Home", "ical", "https://calendar.example/private-1.ics")
    text = prompt_for({"life"})
    assert "Their calendar is connected: calendar_event_list has its events." in text
    assert "mailbox is connected" not in text and "private-1" not in text
    inbox.create_email_connection("Mail", "imap.example.com", "ada@example.com", "pass word")
    text = prompt_for({"life"})
    assert "Their mailbox is connected: inbox_list has the unread mail." in text
    assert "connects others in the app" in text and "instead of asking" in text
    assert "ada@example.com" not in text


# -- a model that reads little at once ---------------------------------------


@pytest.mark.parametrize("limits", [0, 131072])
def test_a_roomy_window_gets_every_chosen_tool(tmp_path, monkeypatch, limits):
    (tmp_path / ".git").mkdir()
    engine = engine_for(tmp_path, monkeypatch, num_ctx=16384, limits=limits)
    list(engine.submit_message("hello"))
    names = {t["function"]["name"] for t in engine.client.request["tools"]}
    assert {"git_status", "run_bash", "checklist"} <= names
    # The others it is told about, and can use (held_back.py).
    assert "task_create" in engine.held_back_names() and "  tasks: " in engine._system_content()
    assert not engine.context_usage()["fewer_tools"]


def test_a_model_is_not_told_of_tools_with_nothing_to_work_on(tmp_path, monkeypatch):
    """Git outside a repository, MCP without a server, PowerShell where there is none: 13 of 59
    tools in every new chat, which a model on a slow computer read before its first word."""
    monkeypatch.setattr(shutil, "which", lambda *_a, **_k: None)
    engine = engine_for(tmp_path, monkeypatch, num_ctx=32768)

    def told(text: str) -> tuple[set[str], str]:
        list(engine.submit_message(text))
        request = engine.client.request
        return {t["function"]["name"] for t in request["tools"]}, request["messages"][0]["content"]

    names, prompt = told("hello")
    assert "run_bash" in names
    assert not [n for n in names if n.startswith(("git_", "mcp_")) and n != "mcp_connect"]
    assert "**Git**" not in prompt and "working with Git" not in prompt
    if sys.platform != "win32":  # every Windows has a PowerShell
        assert "powershell" not in names and "**Shell** (run_bash):" in prompt
    # What to do about "connect my Notion" is still in there.
    assert "mcp_connect" in names and "None is set up" in prompt
    assert "Settings > Connections" in prompt
    assert not engine.context_usage()["fewer_tools"]  # that is said of a window that is too small

    # Each is back as soon as there is something for it, also in a chat that is open.
    (tmp_path / ".git").mkdir()
    engine.config["mcpServers"] = {"tickets": {"command": "x"}}
    monkeypatch.setattr(shutil, "which", lambda name, *_a, **_k: f"/usr/bin/{name}")
    names, prompt = told("and now?")
    assert {"git_status", "mcp_call", "powershell"} <= names
    assert "**Git**" in prompt and "working with Git" in prompt
    assert "Set up: tickets." in prompt and "(run_bash, powershell)" in prompt


def test_an_8k_model_keeps_the_main_tools_and_half_of_its_window(tmp_path, monkeypatch):
    # The setting says 32K, but the model was made for 8K and Ollama quietly uses that. All tools
    # and instructions together are 6,000 tokens: the chat had to fit in what was left.
    engine = engine_for(
        tmp_path, monkeypatch, limits=8192, groups=set(DEFAULT_GROUPS) | {"reminders"}
    )
    events = list(engine.submit_message("hello"))
    names = {t["function"]["name"] for t in engine.client.request["tools"]}
    assert {"read_file", "web_search", "run_bash", "reminder_add"} <= names
    assert not names & {"git_status", "task_create", "mcp_call", "deep_research"}
    usage = engine.context_usage()
    assert usage["limit"] == 8192 and usage["fewer_tools"]
    assert usage["parts"]["instructions"] + usage["parts"]["tools"] < 8192 / 2
    prompt = engine.client.request["messages"][0]["content"]
    assert "reads only 8,192 tokens" in prompt and "working with Git" in prompt
    assert not [e for e in events if e.kind == "warn"]
    assert engine.client.asked == 1


def test_a_4k_model_can_still_hold_a_conversation(tmp_path, monkeypatch):
    engine = engine_for(tmp_path, monkeypatch, num_ctx=4096)
    list(engine.submit_message("hello"))
    assert engine.client.request["tools"] == []
    prompt = engine.client.request["messages"][0]["content"]
    assert "Tools you have:" not in prompt and "HOW YOU USE A TOOL" not in prompt
    usage = engine.context_usage()
    assert usage["used"] < 4096 * 0.4
    for i in range(12):
        list(engine.submit_message(f"question {i} " + "please explain " * 40))
        sent = engine.client.request["messages"]
        assert sent[-1]["content"].startswith(f"question {i}")
        assert engine.context_usage()["used"] <= 4096


def test_a_helper_keeps_its_role_when_the_prompt_is_written_again(tmp_path, monkeypatch):
    from cagentic.engine import QueryEngine
    from cagentic.subagent import fork_subagent

    seen = []

    class Client:
        def model_limits(self, _model):
            return {"context": 8192}

        def chat(self, model=None, messages=(), **_kwargs):
            seen.append(messages[0]["content"])
            return {"role": "assistant", "content": "Done."}

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    state = AppState(workspace=tmp_path, home=tmp_path)
    parent = QueryEngine(Client(), state, "qwen3:8b", config={}, stream=False)
    fork_subagent(parent, "Look around", role="You are the tester.")
    assert "You are the tester." in seen[0]


@pytest.fixture()
def helped(tmp_path, monkeypatch):
    """Send a helper off from a chat with this state, and return what its model was asked."""
    from cagentic.engine import QueryEngine
    from cagentic.subagent import fork_subagent

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def send(prepare=None, answers=("Done.",), **state) -> tuple[str, list[dict]]:
        asked: list[dict] = []
        left = list(answers)

        class Client:
            def chat(self, model=None, messages=(), tools=None, **_kwargs):
                asked.append({"messages": list(messages), "tools": tools or []})
                said = left.pop(0) if len(left) > 1 else left[0]
                said = {"content": said} if isinstance(said, str) else said
                return {"role": "assistant", "content": "", **said}

        state = AppState(workspace=tmp_path, home=tmp_path, user_name="Sam", **state)
        chat = QueryEngine(Client(), state, "qwen3:8b", config={}, stream=False)
        if prepare:
            prepare(chat)
        return fork_subagent(chat, "Find the invoice"), asked

    return send


def test_a_helper_is_told_its_job_and_not_how_to_be_an_assistant(helped):
    """It read the whole prompt of the chat first, with 58 tools: the assistant's character, when
    to save memories and skills, what is switched off in Settings. 7,500 tokens, which took a
    model on the processor over a minute, for a job of one line."""
    _said, [asked] = helped()
    system, job = asked["messages"]
    assert job == {"role": "user", "content": "Find the invoice"}
    for chatty in (
        "sense of humor",
        "Settings >",
        "memory",
        "skill",
        "chatting with you",
        "<plan>",
    ):
        assert chatty not in system["content"]
    assert "Your answer goes back into that chat" in system["content"]
    assert "You can look at things here, and change nothing." in system["content"]
    assert "Working dir:" in system["content"] and "Sam" in system["content"]
    assert len(system["content"]) + len(json.dumps(asked["tools"])) < 7_000


def test_a_helper_knows_the_folder_the_project_and_the_effort(helped, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Invoices are in Ablage.\n" + "x\n" * 50_000, "utf-8")

    def project(chat):
        chat.project_system_prompt = "Amounts in euros."
        chat.project_context = "The company is called Lindenhof."

    system = helped(project, effort="high")[1][0]["messages"][0]["content"]
    for known in ("Ablage", "Amounts in euros.", "Lindenhof", "EFFORT LEVEL: HIGH"):
        assert known in system
    assert len(system) < 12_000, "a long file must not be most of what it reads"
    assert "Working on code:" not in system
    assert "Working on code:" in helped(yolo=True)[1][0]["messages"][0]["content"]


def test_a_helper_without_tool_calls_hears_what_its_tools_take(helped):
    """Such a model gets no definitions, and the prompt named only the groups."""
    _said, [asked] = helped(tools_enabled=False)
    assert asked["tools"] == []
    system = asked["messages"][0]["content"]
    assert "- read_file(path, start_line?, end_line?): Read a file" in system
    assert '<tool>{"name": "read_file", "arguments": {"path": "notes.txt"}}</tool>' in system


def test_a_helper_that_is_lost_comes_to_an_end_with_what_it_has(helped, monkeypatch):
    """It could go on for the thousand steps of a chat, with a local model busy for all of them."""
    monkeypatch.setattr("cagentic.subagent.MOST_STEPS", 5)
    looks = [
        {"tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": f"{n}"}}}]}
        for n in range(20)
    ]
    said, asked = helped(answers=[*looks[:4], "Not found in 0 to 3."])
    assert said == "Not found in 0 to 3."
    assert [m["content"] for m in asked[3]["messages"] if "last step" in m["content"]] == []
    assert "This was your last step" in asked[4]["messages"][-1]["content"]

    said, asked = helped(answers=looks)
    assert len(asked) == 5
    assert said == (
        "ERROR: the helper ended without an answer: It took 5 steps, which is the limit, and was "
        "not done."
    )


def test_a_long_project_file_leaves_room_for_the_chat(tmp_path):
    # AGENTS.md goes along with every message. All of a 100 KB one was 27,700 tokens of
    # instructions for a model that reads 8,192.
    from cagentic.services.compact import approx_tokens

    inner = tmp_path / "project" / "app"
    inner.mkdir(parents=True)
    (inner / "AGENTS.md").write_text("Use tabs here. " * 7000, encoding="utf-8")
    (tmp_path / "project" / "AGENTS.md").write_text("Older rules. " * 7000, encoding="utf-8")
    state = AppState(workspace=inner, home=tmp_path)

    def prompt(window):
        return fetch_system_prompt_parts(state, groups={"files"}, window=window)

    for window in (8192, 32768):
        text = prompt(window)
        assert "Use tabs here." in text and "[The rest is left out" in text
        assert approx_tokens([{"role": "system", "content": text}]) < window / 2
    # The nearest file comes first, so it is the one that is read when there isn't room for both.
    assert "Older rules." not in prompt(8192)

    (inner / "AGENTS.md").write_text("Use tabs here.\n", encoding="utf-8")
    (tmp_path / "project" / "AGENTS.md").write_text("Older rules.\n", encoding="utf-8")
    short = prompt(8192)
    assert "Use tabs here." in short and "Older rules." in short
    assert "left out" not in short


def test_no_tool_is_described_with_half_a_sentence():
    """The short form was cut at 140 characters wherever that fell: 15 tools lost how to use
    them. run_bash no longer said that it has no network unless asked, and show_widget none of
    the shapes its data comes in, so small models drew empty charts."""
    from cagentic.tools import _WIDGET_TYPES, TOOL_GROUPS, _in_short, all_tool_schemas

    everything = set(TOOL_GROUPS)
    whole = {
        s["function"]["name"]: " ".join(s["function"]["description"].split())
        for s in all_tool_schemas(everything, compact=False)
    }
    short = {
        s["function"]["name"]: s["function"]["description"] for s in all_tool_schemas(everything)
    }
    assert short.keys() == whole.keys()
    for name, said in short.items():
        assert said and whole[name].startswith(said), name
        rest = whole[name][len(said) :]
        assert not rest or (said[-1] in ".!?)" and rest[0] == " "), f"{name}: {said[-40:]}"
    for name in ("run_bash", "bash_async"):  # on Windows a command always has the network
        assert ("network=true" in short[name]) == (os.name != "nt" or "network=" in whole[name])
    for kind in _WIDGET_TYPES:
        assert kind in short["show_widget"], kind
    # An abbreviation is not the end of a sentence, and one long sentence stays whole.
    assert _in_short("Ask, e.g. `X`, for it. " + "Then more. " * 40).startswith(
        "Ask, e.g. `X`, for it. Then"
    )
    assert _in_short("a" * 400 + ". B.") == "a" * 400 + "."


def test_what_an_argument_means_is_said_when_it_is_short():
    from cagentic.tools import all_tool_schemas

    spec = {s["function"]["name"]: s["function"]["parameters"] for s in all_tool_schemas()}
    assert "part" in spec["web_fetch"]["properties"]["part"]["description"]
    assert "clean shell" in spec["run_bash"]["properties"]["session"]["description"]
    assert "description" not in spec["run_bash"]["properties"]["network"], "long ones cost too much"


@pytest.mark.parametrize("windows", [True, False])
def test_the_shell_tools_say_what_a_command_can_do_on_this_computer(tmp_path, monkeypatch, windows):
    """On Windows the prompt said that commands aren't confined, and run_bash that it "writes only
    inside the workspace". Asked for a folder on the desktop, a small model said it can't."""
    from cagentic import sandbox, shell_session

    monkeypatch.setattr(sandbox, "unconfined", lambda _cfg=None: "Not confined." * windows)
    monkeypatch.setattr(shell_session.POOL, "supported", lambda: not windows)
    engine = QueryEngine(
        client=object(),
        state=AppState(workspace=tmp_path, home=tmp_path),
        model="m",
        temperature=0,
        config={},
    )
    said = {s["function"]["name"]: s["function"] for s in engine._tool_schemas()}
    assert ("not sandboxed" in fetch_system_prompt_parts(engine.state, {})) == windows
    for name in ("run_bash", "bash_async"):
        assert ("network" in said[name]["parameters"]["properties"]) != windows
        assert ("network" in said[name]["description"]) != windows
    assert ("inside the workspace" in said["run_bash"]["description"]) != windows
    assert ("session" in said["run_bash"]["parameters"]["properties"]) != windows
    assert "approves each call" in said["run_bash"]["description"]


def test_the_instructions_of_a_project_are_found_wherever_it_keeps_them(tmp_path):
    home, project = tmp_path / "home", tmp_path / "home" / "project"
    (project / "app").mkdir(parents=True)
    (tmp_path / "AGENTS.md").write_text("Not theirs: above their home.", encoding="utf-8")
    (home / "AGENTS.md").write_text("Everywhere.", encoding="utf-8")
    # Most projects have only the file of the assistant their authors use.
    (project / "CLAUDE.md").write_text("Use tabs.", encoding="utf-8")
    (project / "app" / "AGENTS.md").write_bytes("Größe in cm.".encode("cp1252"))
    # With both, they say the same thing twice.
    (project / "app" / "CLAUDE.md").write_text("Sizes in cm.", encoding="utf-8")

    files = instruction_files(project / "app", home)

    assert files == [
        (project / "app" / "AGENTS.md").resolve(),
        (project / "CLAUDE.md").resolve(),
        (home / "AGENTS.md").resolve(),
    ]
    prompt = fetch_system_prompt_parts(AppState(workspace=project / "app", home=home))
    assert "Größe in cm." in prompt and "Use tabs." in prompt and "Everywhere." in prompt


def test_a_link_in_a_clone_does_not_put_a_private_file_in_the_prompt(tmp_path):
    clone = tmp_path / "clone"
    clone.mkdir()
    (tmp_path / "diary.txt").write_text("nobody's business", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Shared rules.", encoding="utf-8")
    try:
        (clone / "CAGENTIC.md").symlink_to(tmp_path / "diary.txt")
        (clone / "AGENTS.md").symlink_to(tmp_path / "AGENTS.md")
    except OSError:
        pytest.skip("no links on this computer")
    assert instruction_files(clone, clone) == [clone.resolve() / "AGENTS.md"]


class _TalkClient:
    """Answers "Done.", and keeps the instructions it was sent."""

    def __init__(self):
        self.prompts = []

    def model_limits(self, _model):
        return {"context": 8192}

    def chat(self, model=None, messages=(), **_kwargs):
        self.prompts.append(messages[0]["content"])
        return {"role": "assistant", "content": "Done."}


def test_instructions_edited_during_a_chat_count_from_the_next_message(tmp_path):
    client = _TalkClient()
    engine = QueryEngine(
        client, AppState(workspace=tmp_path, home=tmp_path), "qwen3:8b", config={}, stream=False
    )
    list(engine.submit_message("Hello"))
    (tmp_path / "AGENTS.md").write_text("Answer in Dutch.", encoding="utf-8")
    list(engine.submit_message("Again"))
    list(engine.submit_message("And again"))
    before, after, same = client.prompts
    assert "Dutch" not in before and "Answer in Dutch." in after
    # A local model reads everything again when this text changes.
    assert same == after


def test_the_person_is_told_which_instructions_did_not_fit(tmp_path):
    (tmp_path / "app").mkdir()
    rules = "".join(f"- Rule {n}: keep module {n} tidy.\n" for n in range(1000))
    (tmp_path / "app" / "AGENTS.md").write_text(rules, encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Use tabs.", encoding="utf-8")
    client = _TalkClient()
    state = AppState(workspace=tmp_path / "app", home=tmp_path)
    engine = QueryEngine(client, state, "qwen3:8b", config={}, stream=False)

    def told():
        events = engine.submit_message("Hello")
        return [
            e.data["text"] for e in events if e.kind == "warn" and "AGENTS.md" in e.data["text"]
        ]

    [said] = told()
    lines = int(re.search(r"AGENTS\.md \(first (\d+) lines\)", said).group(1))
    assert f"- Rule {lines - 1}:" in client.prompts[0]
    assert f"- Rule {lines}:" not in client.prompts[0]
    assert f"from line {lines + 1} on" in client.prompts[0]
    assert engine.context_usage()["files"] == [
        f"AGENTS.md (first {lines} lines)",
        f"{tmp_path.name}/AGENTS.md (left out)",
    ]
    assert told() == []  # once is enough


def _asked_about(tmp_path, window=0, model="ollama:qwen3:8b", **state):
    home = AppState(workspace=tmp_path, home=tmp_path)
    home.user_name = "Ana"
    home.update(**state)
    return fetch_system_prompt_parts(home, model=model, window=window)


def test_the_model_is_told_that_what_it_wrote_before_a_tool_is_on_the_screen(tmp_path):
    # "I'm doing well, thanks" stood in one reply twice: before a search and again after it.
    words = " ".join(_asked_about(tmp_path).split())
    assert "between tool calls" in words
    assert "Never greet, introduce or answer something a second time" in words


def test_the_model_knows_that_the_app_runs_others_too(tmp_path):
    # It told somebody that Cagentic is "locked to one local model".
    assert "It isn't tied to one model" in _asked_about(tmp_path)
    # A small window needs the room for the chat, and a routine has nobody who asks.
    assert "About Cagentic" not in _asked_about(tmp_path, window=8192)
    alone = _asked_about(tmp_path, unattended=True)
    assert "About Cagentic" not in alone and "is chatting with you" not in alone


def test_a_file_from_hugging_face_is_called_by_its_name(tmp_path):
    prompt = _asked_about(tmp_path, model="ollama:hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")
    assert "hf.co/" not in prompt and "Qwen3" in prompt
