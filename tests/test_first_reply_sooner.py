"""What a model on this computer reads before its first word, and what is told meanwhile.

"Hey" came with 30,839 tokens to a model that ran on the processor for want of room, and the page
said "Reading your message" for 19 minutes (Jan 2027).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cagentic import held_back, ollama_client, ollama_log
from cagentic.engine import QueryEngine
from cagentic.ollama_client import OllamaClient
from cagentic.ollama_log import Placement, Reading
from cagentic.state import AppState
from cagentic.tools import TOOL_GROUPS, t_tool_search, t_use_tool

LOAD = """\
time=2027-01-02T00:50:14 level=INFO msg="starting llama-server" cmd="llama-server -c 64000 -b 1024 -ub 1024 --flash-attn auto"
common_params_fit_impl: projected to use 31268 MiB of device memory vs. 25558 MiB of free device memory
common_params_fit_impl: cannot meet free memory target of 2372 MiB, need to reduce device memory by 8082 MiB
common_params_fit_impl:   - MTL0 (Apple M2 Max): 49 layers,  22371 MiB used,   3187 MiB free
common_params_fit_impl:   - MTL0 (Apple M2 Max): 49 layers (45 overflowing),  23155 MiB used,   2403 MiB free
load_tensors: offloaded 49/49 layers to GPU
sched_reserve:       MTL0 compute buffer size = 18911.23 MiB
sched_reserve:        CPU compute buffer size =   649.02 MiB
mtmd_context:       MTL0 compute buffer size =   114.80 MiB
"""
FITS = """\
time=2027-01-02T00:51:14 level=INFO msg="starting llama-server" cmd="llama-server -c 64000 -b 512 -ub 512"
common_params_fit_impl: projected to use 21800 MiB of device memory vs. 25558 MiB of free device memory
load_tensors: offloaded 49/49 layers to GPU
sched_reserve:       MTL0 compute buffer size =  9455.60 MiB
"""
READS = (
    "slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   7168, "
    "progress = 0.23, t = 244.04 s / 29.37 tokens per second\n"
    "slot   operator(): id  0 | task 0 | cached n_tokens = 7168, memory_seq_rm [7168, end)\n"
    "[GIN] 2027/01/02 - 09:06:38 | 200 | 42.646us | 127.0.0.1 | GET /api/ps\n"
)


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for noted in (ollama_client._BATCHES, ollama_client._SPILLED, ollama_client._LAST_ASKED):
        noted.clear()


@pytest.fixture
def log(tmp_path, monkeypatch):
    file = tmp_path / "server.log"
    file.write_text("", encoding="utf-8")
    monkeypatch.setattr(ollama_log, "path", lambda: file)
    return file


def _engine(tmp_path, spec="qwen3:8b", groups=None, **state) -> QueryEngine:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return QueryEngine(
        client=SimpleNamespace(host="http://127.0.0.1:9"),
        state=AppState(
            workspace=work, home=tmp_path, active_model_spec=spec, tool_groups=groups, **state
        ),
        model=spec.partition(":")[2] if spec.startswith("openai:") else spec,
        config={"ollama": {"num_ctx": 64000}},
    )


def _names(engine) -> set[str]:
    return {schema["function"]["name"] for schema in engine._tool_schemas()}


# -- tools ----------------------------------------------------------------------------------------


def test_a_local_model_starts_with_few_tools_and_hears_of_the_rest(tmp_path):
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    names = _names(engine)
    assert {"read_file", "web_search", "reminder_add", "tool_search", "use_tool"} <= names
    assert not names & {"calendar_event_delete", "browser_open", "task_create", "github_api"}
    prompt = engine._system_content()
    assert "More tools" in prompt and "\n  life: " in prompt
    assert "Not possible with this model" not in prompt and "Switched off right now" not in prompt


def test_what_has_a_look_alike_is_given_in_full(tmp_path):
    """With only reminder_add in sight, an appointment became a reminder."""
    names = _names(_engine(tmp_path, groups=set(TOOL_GROUPS)))
    assert {"calendar_event_add", "goal_create", "note_write"} <= names
    assert "calendar_event_add" not in _names(_engine(tmp_path))


def test_what_the_person_switched_off_is_not_offered(tmp_path):
    engine = _engine(tmp_path)
    assert "life" not in engine.held_back() and "\n  life: " not in engine._system_content()
    found = t_tool_search({"query": "life"}, SimpleNamespace(state=engine.state, engine=engine))
    assert "use_tool" not in found


@pytest.mark.parametrize("spec", ["openai:gpt-5", "gpt-oss:120b-cloud"])
def test_a_cloud_model_gets_all_of_them(tmp_path, spec):
    engine = _engine(tmp_path, spec, groups=set(TOOL_GROUPS))
    assert not engine.held_back()
    assert "calendar_event_add" in _names(engine) and "use_tool" not in _names(engine)


def test_helpers_and_routines_are_left_alone(tmp_path):
    assert not _engine(tmp_path, unattended=True).held_back()
    assert not _engine(tmp_path, tool_allowlist=frozenset({"task_list"})).held_back()


def test_without_tool_search_nothing_is_held_back(tmp_path):
    assert not _engine(tmp_path, groups={"files", "life"}).held_back()


def test_a_repository_keeps_what_coding_takes(tmp_path):
    (tmp_path / "work" / ".git").mkdir(parents=True)
    names = _names(_engine(tmp_path))
    assert {"multi_edit", "git_diff", "checklist"} <= names and "task_create" not in names


def test_plan_mode_can_be_left_and_a_command_looked_after(tmp_path):
    names = _names(_engine(tmp_path))
    assert {"bash_async", "task_status", "task_stop"} <= names and "exit_plan_mode" not in names
    assert "exit_plan_mode" in _names(_engine(tmp_path, plan_mode=True))


def test_tool_search_says_how_to_call_what_is_held_back(tmp_path):
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    ctx = SimpleNamespace(state=engine.state, engine=engine)
    found = t_tool_search({"query": "add a calendar event"}, ctx)
    assert "use_tool" in found and "calendar_event_update(id: string, title?: string" in found
    assert "goal_update(" in t_tool_search({"query": "life"}, ctx)
    mixed = t_tool_search({"query": "reminder"}, ctx)
    assert "You have these, call them directly:" in mixed


@pytest.mark.parametrize(
    "asked, brings",
    [
        ("My appointment moved to 16:30, please change it in my calendar", "calendar_event_update"),
        ("Delete my running goal", "goal_list"),
        ("Which tabs do I have open in Chrome?", "browser_tabs"),
        ("List the open issues of my GitHub repository", "gh_list_issues"),
        ("What did we talk about in the last chat?", "chat_search"),
    ],
)
def test_the_tools_come_with_a_message_that_asks_for_them(asked, brings):
    """Qwen3 4B didn't look for a tool it only read about: 3 of 3 such requests went wrong."""
    held = {"life", "browser", "github", "notes", "tasks"}
    more = held_back.with_message(asked, held, "")
    assert f"\n{brings}(" in more and len(more) < 3000
    assert f"\n{brings}(" not in held_back.with_message(asked, held, more)  # once is enough
    assert held_back.with_message(asked, set(), "") == ""


def test_an_ordinary_message_brings_none():
    for asked in ("Hey", "Why is the sky blue?", "Create a file with three chores"):
        assert held_back.with_message(asked, set(TOOL_GROUPS), "") == ""


def test_what_comes_with_a_message_is_not_shown_as_the_persons_words(tmp_path):
    from cagentic.permissions import fetch_is_novel

    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    asked = []

    def answer(model, messages, **_how):
        asked.append(messages)
        return {"role": "assistant", "content": "Two tabs."}

    engine.client = SimpleNamespace(host="http://127.0.0.1:9", chat=answer)
    list(engine.submit_message("Which tabs are open in Chrome?"))
    said = next(m for m in engine.messages if m["role"] == "user")
    assert said["_display_content"] == "Which tabs are open in Chrome?"
    assert "\nbrowser_tabs(" in asked[-1][-1]["content"]
    assert not [key for key in asked[-1][-1] if key.startswith("_")]
    # Nor is it something read, after which an address the model makes up asks first.
    assert not fetch_is_novel({"url": "https://example.com/x"}, engine.messages)


@pytest.mark.parametrize(
    "arguments",
    [
        {"name": "goal_update", "arguments": {"title": "Run"}},
        {"name": "goal_update", "arguments": '{"title": "Run"}'},
        {"name": "goal_update", "title": "Run"},
    ],
)
def test_a_call_through_use_tool_is_the_call_it_stands_for(tmp_path, arguments):
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    msg = {"tool_calls": [{"id": "1", "function": {"name": "use_tool", "arguments": arguments}}]}
    calls, _ = engine._extract_calls(msg, "")
    assert calls == [("goal_update", {"title": "Run"}, "tool")]
    # The rules and the saved chat see that one, and the model what it wrote.
    assert msg["tool_calls"][0]["function"]["name"] == "goal_update"
    chat = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", **msg},
        {"role": "tool", "name": "goal_update", "content": "OK", "tool_call_id": "1"},
    ]
    sent = engine._as_sent(chat)
    function = sent[1]["tool_calls"][0]["function"]
    assert function["name"] == "use_tool"
    assert function["arguments"] == {"name": "goal_update", "arguments": {"title": "Run"}}
    assert sent[2]["name"] == "use_tool"
    assert chat[2]["name"] == "goal_update"


def test_use_tool_cannot_reach_what_is_switched_off(tmp_path):
    from cagentic.permissions import can_use_tool

    engine = _engine(tmp_path)
    function = {"name": "use_tool", "arguments": {"name": "goal_create", "arguments": {}}}
    engine._by_its_server(function)
    allowed, _ = can_use_tool(function["name"], {}, engine.state, lambda *_: "yes")
    assert function["name"] == "goal_create" and not allowed


def test_use_tool_without_a_name_says_how_it_is_meant():
    for args in ({}, {"name": "use_tool", "arguments": {}}, {"name": 3}):
        function = {"name": "use_tool", "arguments": dict(args)}
        held_back.meant(function)
        assert function["name"] == "use_tool"
    assert t_use_tool({}, None).startswith("ERROR:")


# -- the batch ------------------------------------------------------------------------------------


def test_the_log_says_what_missed_the_graphics_card(log):
    log.write_text("older\n" + LOAD, encoding="utf-8")
    placed = ollama_log.placement("http://127.0.0.1:11434", 6)
    assert placed == Placement(True, 1024, 8082, 18911.23)
    assert placed.smaller_batch() == 512
    log.write_text(LOAD + FITS, encoding="utf-8")
    assert ollama_log.placement("http://127.0.0.1:11434", 0) == Placement(False, 512, 0, 9455.6)
    assert ollama_log.placement("http://127.0.0.1:11434", len(LOAD + FITS)) is None
    assert ollama_log.placement("http://192.168.1.5:11434", 0) is None  # its log isn't here


@pytest.mark.parametrize(
    "placed, batch",
    [
        (Placement(True, 512, 9772, 18700), 128),
        (Placement(True, 1024, 9000, 400), 0),  # the model itself is too big
        (Placement(False, 1024, 8082, 18911), 0),
        (Placement(True, 0, 8082, 18911), 0),
    ],
)
def test_a_smaller_batch_only_where_it_makes_the_model_fit(placed, batch):
    assert placed.smaller_batch() == batch


class _Ollama:
    """Answers loads, and writes what the real one would write into its log."""

    def __init__(self, log, needs: int):
        self.log, self.needs, self.asked = log, needs, []

    def __call__(self, client, model, call):
        payload = {"model": model}
        client._apply_keep_alive(payload)
        options = payload["options"]
        self.asked.append(options.get("num_batch"))
        with open(self.log, "a", encoding="utf-8") as out:
            out.write(FITS if (options.get("num_batch") or 1024) <= self.needs else LOAD)


def _client(**dials) -> OllamaClient:
    return OllamaClient("http://127.0.0.1:11434", num_ctx=64000, load_options=dials)


def test_a_model_that_missed_the_card_is_loaded_with_a_batch_that_fits(log, monkeypatch):
    ollama = _Ollama(log, 512)
    monkeypatch.setattr(OllamaClient, "_load", lambda *a: ollama(*a))
    client = _client()
    client.load("inkling")
    assert ollama.asked == [None, 512] and not client.spilled("inkling")
    # Every later request says the same, or Ollama loads the model again for it.
    assert client.memory_options("inkling") == {"num_ctx": 64000, "num_batch": 512}
    assert "num_batch" not in client.memory_options("another")
    ollama_client._BATCHES.clear()  # the next start of the app
    ollama.asked.clear()
    _client().load("inkling")
    assert ollama.asked == [512]


def test_it_ends_when_no_batch_is_small_enough(log, monkeypatch):
    ollama = _Ollama(log, 0)
    monkeypatch.setattr(OllamaClient, "_load", lambda *a: ollama(*a))
    client = _client()
    client.load("inkling")
    assert len(ollama.asked) <= 4 and client.spilled("inkling")


@pytest.mark.parametrize("dial", [{"num_batch": 1024}, {"num_gpu": 20}])
def test_a_persons_own_setting_stands(log, monkeypatch, dial):
    ollama = _Ollama(log, 512)
    monkeypatch.setattr(OllamaClient, "_load", lambda *a: ollama(*a))
    client = _client(**dial)
    client.load("inkling")
    assert len(ollama.asked) == 1 and client.spilled("inkling")


# -- how far it has read --------------------------------------------------------------------------


def test_the_log_says_how_far_it_has_read(log):
    host = "http://localhost:11434"
    assert ollama_log.reading(host) is None
    log.write_text(LOAD + READS, encoding="utf-8")
    assert ollama_log.reading(host) == Reading(0.23, 817)
    log.write_text(LOAD + READS + "slot init_sampler: id  0 | task 0 | init\n", encoding="utf-8")
    assert ollama_log.reading(host) is None


def test_no_log_is_no_problem(monkeypatch, tmp_path):
    for file in (None, tmp_path / "none.log"):
        monkeypatch.setattr(ollama_log, "path", lambda file=file: file)
        assert ollama_log.mark("http://localhost:1") == 0
        assert ollama_log.reading("http://localhost:1") is None
        assert ollama_log.placement("http://localhost:1", 0) is None
