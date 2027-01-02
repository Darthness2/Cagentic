"""What a model on this computer reads before its first word, and what is told meanwhile.

"Hey" came with 30,839 tokens to a model that ran on the processor for want of room, and the page
said "Reading your message" for 19 minutes (Jan 2027).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cagentic import ollama_client, ollama_log
from cagentic.engine import QueryEngine
from cagentic.ollama_client import OllamaClient
from cagentic.ollama_log import Placement, Reading
from cagentic.state import AppState
from cagentic.tools import TOOL_GROUPS, t_tool_search

LOAD = """\
time=2027-01-02T00:50:14 level=INFO msg="starting llama-server" cmd="llama-server -c 64000 -b 1024 -ub 1024 --flash-attn auto"
common_params_fit_impl: projected to use 31268 MiB of device memory vs. 25558 MiB of free device memory
common_params_fit_impl: cannot meet free memory target of 2372 MiB, need to reduce device memory by 8082 MiB
common_params_fit_impl:   - MTL0 (Apple M2 Max): 49 layers,  22371 MiB used,   3187 MiB free
common_params_fit_impl:   - MTL0 (Apple M2 Max): 49 layers (45 overflowing),  23155 MiB used,   2403 MiB free
load_tensors: offloaded 49/49 layers to GPU
llama_kv_cache:       MTL0 KV buffer size =  2400.00 MiB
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
    for noted in (
        ollama_client._BATCHES,
        ollama_client._SPILLED,
        ollama_client._SHORTENED,
        ollama_client._LAST_ASKED,
    ):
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
    assert {"read_file", "web_search", "reminder_add", "tool_search"} <= names
    assert not names & {"inbox_list", "browser_open", "task_create", "github_api"}
    prompt = engine._system_content()
    assert "More tools" in prompt and "\n  browser: " in prompt
    assert "Not possible with this model" not in prompt and "Switched off right now" not in prompt


def test_what_has_a_look_alike_is_given_in_full(tmp_path):
    """With only reminder_add in sight, an appointment became a reminder. With only the tool that
    adds one, moving it added a second."""
    names = _names(_engine(tmp_path, groups=set(TOOL_GROUPS)))
    assert {"calendar_event_add", "calendar_event_update", "goal_create", "note_write"} <= names
    assert "calendar_event_add" not in _names(_engine(tmp_path))


def test_what_the_person_switched_off_stays_off(tmp_path):
    engine = _engine(tmp_path)
    engine.messages.append({"role": "user", "content": "Which tabs are open in Chrome?"})
    assert "browser" not in engine.held_back() and "\n  browser: " not in engine._system_content()
    assert "browser_tabs" not in _names(engine)


@pytest.mark.parametrize("spec", ["openai:gpt-5", "gpt-oss:120b-cloud"])
def test_a_cloud_model_gets_all_of_them(tmp_path, spec):
    engine = _engine(tmp_path, spec, groups=set(TOOL_GROUPS))
    assert not engine.held_back() and "task_create" in _names(engine)
    assert "More tools" not in engine._system_content()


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


@pytest.mark.parametrize(
    "asked, brings",
    [
        ("Which tabs do I have open in Chrome?", "browser_tabs"),
        ("List the open issues of my GitHub repository", "gh_list_issues"),
        ("What did we talk about in the last chat?", "chat_search"),
        ("What is in my inbox?", "inbox_list"),
    ],
)
def test_a_message_brings_in_what_it_asks_for(tmp_path, asked, brings):
    """Qwen3 4B doesn't look for a tool it only read about, and used the wrong one it had."""
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    assert brings not in _names(engine)
    engine.messages.append({"role": "user", "content": asked})
    assert brings in _names(engine)
    engine.messages.append({"role": "assistant", "content": "Done."})
    engine.messages.append({"role": "user", "content": "Thanks"})
    assert brings in _names(engine)  # for the rest of the chat, or it is all read again


def test_ordinary_talk_and_attached_files_bring_in_none(tmp_path):
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    before = engine.held_back()
    for asked in ("Hey", "What is a good goal for a runner?", "Put the dentist in my calendar"):
        engine.messages.append({"role": "user", "content": asked})
    engine.messages.append(
        {"role": "user", "content": "Sum this up\nChrome", "_display_content": "Sum this up"}
    )
    engine.messages.append({"role": "tool", "name": "web_fetch", "content": "browser_open(url)"})
    assert engine.held_back() == before


def test_tool_search_brings_in_what_it_finds(tmp_path):
    asked = []

    def answer(model, messages, tools, **_how):
        asked.append((messages[0]["content"], {t["function"]["name"] for t in tools}))
        call = {"name": "tool_search", "arguments": {"query": "browser"}}
        calls = [{"id": "1", "function": call}] if len(asked) == 1 else []
        return {"role": "assistant", "content": "" if calls else "Hm.", "tool_calls": calls}

    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    engine.client = SimpleNamespace(host="http://127.0.0.1:9", chat=answer)
    list(engine.submit_message("Look at what I am reading"))
    (first, few), (second, more) = asked
    assert "browser_read" in more - few and not more & {"task_create", "github_api"}
    # Its instructions change in the same step, not with the next message.
    assert "\n  browser: " in first and "\n  browser: " not in second


def test_tool_search_by_words_brings_it_in_too(tmp_path):
    engine = _engine(tmp_path, groups=set(TOOL_GROUPS))
    ctx = SimpleNamespace(state=engine.state, engine=engine)
    found = t_tool_search({"query": "list the issues of a repo"}, ctx)
    engine.messages.append({"role": "tool", "name": "tool_search", "content": found})
    assert "github" not in engine.held_back()


# -- the batch ------------------------------------------------------------------------------------


def test_the_log_says_what_missed_the_graphics_card(log):
    log.write_text("older\n" + LOAD, encoding="utf-8")
    placed = ollama_log.placement("http://127.0.0.1:11434", 6)
    assert placed == Placement(True, 1024, 8082, 18911.23, 64000, 2400)
    assert placed.what_fits(32000) == (64000, 512)
    log.write_text(LOAD + FITS, encoding="utf-8")
    assert ollama_log.placement("http://127.0.0.1:11434", 0) == Placement(
        False, 512, 0, 9455.6, 64000
    )
    assert ollama_log.placement("http://127.0.0.1:11434", len(LOAD + FITS)) is None
    assert ollama_log.placement("http://192.168.1.5:11434", 0) is None  # its log isn't here


@pytest.mark.parametrize(
    "placed, fits",
    [
        (Placement(True, 512, 9772, 18700, 128000, 4000), (128000, 128)),
        (Placement(True, 512, 5000, 300, 128000, 12000), (64000, 512)),  # the chat takes the room
        (Placement(True, 512, 6200, 300, 128000, 12000), (64000, 128)),
        (Placement(True, 512, 11500, 300, 128000, 12000), None),  # only below the shortest
        (Placement(True, 1024, 9000, 400, 64000, 2000), None),  # the model itself is too big
        (Placement(False, 1024, 8082, 18911, 64000, 2000), None),
        (Placement(True, 0, 8082, 18911), None),
    ],
)
def test_less_only_where_it_makes_the_model_fit(placed, fits):
    assert placed.what_fits(32000) == fits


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


def test_a_chosen_context_without_room_is_made_shorter_and_that_is_said(log, tmp_path, monkeypatch):
    """Mete: nobody should have to change settings to get a usable speed."""
    asked = []

    def loads(client, model, call):
        options = client.memory_options(model)
        asked.append(options["num_ctx"])
        short = 5000 if options["num_ctx"] > 64000 else 0
        need = f"need to reduce device memory by {short} MiB\n9 layers (4 overflowing)\n"
        with open(log, "a", encoding="utf-8") as out:
            out.write(
                f'msg="starting llama-server" cmd="x -c {options["num_ctx"]} -ub 512"\n'
                f"{need if short else ''}MTL0 KV buffer size = 12000.00 MiB\n"
            )

    monkeypatch.setattr(OllamaClient, "_load", loads)
    engine = _engine(tmp_path)
    engine.config = {"host": "http://127.0.0.1:11434", "ollama": {"num_ctx": 128000}}
    engine.client = OllamaClient("http://127.0.0.1:11434", num_ctx=128000)
    model = engine.model
    engine.client.load(model)
    assert asked == [128000, 64000] and not engine.client.spilled(model)
    assert engine._window_told() == 64000  # the chat is shortened in time, and the meter is right
    (said,) = engine._tell_if_shortened()
    assert "128,000" in said.data["text"] and "64,000" in said.data["text"]
    assert not list(engine._tell_if_shortened())
    ollama_client._SHORTENED.clear()  # the next start: what was short of room may be gone
    ollama_client._BATCHES.clear()
    assert engine.client.memory_options(model) == {"num_ctx": 128000}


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


def test_a_context_that_was_set_up_twice_counts_once(log):
    # Inkling 2 on a Mac: without flash attention it starts over, and logs the same lines again.
    line = "llama_kv_cache:       MTL0 KV buffer size =  2400.00 MiB\n"
    off = "resolve_fused_ops: Flash Attention not supported, set to disabled\n"
    log.write_text(LOAD.replace(line, line + off + line), encoding="utf-8")
    assert ollama_log.placement("http://localhost:11434", 0).memory == 2400


def test_no_log_is_no_problem(monkeypatch, tmp_path):
    for file in (None, tmp_path / "none.log"):
        monkeypatch.setattr(ollama_log, "path", lambda file=file: file)
        assert ollama_log.mark("http://localhost:1") == 0
        assert ollama_log.reading("http://localhost:1") is None
        assert ollama_log.placement("http://localhost:1", 0) is None
