"""Budgeting context, and recovering when the model says the prompt is too long.

The failure this covers looked like a broken connection: the gateway was
reachable, the model was installed, and every turn ended in "non-streaming retry
also failed". The prompt was simply too long — and the engine's own estimate said
otherwise, because it counted the messages but not the tool schemas that ride
along with every request.
"""

from __future__ import annotations

import pytest
from cloud_services import CloudServices

from cagentic.engine import _context_overflow
from cagentic.services.compact import approx_schema_tokens, approx_tokens

# -- reading the provider's refusal -----------------------------------------


def test_ollamas_structured_overflow_is_understood():
    text = (
        'chat HTTP 400: {"error":"{\\"error\\":{\\"code\\":400,\\"message\\":\\"request '
        "(11582 tokens) exceeds the available context size (8192 tokens), try increasing "
        'it\\",\\"type\\":\\"exceed_context_size_error\\",\\"n_prompt_tokens\\":11582,'
        '\\"n_ctx\\":8192}}"}'
    )

    assert _context_overflow(text) == (11582, 8192)


def test_the_human_sentence_alone_is_enough():
    # Not every provider includes the machine-readable fields.
    text = "request (9000 tokens) exceeds the available context size (4096 tokens)"

    assert _context_overflow(text) == (9000, 4096)


def test_other_failures_are_not_mistaken_for_overflow():
    # These must keep taking the ordinary retry path.
    assert _context_overflow("connection reset by peer") is None
    assert _context_overflow("chat HTTP 500: internal error") is None
    assert _context_overflow("model 'x' not found") is None
    assert _context_overflow("") is None


def test_an_overflow_without_numbers_is_not_guessed_at():
    assert _context_overflow("exceeds the available context size") is None


# -- counting what actually goes on the wire --------------------------------


def test_tool_schemas_are_counted():
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ] * 24

    counted = approx_schema_tokens(schemas)
    # Two dozen schemas are thousands of tokens; treating them as free is what
    # let the budget check pass on a prompt the model then rejected.
    assert counted > 1000


def test_no_schemas_costs_nothing():
    assert approx_schema_tokens([]) == 0
    assert approx_schema_tokens(None) == 0


def test_unserializable_schemas_still_produce_a_number():
    class Odd:
        pass

    # Never raise while sizing a budget; an approximation beats an exception.
    assert approx_schema_tokens([{"fn": Odd()}]) > 0


def test_schema_cost_is_additive_with_the_message_estimate():
    messages = [{"role": "user", "content": "hello " * 100}]
    schemas = [{"type": "function", "function": {"name": "x", "description": "y" * 400}}]

    total = approx_tokens(messages) + approx_schema_tokens(schemas)

    assert total > approx_tokens(messages)
    assert total > approx_schema_tokens(schemas)


# -- saying "compacting" only when something is ------------------------------


def test_a_short_chat_with_many_tools_is_not_announced_as_compacting(tmp_path, monkeypatch):
    # The note added the tool definitions to the count, which compaction can't touch, while
    # compaction measured the messages alone. With a small window every turn said
    # "compacting context (~7,354 → ≤4,915 tokens)…" and nothing was compacted.
    from cagentic.engine import QueryEngine
    from cagentic.state import AppState

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class Client:
        def chat(self, model=None, messages=(), **_k):
            return {"message": {"role": "assistant", "content": "hi"}, "content": "hi"}

    state = AppState(workspace=tmp_path, home=tmp_path)
    engine = QueryEngine(Client(), state, "m", config={"ollama": {"num_ctx": 8192}})
    engine.learning = False
    monkeypatch.setattr(engine, "_tool_schema_tokens", lambda: 6000)

    for message in ("hello", "and again", "and once more"):
        assert "compact" not in [e.kind for e in engine.submit_message(message)]


# -- the meter --------------------------------------------------------------


def test_the_context_breakdown_adds_up_to_what_the_meter_says(tmp_path, monkeypatch):
    # A new chat read "13.9k/128k" with nothing to say that most of it was tool definitions.
    from cagentic.engine import QueryEngine
    from cagentic.services.compact import SUMMARY_MARKER
    from cagentic.state import AppState

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    state = AppState(workspace=tmp_path, home=tmp_path)
    engine = QueryEngine(object(), state, "m", config={"ollama": {"num_ctx": 32768}})
    monkeypatch.setattr(engine, "_tool_schema_tokens", lambda: 6000)
    engine.messages = [
        {"role": "system", "content": "s" * 400},
        {"role": "system", "content": SUMMARY_MARKER + "c" * 400},
        {"role": "user", "content": "u" * 400},
        {"role": "tool", "name": "read_file", "content": "t" * 800},
        {"role": "user", "content": "Tool result for read_file: " + "t" * 373},
    ]

    usage = engine.context_usage()

    assert usage["used"] == sum(usage["parts"].values())
    assert usage["parts"]["instructions"] == 100
    assert usage["parts"]["tools"] == 6000
    assert usage["parts"]["results"] == 300
    # Condensed history is conversation, though it is stored as a system message.
    assert usage["parts"]["conversation"] > 200
    assert usage["limit"] == 32768 and usage["adjustable"]
    assert 0 < usage["shorten_at"] < usage["limit"]

    state.update(active_model_spec="anthropic:claude-opus-4-8")
    assert not engine.context_usage()["adjustable"]


def test_a_context_that_cant_be_longer_isnt_offered_to_be(tmp_path, monkeypatch) -> None:
    # A model made for 4,096 tokens was told "a longer context length brings them back", with the
    # button for it, and Ollama gives such a model 4,096 whatever is set.
    from cagentic.engine import QueryEngine
    from cagentic.state import AppState

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class Client:
        def model_limits(self, _name):
            return {"context": 4096}

    def usage(num_ctx) -> tuple[int, bool]:
        state = AppState(workspace=tmp_path, home=tmp_path)
        engine = QueryEngine(Client(), state, "old", config={"ollama": {"num_ctx": num_ctx}})
        now = engine.context_usage()
        return now["limit"], now["adjustable"]

    assert usage(None) == (4096, False)
    assert usage(32768) == (4096, False)
    assert usage(2048) == (2048, True)  # here it is the setting


@pytest.mark.parametrize(
    ("spec", "config", "advice"),
    [
        ("old", {"ollama": {"num_ctx": 2048}}, "give the model a longer context length, or"),
        ("old", {"ollama": {"num_ctx": 32768}}, "pick a model that can read more"),
        ("anthropic:claude-opus-4-8", {}, "pick a model that can read more"),
        ("openai:gpt-9", {}, "pick a model that can read more"),
        # LM Studio loads a model with a length that is set there, so there it can be longer.
        (
            "openai:qwen3-8b",
            {"providers": {"openai": {"base_url": "http://127.0.0.1:1234/v1"}}},
            "give the model a longer context length, or",
        ),
    ],
)
def test_a_longer_context_is_only_advised_where_there_can_be_one(
    tmp_path, monkeypatch, spec, config, advice
) -> None:
    from cagentic import engine as engine_module
    from cagentic.engine import QueryEngine
    from cagentic.ollama_client import OllamaError
    from cagentic.state import AppState

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    class Client:
        def model_limits(self, _name):
            return {"context": 4096}

        def chat_stream_assembled(self, *_args, **_kwargs):
            fits = engine.context_window()
            raise OllamaError(
                f"request (900000 tokens) exceeds the available context size ({fits} tokens)"
            )

    state = AppState(workspace=tmp_path, home=tmp_path, active_model_spec=spec)
    engine = QueryEngine(Client(), state, spec.partition(":")[2] or spec, config=config)
    assert engine._more_room().startswith(advice)
    ended = [e.data["text"] for e in engine.submit_message("hello") if e.kind == "error"]
    longer = advice.startswith("give")
    assert ended == [engine_module.TOO_LONG if longer else engine_module.TOO_LONG_AS_IT_IS]
    assert ("longer context length" in ended[0]) == longer


def _lm_studio(length: int) -> dict:
    loaded = [{"id": "gpt-4o", "config": {"context_length": length}}] if length else []
    capable = {"vision": False, "trained_for_tool_use": True}
    row = {"type": "llm", "key": "gpt-4o", "max_context_length": 131072, "capabilities": capable}
    other = {"type": "embedding", "key": "nomic", "max_context_length": 2048}
    return {"models": [other | {"loaded_instances": []}, row | {"loaded_instances": loaded}]}


def _llama_cpp(length: int) -> dict:
    return {"default_generation_settings": {"n_ctx": length}, "modalities": {"vision": False}}


@pytest.fixture
def own_server(tmp_path, monkeypatch):
    """A chat with a model in a program of one's own, and that program."""
    from cagentic import engine as engine_module
    from cagentic.engine import QueryEngine
    from cagentic.state import AppState

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(engine_module, "_told_no_tools", set())
    with CloudServices() as program:
        state = AppState(workspace=tmp_path, home=tmp_path, active_model_spec="openai:gpt-4o")
        config = {"providers": {"openai": {"base_url": f"{program.url}/v1"}}}
        yield QueryEngine(program.compatible(), state, "gpt-4o", config=config), program


@pytest.mark.parametrize(("page", "says"), [("/api/v1/models", _lm_studio), ("/props", _llama_cpp)])
def test_a_program_of_ones_own_is_asked_how_it_loaded_the_model(own_server, page, says) -> None:
    """LM Studio gives a model 4,096 tokens until somebody changes that, and its list of models
    doesn't say so. The first message was refused, the chat went on without a single tool, and
    nothing anywhere said that a number in LM Studio is all it takes."""
    engine, program = own_server
    program.pages[page] = says(4096)
    said = [e.data["text"] for e in engine.submit_message("hello") if e.kind == "warn"]
    assert len(said) == 1 and "only 4,096 tokens" in said[0] and "16,000 or more" in said[0]
    assert not program.refusals and "tools" not in program.asked[0]
    assert engine.context_window() == 4096 and engine.sees_pictures() is False
    assert not [e for e in engine.submit_message("again") if e.kind == "warn"]  # it is known now

    program.pages[page] = says(32768)  # loaded anew over there, as people are advised
    engine._own_window = {spec: (known, 0.0) for spec, (known, _) in engine._own_window.items()}
    assert not [e for e in engine.submit_message("what is in this folder?") if e.kind == "warn"]
    assert engine.context_window() == 32768 and len(program.asked[-1]["tools"]) > 20


def test_what_a_refusal_taught_ends_when_the_model_is_loaded_anew(own_server) -> None:
    """The length out of a refusal held for as long as the chat was open."""
    engine, program = own_server
    program.pages["/api/v1/models"] = _lm_studio(0)  # LM Studio loads it with the first message
    assert engine.context_window() == 128_000
    refusal = "request (8728 tokens) exceeds the available context size (4096 tokens)"
    assert engine._too_long(RuntimeError(refusal))
    assert engine.context_window() == 4096
    program.pages["/api/v1/models"] = _lm_studio(32768)
    engine._own_window.clear()
    assert engine.context_window() == 32768


def test_only_a_program_of_ones_own_is_asked(monkeypatch) -> None:
    from cagentic.openai_client import OpenAIClient

    monkeypatch.setattr("requests.Session.get", lambda *_a, **_kw: pytest.fail("asked"))
    assert OpenAIClient("k", base_url="https://openrouter.ai/api/v1").model_limits("gpt-4o") == {}
