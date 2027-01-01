"""A chat longer than its model can read keeps everything that was said.

Older messages used to be replaced by a summary in the chat itself, so a long chat opened the next
day began in the middle: the first half was gone from the disk, not only from the model's view.
Two messages sent while a model wouldn't load were joined in the chat as well, after which Edit and
Delete acted on the wrong one. And the budget was checked once per message, so a model that read a
few long files to answer one question ran over its window halfway, where Ollama drops the start of
the request (the instructions and the question) without a word.
"""

from __future__ import annotations

import copy
import json
import threading
import time

import pytest

from cagentic import sessions
from cagentic.engine import (
    SENT_IN_PART,
    STOPPED,
    TOO_LONG,
    QueryEngine,
    normalize_messages_for_api,
)
from cagentic.ollama_client import OllamaError
from cagentic.services.compact import (
    BOUNDARY_MARKER,
    SUMMARY_MARKER,
    approx_tokens,
    chat_before,
    is_turn_start,
    manage_context,
)
from cagentic.state import AppState


class Model:
    """Answers from a list, and keeps every request it was sent."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def chat(self, model=None, messages=(), tools=None, options=None, **_kwargs):
        self.requests.append(copy.deepcopy(list(messages)))
        reply = self.replies.pop(0) if self.replies else "Fine."
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            return copy.deepcopy(reply)
        return {"role": "assistant", "content": reply}


def call(name: str, **args) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"function": _fn(name, args)}]}


def _fn(name: str, args: dict) -> dict:
    return {"name": name, "arguments": args}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def make(client: object, num_ctx: int = 8192, **context) -> QueryEngine:
        state = AppState(workspace=tmp_path, home=tmp_path)
        config = {"ollama": {"num_ctx": num_ctx}, "context": context}
        engine = QueryEngine(client, state, "m", config=config, stream=False)
        engine.learning = False
        engine.messages = [{"role": "system", "content": "You are Cagentic."}]
        monkeypatch.setattr(engine, "refresh_system_prompt", lambda: None)
        monkeypatch.setattr(engine, "_tool_schema_tokens", lambda: 1000)
        return engine

    return make


def ask(engine: QueryEngine, text: str) -> list:
    return list(engine.submit_message(text))


def fits(engine: QueryEngine, request: list[dict]) -> bool:
    """With the tool definitions, and a quarter of the window left for the reply."""
    return approx_tokens(request) + 1000 <= engine.context_window() * 3 // 4


def assert_well_formed(request: list[dict]) -> None:
    """What every provider accepts: instructions first, sides taking turns, one result per call."""
    assert [i for i, m in enumerate(request) if m["role"] == "system"] == [0]
    waiting = 0
    for previous, message in zip(request, request[1:]):
        if message["role"] == "tool":
            waiting -= 1
            assert waiting >= 0, "a result without its call"
            continue
        assert waiting == 0, "a call without its result"
        assert previous["role"] != message["role"]
        waiting = len(message.get("tool_calls") or [])


# -- the chat itself ---------------------------------------------------------


def test_a_long_chat_keeps_every_message_and_every_request_fits(chat):
    model = Model(*[f"answer {i}: " + "because of this and that. " * 60 for i in range(40)])
    engine = chat(model)
    marks = []
    for i in range(40):
        events = ask(engine, f"question {i}: " + "why is that so? " * 20)
        marks += [e.data["turn"] for e in events if e.kind == "compact"]

    asked = [m["content"] for m in engine.messages if is_turn_start(m)]
    assert [text.split(":")[0] for text in asked] == [f"question {i}" for i in range(40)]
    answers = [m["content"] for m in engine.messages if m["role"] == "assistant"]
    assert len(answers) == 40 and all(len(text) > 1500 for text in answers)

    for i, request in enumerate(model.requests):
        assert_well_formed(request)
        assert approx_tokens(request) + 1000 <= engine.compact_threshold()
        assert request[-1]["content"].startswith(f"question {i}:")
    # Said when it happens, which is a few times in forty messages, and further down each time.
    assert 1 <= len(marks) <= 8 and marks == sorted(set(marks))


def test_the_requests_start_the_same_while_the_chat_fits(chat):
    # A local model re-reads everything after the first difference.
    model = Model()
    engine = chat(model, num_ctx=32768)
    for i in range(6):
        ask(engine, f"question {i}")
    for earlier, later in zip(model.requests, model.requests[1:]):
        assert later[: len(earlier)] == earlier


def test_two_messages_without_a_reply_stay_two_in_the_chat(chat):
    model = Model(OllamaError("the model crashed"), OllamaError("the model crashed"))
    engine = chat(model)
    ask(engine, "first question")
    ask(engine, "second question")
    ask(engine, "third question")
    assert [m["content"] for m in engine.messages if m["role"] == "user"] == [
        "first question",
        "second question",
        "third question",
    ]
    request = model.requests[-1]
    assert_well_formed(request)
    assert request[-1]["content"] == "first question\n\nsecond question\n\nthird question"


def test_a_saved_long_chat_opens_whole_and_shows_where_the_summary_begins(tmp_path, monkeypatch):
    from test_gateway_projects import make_gateway

    gw = make_gateway(tmp_path, monkeypatch, 19144)
    gw.engine.load_messages(
        [m for i in range(12) for m in _turn(f"question {i}", f"answer {i} " + "word " * 1200)]
    )
    list(gw.engine._make_room(new_turn=True))
    gw._save_current()

    current = gw.load_chat(gw.session["id"])
    users = [m for m in current["messages"] if m["role"] == "user"]
    assert [m["content"] for m in users] == [f"question {i}" for i in range(12)]
    marked = [i for i, m in enumerate(users) if m.get("summary_above")]
    assert len(marked) == 1 and 0 < marked[0] < 12

    # Deleting the message below the line takes the summary along: what it stood for fits now.
    gw.delete_message(marked[0])
    assert not any(SUMMARY_MARKER in str(m.get("content")) for m in gw.engine.messages)
    stored = sessions.load(gw.session["id"])["messages"]
    assert [m["content"] for m in stored if m["role"] == "user"] == [
        f"question {i}" for i in range(marked[0])
    ]


def test_a_message_the_model_read_in_part_still_says_so_after_a_reload(tmp_path, monkeypatch):
    from test_gateway_projects import make_gateway

    gw = make_gateway(tmp_path, monkeypatch, 19145)
    paste = "Why?\n" + "INFO all is well\n" * 30_000
    gw.engine.load_messages([{"role": "user", "content": paste}])
    list(gw.engine._make_room(new_turn=True))
    gw._save_current()
    (shown,) = gw.load_chat(gw.session["id"])["messages"]
    assert shown["content"] == paste.strip() and shown["note"] == SENT_IN_PART


def _turn(question: str, answer: str) -> list[dict]:
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_a_chat_saved_by_an_older_version_still_opens(chat):
    model = Model()
    engine = chat(model)
    engine.load_messages(
        [
            {"role": "system", "content": f"{SUMMARY_MARKER}\n- user: the cat is called Miso"},
            {"role": "system", "content": BOUNDARY_MARKER},
            *_turn("and the dog?", "Pixel."),
        ]
    )
    ask(engine, "Who is Miso?")
    request = model.requests[-1]
    assert_well_formed(request)
    assert "the cat is called Miso" in request[1]["content"]
    assert BOUNDARY_MARKER not in json.dumps(request)
    # That summary is all there is of the first half, so nothing may throw it away.
    kept = chat_before(engine.messages, 3)
    assert SUMMARY_MARKER in kept[-1]["content"]


def test_a_message_that_only_looks_like_one_of_the_apps_own_is_shown():
    # "STOP. " and "You called " at the start hid a person's message from their own chat.
    assert is_turn_start({"role": "user", "content": "STOP. Do it the other way."})
    assert is_turn_start({"role": "user", "content": "You called it a feature?"})
    for own in (
        "Tool result for grep:\n(no matches)",
        "[background] job 3 finished (ok): tests",
        "STOP. You have called grep and received the SAME result 4 times.",
        "You called grep with the same arguments across 4 turns. Stop repeating.",
    ):
        assert not is_turn_start({"role": "user", "content": own}), own


# -- in the middle of an answer ----------------------------------------------


def test_reading_long_files_does_not_push_the_question_out(chat, tmp_path):
    for i in range(8):
        (tmp_path / f"part{i}.txt").write_text(f"part {i}\n" + "some line of text\n" * 700)
    steps = [call("read_file", path=f"part{i}.txt") for i in range(8)]
    model = Model(*steps, "The answer is 42.")
    engine = chat(model)
    events = ask(engine, "What is the answer? It is somewhere in these files.")

    assert [e.kind for e in events][-1] == "done"
    assert len(model.requests) == 9
    for request in model.requests:
        assert_well_formed(request)
        assert fits(engine, request)
        assert "What is the answer?" in request[1]["content"]
    # The newest result is the one it is about to use, so that one gets most of the room.
    results = [len(m["content"]) for m in model.requests[-1] if m["role"] == "tool"]
    assert results[-1] > 8000 and max(results[:-1]) < 1000
    # The files are still in the chat as they were read.
    results = [m for m in engine.messages if m["role"] == "tool"]
    assert len(results) == 8 and all(len(m["content"]) > 10_000 for m in results)


def test_twenty_results_at_once_share_the_room(chat, tmp_path):
    for i in range(20):
        (tmp_path / f"f{i}.txt").write_text(
            f"file {i}\n" + ("tiny\n" if i % 5 == 0 else "x = 1\n" * 2500)
        )
    batch = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": _fn("read_file", {"path": f"f{i}.txt"})} for i in range(20)],
    }
    model = Model(batch, "They are the same.")
    engine = chat(model)
    ask(engine, "Compare these twenty files")
    request = model.requests[-1]
    assert_well_formed(request)
    assert fits(engine, request)
    results = [m["content"] for m in request if m["role"] == "tool"]
    assert len(results) == 20
    assert all(f"file {i}" in text[:200] for i, text in enumerate(results))


# -- a message or a window of an awkward size --------------------------------


def test_a_paste_longer_than_the_window_is_sent_in_part_and_says_so(chat):
    log = "Why does this fail?\n" + "INFO all is well\n" * 12_000 + "ERROR: the disk is full"
    model = Model("The disk is full.")
    engine = chat(model)
    events = ask(engine, log)
    sent = model.requests[-1][-1]["content"]
    assert sent.startswith("Why does this fail?") and sent.endswith("ERROR: the disk is full")
    assert "characters left out here" in sent
    assert fits(engine, model.requests[-1])
    assert engine.messages[1]["content"] == log
    notes = [e.data["text"] for e in events if e.kind == "warn"]
    assert notes == [SENT_IN_PART]


@pytest.mark.parametrize("words", [2600, 9000])
def test_make_that_shorter_reaches_the_model_with_the_answer_it_is_about(chat, words):
    # Condensing starts at 75% of the window. The last answer may go past that, and one longer
    # than the window loses its middle, never all of it.
    answer = "It begins here. " + "word " * words + "It ends here."
    model = Model("Hello.", answer, "Short.")
    engine = chat(model)
    for text in ("hi", "Write something long", "Make that shorter"):
        ask(engine, text)
    request = model.requests[-1]
    assert_well_formed(request)
    assert fits(engine, request)
    sent = request[-2]["content"]
    assert sent.startswith("It begins here.") and sent.endswith("It ends here.")
    assert (sent == answer) == (words == 2600)
    assert approx_tokens(request) > 2500
    assert request[-1]["content"] == "Make that shorter"


def test_a_model_with_more_room_gets_the_older_messages_back(chat):
    model = Model()
    engine = chat(model)
    engine.messages += [
        m for i in range(12) for m in _turn(f"question {i}", f"answer {i} " + "word " * 900)
    ]
    small = ask(engine, "go on")
    assert [e.data["turn"] is not None for e in small if e.kind == "compact"] == [True]
    assert "question 0" not in [m["content"] for m in model.requests[-1]]

    engine.config["ollama"]["num_ctx"] = 131072
    large = ask(engine, "go on")
    assert [e.data["turn"] for e in large if e.kind == "compact"] == [None]
    request = model.requests[-1]
    assert [m["content"] for m in request[1:] if m["role"] == "user"][0] == "question 0"
    assert request[2]["content"] == "answer 0 " + "word " * 900


def test_a_refusal_for_length_is_answered_with_a_shorter_request(chat):
    refusal = OllamaError(
        "chat HTTP 400: request (30000 tokens) exceeds the available context size (8192 tokens)"
    )
    model = Model(refusal, "Here you are.")
    engine = chat(model, num_ctx=32768)
    engine.messages += [
        m for i in range(12) for m in _turn(f"question {i}", f"answer {i} " + "word " * 900)
    ]
    events = ask(engine, "go on")
    assert [e.kind for e in events][-1] == "done"
    assert not [e for e in events if e.kind in ("error", "warn")]
    first, second = map(approx_tokens, model.requests)
    assert second < first / 3
    assert engine.context_window() == 8192


def test_a_longer_context_chosen_during_a_reply_is_not_held_to_the_refusal_of_the_short_one(chat):
    refusal = OllamaError(
        "chat HTTP 400: request (30000 tokens) exceeds the available context size (8192 tokens)"
    )
    engine = chat(Model(refusal, "Here you are."), num_ctx=8192)
    engine.messages += _turn("question", "answer " + "word " * 900)
    engine._request_window = engine._window_told()  # sent, and then the person raises it
    engine.config["ollama"]["num_ctx"] = 32768
    assert engine._too_long(refusal)
    assert engine.context_window() == 32768


def test_ollama_is_asked_to_refuse_instead_of_cutting_in_silence(chat, monkeypatch):
    # Its default is to read half a window of what is too long, and say nothing.
    from cagentic import ollama_client

    bodies = []

    class Reply:
        def __init__(self, status, body):
            self.status_code, self.text = status, json.dumps(body)

        def json(self):
            return json.loads(self.text)

    def post(url, json=None, **_kwargs):
        if url.endswith("/api/show"):
            return Reply(200, {})
        bodies.append(json)
        if len(bodies) == 1:
            refusal = "request (12026 tokens) exceeds the available context size (8192 tokens)"
            return Reply(400, {"error": refusal + ", try increasing it"})
        return Reply(200, {"message": {"role": "assistant", "content": "Here you are."}})

    monkeypatch.setattr(ollama_client.hang_up, "post", post)
    engine = chat(ollama_client.OllamaClient("http://127.0.0.1:1"))
    _long(engine)
    events = ask(engine, "go on")
    assert [e.kind for e in events][-1] == "done"
    assert [body["truncate"] for body in bodies] == [False, False]
    assert len(json.dumps(bodies[1])) < len(json.dumps(bodies[0]))


def test_a_reply_is_never_longer_than_the_context(monkeypatch):
    """Ollama doesn't end it there. It throws away the older half of what the model has read, the
    question with it, and "Hello, Hello, Hello" went on for ever."""
    from cagentic import ollama_client

    bodies = []

    class Reply:
        status_code, text = 200, "{}"

        def json(self):
            return {"message": {"role": "assistant", "content": "Hello."}}

    def post(_url, json=None, **_kwargs):
        bodies.append(json)
        return Reply()

    monkeypatch.setattr(ollama_client.hang_up, "post", post)
    monkeypatch.setattr(ollama_client.OllamaClient, "_template", lambda *_: None)
    client = ollama_client.OllamaClient("http://127.0.0.1:1", num_ctx=32768)
    small = (client.host, ollama_client.model_key("small"))
    facts = {"can": ["completion"], "context": 8192, "asked": True}
    monkeypatch.setattr(ollama_client, "_FACTS", {small: facts})

    def longest(model: str, **more) -> int | None:
        client.chat(model, [{"role": "user", "content": "Say hello in one word."}], **more)
        return bodies[-1]["options"].get("num_predict")

    assert (longest("small"), longest("big")) == (8192, 32768)
    # Whoever asks for a few words has a limit of their own, and so has the other side of a cloud
    # model: it takes ours for the most it may write, and refuses more than the model can.
    assert (longest("big", options={"num_predict": 5}), longest("glm:cloud")) == (5, None)
    client.num_predict = 300
    assert (longest("small"), longest("glm:cloud")) == (300, 300)


def test_a_paste_that_needs_a_second_cut_is_announced_once(chat):
    refusal = OllamaError("request (9000 tokens) exceeds the available context size (8192 tokens)")
    engine = chat(Model(refusal, "Fine."))
    events = ask(engine, "7 3 " * 30_000)
    assert [e.data["text"] for e in events if e.kind == "warn"] == [SENT_IN_PART]
    assert events[-1].kind == "done"


def test_a_chat_that_never_fits_ends_in_one_plain_sentence(chat):
    refusal = "request (30000 tokens) exceeds the available context size (8192 tokens)"
    model = Model(*[OllamaError(refusal)] * 9)
    engine = chat(model)
    events = ask(engine, "hello")
    errors = [e.data["text"] for e in events if e.kind == "error"]
    assert errors == [TOO_LONG]
    assert len(model.requests) == 3


def test_a_refusal_that_does_not_say_by_how_much_still_shortens_the_chat(chat):
    # LM Studio and OpenAI's newer API only say that it is too long. That was the end: every
    # further message in the chat got the same error.
    from cagentic.openai_client import OpenAIError, refusal

    said = {"code": "context_length_exceeded"}
    said["message"] = "Your input exceeds the context window of this model."
    refused = [refusal(OpenAIError, "OpenAI", 400, json.dumps({"error": said}), "m")] * 2
    model = Model(*refused, "Here you are.")
    engine = chat(model, num_ctx=32768)
    engine.messages += [
        m for i in range(12) for m in _turn(f"question {i}", f"answer {i} " + "word " * 900)
    ]
    events = ask(engine, "go on")
    assert [e.kind for e in events][-1] == "done"
    assert not [e for e in events if e.kind in ("error", "warn")]
    first, second, third = map(approx_tokens, model.requests)
    assert first > second > third
    assert model.requests[-1][-1]["content"].endswith("go on")


def test_a_cloud_model_is_not_given_a_longer_context_length(chat):
    # There is no such setting for one.
    refusal = "request (300000 tokens) exceeds the available context size (200000 tokens)"
    engine = chat(Model(*[OllamaError(refusal)] * 9))
    engine.state.update(active_model_spec="anthropic:claude-haiku-4-5")
    errors = [e.data for e in ask(engine, "hello") if e.kind == "error"]
    assert [e["code"] for e in errors] == ["too_long"]
    assert "context length" not in errors[0]["text"]
    assert "new chat" in errors[0]["text"]


# -- the summary a model writes ----------------------------------------------


def _long(engine: QueryEngine) -> None:
    engine.messages += [
        m for i in range(12) for m in _turn(f"question {i}", f"answer {i} " + "word " * 900)
    ]


@pytest.mark.parametrize("summary", ["", OllamaError("out of memory"), "word " * 9000])
def test_a_summary_that_fails_or_runs_on_never_costs_the_reply(chat, summary):
    model = Model(summary, "Fine.")
    engine = chat(model)
    engine.config["ollama"]["llm_summarize"] = True
    _long(engine)
    events = ask(engine, "go on")
    assert [e.kind for e in events][-1] == "done"
    request = model.requests[-1]
    assert_well_formed(request)
    assert approx_tokens(request) + 1000 <= engine.compact_threshold()
    assert request[-1]["content"].endswith("go on")


def test_stop_works_while_a_model_writes_the_summary(chat):
    begun, let_go = threading.Event(), threading.Event()

    class Slow(Model):
        def chat(self, **kwargs):
            begun.set()
            let_go.wait(10)
            return super().chat(**kwargs)

    model = Slow("a summary")
    engine = chat(model)
    engine.config["ollama"]["llm_summarize"] = True
    _long(engine)
    before = [dict(m) for m in engine.messages]
    worker = threading.Thread(target=ask, args=(engine, "go on"))
    worker.start()
    assert begun.wait(5)
    started = time.monotonic()
    engine._abort_turn = True
    worker.join(5)
    let_go.set()
    assert not worker.is_alive() and time.monotonic() - started < 2
    said = [m for m in engine.messages if SUMMARY_MARKER not in str(m.get("content"))]
    assert [m["content"] for m in said[:-1]] == [m["content"] for m in before] + ["go on"]
    assert said[-1]["ending"] == STOPPED


# -- /compact ----------------------------------------------------------------


def test_compacting_by_hand_works_on_a_chat_that_still_fits(chat):
    engine = chat(Model(), num_ctx=131072)
    _long(engine)
    before = engine.context_usage()["used"]
    assert engine.condense()
    assert engine.context_usage()["used"] < before * 0.6
    assert sum(1 for m in engine.messages if is_turn_start(m)) == 12
    # Twice in a row changes nothing, and a chat of one message has nothing to sum up.
    snapshot = copy.deepcopy(engine.messages)
    assert not engine.condense() and engine.messages == snapshot
    fresh = chat(Model())
    ask(fresh, "hello")
    assert not fresh.condense()


def test_shortening_never_touches_what_was_said():
    messages = [{"role": "system", "content": "s" * 400}]
    for i in range(10):
        messages += [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": _fn("grep", {})}]},
            {"role": "tool", "name": "grep", "content": f"hit {i}\n" * 1500},
            {"role": "assistant", "content": f"answer {i} " * 50},
        ]
    original = copy.deepcopy(messages)
    report = manage_context(messages, max_tokens=4000, keep_recent=24)
    assert report.triggered and approx_tokens(normalize_messages_for_api(messages)) <= 4000
    said = [m for m in messages if SUMMARY_MARKER not in str(m["content"])]
    assert [{k: v for k, v in m.items() if k != "_sent"} for m in said] == original
