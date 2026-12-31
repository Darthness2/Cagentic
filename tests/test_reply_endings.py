"""How a reply ends, and what is left of it.

A turn can end in more ways than an answer: the person stops it, the model fails halfway, a
limit cuts it off. Each of those used to look different while it happened, leave something else
(or nothing) in the saved chat, and could spoil the message after it.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from cagentic import calls_in_words
from cagentic import engine as engine_module
from cagentic.engine import QueryEngine, _Markup, normalize_messages_for_api
from cagentic.gateway import _tool_details
from cagentic.ollama_client import (
    ModelMemoryError,
    OllamaError,
    OllamaUnreachableError,
    ToolsUnsupportedError,
)
from cagentic.state import AppState


class _Client:
    """Answers each request with the next scripted reply: pieces, an exception to raise, or a
    function to call (to wait, or to press Stop) where it stands in the list."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def _next(self, messages, tools):
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.replies.pop(0)

    def chat_stream_assembled(self, *, model, messages, tools=None, options=None):
        text = thinking = ""
        calls, extra = [], {}
        for piece in self._next(messages, tools):
            if isinstance(piece, Exception):
                raise piece
            if callable(piece):
                piece()
            elif isinstance(piece, dict):
                extra = piece
            elif piece[0] == "call":
                calls.append({"function": {"name": piece[1], "arguments": piece[2]}})
            else:
                text += piece[1] if piece[0] == "delta" else ""
                thinking += piece[1] if piece[0] == "thinking" else ""
                yield piece
        message = {"role": "assistant", "content": text, "thinking": thinking, "tool_calls": calls}
        yield "done", {"message": message, **extra}

    def chat(self, *, model, messages, tools=None, options=None):
        reply = self._next(messages, tools)
        for piece in reply:
            if isinstance(piece, Exception):
                raise piece
        return {"role": "assistant", "content": "".join(p[1] for p in reply if p[0] == "delta")}


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()

    def build(*replies, **more) -> QueryEngine:
        engine = QueryEngine(
            client=_Client(*replies),
            state=AppState(workspace=workspace, home=tmp_path),
            model="m",
            config=more.pop("config", {}),
            permission_resolver=lambda name, args, state: "yes",
            **more,
        )
        engine.learning = False
        return engine

    return build


def _said(events, kind: str) -> str:
    return "".join(e.data["text"] for e in events if e.kind == kind)


HI = [("delta", "Hello.")]


# -- stopping ------------------------------------------------------------------


def test_a_stop_is_heard_while_the_model_says_nothing(make) -> None:
    # A large model takes minutes to load. Stop was only noticed at its first word, and every
    # message until then was refused with "still working on the previous message".
    loading = threading.Event()
    engine = make([lambda: loading.wait(20), ("delta", "too late")], HI)
    threading.Timer(0.2, lambda: setattr(engine, "_abort_turn", True)).start()
    began = time.monotonic()
    events = list(engine.submit_message("first"))
    assert time.monotonic() - began < 5
    assert not [e for e in events if e.kind in ("delta", "assistant", "done", "error")]
    assert engine.messages[-1] == {
        "role": "assistant",
        "content": "",
        "ending": engine_module.STOPPED,
    }

    assert _said(engine.submit_message("second"), "assistant") == "Hello."
    loading.set()
    # Two messages, not one bubble with both in it; the model still gets both.
    assert [m["content"] for m in engine.messages if m["role"] == "user"] == ["first", "second"]
    sent = engine.client.requests[-1]["messages"]
    assert [m["content"] for m in sent if m["role"] == "user"] == ["first\n\nsecond"]


def test_a_stop_between_two_tool_calls_does_not_run_the_second(make) -> None:
    calls = [
        ("call", "list_dir", {"path": "."}),
        ("call", "write_file", {"path": "a", "content": ""}),
    ]
    engine = make(calls, HI)
    for event in engine.submit_message("go"):
        if event.kind == "tool_result":
            engine._abort_turn = True  # what Stop does
    assert not (engine.state.workspace / "a").exists()
    results = [m["content"] for m in engine.messages if m["role"] == "tool"]
    # Neither is it a step of the reply: the page never had it, and a chat opened again said that
    # it had been "Stopped".
    assert len(results) == 2
    assert results[1] == "ERROR: not run, because the reply was stopped."
    at = next(i for i, m in enumerate(engine.messages) if m.get("tool_calls"))
    [step] = _tool_details(engine.messages[at]["tool_calls"], engine.messages, at + 1)
    assert (step["name"], step["went"]) == ("list_dir", "ok")
    assert engine.messages[-1]["ending"]["how"] == "stopped"


def test_the_work_of_a_tool_is_kept_when_nobody_is_listening_any_more(make) -> None:
    # The page is gone after Stop, and its absence was noticed at the result: the file was
    # written, and the chat had a call without an answer, which cloud services refuse.
    engine = make([("call", "write_file", {"path": "a.txt", "content": "hi"})], HI)
    turn = engine.submit_message("go")
    for event in turn:
        if event.kind == "tool_result":
            turn.close()
    results = [m["content"] for m in engine.messages if m["role"] == "tool"]
    assert len(results) == 1 and results[0].startswith("OK")


def test_a_stop_does_not_wait_for_something_that_is_only_read(make, monkeypatch) -> None:
    hangs = threading.Event()
    monkeypatch.setattr(engine_module, "dispatch", lambda *_a: hangs.wait(20) and "late")
    engine = make([("call", "list_dir", {"path": "."})], HI)
    threading.Timer(0.2, lambda: setattr(engine, "_abort_turn", True)).start()
    began = time.monotonic()
    list(engine.submit_message("go"))
    hangs.set()
    assert time.monotonic() - began < 5
    assert [m["role"] for m in engine.messages[-2:]] == ["tool", "assistant"]
    assert engine.messages[-1]["ending"]["how"] == "stopped"


def test_a_stop_reaches_the_sub_agent_it_waits_for(make) -> None:
    from cagentic.coding_tools import t_agent_call
    from cagentic.tools import ToolContext

    parent = make()
    slow = threading.Event()

    class Slow:
        def chat(self, **_kwargs):
            slow.wait(20)
            return {"role": "assistant", "content": "late"}

    parent.client = Slow()
    threading.Timer(0.2, lambda: setattr(parent, "_abort_turn", True)).start()
    began = time.monotonic()
    context = ToolContext(**parent.state.to_tool_ctx_kwargs(), state=parent.state, engine=parent)
    t_agent_call({"prompt": "look around"}, context)
    slow.set()
    assert time.monotonic() - began < 5


def test_a_stopped_plan_and_its_words_are_kept(make) -> None:
    engine = make([("delta", "<plan>Look\nTell</plan>\nLooking no"), lambda: time.sleep(5)])
    for event in engine.submit_message("go"):
        if event.kind == "delta":
            engine._abort_turn = True
    assert engine.messages[-1]["content"] == "<plan>Look\nTell</plan>\n\nLooking no"


# -- failing -------------------------------------------------------------------


def test_a_reply_that_breaks_halfway_keeps_what_was_read(make) -> None:
    # It was wiped from the screen, and a second try sat there silent for as long as the whole
    # reply took, to say something else.
    lost = OllamaError("The connection to Ollama was lost in the middle of the reply.")
    engine = make([("delta", "The first half"), lost], HI)
    events = list(engine.submit_message("hello"))
    assert len(engine.client.requests) == 1
    assert (events[-1].kind, events[-1].data) == ("error", {"text": str(lost), "code": "other"})
    assert engine.messages[-1] == {
        "role": "assistant",
        "content": "The first half",
        "ending": {"how": "failed", "text": str(lost), "code": "other"},
    }


def test_no_answer_at_all_is_tried_once_more(make) -> None:
    engine = make([("thinking", "hm"), OllamaError("bad gateway")], HI)
    events = list(engine.submit_message("hello"))
    # The page starts the reply over on `restart`; the reason is told only if this fails too.
    again = [e for e in events if e.data.get("restart")]
    assert len(again) == 1 and "bad gateway" not in again[0].data["text"]
    assert _said(events, "assistant") == "Hello."
    assert "ending" not in engine.messages[-1]


def test_a_model_that_said_nothing_is_asked_again_in_the_same_message(make) -> None:
    """Some models insist on taking turns, and two messages of the person's on end broke that."""
    engine = make([("delta", "")], HI)
    assert _said(list(engine.submit_message("hello")), "assistant") == "Hello."
    first, again = (
        [m for m in r["messages"] if m["role"] != "system"] for r in engine.client.requests
    )
    assert [m["role"] for m in again] == ["user"]
    assert again[0]["content"].startswith("hello\n\n") and first[0]["content"] == "hello"
    assert [m["content"] for m in engine.messages if m["role"] == "user"] == ["hello"]


@pytest.mark.parametrize(
    "error, code",
    [
        (OllamaUnreachableError("Ollama isn't running."), "not_running"),
        (ModelMemoryError("This model ran out of memory."), "no_memory"),
        (ValueError("a bug of ours"), "other"),
    ],
)
def test_every_failure_is_said_once_with_its_code(make, error, code) -> None:
    engine = make([error], HI, HI)
    events = list(engine.submit_message("hello"))
    failures = [e.data for e in events if e.kind == "error"]
    assert len(failures) == 1 and failures[0]["code"] == code
    assert engine.messages[-1]["ending"] == {"how": "failed", **failures[0]}
    assert _said(engine.submit_message("again"), "assistant") == "Hello."


def test_a_model_without_tools_is_told_about_them_in_words(make) -> None:
    # Caught as an ordinary failure, so such a model could not answer at all.
    call = ("delta", '<tool>{"name":"list_dir","arguments":{"path":"."}}</tool>')
    engine = make([ToolsUnsupportedError("does not support tools")], [call], HI)
    events = list(engine.submit_message("what is here?"))
    assert not [e for e in events if e.kind == "error"]
    assert [e.data["name"] for e in events if e.kind == "tool_result"] == ["list_dir"]
    assert _said(events, "assistant") == "Hello."
    assert engine.client.requests[1]["tools"] is None
    assert "HOW YOU USE A TOOL" in engine.client.requests[1]["messages"][0]["content"]


# -- cut off ---------------------------------------------------------------------


def test_a_reply_cut_at_a_limit_says_so(make) -> None:
    engine = make([("delta", "This stops in the mid"), {"stop_reason": "length"}])
    done = list(engine.submit_message("hello"))[-1]
    assert done.data["ending"]["how"] == "length" and "continue" in done.data["ending"]["text"]
    assert engine.messages[-1]["ending"] == done.data["ending"]


@pytest.mark.parametrize(
    "model, longest, full",
    [("m", -1, True), ("m", 200, False), ("glm:cloud", -1, False)],  # Ollama passes that one on
)
def test_a_full_context_is_named_where_that_is_the_limit(make, model, longest, full) -> None:
    """Nobody had set a limit, and "continue" only gets a little further each time."""
    config = {"ollama": {"num_predict": longest}}
    engine = make([("delta", "This stops in the mid"), {"stop_reason": "length"}], config=config)
    engine.model, engine.client.num_ctx = model, 4096
    [done] = [e for e in engine.submit_message("hi") if e.kind == "done"]
    text = done.data["ending"]["text"]
    assert ("context length in Settings > Tuning" in text) is full and "continue" in text


def test_a_limit_spent_on_thinking_is_not_asked_for_again(make) -> None:
    engine = make([("thinking", "hm hm hm"), {"stop_reason": "length"}])
    done = list(engine.submit_message("hello"))[-1]
    assert len(engine.client.requests) == 1
    assert done.data["ending"]["how"] == "failed" and "thinking" in done.data["ending"]["text"]


def test_a_connection_that_closed_early_says_so(make) -> None:
    engine = make([("delta", "Half"), {"truncated": True}])
    done = list(engine.submit_message("hello"))[-1]
    assert (done.data["text"], done.data["ending"]["how"]) == ("Half", "cut")


def test_the_model_never_sees_how_a_reply_ended() -> None:
    chat = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "half", "ending": engine_module.STOPPED, "_shown": "x"},
        {"role": "user", "content": "b"},
    ]
    assert normalize_messages_for_api(chat)[1] == {"role": "assistant", "content": "half"}


# -- a call, or words about one ----------------------------------------------------


LIST = '{"name": "list_dir", "arguments": {"path": "."}}'


@pytest.mark.parametrize(
    "text, native, runs",
    [
        ('```json\n{"name": "Ada", "age": 36}\n```', True, False),
        ('```json\n{"name": "Ada", "age": 36}\n```', False, False),
        ('{"name": "greet", "arguments": {"who": "Ada"}}', False, False),
        (f"Here is an example:\n```json\n{LIST}\n```\nChange it to suit.", True, False),
        (f"In tags it looks like this: `<tool>{LIST}</tool>`", True, False),
        (LIST, True, True),  # all it wrote: how some builds of qwen2.5-coder call
        (f"```json\n{LIST}\n```", True, True),
        (f"I will look.\n```json\n{LIST}\n```", False, True),
        (f"I will look. <tool>{LIST}</tool>", True, True),
        (f"<tool_call>\n{LIST}\n</tool_call>", True, True),
        # Llama 3 says what it is going to do first, and Ollama takes the call for text then.
        (f"I will look.\n\n{LIST}", True, True),
        (f"I will look.\n\n{LIST}\n", True, True),
        (f"The call is {LIST}", True, False),
        (f"I would call it like this:\n\n{LIST}\n\nShall I?", True, False),
        (f"An example:\n```\n{LIST}\n```", True, False),
        ('She is\n{"name": "list_dir", "age": 36}', True, False),
    ],
)
def test_json_in_an_answer_is_only_a_call_when_it_is_one(home_config, text, native, runs) -> None:
    calls, rest = calls_in_words.find(text, native)
    assert [name for name, _args in calls] == (["list_dir"] if runs else [])
    assert "list_dir" not in rest if runs else rest == text


def test_several_calls_at_the_end_of_an_answer_are_all_made(home_config) -> None:
    read = '{"type": "function", "name": "read_file", "parameters": {"path": "a.txt"}}'
    for between in ("\n", "; ", ",\n"):
        calls, rest = calls_in_words.find(f"Both, then.\n{LIST}{between}{read}", native=True)
        assert calls == [("list_dir", {"path": "."}), ("read_file", {"path": "a.txt"})]
        assert rest == "Both, then."


@pytest.fixture
def home_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.mark.parametrize(
    "text, shown, plan",
    [
        ("<plan>Look\nTell</plan>\nStarting.", "\nStarting.", ["Look", "Tell"]),
        (f"I will look. <tool>{LIST}</tool>", "I will look. ", None),
        (f"<tool_call>\n{LIST}\n</tool_call>", "", None),
        ("Four.<|im_end|>\n<|im_start|>user\nAnd five?", "Four.", None),
        ("Four.<|eot_id|>", "Four.", None),
        ("The <|im_end|> token ends a turn, and `<plan>` starts one.", None, None),
        ("if a < b and c <plan", None, None),
        ("<tool>not a call</tool> stays", None, None),
        ("```\n<plan>x</plan>\n```", None, None),
        (f"I will look.\n\n{LIST}", "I will look.\n\n", None),
        (LIST, "", None),
        (f"Like this:\n{LIST}\nShall I?", None, None),
        ('She is\n{"name": "Ada", "age": 36}', None, None),
        ('Half a call:\n{"name": "list_dir", "arguments": {"pa', None, None),
        ("Sets:\n{1, 2, 3}\n{a", None, None),
    ],
)
def test_markup_stays_off_the_screen_however_it_arrives(home_config, text, shown, plan) -> None:
    for size in (1, 3, 7, len(text)):
        markup, out = _Markup(native=True), []
        for at in range(0, len(text), size):
            out += markup.feed(text[at : at + size])
        out += markup.feed("", final=True)
        assert "".join(p for k, p in out if k == "delta") == (text if shown is None else shown)
        assert next((p for k, p in out if k == "plan"), None) == plan


def test_a_model_that_plays_the_next_speaker_is_cut_off(make) -> None:
    more = [("delta", "Four.<|im_end|>\n"), ("delta", "<|im_start|>user\n"), ("delta", "And five?")]
    engine = make(more)
    events = list(engine.submit_message("two and two?"))
    assert (_said(events, "delta"), _said(events, "assistant")) == ("Four.", "Four.")
    assert engine.messages[-1]["content"] == "Four."


# -- the loop guard ----------------------------------------------------------------


def test_a_model_that_repeats_itself_is_stopped_with_a_reason(make) -> None:
    engine = make(*[[("call", "list_dir", {"path": "."})] for _ in range(40)])
    events = list(engine.submit_message("go"))
    assert len(engine.client.requests) < 15
    assert events[-1].kind == "error" and "repeating the same step" in events[-1].data["text"]
    # A provider refuses a step whose results are not right behind it.
    for i, message in enumerate(engine.messages):
        if message.get("tool_calls"):
            assert engine.messages[i + 1]["role"] == "tool"


def test_a_tool_that_speaks_to_the_person_stays_on_the_turns_own_thread(make) -> None:
    # The app finds the chat a question or a card is for by the thread, and the terminal hears
    # Ctrl-C only there. Reading runs apart from it, so that Stop needn't wait.
    seen = {}

    def asker(question, options):
        seen["ask"] = threading.current_thread()
        return "a"

    def widget(kind, title, data):
        seen["widget"] = threading.current_thread()
        return "emitted"

    ask = ("call", "ask_user_question", {"question": "Which one?", "options": ["a", "b"]})
    card = ("call", "show_widget", {"type": "list", "title": "T", "data": {"items": ["x"]}})
    engine = make([ask], [card], HI)
    engine.executor.ask_user, engine.executor.widget_action = asker, widget
    events = list(engine.submit_message("go"))
    assert [e.data["ok"] for e in events if e.kind == "tool_result"] == [True, True], events
    assert set(seen.values()) == {threading.current_thread()}
    assert set(seen) == {"ask", "widget"}


def test_stop_in_the_app_ends_the_wait_for_an_answer(tmp_path, monkeypatch) -> None:
    # Only an approval was woken. With a question open, the chat stayed busy for five minutes.
    from cagentic.agent import Agent
    from cagentic.gateway import Gateway

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    gw = Gateway(Agent(_Client(), "m", tmp_path), {"gateway": {"port": 19615}}, port=19615)
    asked = threading.Event()
    gw._active_emit = lambda kind, data: asked.set()
    answers: list[str] = []
    asking = threading.Thread(target=lambda: answers.append(gw.ask_user("Which one?", ["a", "b"])))
    asking.start()
    assert asked.wait(5)
    gw.abort_generation()
    asking.join(5)
    assert answers and answers[0].startswith("ERROR: not answered")
