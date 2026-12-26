"""A model's reasoning is kept apart from its answer, all the way to the screen.

Mete, Dec 25 2026: "why is the model thinking while its talking?" The reply started in the middle
of a sentence (", user sees dimmed. I should not expose reasoning"), went on thinking and ended in
a literal closing tag before the answer. The system prompt told every model to wrap its reasoning
in <think> tags; a model that reasons natively quoted that rule while thinking; the client then
wrapped that very reasoning in the same tags, so the quoted closing tag ended the block.
"""

from __future__ import annotations

import json
import random

import pytest

from cagentic import engine as engine_module
from cagentic import reasoning
from cagentic.engine import QueryEngine, normalize_messages_for_api
from cagentic.ollama_client import OllamaClient, OllamaError
from cagentic.state import AppState

QUOTED = (
    "The rules say: wrap private reasoning in <think>...</think>, user sees dimmed. "
    "I should not expose reasoning."
)

# text of one message -> (reasoning, answer)
CASES = {
    "no tags": ("Hello there.", "", "Hello there."),
    "one block": ("<think>\nLet me see.\n</think>\n\nIt is 4.", "Let me see.", "It is 4."),
    "the other spelling": ("<thinking>x</thinking>\ny", "x", "y"),
    "mistral's spelling": ("[THINK]x[/THINK]Hello", "x", "Hello"),
    "gemma's": ("<|channel>thought\nx\n<channel|>Hello", "x", "Hello"),
    "gemma's, with nothing in it": ("<|channel>thought\n<channel|>Hello", "", "Hello"),
    "seed's": ("<seed:think>x</seed:think>Hello", "x", "Hello"),
    "kimi's": ("\u25c1think\u25b7x\u25c1/think\u25b7Hello", "x", "Hello"),
    "others": ("<thought>x</thought>\n<reasoning>y</reasoning>Hello", "x\n\ny", "Hello"),
    "a file that a call is to write": (
        "<tool_call>\n<function=write_file>\n<parameter=content>\n<think>\n</parameter>",
        "",
        "<tool_call>\n<function=write_file>\n<parameter=content>\n<think>\n</parameter>",
    ),
    "the reported bug": (f"<think>{QUOTED}</think>Hi Mete!", QUOTED, "Hi Mete!"),
    "opened by the template": (
        "The user wants X.\n</think>\n\nDone.",
        "The user wants X.",
        "Done.",
    ),
    "opened twice": ("<think>\n<think>\nhm</think>ok", "hm", "ok"),
    "tag in backticks": (
        "<think>The `</think>` tag ends it.</think>Done",
        "The `</think>` tag ends it.",
        "Done",
    ),
    "a stray backtick": ("<think>a ` b</think>Answer", "a ` b", "Answer"),
    "never closed": ("<think>and then", "and then", ""),
    "two blocks": ("<think>a</think>\nOne.\n<think>b</think>\nTwo.", "a\n\nb", "One.\n\nTwo."),
    "quoted in a code block": (
        "<think>It says:\n```\n<think>\nfoo\n</think>\n```\nso I answer</think>Hi",
        "It says:\n```\n<think>\nfoo\n</think>\n```\nso I answer",
        "Hi",
    ),
    # An answer about the tags is an answer.
    "names them in code": ("Use `<think>` and `</think>`.", "", "Use `<think>` and `</think>`."),
    "names the pair": (
        "Wrap it in <think>...</think> tags.",
        "",
        "Wrap it in <think>...</think> tags.",
    ),
    "shows a code block": (
        "Like this:\n```xml\n<think>\nhidden\n</think>\n```\nThat's it.",
        "",
        "Like this:\n```xml\n<think>\nhidden\n</think>\n```\nThat's it.",
    ),
    # A file being written may contain them.
    "inside a tool call": (
        '<tool>{"name":"write_file","arguments":{"content":"s.split(\'</think>\')"}}</tool>',
        "",
        '<tool>{"name":"write_file","arguments":{"content":"s.split(\'</think>\')"}}</tool>',
    ),
    "a comparison": ("a < b and c <t", "", "a < b and c <t"),
}


@pytest.mark.parametrize("name", CASES)
def test_reasoning_and_answer_are_told_apart(name: str) -> None:
    text, thinking, answer = CASES[name]
    assert reasoning.split(text) == (thinking, answer)


def _replay(pieces: list[str]) -> tuple[str, str]:
    """What a screen ends up with when the message arrives in these pieces."""
    splitter, thinking, answer = reasoning.Splitter(), "", ""
    events = [e for piece in pieces for e in splitter.feed(piece)] + splitter.close()
    for kind, piece in events:
        if kind == reasoning.TEXT:
            answer += piece
        else:
            thinking += piece
            if kind == reasoning.RECLAIM:
                answer = ""
    assert (thinking, answer) == (splitter.thinking, splitter.answer)
    return thinking.strip(), answer.strip()


@pytest.mark.parametrize("name", CASES)
def test_the_way_a_reply_was_cut_up_never_changes_it(name: str) -> None:
    """A tag split over two network packets used to be a different reply from one that wasn't."""
    text, *expected = CASES[name]
    assert _replay(list(text)) == tuple(expected)
    rnd = random.Random(name)
    for _ in range(60):
        cuts = sorted(rnd.sample(range(len(text) + 1), rnd.randint(0, min(9, len(text)))))
        edges = [0, *cuts, len(text)]
        assert _replay([text[a:b] for a, b in zip(edges, edges[1:])]) == tuple(expected)


# -- the clients ----------------------------------------------------------------------------------


def _ollama(monkeypatch, *messages: dict, done: bool = True) -> list[tuple]:
    client = OllamaClient("http://127.0.0.1:1")
    chunks = [{"message": {"role": "assistant", **m}, "done": False} for m in messages]
    if done:
        chunks.append({"message": {"role": "assistant", "content": ""}, "done": True})
    monkeypatch.setattr(client, "chat_stream", lambda *a, **k: iter(chunks))
    return list(client.chat_stream_assembled("m", [{"role": "user", "content": "hi"}]))


def test_ollama_hands_reasoning_over_on_its_own(monkeypatch) -> None:
    events = _ollama(
        monkeypatch, {"thinking": QUOTED[:60]}, {"thinking": QUOTED[60:]}, {"content": "Hi!"}
    )
    assert [e for e in events if e[0] == "thinking"] == [
        ("thinking", QUOTED[:60]),
        ("thinking", QUOTED[60:]),
    ]
    assert [e for e in events if e[0] == "delta"] == [("delta", "Hi!")]
    message = events[-1][1]["message"]
    assert (message["thinking"], message["content"]) == (QUOTED, "Hi!")


def test_a_cut_ollama_stream_keeps_the_two_apart_too(monkeypatch) -> None:
    payload = _ollama(monkeypatch, {"thinking": "half a thou"}, done=False)[-1][1]
    assert payload["truncated"]
    assert (payload["message"]["thinking"], payload["message"]["content"]) == ("half a thou", "")


# -- the engine -----------------------------------------------------------------------------------


class _Client:
    """Answers each request with the next scripted reply: a list of (kind, piece)."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []
        self.options: list[dict] = []

    def chat_stream_assembled(self, *, model, messages, tools=None, options=None):
        self.requests.append(json.loads(json.dumps(messages)))
        self.options.append(dict(options or {}))
        reply = self.replies.pop(0)
        calls = [p for k, p in reply if k == "call"]
        for kind, piece in reply:
            if kind != "call":
                yield kind, piece
        yield (
            "done",
            {
                "message": {
                    "role": "assistant",
                    "content": "".join(p for k, p in reply if k == "delta"),
                    "thinking": "".join(p for k, p in reply if k == "thinking"),
                    "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls],
                }
            },
        )

    def chat(self, *, model, messages, tools=None, options=None):
        self.requests.append(json.loads(json.dumps(messages)))
        reply = self.replies.pop(0)
        return {
            "role": "assistant",
            "content": "".join(p for k, p in reply if k == "delta"),
            "thinking": "".join(p for k, p in reply if k == "thinking"),
        }


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def _engine(home, *replies, stream: bool = True) -> QueryEngine:
    engine = QueryEngine(
        client=_Client(*replies),
        state=AppState(workspace=home, home=home),
        model="m",
        stream=stream,
        config={},
    )
    engine.learning = False
    return engine


def _screen(events) -> tuple[str, str]:
    """(thinking, live answer) as a front end that follows the event stream draws them."""
    thinking = answer = ""
    for ev in events:
        if ev.kind == "thinking":
            thinking += ev.data["text"]
            if ev.data.get("reclaim"):
                answer = ""
        elif ev.kind == "delta":
            answer += ev.data["text"]
    return thinking, answer


def test_a_model_that_quotes_the_tags_while_thinking_does_not_think_out_loud(home) -> None:
    engine = _engine(home, [("thinking", QUOTED), ("delta", "Hi "), ("delta", "Mete!")])
    events = list(engine.submit_message("hello"))
    assert _screen(events) == (QUOTED, "Hi Mete!")
    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["Hi Mete!"]
    saved = engine.messages[-1]
    assert (saved["thinking"], saved["content"]) == (QUOTED, "Hi Mete!")


def test_an_engine_that_stopped_reading_at_the_quoted_tag_is_put_right(home) -> None:
    """Ollama and Magnitude cut the reasoning out themselves, with the same first-tag rule."""
    before, after = QUOTED.split("</think>")
    engine = _engine(home, [("thinking", before), ("delta", after), ("delta", "</think>Hi!")])
    events = list(engine.submit_message("hello"))
    thinking, answer = _screen(events)
    assert (thinking, answer) == (before + after, "Hi!")
    assert engine.messages[-1]["content"] == "Hi!"


def test_tags_written_into_the_answer_are_still_understood(home) -> None:
    engine = _engine(home, [("delta", "<thi"), ("delta", "nk>hm</th"), ("delta", "ink>Hi!")])
    events = list(engine.submit_message("hello"))
    assert _screen(events) == ("hm", "Hi!")
    assert "think>" not in json.dumps(engine.messages[1:])


def test_a_reply_that_is_not_streamed_shows_its_reasoning_once(home) -> None:
    engine = _engine(home, [("thinking", QUOTED), ("delta", "Hi!")], stream=False)
    events = list(engine.submit_message("hello"))
    assert [e.data for e in events if e.kind == "thinking"] == [{"text": QUOTED}]
    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["Hi!"]


def test_the_model_sees_its_reasoning_again_only_while_it_works_on_the_same_request(home) -> None:
    (home / "a.txt").write_text("x", encoding="utf-8")
    call = ("call", ("list_dir", {"path": "."}))
    engine = _engine(
        home,
        [("thinking", "look first"), call],
        [("thinking", "now I know"), ("delta", "One file.")],
        [("delta", "You're welcome.")],
    )
    list(engine.submit_message("what is here?"))
    list(engine.submit_message("thanks"))
    first, second, third = engine.client.requests
    assert not any("thinking" in m for m in first)
    assert [m["thinking"] for m in second if "thinking" in m] == ["look first"]
    assert not any("thinking" in m for m in third)
    assert "look first" not in json.dumps(third)


def test_the_time_spent_thinking_is_saved_with_the_reply(home, monkeypatch) -> None:
    """ "Thought for 51s" turned into "Thought process" when the chat was opened again."""
    now = [100.0]
    monkeypatch.setattr("cagentic.reasoning.time.monotonic", lambda: now[0])

    engine = _engine(home, [("thinking", "hm"), ("delta", "Hi!")])
    # Seen from here, because the model is read on a thread of its own.
    takes = {"context": 9, "thinking": 51, "delta": 5}  # reading the prompt is not thinking
    for event in engine.submit_message("hello"):
        now[0] += takes.get(event.kind, 0)
    assert engine.messages[-1]["thinking_ms"] == 51_000


def test_a_model_that_thinks_and_then_says_nothing_is_asked_once_more(home) -> None:
    """Qwen3 0.6B did this on a plain question: a minute of reasoning, then an empty reply."""
    engine = _engine(home, [("thinking", "hm")], [("delta", "Paris.")])
    events = list(engine.submit_message("the capital of France?"))
    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["Paris."]
    assert engine.client.requests[1][-1]["role"] == "user"
    # It was never the user's message, so it isn't in their chat.
    assert [m["content"] for m in engine.messages if m["role"] == "user"] == [
        "the capital of France?"
    ]


def test_a_model_that_never_answers_is_reported_and_not_asked_forever(home) -> None:
    engine = _engine(home, [("thinking", "hm")], [("thinking", "hm")])
    events = list(engine.submit_message("hello"))
    assert len(engine.client.requests) == 2
    assert (events[-1].kind, events[-1].data["text"]) == ("done", "")
    # Saved with the reply, so it is still there when the chat is opened again.
    assert events[-1].data["ending"]["text"] == engine_module.NO_ANSWER
    assert engine.messages[-1]["ending"] == events[-1].data["ending"]


# What a real Qwen3.5 0.8B went on writing about three office laptops, thirty times, until somebody
# pressed Stop.
ROUND = (
    "Without knowing the specific product, I can't determine which is the best offer.\n\n"
    "Actually, I should just give a general answer.\n\nLet me provide a brief answer about office "
    "equipment pricing.\n\nBased on typical office equipment pricing, a 2130 euro laptop would be "
    "expensive, a 1890 euro laptop would be reasonable.\n\n"
)


def test_thoughts_that_go_round_in_circles_are_noticed() -> None:
    start = "The user asks about three offers. Let me look at each of them.\n\n"
    text = start + ROUND * 40
    seen = next(n for n in range(len(text)) if reasoning.in_circles(text[:n]))
    # Soon, and not before it is sure.
    assert 3000 <= seen - len(start) <= 3000 + 2 * len(ROUND)
    longer = "".join(f"Now offer {n}. {ROUND}" for n in "ABCD")
    text = start + longer * 9
    seen = next(n for n in range(len(text)) if reasoning.in_circles(text[:n]))
    assert 3 * len(longer) <= seen - len(start) <= 4 * len(longer)
    assert reasoning.in_circles(start + "Wait, " * 2000)
    # Asked for countries with an x: the list goes on, the thought doesn't.
    listed = "".join(f"{n}. United States - no 'x'\n" for n in range(37, 400))
    assert reasoning.in_circles(start + listed)
    assert reasoning.in_circles(start + "\n" * 5000)


@pytest.mark.parametrize(
    "thoughts",
    [
        "",
        "Let me see.",
        ROUND * 3,
        "".join(f"Now offer {n}. {ROUND}" for n in "ABCD") * 2,  # a draft, and the same again
        "| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |\n" * 30,  # an empty board
        "-" * 400,
        "".join(f"Line {n}: that is {n * n}.\n" for n in range(900)),
        "".join(f"{n}. {n} x 7 = {n * 7}\n" for n in range(900)),  # somebody has to try them all
        "".join(f"{ROUND}So offer {n} is out.\n" for n in range(20)),  # it does get further
    ],
)
def test_thoughts_that_only_repeat_a_little_are_left_alone(thoughts) -> None:
    assert not any(reasoning.in_circles(thoughts[:n]) for n in range(0, len(thoughts) + 1, 7))


def test_a_model_that_thinks_in_circles_is_asked_for_its_answer(home) -> None:
    """A small model did this until its context was full, for minutes, and nothing could be seen of
    it but the word "Thinking"."""
    first = [("thinking", "Three offers. "), *[("thinking", ROUND)] * 400, ("delta", "Never.")]
    engine = _engine(home, first, [("delta", "The second one.")])
    events = list(engine.submit_message("which of these is the best?"))
    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["The second one."]
    assert events[-1].kind == "done" and "ending" not in events[-1].data
    # Stopped after some rounds. They stay with the chat, the way they were on the screen.
    thought, _answer = _screen(events)
    assert 3000 < len(thought) < 6000
    assert engine.messages[-2]["thinking"] == thought.strip()
    # The second request says so, wants no more of them, and doesn't show them to the model.
    _first, second = engine.client.requests
    assert "over and over" in second[-1]["content"]
    assert "2130 euro" not in json.dumps(second)
    assert [o.get("think") for o in engine.client.options] == [None, False]
    assert any("over and over" in e.data["text"] for e in events if e.kind == "warn")


def test_the_speed_under_the_reply_leaves_the_circles_out(home, monkeypatch) -> None:
    """Nobody told how many tokens they were, so a model that writes 45 a second showed 12."""
    now = [100.0]
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now[0])
    engine = _engine(
        home, [("thinking", ROUND)] * 400, [("delta", "The second "), ("delta", "one.")]
    )
    for event in engine.submit_message("which of these is the best?"):
        now[0] += 5 if event.kind == "thinking" else 0
    assert "write_ms" not in engine.messages[-1]["stats"]


def test_the_rest_of_that_reply_goes_without_thoughts_and_the_next_one_with(home) -> None:
    """The real one looked something up first, and would have gone round again after that."""
    look = ("call", ("list_dir", {"path": "."}))
    circles = [("thinking", ROUND)] * 400
    engine = _engine(home, circles, [look], [("delta", "Two files.")], [("delta", "Yes.")])
    list(engine.submit_message("what is here?"))
    list(engine.submit_message("sure?"))
    assert [o.get("think") for o in engine.client.options] == [None, False, False, None]


def test_a_model_that_only_thinks_in_circles_is_reported(home) -> None:
    circles = [("thinking", ROUND)] * 400
    engine = _engine(home, circles, circles)
    events = list(engine.submit_message("hello"))
    assert len(engine.client.requests) == 2
    ending = events[-1].data["ending"]
    assert ending["how"] == "failed"
    assert "over and over" in ending["text"] and "Turn thinking off" in ending["text"]


# -- what is saved --------------------------------------------------------------------------------


def test_a_chat_saved_with_the_bug_reads_right_when_it_is_opened_again(home) -> None:
    engine = _engine(home)
    engine.load_messages(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": f"<think>{QUOTED}</think>Hi Mete!"},
        ]
    )
    saved = engine.messages[-1]
    assert (saved["thinking"], saved["content"]) == (QUOTED, "Hi Mete!")


def test_reasoning_is_never_sent_as_part_of_an_answer() -> None:
    api = normalize_messages_for_api(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b", "thinking": "hm", "thinking_ms": 5},
            {"role": "user", "content": "c"},
        ]
    )
    assert api[1] == {"role": "assistant", "content": "b"}


def test_a_message_with_only_reasoning_is_not_sent_as_an_empty_answer() -> None:
    from cagentic.anthropic_client import AnthropicClient
    from cagentic.openai_client import OpenAIClient

    chat = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "thinking": "hm"},
        {"role": "user", "content": "Write the answer."},
    ]
    sent = OpenAIClient("k")._normalize(chat)
    assert [m["role"] for m in sent] == ["user"]
    _system, sent = AnthropicClient("k")._convert_messages(chat)
    assert [m["role"] for m in sent] == ["user"]


def test_the_prompt_no_longer_tells_models_to_write_tags(home) -> None:
    prompt = _engine(home).messages[0]["content"]
    assert "<think>" not in prompt


def test_a_failed_stream_still_ends_in_one_clean_reply(home) -> None:
    engine = _engine(home)

    def broken(**kwargs):
        yield "thinking", "half"
        raise OllamaError("connection reset")

    engine.client.chat_stream_assembled = broken
    engine.client.replies = [[("thinking", "again"), ("delta", "Hi!")]]
    events = list(engine.submit_message("hello"))
    assert [e.data["text"] for e in events if e.kind == "assistant"] == ["Hi!"]
    assert engine.messages[-1]["thinking"] == "again"
