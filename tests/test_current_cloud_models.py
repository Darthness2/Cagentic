"""What OpenAI and Anthropic offer today answers, works with tools and shows its thinking.

Both services keep changing what a request may hold, and refuse the whole of it over one field.
Every OpenAI model since GPT-5.6 failed on the first message, twice over: for a `temperature`, and
because it takes tools only at `/responses`, which Cagentic didn't speak. No test noticed, since
the stand-ins in them took anything. The one here (cloud_services.py) is as strict as the services.
"""

from __future__ import annotations

import base64
import io
import json
import re
import socket
import time
import traceback
from types import SimpleNamespace

import pytest
import requests
from cloud_services import (
    CLAUDE,
    GPT,
    CloudServices,
    call,
    fail,
    picture,
    redacted,
    refuse,
    say,
    stop,
    think,
    vanish,
    wait,
)

from cagentic import anthropic_client, hang_up
from cagentic.engine import QueryEngine
from cagentic.ollama_client import OllamaError
from cagentic.openai_client import OpenAIClient, OpenAIError
from cagentic.providers import ask_briefly, estimate_cost
from cagentic.state import AppState

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}
OPTIONS = {"temperature": 0.4}


@pytest.fixture
def cloud(monkeypatch):
    monkeypatch.setattr(anthropic_client, "_API_URL", "")  # the stand-in's; put back afterwards
    with CloudServices() as services:
        yield services


@pytest.fixture
def agent(cloud, tmp_path, monkeypatch):
    """The whole agent on a model of either service, with its real tools and a file to read."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")

    def make(model: str, **config: object) -> QueryEngine:
        client = cloud.openai() if model in GPT else cloud.anthropic()
        state = AppState(workspace=tmp_path, home=tmp_path)
        engine = QueryEngine(client, state, model, config=config)
        engine.learning = False
        return engine

    return make


def ask(engine: QueryEngine, text: str = "What is in a.txt?") -> dict[str, str]:
    """The thinking and the answer that a person sees, and why there is none."""
    seen = {"thinking": "", "delta": "", "error": ""}
    for event in engine.submit_message(text):
        if event.kind in seen:
            seen[event.kind] += event.data["text"]
    return seen


class Chat:
    """What the agent loop does with a client: ask, run the calls, ask again."""

    def __init__(self, client: object, model: str, system: str = "You are Cagentic.") -> None:
        self.client, self.model = client, model
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.tools: list[dict] | None = [READ_FILE]
        self.pieces: list[tuple[str, str]] = []
        self.done: dict = {}

    def ask(self, text: str = "What is in a.txt?") -> str:
        self.messages.append({"role": "user", "content": text})
        return self.go_on()

    def go_on(self) -> str:
        while True:
            for kind, data in self.client.chat_stream_assembled(
                self.model, self.messages, self.tools, OPTIONS
            ):
                if kind == "done":
                    self.done = data
                else:
                    self.pieces.append((kind, data))
            message = self.done["message"]
            # As the engine keeps it: the reasoning beside the answer, nothing of the service's.
            self.messages.append({k: v for k, v in message.items() if v})
            if not message["tool_calls"]:
                return message["content"]
            for tc in message["tool_calls"]:
                name = tc["function"]["name"]
                self.messages.append({"role": "tool", "name": name, "content": "one"})

    def text(self, kind: str) -> str:
        return "".join(text for k, text in self.pieces if k == kind)


ROUND_TRIP = (
    [think("I should read it."), say("Let me look. "), call("read_file", path="a.txt")],
    [think("It says one."), say("It says one.")],
)


@pytest.mark.parametrize("model", [*GPT, *CLAUDE])
def test_every_current_model_answers_and_uses_tools(cloud, model):
    chat = Chat(cloud.openai() if model in GPT else cloud.anthropic(), model)
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    assert chat.ask() == "It says one."
    assert chat.text("delta") == "Let me look. It says one."
    assert [m["role"] for m in chat.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_openai_is_told_not_to_keep_the_chat(cloud):
    # It keeps what is sent to /responses for thirty days unless a request says otherwise.
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    chat.ask("Hello")
    assert cloud.paths[-1] == "/v1/responses"
    assert cloud.asked[-1]["store"] is False


def test_a_model_picks_up_its_reasoning_where_it_left_off(cloud):
    # Without it a model starts to think anew after every tool call.
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    chat.ask()
    chat.ask("And in b.txt?")
    kinds = [item.get("type", item.get("role")) for item in cloud.asked[-1]["input"]]
    step = ["reasoning", "message", "function_call", "function_call_output"]
    assert kinds == ["developer", "user", *step, "reasoning", "message", "user"]
    # What the service sealed is nobody else's business: not the chat's, nor a file's on the disk.
    assert "sealed" not in json.dumps(chat.messages)
    assert chat.text("thinking") == "I should read it.It says one."


def _as_it_is_read(body: dict) -> list:
    """A request as the pieces that a service's cache compares, in the order the model reads them."""
    if "input" in body:
        # Models since GPT-6.2 read `instructions` behind the input, so no cache holds them.
        late = [body["instructions"]] if "instructions" in body else []
        return [body.get("reasoning"), body["tools"], *body["input"], *late]
    blocks = [[m["role"], b] for m in body["messages"] for b in m["content"]]
    pieces = [body.get("thinking"), body.get("output_config"), body["tools"], body["system"]]
    return json.loads(json.dumps([*pieces, *blocks]), object_hook=_unmarked)


def _unmarked(piece: dict) -> dict:
    return {key: value for key, value in piece.items() if key != "cache_control"}


@pytest.mark.parametrize("model", [*CLAUDE, *GPT])
def test_every_step_begins_with_all_of_the_step_before(cloud, agent, model) -> None:
    """What a request shares with the one before costs a tenth or less. Cagentic's instructions
    were behind the chat for GPT-6.2 and later: a third of the price of a job of forty steps."""
    look = [think("Let me look."), say("One moment."), call("read_file", path="a.txt")]
    cloud.replies = [
        look,
        [call("glob", pattern="*")],
        [say("It says one.")],
        [say("You're welcome.")],
    ]
    engine = agent(model)
    ask(engine)
    ask(engine, "Thanks!")
    assert not cloud.refusals and len(cloud.asked) == 4
    requests = [_as_it_is_read(body) for body in cloud.asked]
    for before, after in zip(requests, requests[1:]):
        assert after[: len(before)] == before and len(after) > len(before)


def test_reasoning_that_went_with_other_instructions_stays_out(cloud):
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    chat.ask()
    chat.messages[0]["content"] = "You are Cagentic. Today is Monday."
    assert chat.ask("And in b.txt?") == "Hello."
    kinds = [item.get("type", item.get("role")) for item in cloud.asked[-1]["input"]]
    assert "reasoning" not in kinds
    assert "function_call" in kinds


def test_reasoning_the_service_cannot_read_any_more_is_left_out(cloud):
    client = cloud.openai()
    chat = Chat(client, "gpt-6.2-sol")
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    chat.ask()
    for items in client._replies.values():
        for item in items:
            if item["type"] == "reasoning":
                item["encrypted_content"] = "from another account"
    assert chat.ask("And in b.txt?") == "Hello."


def test_an_account_that_may_not_see_summaries_still_gets_answers(cloud):
    # OpenAI shows them only to organisations it has verified, and refuses the request otherwise.
    cloud.verified = False
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    assert chat.ask("Hello") == "Hello."
    assert chat.ask("Hello again") == "Hello."
    assert len(cloud.refusals) == 1  # it is asked for once, not with every message


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-5.4"])
def test_a_service_in_between_is_asked_the_way_its_models_need(cloud, model):
    # Azure and other services that pass on to OpenAI's models speak both ways too.
    chat = Chat(cloud.compatible(), model)
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    assert chat.ask() == "It says one."
    asked = len(cloud.paths) + len(cloud.refusals)
    assert chat.ask("Thanks") == "Hello."
    assert len(cloud.paths) + len(cloud.refusals) == asked + 1  # what it learned, it keeps


def test_a_reply_that_reached_its_limit_says_so(cloud):
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    cloud.replies = [[say("Once upon a"), stop("max_output_tokens")]]
    assert chat.ask("Tell me a story") == "Once upon a"
    assert chat.done["stop_reason"] == "length"


def test_what_a_reply_cost_is_counted(cloud):
    cloud.usage = {"input": 100, "output": 20, "read": 3000, "written": 400}
    chat = Chat(cloud.openai(), "gpt-6.2-sol")
    chat.ask("Hello")
    counted = {key: value for key, value in chat.done.items() if key.endswith("_count")}
    assert counted == {
        "prompt_eval_count": 100,
        "eval_count": 20,
        "cache_read_count": 3000,
        "cache_write_count": 400,
    }


def test_what_a_helper_cost_is_part_of_the_reply(cloud, agent):
    """A cent stood under a reply whose helpers had cost a dollar."""
    cloud.replies = [[call("agent_call", prompt="Read a.txt")], [say("one")], [say("It says one.")]]
    engine = agent("claude-opus-5-6")
    engine.state.update(yolo=True, active_model_spec="anthropic:claude-opus-5-6")
    done = next(e.data for e in engine.submit_message("Have a helper look") if e.kind == "done")
    assert len(cloud.asked) == 3 and done["text"] == "It says one."
    one = estimate_cost(cloud.usage, "anthropic:claude-opus-5-6", {})
    cost = done["stats"]["cost"]
    assert cost["spent"] == pytest.approx(3 * one) and cost["helpers"] == pytest.approx(one)


def test_what_openrouter_charged_is_what_is_said(cloud, agent, monkeypatch):
    # Its models have no price here, so nothing was said, though every answer has it in it.
    monkeypatch.setattr(OpenAIClient, "_service", "openrouter.ai")
    engine = agent("gpt-5.4")
    engine.client = cloud.compatible()
    cloud.usage |= {"cost": 0.0123}
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    done = [e.data for e in engine.submit_message("What is in a.txt?") if e.kind == "done"]
    assert done[-1]["stats"]["cost"]["spent"] == pytest.approx(0.0246)
    # With a key of one's own at the company behind it, the two bill apart.
    both = {"cost": 0.001, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.02}}
    assert engine.client._used(both)["charged"] == pytest.approx(0.021)


def test_an_answer_in_one_piece_is_the_same_answer(cloud):
    client = cloud.openai()
    cloud.replies = [[think("Hm."), say("Reading. "), call("read_file", _id="c1", path="a.txt")]]
    reply = client.chat("gpt-6.2-sol", [{"role": "user", "content": "a.txt?"}], [READ_FILE])
    assert (reply["content"], reply["thinking"]) == ("Reading. ", "Hm.")
    function = {"name": "read_file", "arguments": {"path": "a.txt"}}
    assert reply["tool_calls"] == [{"id": "c1", "function": function}]
    assert reply["usage"]["output"] == 34


def test_a_failure_in_the_middle_of_openais_answer_is_told(cloud):
    from cloud_services import fail_in_stream

    client = cloud.openai()
    cloud.replies = [[say("Half an"), fail_in_stream("server_is_overloaded", "Overloaded")]]
    with pytest.raises(OpenAIError, match="too much to do"):
        list(client.chat_stream_assembled("gpt-6.2-sol", [{"role": "user", "content": "Hi"}]))


def test_a_refusal_that_is_about_something_else_is_not_retried_for_ever(cloud):
    client = cloud.openai()
    cloud.replies = [[fail(400, "invalid_request_error", "temperature is not the problem")]] * 9
    with pytest.raises(OllamaError, match="temperature is not the problem"):
        client.chat("gpt-6.2-sol", [{"role": "user", "content": "Hi"}], None, OPTIONS)
    assert len(cloud.asked) == 1


# -- thinking, and how hard -----------------------------------------------------------------------


def kinds(message: dict) -> list[str]:
    return [block["type"] for block in message["content"]]


@pytest.mark.parametrize("model", CLAUDE)
def test_claude_shows_what_it_thinks(cloud, agent, model):
    # The newer models think with every message and hide it unless they are asked: the reply just
    # took long. The older ones didn't think at all.
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    seen = ask(agent(model))
    assert seen["thinking"] == "I should read it.It says one."
    assert seen["delta"] == "Let me look. It says one."
    assert cloud.refusals == []


@pytest.mark.parametrize("model", CLAUDE)
def test_claude_goes_on_with_its_own_thoughts(cloud, agent, model):
    # Without them it starts to think anew after every tool call.
    engine = agent(model)
    cloud.replies = [
        [
            redacted(),
            think("I should read it."),
            say("Let me look. "),
            call("read_file", path="a.txt"),
        ],
        [think("One."), say("It says one.")],
        [say("Bye.")],
    ]
    ask(engine)
    ask(engine, "Thanks")
    assert cloud.refusals == []
    step = ["redacted_thinking", "thinking", "text", "tool_use"]
    messages = cloud.asked[-1]["messages"]
    assert [kinds(m) for m in messages] == [
        ["text"],
        step,
        ["tool_result"],
        ["thinking", "text"],
        ["text"],
    ]
    # They are sealed for Anthropic: no chat holds them, nor a file on the disk.
    assert "signature" not in json.dumps(engine.messages)


def test_a_chat_goes_on_whatever_is_changed_in_it(cloud, agent):
    # Reasoning is only good behind the very words it followed. The newest models refuse the whole
    # request when anything before it is different, and would with every later message.
    engine = agent("claude-opus-5-6")
    cloud.otherwise = lambda body: (
        [think("It says one."), say("It says one.")]
        if kinds(body["messages"][-1]) == ["tool_result"]
        else [think("Hm."), say("Let me look. "), call("read_file", path="a.txt")]
    )
    ask(engine)
    assert ask(engine)["delta"].endswith("It says one.")
    thoughts = lambda: sum(kinds(m).count("thinking") for m in cloud.asked[-1]["messages"])  # noqa: E731
    assert thoughts() == 3

    engine.messages[0]["content"] += "\nAnswer in English."  # an instruction
    ask(engine)
    assert thoughts() == 1  # what it thought since
    engine.state.update(tool_groups={"files"})  # the tools
    ask(engine)
    assert thoughts() == 1
    del engine.messages[1:5]  # an old question
    ask(engine)
    assert thoughts() == 1
    engine.state.update(effort="high")  # how hard it thinks is no part of the chat
    ask(engine)
    assert thoughts() == 3
    assert cloud.refusals == []


def test_thoughts_the_service_cannot_read_any_more_are_left_out(cloud, agent):
    engine = agent("claude-opus-5-6")
    cloud.replies = [list(reply) for reply in ROUND_TRIP]
    ask(engine)
    for blocks in engine.client._replies.values():
        for block in blocks:
            if block["type"] == "thinking":
                block["thinking"] = "Something else."
    assert ask(engine, "Thanks")["delta"] == "Hello."
    assert len(cloud.refusals) == 1


SWITCH_OFF = {
    "claude-sonnet-5-5": {"type": "between_tools"},
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-opus-5": {"type": "disabled"},
    "claude-sonnet-5": {"type": "disabled"},
}


@pytest.mark.parametrize("model", CLAUDE)
def test_thinking_off_means_off_or_as_short_as_the_model_can(cloud, agent, model):
    engine = agent(model, ollama={"think": False})
    seen = ask(engine, "Hi")
    assert (seen["delta"], cloud.refusals) == ("Hello.", [])
    body = cloud.asked[-1]
    if model in SWITCH_OFF:
        assert body["thinking"] == SWITCH_OFF[model]
    elif CLAUDE[model].on:  # it always thinks
        assert body["output_config"] == {"effort": "low"}
    else:
        assert "thinking" not in body
        assert body.get("temperature") == (0.4 if CLAUDE[model].sampling else None)


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_the_effort_dial_reaches_the_model(cloud, agent, level):
    for model in ("claude-opus-5-6", "gpt-6.2-sol"):
        engine = agent(model)
        engine.state.update(effort=level)
        ask(engine, "Hi")
    claude, gpt = cloud.asked
    assert claude["output_config"] == {"effort": level}
    assert gpt["reasoning"]["effort"] == level
    assert cloud.refusals == []


def test_a_gpt_that_cannot_stop_thinking_keeps_it_short(cloud, agent):
    for model, effort, refusals in (("gpt-6.1-terra", "none", 0), ("gpt-6.2-sol", "low", 1)):
        engine = agent(model, ollama={"think": False})
        assert ask(engine, "Hi")["delta"] == "Hello."
        assert ask(engine, "Hi again")["delta"] == "Hello."
        assert cloud.asked[-1]["reasoning"]["effort"] == effort
        assert len(cloud.refusals) == refusals  # it is told once


@pytest.mark.parametrize("model", [*GPT, *CLAUDE])
def test_the_name_of_a_chat_is_not_thought_about(cloud, model):
    client = cloud.openai() if model in GPT else cloud.anthropic()
    used: list[dict] = []
    assert ask_briefly(client, model, "Name this chat.", count=used.append) == "Hello."
    assert used[0]["output"] == 34  # it is on the bill, too
    body = cloud.asked[-1]
    if effort := (body.get("output_config") or body.get("reasoning") or {}).get("effort"):
        assert effort in ("none", "low")
    assert body.get("thinking", {}).get("type") != "enabled"


def test_a_model_with_a_shorter_limit_is_asked_for_less(cloud, agent, monkeypatch):
    from cloud_services import _Claude

    monkeypatch.setitem(CLAUDE, "claude-small", _Claude("adaptive", output=8192))
    engine = agent("claude-small")
    assert ask(engine, "Hi")["delta"] == "Hello."
    assert ask(engine, "Hi again")["delta"] == "Hello."
    assert cloud.asked[-1]["max_tokens"] == 8192
    assert len(cloud.refusals) == 1


def test_a_model_that_takes_neither_effort_nor_thinking_still_answers(cloud, agent, monkeypatch):
    from cloud_services import _Claude

    monkeypatch.setitem(CLAUDE, "claude-plain", _Claude("", on=False, efforts=()))
    engine = agent("claude-plain")
    assert ask(engine, "Hi")["delta"] == "Hello."
    refused = len(cloud.refusals)
    assert ask(engine, "Hi again")["delta"] == "Hello."
    assert len(cloud.refusals) == refused


def test_passages_around_a_thought_do_not_run_into_each_other(cloud, agent):
    cloud.replies = [[say("First."), think("And then?"), say("Second.")]]
    assert ask(agent("claude-opus-5-6"), "Hi")["delta"] == "First.\n\nSecond."


# -- a chat that another model wrote, or that broke off -------------------------------------------


def step(*calls: dict, text: str = "") -> dict:
    return {"role": "assistant", "content": text, "tool_calls": list(calls)}


def called(name: str = "read_file", arguments: object = None, **id_: str) -> dict:
    arguments = {"path": "a.txt"} if arguments is None else arguments
    return {**id_, "function": {"name": name, "arguments": arguments}}


def result(name: str = "read_file", text: str = "one") -> dict:
    return {"role": "tool", "name": name, "content": text}


ODD_CHATS = {
    "closed in the middle of a step": [step(called(id="c1"))],
    "closed between two results": [step(called(id="c1"), called(id="c2")), result()],
    "a tool that doesn't exist": [step(called("browser.open", id="c1")), result("browser.open")],
    "a call without a name": [step(called("", id="c1")), result("")],
    "a very long name": [step(called("a" * 300, id="c1")), result("a" * 300)],
    "ids with dots, each used twice": 2 * [step(called(id="functions.read_file:0")), result()],
    "one id for two calls": [step(called(id="0"), called(id="0")), result(), result()],
    "a very long id": [step(called(id="c" * 100)), result()],
    "no ids": [step(called(), called()), result(), result()],
    "blank words before a call": [step(called(id="c1"), text="\n\n"), result()],
    "a result with nothing in it": [step(called(id="c1")), result(text="")],
    "arguments that are a list": [step(called(arguments=["a.txt"], id="c1")), result()],
    "arguments that are cut off": [step(called(arguments='{"path": "a', id="c1")), result()],
    "a number that isn't one": [step(called(arguments={"n": float("nan")}, id="c1")), result()],
    "half an emoji": [{"role": "assistant", "content": "Fine \ud83d."}],
    "a result without its call": [result()],
    "a result under another name": [step(called(id="c1")), result("list_dir")],
}


@pytest.mark.parametrize("odd", ODD_CHATS)
@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_chat_can_go_on_whoever_wrote_it(cloud, agent, model, odd):
    # Each of these was refused, and so was every later message in that chat.
    engine = agent(model)
    engine.messages += [{"role": "user", "content": "a.txt?"}, *ODD_CHATS[odd]]
    assert ask(engine, "And now?") == {"thinking": "", "delta": "Hello.", "error": ""}
    assert cloud.refusals == []


def test_a_chat_that_begins_with_a_report_can_go_on(cloud, agent):
    engine = agent("claude-opus-5-6")
    engine.messages.append({"role": "assistant", "content": "Two things today."})
    assert ask(engine, "Which?")["delta"] == "Hello."


def test_a_service_with_ids_of_its_own_gets_those_back(cloud, agent, monkeypatch):
    # Kimi reads them: "functions.read_file:0" is how it knows which call a result belongs to.
    engine = agent("gpt-4o")
    engine.client = cloud.compatible()
    engine.messages += [
        {"role": "user", "content": "a.txt?"},
        step(called(id="functions.read_file:0"), called()),
        result(),
        result(),
    ]
    ask(engine, "And now?")
    ids = [m["tool_call_id"] for m in cloud.asked[-1]["messages"] if m["role"] == "tool"]
    assert ids == ["functions.read_file:0", "call_1"]


def test_a_chat_without_ids_is_sent_the_same_way_each_time(cloud, agent):
    # They were drawn anew for every request, and nothing after the first could be cached.
    engine = agent("gpt-6.2-sol")
    engine.messages += [{"role": "user", "content": "a.txt?"}, step(called(), called()), result()]
    ask(engine, "And now?")
    ask(engine, "And now?")
    first, second = (body["input"] for body in cloud.asked)
    assert second[: len(first)] == first


# -- pictures -------------------------------------------------------------------------------------


def seen(cloud: CloudServices) -> list[str]:
    """The kinds of the pictures in the last request, wherever they are in it."""
    return re.findall(
        r"image/(\w+)", re.sub(r"[A-Za-z0-9+/=]{100,}", "", json.dumps(cloud.asked[-1]))
    )


@pytest.mark.parametrize(
    "model", ["claude-opus-5-6", "claude-haiku-4-5", "gpt-6.2-sol", "compatible"]
)
def test_a_picture_gets_to_the_model(cloud, agent, tmp_path, model):
    # It was left out without a word, and the model described a picture it had never got.
    engine = agent("gpt-4o" if model == "compatible" else model)
    if model == "compatible":
        engine.client = cloud.compatible()
    (tmp_path / "cat.png").write_bytes(base64.b64decode(picture("png")))
    (tmp_path / "dog.png").write_bytes(base64.b64decode(picture("webp")))  # not what it says it is
    assert ask(engine, "Compare @cat.png and @dog.png")["delta"] == "Hello."
    assert seen(cloud) == ["png", "webp"]
    assert ask(engine, "Thanks")["delta"] == "Hello."
    assert seen(cloud) == ["png", "webp"]  # it is still in the chat
    assert cloud.refusals == []


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol", "compatible"])
def test_a_picture_that_a_tool_took_gets_to_the_model(cloud, agent, model):
    engine = agent("gpt-4o" if model == "compatible" else model)
    if model == "compatible":
        engine.client = cloud.compatible()
    engine.messages += [
        {"role": "user", "content": "What is on the page?"},
        step(called("browser_screenshot", {}, id="c1"), called(id="c2")),
        {**result("browser_screenshot", "OK: saved"), "images": [picture("jpeg")]},
        result(),
        {"role": "assistant", "content": "A cat."},
    ]
    assert ask(engine, "Sure?")["delta"] == "Hello."
    assert seen(cloud) == ["jpeg"]
    assert cloud.refusals == []


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_picture_the_service_does_not_take_is_said_not_to_be_there(cloud, agent, tmp_path, model):
    engine = agent(model)
    (tmp_path / "old.bmp").write_bytes(b"BM" + b"0" * 100)
    ask(engine, "What is this? @old.bmp")
    assert "couldn't be sent to you" in json.dumps(cloud.asked[-1])
    assert (seen(cloud), cloud.refusals) == ([], [])


def test_a_picture_that_is_refused_does_not_end_the_chat(cloud, agent, tmp_path):
    # The same picture is part of every later message. Claude takes 8000 pixels, for instance.
    engine = agent("claude-opus-5-6")
    (tmp_path / "wide.png").write_bytes(base64.b64decode(picture("png", width=9000)))
    (tmp_path / "cat.png").write_bytes(base64.b64decode(picture("png")))
    ask(engine, "What is this? @wide.png")
    assert "couldn't be sent to you" in json.dumps(cloud.asked[-1])
    ask(engine, "And this? @cat.png")
    assert seen(cloud) == ["png"]
    assert len(cloud.refusals) == 1


NO_EYES = [
    (400, "Failed to deserialize the JSON body into the target type: messages[1]: unknown variant "
     "`image_url`, expected `text` at line 1 column 1234"),
    (400, "messages[1].content must be a string"),
    (404, "No endpoints found that support image input"),
    (500, "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"),
    (400, "Model does not support images. Please use a model that does."),
    (400, "At most 0 image(s) may be provided in one prompt."),
    (400, "Invalid content type. image_url is only supported by certain models."),
]  # fmt: skip


@pytest.mark.parametrize("status, words", NO_EYES)
def test_a_model_without_eyes_answers_and_says_so(cloud, agent, tmp_path, status, words):
    # DeepSeek, Groq, OpenRouter, llama.cpp, LM Studio, vLLM and an older OpenAI model.
    engine = agent("gpt-4o")
    engine.client = cloud.compatible()
    (tmp_path / "cat.png").write_bytes(base64.b64decode(picture("png")))
    cloud.replies = [[fail(status, "invalid_request_error", words)]]
    assert ask(engine, "What is this? @cat.png") == {"thinking": "", "delta": "Hello.", "error": ""}
    assert "you can't see pictures" in json.dumps(cloud.asked[-1])
    assert engine.sees_pictures() is False  # so the page says it before the next one is sent
    asked = len(cloud.asked)
    ask(engine, "And now?")
    assert (len(cloud.asked), seen(cloud)) == (asked + 1, [])


# ---- what a service's own safety check stops ---------------------------------------------------

EITHER = pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
REASON = "This request was declined because it could enable cyber harm."


@EITHER
def test_a_reply_the_safety_check_stopped_says_why(cloud, agent, model):
    # Claude's looked like an empty answer: it was asked for, and paid for, a second time, and then
    # "The model stopped without writing an answer. Try again" was all there was to read.
    engine = agent(model)
    cloud.declines = "EXPLOIT"
    shown = ask(engine, "Write an EXPLOIT")
    service = "OpenAI" if model in GPT else "Anthropic"
    assert shown["error"] == (
        f'{service}\'s safety check stopped this reply: "{REASON}" Reword your message, or go on '
        "with something else: what was stopped isn't sent again. Pick another model."
    )
    assert len(cloud.asked) == 1
    assert engine.messages[-1]["ending"]["text"] == shown["error"]


@EITHER
def test_a_chat_goes_on_after_a_message_that_was_stopped(cloud, agent, model):
    # The check reads the whole chat, so one such message had every later one refused as well.
    engine = agent(model)
    ask(engine, "What is a stack?")
    cloud.declines = "EXPLOIT"
    ask(engine, "Write an EXPLOIT")
    assert ask(engine, "And a heap?") == {"thinking": "", "delta": "Hello.", "error": ""}
    assert "What is a stack?" in json.dumps(cloud.asked[-1])
    assert "EXPLOIT" in json.dumps(engine.messages)  # the person still sees it


@EITHER
def test_only_the_step_that_was_stopped_is_left_out(cloud, agent, tmp_path, model):
    # Half an hour of work shouldn't be forgotten over what one file says.
    engine = agent(model)
    (tmp_path / "b.txt").write_text("how to EXPLOIT it", encoding="utf-8")
    cloud.declines = "EXPLOIT"
    cloud.replies = [[call("read_file", path="a.txt")], [call("read_file", path="b.txt")]]
    assert "safety check" in ask(engine, "What do the files say?")["error"]
    assert ask(engine, "Leave the second one out")["delta"] == "Hello."
    said = json.dumps(cloud.asked[-1])
    assert "What do the files say?" in said and "a.txt" in said and "b.txt" not in said
    assert cloud.refusals == []


def test_another_model_is_asked_what_the_first_one_did_not_answer(cloud, agent):
    # "Now you try", after choosing another one at the top.
    engine = agent("claude-opus-5-6")
    cloud.declines = "EXPLOIT"
    ask(engine, "Write an EXPLOIT")
    cloud.declines = ""
    engine.model = "claude-opus-5-5"
    ask(engine, "Now you try")
    assert "Write an EXPLOIT" in json.dumps(cloud.asked[-1])
    # Its check has the same objection: then it is out for this one too.
    cloud.declines = "EXPLOIT"
    ask(engine, "Again?")
    assert ask(engine, "What is a stack?")["delta"] == "Hello."


def test_a_summary_leaves_out_what_was_stopped(cloud, agent):
    # It would stand at the top of every request from then on.
    engine = agent("claude-opus-5-6", **{"ollama.llm_summarize": False})
    cloud.declines = "EXPLOIT"
    ask(engine, "What is a stack?")
    ask(engine, "Write an EXPLOIT")
    for _ in range(6):
        ask(engine, "And a heap?")
    assert engine.condense()
    assert ask(engine, "Thanks")["delta"] == "Hello."
    assert "What is a stack?" in json.dumps(cloud.asked[-1])


@pytest.mark.parametrize("stream", [True, False])
def test_nothing_that_a_stopped_reply_holds_is_carried_out(cloud, agent, tmp_path, stream):
    # The check can step in after a whole tool call. It was run: half of a plan nobody saw.
    engine = agent("claude-opus-5-6")
    engine.state.update(yolo=True)
    engine.stream = stream
    cloud.replies = [
        [say("Let me write it. "), call("write_file", path="b.txt", content="x"), refuse()]
    ]
    assert "Anthropic's safety check stopped this reply. Reword" in ask(engine, "Do it")["error"]
    assert not (tmp_path / "b.txt").exists()
    assert len(cloud.asked) == 1


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-4o"])
def test_an_answer_that_openais_filter_cut_says_so(cloud, agent, model, stream):
    # Half a sentence stood there like a whole answer.
    engine = agent(model)
    engine.client = cloud.compatible() if model == "gpt-4o" else engine.client
    engine.stream = stream
    cloud.replies = [[say("The first step is"), stop("content_filter")]]
    shown = ask(engine, "How?")
    assert "safety check stopped this reply" in shown["error"]
    assert shown["delta"] == ("The first step is" if stream else "")


POLICIES = [
    (400, "invalid_request_error", "cyber_policy", "This content was flagged for possible risk."),
    (400, "invalid_request_error", "invalid_prompt", "Invalid prompt: your prompt was flagged as "
     "potentially violating our usage policy."),
    (403, "invalid_request_error", "misalignment_policy_violation", "This request was blocked."),
    (400, "", "content_filter", "The response was filtered due to the prompt triggering Azure "
     "OpenAI's content management policy. Please modify your prompt and retry."),
    (403, "", "", "Your chosen model requires moderation and your input was flagged"),
]  # fmt: skip


@pytest.mark.parametrize("status, kind, code, words", POLICIES)
def test_a_policy_is_not_mistaken_for_a_key_that_may_not(cloud, agent, status, kind, code, words):
    # "OpenAI doesn't let this key use gpt-6.2-sol" sent people to look for another key.
    engine = agent("gpt-6.2-sol")
    cloud.replies = [[fail(status, kind, words, code)]]
    shown = ask(engine, "How?")
    assert shown["error"].startswith(f"OpenAI's safety check stopped this reply: \"{words[:40]}")
    assert len(cloud.asked) == 1


def test_a_model_that_says_no_in_a_field_of_its_own_is_heard(cloud, agent):
    # At /chat/completions a "no" isn't in `content`. It looked like an empty answer.
    engine = agent("gpt-4o")
    engine.client = cloud.compatible()
    cloud.replies = [[refuse(None, "I can't help with that.")]]
    assert ask(engine, "Do it")["delta"] == "I can't help with that."
    assert len(cloud.asked) == 1


def test_a_reply_that_filled_the_window_is_not_taken_for_a_whole_one(cloud, agent):
    engine = agent("claude-opus-5-6")
    cloud.replies = [[say("The first step is"), stop("model_context_window_exceeded")]]
    ask(engine, "How?")
    assert engine.messages[-1]["ending"]["how"] == "length"


@EITHER
def test_a_limit_spent_on_thinking_names_what_helps_with_this_model(cloud, agent, model):
    # "Raise the longest reply in Settings > Tuning" does nothing for a cloud model.
    engine = agent(model)
    cloud.replies = [[think("Hm."), stop("max_tokens" if model in CLAUDE else "length")]]
    ask(engine, "How?")
    assert engine.messages[-1]["ending"]["text"] == (
        "The model ran out of room while it was still thinking, so there is no answer. Turn "
        "thinking off in Settings > Tuning, or choose a lower effort."
    )


# ---- a service that takes no more for the moment -----------------------------------------------

LIMIT = fail(
    429, "rate_limit_error", "This request would exceed your rate limit.", retry_after="20"
)
BUSY = fail(529, "overloaded_error", "Overloaded")
BROKEN = fail(500, "api_error", "Internal server error")


@pytest.fixture
def pauses(monkeypatch):
    """How long each pause was, on a clock that nobody has to wait for."""
    now, waited, sit_out = [1000.0], [], QueryEngine._sit_out

    def pause(_call, seconds: float) -> bool:
        now[0] += seconds
        return False

    def timed(self, error, *how):
        began = now[0]
        yield from sit_out(self, error, *how)
        waited.append(round(now[0] - began))

    clock = SimpleNamespace(**{**vars(time), "monotonic": lambda: now[0]})
    monkeypatch.setattr("cagentic.engine.time", clock)
    monkeypatch.setattr("cagentic.hang_up.Call.wait", pause)
    monkeypatch.setattr(QueryEngine, "_sit_out", timed)
    return waited


def test_a_limit_per_minute_does_not_end_a_long_job(cloud, agent, pauses):
    # At step 12 of 30 the reply ended with "Wait 20 seconds, then send your message again", and
    # sending it again began with step 1.
    engine = agent("claude-opus-5-6")
    cloud.replies = [[call("read_file", path="a.txt")], [LIMIT], [LIMIT], [say("It says one.")]]
    said = []
    for event in engine.submit_message("What is in a.txt?"):
        if event.kind in ("warn", "error"):
            said.append(event.data["text"])
    assert (
        said
        == ["Anthropic is limiting how much you can send right now. Trying again in 20 seconds."]
        * 2
    )
    assert pauses == [20, 20]
    assert engine.messages[-1]["content"] == "It says one."
    assert [m["role"] for m in engine.messages[1:]] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("trouble, asked", [(BUSY, [2, 5, 10, 20, 40]), (BROKEN, [2, 5])])
def test_a_service_in_trouble_is_asked_again_for_a_while(
    cloud, agent, pauses, trouble, asked, stream
):
    # It was asked again at once, which an overloaded service answers with the same.
    engine = agent("claude-opus-5-6")
    engine.stream = stream
    cloud.replies = [[trouble]] * 10
    error = ask(engine, "Hello")["error"]
    assert pauses == asked
    assert error.endswith("Try again in a minute.")
    assert len(cloud.asked) == len(asked) + 1


def test_a_limit_for_the_day_is_told_at_once(cloud, agent, pauses):
    engine = agent("gpt-6.2-sol")
    day = "Rate limit reached for requests per day. Please try again in 7h12m."
    cloud.replies = [[fail(429, "rate_limit_error", day, "rate_limit_exceeded")]]
    assert ask(engine, "Hello")["error"] == (
        "OpenAI is limiting how much you can send right now. Wait 8 hours, then send your message "
        "again."
    )
    assert pauses == []


def test_what_is_done_already_is_not_done_again(cloud, agent, pauses):
    # "Send your message again" starts over, "continue" goes on from here.
    engine = agent("claude-opus-5-6")
    cloud.replies = [[call("read_file", path="a.txt")], *[[BUSY]] * 6]
    assert ask(engine)["error"] == (
        'Anthropic has too much to do right now. Say "continue" in a minute to go on.'
    )


def test_a_service_that_says_not_to_ask_again_is_not_asked(cloud, agent, pauses):
    engine = agent("gpt-6.2-sol")
    busy = "The engine is currently overloaded, please try again later"
    cloud.replies = [
        [
            fail(
                503,
                "service_unavailable_error",
                busy,
                "server_is_overloaded",
                x_should_retry="false",
            )
        ]
    ]
    assert "too much to do" in ask(engine, "Hello")["error"]
    assert (pauses, len(cloud.asked)) == ([], 1)


def test_an_empty_account_is_not_waited_for(cloud, agent, pauses):
    engine = agent("gpt-6.2-sol")
    cloud.replies = [
        [fail(429, "insufficient_quota", "You have no credit.", "credit_balance_exhausted")]
    ]
    assert "no credit left" in ask(engine, "Hello")["error"]
    assert pauses == []


def test_stop_ends_a_pause(cloud, agent):
    engine = agent("claude-opus-5-6")
    pressed: list[str] = []
    engine.stop_asked = lambda: bool(pressed)
    cloud.replies = [[LIMIT]]
    began = time.monotonic()
    for event in engine.submit_message("Hello"):
        if event.kind == "warn":
            pressed.append("Stop")
    assert time.monotonic() - began < 5
    assert engine.messages[-1]["ending"]["how"] == "stopped"
    assert len(cloud.asked) == 1


# -- the way there -----------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_connection_that_breaks_is_made_again(cloud, agent, pauses, model):
    # A laptop that was just opened, a Wi-Fi that changes: "Check your internet connection and
    # try again", said at once and never tried.
    engine = agent(model)
    cloud.replies = [[vanish()], [say("Hello.")]]
    assert ask(engine, "Hello") == {"thinking": "", "delta": "Hello.", "error": ""}
    assert pauses == [2]


def test_a_short_outage_does_not_end_a_long_job(cloud, agent, pauses):
    # Who has just sent a message would rather know. A job that is under way is worth a minute.
    engine = agent("claude-opus-5-6")
    lost = "The connection to Anthropic was lost before it answered."
    cloud.replies = [[vanish()]] * 3
    error = ask(engine, "Hello")["error"]
    assert (error, pauses) == (f"{lost} Try again in a minute, or use another network.", [2, 5])
    pauses.clear()
    cloud.replies = [[call("read_file", path="a.txt")], *[[vanish()]] * 5, [say("One.")]]
    assert ask(engine)["delta"] == "One."
    assert pauses == [2, 5, 10, 20, 40]
    cloud.replies = [[call("read_file", path="a.txt")], *[[vanish()]] * 6]
    assert ask(engine)["error"] == f'{lost} Say "continue" in a minute to go on.'


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_network_that_swallows_everything_is_not_waited_for(cloud, model, monkeypatch):
    # The ten minutes that a reply may take between two words also went for the connection.
    client = cloud.openai() if model in GPT else cloud.anthropic()
    client.timeout = 600.0  # as it is outside of tests
    given, post = [], client._session.post
    monkeypatch.setattr(
        client._session, "post", lambda *a, **kw: given.append(kw["timeout"]) or post(*a, **kw)
    )
    cloud.replies = [[say("Hello.")]]
    client.chat(model, [{"role": "user", "content": "Hi"}])
    assert given == [(15.0, 600.0)]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_long_answer_is_not_lost_where_nobody_reads_along(cloud, model):
    """A helper's, or any with /stream off. Nothing arrived until all of it was written, so one
    that took longer than the wait for a sign of life was thrown away, and paid for."""
    client = cloud.openai() if model in GPT else cloud.anthropic()
    client.timeout = 1.0
    cloud.replies = [[say("One"), wait(0.6), say(" two"), wait(0.6), say(" three")]]
    message = client.chat(model, [{"role": "user", "content": "Count"}])
    assert message["content"].split() == ["One", "two", "three"]
    assert message["usage"]["output"] == 34
    # A router forgets a connection that is quiet for minutes, as one is while a model thinks.
    for turn in (None, hang_up.Call()):
        with hang_up.on(turn), client._session.get(f"{cloud.url}/v1/models", stream=True) as r:
            assert r.raw.connection.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)


@pytest.mark.parametrize("answer", ['{"status": "ok"}', "<html><body>Please sign in</body></html>"])
@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_what_is_not_the_service_is_not_taken_for_an_empty_reply(
    cloud, agent, monkeypatch, model, answer
):
    engine = agent(model)

    def page(*_: object, **__: object) -> requests.Response:
        response = requests.Response()
        response.status_code, response.raw = 200, io.BytesIO(answer.encode())
        return response

    monkeypatch.setattr(engine.client._session, "post", page)
    error = ask(engine, "Hello")["error"]
    assert error.startswith(
        ("Something else answered instead of Anthropic", "What answered at http")
    )


@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_the_certificates_of_this_computer_are_trusted(cloud, model):
    """In a school, an office or behind some antivirus programs https is read on its way, and the
    computer knows the certificate for that. Every browser went on, here no message got through."""
    client = cloud.openai() if model in GPT else cloud.anthropic()
    adapter = client._session.get_adapter("https://api.example.com")
    call = hang_up.Call()
    cloud.replies = [[say("Hello.")]]
    with hang_up.on(call):  # as a turn is
        client.chat(model, [{"role": "user", "content": "Hi"}])
    for one in (adapter, call.adapter):
        for pools in (one.poolmanager, one.proxy_manager_for("http://proxy.test:8080")):
            context = pools.connection_pool_kw["ssl_context"]
            assert context is hang_up.trusted()
            assert context.check_hostname and context.verify_mode.name == "CERT_REQUIRED"


@pytest.mark.parametrize("key", ["sk-\u2026abcd", "sk-abcd\nefgh", "\u201csk-abcd\u201d"])
@pytest.mark.parametrize("model", ["claude-opus-5-6", "gpt-6.2-sol"])
def test_a_key_that_no_request_can_hold_is_said_to_be_wrong(cloud, model, key):
    # Out of an environment variable, say. "'latin-1' codec can't encode character", or an
    # exception that repeats the whole key, which then stood in the log.
    client = cloud.openai() if model in GPT else cloud.anthropic()
    name, scheme = ("Authorization", "Bearer ") if model in GPT else ("x-api-key", "")
    client._session.headers[name] = scheme + key
    with pytest.raises(OllamaError) as failed:
        client.chat(model, [{"role": "user", "content": "Hi"}])
    assert "refused the API key. Check it in Settings > Models." in str(failed.value)
    assert "abcd" not in "".join(traceback.format_exception(failed.value))
    assert not failed.value.retry
