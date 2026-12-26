"""What OpenAI and Anthropic offer today answers, works with tools and shows its thinking.

Both services keep changing what a request may hold, and refuse the whole of it over one field.
Every OpenAI model since GPT-5.6 failed on the first message, twice over: for a `temperature`, and
because it takes tools only at `/responses`, which Cagentic didn't speak. No test noticed, since
the stand-ins in them took anything. The one here (cloud_services.py) is as strict as the services.
"""

from __future__ import annotations

import json

import pytest
from cloud_services import CLAUDE, GPT, CloudServices, call, fail, say, stop, think

from cagentic import anthropic_client
from cagentic.ollama_client import OllamaError
from cagentic.openai_client import OpenAIError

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
    assert kinds == ["user", *step, "reasoning", "message", "user"]
    # What the service sealed is nobody else's business: not the chat's, nor a file's on the disk.
    assert "sealed" not in json.dumps(chat.messages)
    assert chat.text("thinking") == "I should read it.It says one."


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
