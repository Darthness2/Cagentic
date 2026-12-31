"""DeepSeek, Kimi, Gemini, OpenRouter, Mistral, Groq and the servers people run themselves.

They all speak OpenAI's protocol, each with an accent of its own, and the client only understood
OpenAI's: a thinking model of DeepSeek or Kimi stopped at the second step of every job, as did each
Gemini, and Magistral's first word was "can only concatenate str". What they send and what they
refuse is from their documentation and from the reports about it (December 2026).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from cagentic.engine import QueryEngine
from cagentic.openai_client import OpenAIClient, explain_refusal
from cagentic.services.compact import SUMMARY_MARKER
from cagentic.state import AppState

MODEL = "maker/brain-1"


class Service:
    """Gives out *replies* in turn: the chunks of a stream, or one dict that is all of the answer.

    *check* looks at a request and says what is wrong with it: (status, body), or None.
    """

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.check: Callable[[dict], tuple[int, Any] | None] = lambda _body: None
        self.asked: list[dict] = []
        self.refused: list[Any] = []
        self.paths: list[str] = []
        self.ending = "[DONE]"
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                service.asked.append(body)
                service.paths.append(self.path)
                if (wrong := service.check(body)) is not None:
                    service.refused.append(wrong[1])
                    return self.whole(*wrong)
                reply = service.replies.pop(0)
                if isinstance(reply, tuple):
                    return self.whole(*reply)
                if isinstance(reply, dict):
                    return self.whole(200, reply)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in reply:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                if service.ending:
                    self.wfile.write(f"data: {service.ending}\n\n".encode())
                self.close_connection = True

            def whole(self, status: int, body: Any) -> None:
                raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header(
                    "Content-Type", "text/html" if isinstance(body, str) else "application/json"
                )
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class Server(ThreadingHTTPServer):
            def handle_error(self, *_args: Any) -> None:
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()


@pytest.fixture
def service():
    one = Service()
    yield one
    one.server.shutdown()
    one.server.server_close()


@pytest.fixture
def agent(service, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")

    def make(**config: object) -> QueryEngine:
        state = AppState(workspace=tmp_path, home=tmp_path)
        engine = QueryEngine(
            OpenAIClient("k", service.url, timeout=10), state, MODEL, config=config
        )
        engine.learning = False
        return engine

    return make


def ask(engine: QueryEngine, text: str = "What is in a.txt?") -> dict[str, str]:
    seen = {"thinking": "", "delta": "", "error": ""}
    for event in engine.submit_message(text):
        if event.kind in seen:
            seen[event.kind] += event.data["text"]
    return seen


def chunk(finish: str | None = None, /, **delta: Any) -> dict:
    return {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def tool(cid: str | None = "c1", index: int | None = 0, name: str = "read_file", **args: Any):
    fn = {"name": name, "arguments": json.dumps(args or {"path": "a.txt"})}
    numbers = {"id": cid, "index": index}
    return {
        "type": "function",
        "function": fn,
        **{k: v for k, v in numbers.items() if v is not None},
    }


def answer(text: str = "One.", **delta: Any) -> list[dict]:
    return [chunk(**delta), chunk(content=text), chunk("stop")]


def refusal(message: str, status: int = 400, **more: Any) -> tuple[int, dict]:
    return status, {"error": {"message": message, **more}}


def said(body: dict) -> list[dict]:
    """What the model is told that it said."""
    return [m for m in body["messages"] if m["role"] == "assistant"]


# ---- the reasoning behind a reply ------------------------------------------------------------


def deepseek(body: dict) -> tuple[int, dict] | None:
    if all(m.get("reasoning_content") for m in said(body)):
        return None
    why = "The `reasoning_content` in the thinking mode must be passed back to the API."
    return refusal(why, type="invalid_request_error")


def kimi(body: dict) -> tuple[int, dict] | None:
    for i, m in enumerate(body["messages"]):
        if m.get("tool_calls") and not m.get("reasoning_content"):
            why = "thinking is enabled but reasoning_content is missing in assistant tool call message"
            return refusal(f"{why} at index {i}", type="invalid_request_error")
    return None


@pytest.mark.parametrize("maker", [deepseek, kimi])
def test_a_model_that_has_to_hear_its_own_thoughts_again_does(agent, service, maker) -> None:
    service.check = maker
    service.replies = [
        [
            chunk(reasoning_content="Read "),
            chunk(reasoning_content="it."),
            chunk(tool_calls=[tool()]),
        ],
        answer(reasoning_content="It says one."),
        answer("Welcome.", reasoning_content="Easy."),
        answer("Bye.", reasoning_content="Go."),
    ]
    engine = agent()
    assert ask(engine) == {"thinking": "Read it.It says one.", "delta": "One.", "error": ""}
    assert [m["reasoning_content"] for m in said(service.asked[1])] == ["Read it."]
    assert not service.refused
    assert ask(engine, "Thanks") == {"thinking": "Easy.", "delta": "Welcome.", "error": ""}
    assert ask(engine, "Bye")["delta"] == "Bye."
    # Once it has said so, it gets those of the whole chat, and nothing is refused again.
    assert len(service.refused) == 1
    thoughts = [m["reasoning_content"] for m in said(service.asked[-1])]
    assert thoughts == ["Read it.", "It says one.", "Easy."]


def test_a_chat_goes_on_there_whoever_wrote_it(agent, service) -> None:
    service.check = deepseek
    service.replies = [answer(reasoning_content="Well."), answer(reasoning_content="Well.")]
    engine = agent()
    call = {"id": "c1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
    engine.messages += [
        {"role": "user", "content": "What is in a.txt?"},
        {"role": "assistant", "content": "", "thinking": "Look.", "tool_calls": [call]},
        {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "one"},
        {"role": "assistant", "content": "One."},
    ]
    assert ask(engine, "Sure?")["delta"] == "One."
    ask(engine, "Really?")
    # The least it takes, for one who never said what it thought.
    assert [m["reasoning_content"] for m in said(service.asked[-1])] == ["Look.", " ", "Well."]


def test_reasoning_goes_back_in_the_field_it_came_in_and_not_where_that_is_refused(
    agent, service
) -> None:
    service.replies = [[chunk(reasoning="Hm."), chunk(tool_calls=[tool()])], answer()] * 2
    engine = agent()
    assert ask(engine)["delta"] == "One."
    assert said(service.asked[1])[0]["reasoning"] == "Hm."

    def strict(body: dict) -> tuple[int, dict] | None:
        if any("reasoning" in m for m in body["messages"]):
            return refusal("'messages.4' : property 'reasoning' is unsupported")
        return None

    service.check = strict
    assert ask(engine, "Again")["delta"] == "One."
    assert len(service.refused) == 1
    # Answered before: the thoughts about it are spent.
    assert not any("reasoning" in m for m in service.asked[2]["messages"])


def gemini(body: dict) -> tuple[int, Any] | None:
    asked = max(i for i, m in enumerate(body["messages"]) if m["role"] == "user")
    steps = [m["tool_calls"] for m in body["messages"][asked:] if m.get("tool_calls")]
    for number, calls in enumerate(steps):
        # Only the first of several calls has one, and it has to stay there.
        signs = [call.get("extra_content") for call in calls]
        if signs != [{"google": {"thought_signature": f"sign{number}"}}, *signs[1:]] or any(
            signs[1:]
        ):
            why = "Function call is missing a thought_signature in functionCall parts."
            return 400, [{"error": {"code": 400, "message": why, "status": "INVALID_ARGUMENT"}}]
    return None


def signed(number: int, *more: dict) -> list[dict]:
    call = tool("function-call-0", None)
    call["extra_content"] = {"google": {"thought_signature": f"sign{number}"}}
    return [chunk(tool_calls=[call, *more]), chunk("stop")]


def test_gemini_gets_the_signature_of_every_step_back(agent, service) -> None:
    service.check = gemini
    second = tool("function-call-1", None, "list_dir", path=".")
    service.replies = [signed(0, second), signed(1), signed(2), answer()]
    engine = agent()
    assert ask(engine) == {"thinking": "", "delta": "One.", "error": ""}
    assert not service.refused
    # It calls the first one of every step the same, and a result has to find its own call.
    ids = [tc["id"] for m in said(service.asked[-1]) for tc in m["tool_calls"]]
    assert len(set(ids)) == 4
    results = [m["tool_call_id"] for m in service.asked[-1]["messages"] if m["role"] == "tool"]
    assert results == ids


def test_a_signature_is_still_there_when_a_long_job_was_summed_up(agent, service) -> None:
    service.check = gemini
    service.replies = [signed(0), signed(1), answer()]
    engine = agent()
    asked = engine.client._ask

    def summed_up(*args: Any, **kw: Any) -> Any:
        if len(service.asked) == 1:  # before the second step, as `manage_context` does it
            at = next(i for i, m in enumerate(engine.messages) if m.get("tool_calls"))
            engine.messages.insert(at, {"role": "system", "content": f"{SUMMARY_MARKER}\nOld."})
            args = (args[0], engine._request_messages(), *args[2:])
        return asked(*args, **kw)

    engine.client._ask = summed_up
    assert ask(engine)["delta"] == "One."
    assert not service.refused


def test_openrouter_gets_its_reasoning_details_back_as_its_own_client_sends_them(
    agent, service
) -> None:
    def text(words: str, **more: Any) -> dict:
        detail = {"type": "reasoning.text", "text": words, "format": "anthropic-claude-v1", **more}
        return chunk(reasoning=words, reasoning_details=[{"index": 0, **detail}])

    secret = {"type": "reasoning.encrypted", "data": "CiQB", "format": "google-gemini-v1"}
    service.replies = [
        [text("Look "), text("first."), text("", signature="abc"), chunk(tool_calls=[tool()])],
        [text("No signature."), chunk(reasoning_details=[secret]), chunk(tool_calls=[tool("c2")])],
        [chunk(reasoning_details=[]), chunk(tool_calls=[tool("c3")])],
        [chunk(reasoning_details=[{"type": "reasoning.summary", "summary": "Done."}]), *answer()],
    ]
    seen = ask(agent())
    assert seen == {"thinking": "Look first.No signature.Done.", "delta": "One.", "error": ""}
    first, second, third = said(service.asked[-1])
    (whole,) = first["reasoning_details"]
    assert (whole["text"], whole["signature"]) == ("Look first.", "abc")
    # Claude's and Gemini's words are refused without a signature, and so are the plain ones.
    assert second["reasoning_details"] == [secret]
    assert third["reasoning_details"] == []
    assert not any("reasoning" in m for m in (first, second, third))


def test_a_chat_goes_on_when_its_reasoning_cant_be_read_any_more(agent, service) -> None:
    detail = {"type": "reasoning.text", "text": "Hm.", "signature": "abc"}
    service.replies = [[chunk(reasoning_details=[detail]), *answer()], answer("Yes.")]
    service.check = lambda body: (
        refusal("Provider returned error: Invalid `signature` in `thinking` block")
        if any(m.get("reasoning_details") for m in body["messages"])
        else None
    )
    engine = agent()
    ask(engine)
    assert ask(engine, "Sure?")["delta"] == "Yes."


def thinks(words: str) -> dict:
    return {"type": "thinking", "thinking": [{"type": "text", "text": words}]}


def test_mistrals_thoughts_come_as_a_list_and_go_back_as_one(agent, service) -> None:
    service.replies = [
        [
            chunk(content=[thinks("Look.")]),
            chunk(content=""),
            chunk(tool_calls=[tool("D681PevKs")]),
        ],
        [
            chunk(content=[thinks("It says ")]),
            chunk(content=[thinks("one."), {"type": "text", "text": "On"}]),
            chunk(content="e."),
            chunk("stop"),
        ],
    ]
    engine = agent()
    assert ask(engine) == {"thinking": "Look.It says one.", "delta": "One.", "error": ""}
    assert said(service.asked[1])[0]["content"] == [thinks("Look.")]
    parts = [thinks("Hi."), {"type": "text", "text": "Hello."}]
    service.replies = [{"choices": [{"message": {"content": parts}, "finish_reason": "stop"}]}]
    reply = engine.client.chat(MODEL, [{"role": "user", "content": "Hi"}])
    assert (reply["thinking"], reply["content"]) == ("Hi.", "Hello.")


# ---- the shape of a reply --------------------------------------------------------------------


def part(index: int | None = 0, cid: str = "", name: str = "", args: Any = "") -> dict:
    return {"index": index, "id": cid, "function": {"name": name, "arguments": args}}


READ, LIST = ("read_file", {"path": "a.txt"}), ("list_dir", {"path": "."})
HALF, REST = '{"path": ', '"a.txt"}'
SHAPES = {
    "arguments as an object": ([[part(0, "c1", *READ)]], [READ]),
    "one call, not in a list": ([part(0, "c1", *READ)], [READ]),
    "no number and no id": (
        [[part(None, "", READ[0], HALF + REST)], [part(None, "", LIST[0], json.dumps(LIST[1]))]],
        [READ, LIST],
    ),
    "no number, in pieces": (
        [[part(None, "", READ[0])], [part(None, args=HALF)], [part(None, args=REST)]],
        [READ],
    ),
    "all numbered 0, no id": ([[part(0, "", *READ), part(0, "", *LIST)]], [READ, LIST]),
    "all numbered 0": ([[part(0, "a", *READ)], [part(0, "b", *READ)]], [READ, READ]),
    "a new id in every piece": (
        [[part(0, "x1", READ[0])], [part(0, "x2", "", HALF)], [part(0, "x3", "", REST)]],
        [READ],
    ),
    "the name in every piece": (
        [[part(0, "a", READ[0])], [part(0, "a", READ[0], HALF)], [part(0, "a", READ[0], REST)]],
        [READ],
    ),
    "all of it once more at the end": (
        [[part(0, "a", READ[0], HALF)], [part(0, "a", "", REST)], [part(0, "a", *READ)]],
        [READ],
    ),
    "two that need nothing": (
        [[part(None, "", "git_status")], [part(None, "", "list_dir")]],
        [("git_status", {}), ("list_dir", {})],
    ),
    "in turns": (
        [
            [part(0, "a", READ[0]), part(1, "b", LIST[0])],
            [part(1, args='{"path"'), part(0, args=HALF)],
            [part(0, args=REST), part(1, args=': "."}')],
        ],
        [READ, LIST],
    ),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_call_is_read_in_every_shape_it_comes_in(service, shape) -> None:
    pieces, wanted = SHAPES[shape]
    service.replies = [[*(chunk(tool_calls=piece) for piece in pieces), chunk("tool_calls")]]
    client = OpenAIClient("k", service.url, timeout=10)
    question = [{"role": "user", "content": "Hi"}]
    *_, (_kind, done) = client.chat_stream_assembled(MODEL, question)
    calls = done["message"]["tool_calls"]
    assert [(c["function"]["name"], c["function"]["arguments"] or {}) for c in calls] == wanted
    assert len({c["id"] for c in calls}) == len(wanted)


def test_an_answer_in_one_piece_is_one(agent, service) -> None:
    usage = {"prompt_tokens": 7, "completion_tokens": 2}
    message = {"role": "assistant", "content": "Hello.", "reasoning_content": "A greeting."}
    choice = {"message": message, "finish_reason": "stop", "usage": usage}
    service.replies = [{"choices": [choice]}]
    engine = agent()
    assert ask(engine, "Hello") == {"thinking": "A greeting.", "delta": "Hello.", "error": ""}
    assert engine._usage["input"], engine._usage["output"] == (7, 2)


# ---- what a service says no to ---------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        (200, {"error": "Unexpected endpoint or method. (POST /chat/completions). Returning 200"}),
        (404, {"detail": "Not Found"}),
        (404, {"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}}),
        (404, "<html><head><title>404 Not Found</title></head></html>"),
        (405, "<html><body>Method Not Allowed</body></html>"),
        (200, "<html><body>It works</body></html>"),
        (200, {"status": "ok"}),
    ],
)
def test_a_wrong_address_isnt_told_as_a_wrong_model(agent, service, reply) -> None:
    service.replies = [reply]
    engine = agent()
    engine.client.base_url = service.url.removesuffix("/v1")
    text = ask(engine, "Hello")["error"]
    assert text == (
        f"What answered at {engine.client.base_url} isn't an OpenAI-style service. Check the "
        "address in Settings > Models. Most of them have one that ends in /v1."
    )


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (
            404,
            "No endpoints found that support tool use. To learn more about provider routing, see",
        ),
        (400, "`tool calling` is not supported with this model"),
        (400, '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser'),
        (500, "tools param requires --jinja flag"),
        (400, "registry.ollama.ai/library/gemma:2b does not support tools"),
        (400, "Function calling is not enabled for this model"),
        (400, "Unsupported parameter: 'tools' is not supported with this model."),
    ],
)
def test_a_model_without_tools_has_them_described_to_it(agent, service, status, message) -> None:
    service.check = lambda body: refusal(message, status) if body.get("tools") else None
    call = '<tool>{"name": "read_file", "args": {"path": "a.txt"}}</tool>'
    service.replies = [answer(call), answer()]
    engine = agent()
    seen = ask(engine)
    assert (seen["delta"], seen["error"]) == ("One.", "")
    assert "one" in service.asked[-1]["messages"][-1]["content"]
    assert len(service.refused) == 1


def test_mistral_gets_ids_of_the_length_it_wants(agent, service) -> None:
    def nine(body: dict) -> tuple[int, dict] | None:
        ids = [tc["id"] for m in said(body) for tc in m.get("tool_calls") or ()]
        ids += [m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"]
        for cid in ids:
            if len(cid) != 9 or not cid.isalnum():
                why = "but must be a-z, A-Z, 0-9, with a length of 9."
                return 400, {"object": "error", "message": f"Tool call id was {cid} {why}"}
        assert len(ids) == 2 * len(set(ids))
        return None

    service.check = nine
    service.replies = [[chunk(tool_calls=[tool("D681PevKs")]), chunk("tool_calls")], answer()]
    engine = agent()
    for cid in ("call_0123456789ab", "toolu_01"):
        call = {"id": cid, "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
        engine.messages += [
            {"role": "user", "content": f"Read it {cid}"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "name": "read_file", "tool_call_id": cid, "content": "one"},
        ]
    assert ask(engine, "Once more")["delta"] == "One."
    assert len(service.refused) == 1


def test_a_model_without_a_system_role_gets_the_instructions_all_the_same(agent, service) -> None:
    service.check = lambda body: (
        refusal("System role not supported") if body["messages"][0]["role"] == "system" else None
    )
    service.replies = [answer("Hello.")]
    engine = agent()
    assert ask(engine, "Good evening")["delta"] == "Hello."
    (first,) = service.asked[-1]["messages"]
    assert first["role"] == "user" and first["content"].endswith("Good evening")
    assert engine.messages[0]["content"][:200].strip() in first["content"]


@pytest.mark.parametrize(
    ("status", "error", "wanted"),
    [
        (400, {"message": "Model Not Exist"}, "doesn't offer"),
        (400, {"message": "Invalid model: x", "type": "invalid_model"}, "doesn't offer"),
        (
            400,
            {"message": "The model `x` has been decommissioned", "code": "model_decommissioned"},
            "doesn't offer",
        ),
        (
            404,
            {"message": "No endpoints found matching your data policy. Configure: https://o.ai/p"},
            "data policy. Configure: https://o.ai/p",
        ),
    ],
)
def test_a_model_that_isnt_there_is_said_to_be(status, error, wanted) -> None:
    text, _what = explain_refusal("openrouter.ai", status, json.dumps({"error": error}), MODEL)
    assert wanted in text and MODEL in text and text.endswith("Pick another model.")


def test_a_call_that_groq_couldnt_read_is_asked_for_again(agent, service, monkeypatch) -> None:
    monkeypatch.setattr("cagentic.openai_client._PAUSES", (0, 0))
    why = "Failed to call a function. Please adjust your prompt. See 'failed_generation'"
    service.replies = [refusal(why, code="tool_use_failed"), answer()]
    assert ask(agent())["delta"] == "One."
