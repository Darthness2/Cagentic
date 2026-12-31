"""A model that can't call tools by itself writes its calls into the answer, and they work.

Gemma 3 is one, Phi 4 too, and so are many of the files on Hugging Face. A real Gemma 3 4B was told
the names of the tools and not what they take. Asked to read a file it made up what was in it, and
asked for a reminder it said "I'll set it", and there was none.
"""

from __future__ import annotations

import json
import time

import pytest

from cagentic import calls_in_words, cli, providers
from cagentic.agent import Agent
from cagentic.engine import QueryEngine, _Markup
from cagentic.gateway import Gateway
from cagentic.state import AppState

READ = ("read_file", {"path": "notes.txt"})
LIST = ("list_dir", {"path": "."})
READ_JSON = '{"name": "read_file", "arguments": {"path": "notes.txt"}}'
LIST_JSON = '{"name": "list_dir", "parameters": {"path": "."}}'


@pytest.fixture(autouse=True)
def home_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def fence(language: str, body: str) -> str:
    return f"```{language}\n{body}\n```"


CALLS = [
    # The way it is told to.
    (f"<tool>{READ_JSON}</tool>", "", [READ]),
    (f"I'll look.\n\n<tool>{READ_JSON}</tool>", "I'll look.\n\n", [READ]),
    (f"I'll look: <tool>\n{READ_JSON}\n</tool>\n", "I'll look: ", [READ]),
    (f"<tool>{READ_JSON}</tool>\n<tool>{LIST_JSON}</tool>", "", [READ, LIST]),
    # The way it was trained to, which many can't leave.
    (fence("tool_code", 'read_file(path="notes.txt")'), "", [READ]),
    (fence("tool_code", 'print(read_file("notes.txt"))'), "", [READ]),
    (fence("tool_code", 'default_api.read_file(path="notes.txt")\n'), "", [READ]),
    ("Sure.\n" + fence("tool_code", 'read_file(path="notes.txt")\nls(path=".")'), "Sure.\n", None),
    (fence("json", READ_JSON), "", [READ]),
    (fence("", READ_JSON), "", [READ]),
    (fence("tool_call", f"{READ_JSON}\n{LIST_JSON}"), "", [READ, LIST]),
    (fence("", 'list_dir(path=".")'), "", [LIST]),
    (f"I'll look: {READ_JSON}", "I'll look: ", [READ]),
    ('[read_file(path="notes.txt"), list_dir(path=".")]', "", [READ, LIST]),
    ('Then:\nread_file(path="notes.txt")', "Then:\n", [READ]),
    # Nearly right, the first from a real Gemma 3: the person read it, and had no reminder.
    (
        '<tool>{"name": "reminder_add", "arguments": {"text": "Mum", "tags": ["a"}}</tool>',
        "",
        [("reminder_add", {"text": "Mum", "tags": ["a"]})],
    ),
    (f"<tool>{READ_JSON[:-1]}</tool>", "", [READ]),
    ("<tool>{'name': 'read_file', 'arguments': {'path': 'notes.txt',}}</tool>", "", [READ]),
    (f"I'll look: {READ_JSON[:-1]}", "I'll look: ", [READ]),
    (
        '<tool>{"name": "write_file", "arguments": {"path": "a", "content": "one\ntwo"}}</tool>',
        "",
        [("write_file", {"path": "a", "content": "one\ntwo"})],
    ),
    # Not closed, because it takes the end of its turn for the end of the call.
    (f"<tool>{READ_JSON}", "", [READ]),
    ('```tool_code\nread_file(path="notes.txt")', "", [READ]),
]
NONE = [
    "Paris is the capital of France.",
    "Use `read_file(path)` for that, and <tool> is only a tag.",
    "read_file(path) reads a file.\nread_file is its name.",
    fence("python", 'read_file(path="notes.txt")'),
    fence("python", 'import time\ntime.sleep(5)\nprint("done")'),
    fence("", "sleep(5)"),
    fence("", "name  size\nnotes.txt  12"),
    fence("json", '{"name": "Ada", "age": 36}'),
    fence("json", '{"items": [1, 2, 3], "of": {"a": "b"}}'),
    fence("js", 'const a = {name: "list_dir"};'),
    fence("tool_code", "for i in range(3):\n    print(i)"),
    "Sets are written {1, 2, 3} or {}.",
    '{"name": "Ada"}',
    "<tool>nothing</tool> stays",
    "The array [1, 2] and [see here](https://example.com).",
]


def screen(text: str, size: int) -> str:
    markup, out = _Markup(native=False), []
    for at in range(0, len(text), size):
        if markup.over:
            break
        out += markup.feed(text[at : at + size])
    out += markup.feed("", final=True)
    return "".join(piece for kind, piece in out if kind == "delta")


@pytest.mark.parametrize("text, before, calls", CALLS)
def test_a_call_is_found_however_the_model_writes_it(text, before, calls) -> None:
    found, rest = calls_in_words.find(text, native=False)
    if calls is not None:
        assert found == calls
    assert found and rest == before.strip()
    for size in (1, 3, 7, len(text)):
        assert screen(text, size) == before, f"in pieces of {size}"


@pytest.mark.parametrize("text", NONE)
def test_what_is_no_call_is_shown_as_it_is(text) -> None:
    assert calls_in_words.find(text, native=False) == ([], text)
    for size in (1, 3, 7, len(text)):
        assert screen(text, size) == text, f"in pieces of {size}"


@pytest.mark.parametrize("text, before, _calls", CALLS)
def test_what_it_says_after_a_call_is_made_up(text, before, _calls) -> None:
    """ "I've added a reminder for tomorrow at 5pm" stood there before there was one."""
    if text.startswith("```tool_code") and not text.endswith("```"):
        return  # still inside the block
    told = f"{text}\n\nOkay, I've read it. It says you like tea."
    found, rest = calls_in_words.find(told, native=False)
    assert found and rest == before.strip()
    for size in (1, 5, len(told)):
        assert "tea" not in screen(told, size) and "Okay" not in screen(told, size)


class Model:
    """Writes its scripted answers in small pieces, and counts how many somebody took."""

    def __init__(self, *answers: str) -> None:
        self.answers, self.sent, self.taken = list(answers), [], 0

    def chat_stream_assembled(self, *, model, messages, tools=None, options=None):
        self.sent.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        text = self.answers.pop(0)
        for at in range(0, len(text), 6):
            time.sleep(0.002)
            self.taken += 1
            yield "delta", text[at : at + 6]
        yield "done", {"message": {"role": "assistant", "content": text, "tool_calls": []}}

    def chat(self, **_more):
        return {"role": "assistant", "content": "A title"}


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "notes.txt").write_text("Friday at 10, Ana.\n", "utf-8")

    def build(*answers: str) -> QueryEngine:
        made = QueryEngine(
            client=Model(*answers),
            state=AppState(workspace=tmp_path, home=tmp_path, tools_enabled=False),
            model="m",
            config={},
            permission_resolver=lambda name, args, state: "yes",
        )
        made.learning = False
        return made

    return build


def test_the_reply_ends_with_the_call(engine) -> None:
    made_up = "I've read it for you, and it says that you like tea. " * 40
    chat = engine(f"I'll look.\n\n<tool>{READ_JSON}</tool>\n\n{made_up}", "On Friday at 10.")
    events = list(chat.submit_message("Read notes.txt"))
    said = "".join(e.data["text"] for e in events if e.kind == "delta")
    assert said == "I'll look.\n\nOn Friday at 10."
    assert [(e.data["name"], e.data["ok"]) for e in events if e.kind == "tool_result"] == [
        ("read_file", True)
    ]
    assert chat.client.taken < 60, "nobody waits for the rest of it"
    # Nor does it read its own invention again.
    sent = chat.client.sent[1]["messages"]
    assert sent[-2]["content"] == f"I'll look.\n\n<tool>{READ_JSON}</tool>"
    assert sent[-1]["content"].startswith("Tool result for read_file:\n") and "Ana" in str(sent[-1])


def test_a_call_that_cant_be_read_is_asked_for_again(engine) -> None:
    broken = '<tool>{"name": "read_file", "arguments": {"path": notes, "txt"}}</tool>'
    chat = engine(broken, f"<tool>{READ_JSON}</tool>", "On Friday at 10.")
    events = list(chat.submit_message("Read notes.txt"))
    said = "".join(e.data["text"] for e in events if e.kind == "delta")
    assert said == "On Friday at 10."
    assert [e.data["ok"] for e in events if e.kind == "tool_result"] == [False, True]
    assert "one JSON object" in chat.client.sent[1]["messages"][-1]["content"]


def test_it_is_told_every_tool_with_what_it_takes_and_last_of_all(engine) -> None:
    chat = engine("Hello.")
    chat.system_suffix = "Answer in rhymes."
    chat.refresh_system_prompt()
    list(chat.submit_message("hi"))
    [asked] = chat.client.sent
    system = asked["messages"][0]["content"]
    assert asked["tools"] is None
    assert system.index("Answer in rhymes.") < system.index("HOW YOU USE A TOOL")
    how = system[system.index("HOW YOU USE A TOOL") :]
    assert f"<tool>{READ_JSON}</tool>" in how
    named = [line.split("(")[0][2:] for line in how.splitlines() if line.startswith("- ")]
    assert named == [tool["function"]["name"] for tool in chat._tool_schemas()]
    assert "- read_file(path, start_line?, end_line?): Read a file" in how


def test_the_example_is_a_tool_that_it_has(engine) -> None:
    chat = engine("Hello.")
    chat.state.update(tool_groups={"reminders"})
    how = calls_in_words.how_to_call(chat._tool_schemas())
    assert '<tool>{"name": "reminder_add"' in how and "read_file" not in how
    assert calls_in_words.how_to_call([]) == ""


def test_such_a_model_isnt_taught_to_draw_cards(tmp_path, monkeypatch) -> None:
    """Asked for a reminder, it wrote {"panel": "reminder"} and set none."""
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    gw = Gateway(Agent(Model(), "m", tmp_path), {"gateway": {"port": 19631}}, port=19631)
    assert "Cards in your reply" in gw._composed_suffix()
    gw.engine.state.update(tools_enabled=False)
    assert "Cards in your reply" not in gw._composed_suffix()


# -- a model that is said to know tools, and never sees any -----------------------------------------

# Chat templates of real files, cut down to what they do with tools.
TEMPLATES = {
    # Only under names of its own, which nothing fills in. In a text the word stands all the same.
    "smollm3": """{%- if xml_tools is defined -%}
      {{- "You are provided with functions within <tools></tools> XML tags:\\n" -}}
      {%- for tool in xml_tools -%}{{- (tool | string) + "\\n" -}}{%- endfor -%}
    {%- endif -%}{%- for message in messages -%}{{ message.content }}{%- endfor -%}""",
    # Knows a call in the chat, and that is all.
    "r1": """{%- for message in messages %}{%- for tool in message['tool_calls']%}
      {{'<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name']}}
    {%- endfor %}{%- endfor -%}""",
    "granite4": """{%- if tools %}{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}{%- endif %}
      {%- for message in messages %}{{- message.content }}{%- endfor %}""",
    # Ollama's own kind, and one whose prompt it writes itself.
    "llama3.2": "{{- if .Tools }}{{ .Tools }}{{ end }}{{ range .Messages }}{{ .Content }}{{ end }}",
    "gpt-oss": "{{ .Prompt }}",
    "nothing said": "",
}


@pytest.fixture
def an_ollama(monkeypatch) -> list[str]:
    """One with the models of `TEMPLATES`, all listed as able to use tools. Whom it was asked about."""
    asked: list[str] = []

    class Reply:
        status_code = 200

        def __init__(self, model: str) -> None:
            self.model = model

        def json(self) -> dict:
            can = ["completion", "tools"]
            info = {"general.architecture": "x", "x.context_length": 65536}
            return {"capabilities": can, "template": TEMPLATES[self.model], "model_info": info}

    def post(url: str, json: dict, **_kw) -> Reply:
        assert url.endswith("/api/show")
        asked.append(json["model"])
        return Reply(json["model"])

    monkeypatch.setattr("cagentic.ollama_client.hang_up.post", post)
    for noted in ("_FACTS", "_LISTED", "_TEMPLATES"):
        monkeypatch.setattr(f"cagentic.ollama_client.{noted}", {})
    return asked


def test_a_model_that_never_sees_its_tools_is_told_in_words(an_ollama) -> None:
    """Ollama takes the tools for SmolLM3 and drops them without a word: the prompt was as long with
    them as without. It said that it can't read files."""
    takes = {model: providers.takes_tools(model, {}) for model in TEMPLATES}
    assert [model for model, yes in takes.items() if not yes] == ["smollm3", "r1"]
    assert cli._tools_supported({}, "smollm3") is False  # the terminal asks the same


def test_that_is_asked_once_and_never_waited_for_when_a_model_is_chosen(an_ollama) -> None:
    assert providers.takes_tools("smollm3", {}, ask=False) is True and not an_ollama
    assert providers.takes_tools("smollm3", {}) is False
    asked = list(an_ollama)
    assert providers.takes_tools("smollm3", {}, ask=False) is False
    assert providers.takes_tools("smollm3", {}) is False
    assert an_ollama == asked


def test_a_model_found_out_at_its_first_message_is_told_right_then(tmp_path, monkeypatch) -> None:
    """By then its instructions had been written for one that can call tools."""
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setattr("cagentic.gateway.takes_tools", lambda spec, cfg, ask=True: not ask)
    model = Model("Hello.")
    gw = Gateway(Agent(model, "m", tmp_path), {"gateway": {"port": 19632}}, port=19632)
    gw.run_turn("hi", lambda *_: None)
    [first, *_] = model.sent
    system = first["messages"][0]["content"]
    assert first["tools"] is None
    assert "HOW YOU USE A TOOL" in system and "Cards in your reply" not in system


def test_code_that_calls_none_of_our_tools_is_there_as_it_is_written() -> None:
    """Not only once the block is complete, which takes a slow model a minute."""
    for text in ("```\nprint_all(rows)\nmore = 1", "```python\nread_file(path)\nmore = 1"):
        markup = _Markup(native=False)
        shown = "".join(p for letter in text for kind, p in markup.feed(letter) if kind == "delta")
        assert shown == text
