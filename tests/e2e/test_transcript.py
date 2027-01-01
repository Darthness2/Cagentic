"""What a conversation looks like, while it is written and when it is opened again.

The page used to have two renderers, one for the live reply and one for a saved chat, and they
drifted apart: a reply that used two tools became two or three replies after a restart, the error
that ended a chat was gone, and with several calls in one message a tool row never stopped
spinning. Each case here is a kind of reply a model really gives, drawn live, then reloaded.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time

import pytest
from pypdf import PdfReader

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import memory, skills  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaError  # noqa: E402
from cagentic.openai_client import OpenAIError  # noqa: E402

PORT = 18982

# Tag, classes and own text of everything in the conversation.
DUMP = r"""() => {
  const out=[];
  const walk=(el,depth)=>{ for(const c of el.children){
    if(['svg','use'].includes(c.tagName.toLowerCase())) continue;
    const own=[...c.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join('').trim();
    out.push('  '.repeat(depth)+c.tagName.toLowerCase()+[...c.classList].sort().map(n=>'.'+n).join('')+(own?' | '+own:''));
    walk(c,depth+1);
  } };
  walk(document.querySelector('.j-thread'),0);
  return out.join('\n');
}"""


def call(name: str, /, **args) -> dict:
    return {"function": {"name": name, "arguments": args}}


READ = call("read_file", path="notes.txt")
WEIGHT = {
    "labels": ["2026-10-01", "2026-11-01", "2026-12-01"],
    "datasets": [{"label": "kg", "values": [84.2, 82.4, 80.8]}],
}
# case -> the steps of the reply: (thinking, text, tool calls). An exception ends the stream.
CASES: dict[str, list[tuple]] = {
    "plain": [("", "A plain answer.\n\n1. one\n2. two", [])],
    "steps": [
        ("First the folder.", "Let me look.", [call("list_dir", path=".")]),
        ("\n\nNow the notes.\n", "Reading them.", [READ]),
        ("Done.", "They say one and two.", []),
    ],
    # The way Qwen3.5 and Gemma think.
    "thinks": [
        (
            "A process: <img src=x>\n\n1.  **Analyze the Request:**\n    *   **Options:**\n"
            "        *   A: 2130 euros\n        *   B: 1890 euros\n\n2.  **Compare:**\n"
            + "".join(f"    *   *Point {i}* of many\n" for i in range(30)),
            "Take B.",
            [],
        )
    ],
    # Twenty times the same passage; then it is asked for its answer, without thoughts.
    "circles": [
        (
            "Three offers.\n\n"
            + "I can't tell which is the best offer without knowing more about the office.\n\n"
            "Actually, I should just give a general answer. Let me look at the prices again: 2130 "
            "euros is the most, 1890 euros is the least, and 1990 euros has the delivery.\n\n" * 20,
            "",
            [],
        ),
        ("", "Take C.", []),
    ],
    "bold": [("", "Two days.\n\n- one [1]\n\n**Day 2: Belem, the river and back at night**", [])],
    "advice": [("", "**B** is best:\n\n- *240 euros* less\n- in stock, by its o", [])],
    "helper": [
        ("", "", [call("agent_call", prompt="case advice", title="Read the offers")]),
        ("", "Take B.", []),
    ],
    "silent": [("", "", [READ]), ("", "", [call("list_dir", path=".")]), ("", "Looked.", [])],
    "together": [
        ("", "Three at once.", [READ, call("read_file", path="missing.txt"), READ | {}]),
        ("", "Two worked.", []),
    ],
    "approve": [("", "I will write it.", [call("write_file", path="new.txt", content="hi\n")])]
    + [("", "Written.", [])],
    "workbook": [
        (
            "",
            "",
            [
                call(
                    "write_file",
                    path="budget.xlsx",
                    content="## Monthly\n\n| Item | Qty | Price | Total |\n|---|---:|---:|---:|\n"
                    "| Rent | 1 | $1,200.00 | =B2*C2 |\n| Food | 4 | $85.50 | =B3*C3 |\n"
                    "| **Total** | | | =SUM(D2:D3) |\n",
                )
            ],
        ),
        ("", "Your budget is ready. A month comes to **$1,542.00**.", []),
    ],
    "twice": [
        ("", "Two files.", [call("write_file", path=f"{n}.txt", content="hi\n") for n in "ab"]),
        ("", "Written.", []),
    ],
    "proposal": [
        ("", "This is how.", [call("exit_plan_mode", plan="## The move\n\n1. Pack\n2. Drive")]),
        ("", "On it.", []),
    ],
    # A name the model knows from elsewhere: the card says run_bash, the call says bash.
    "alias": [("", "Running it.", [call("bash", command="touch new.txt")]), ("", "Ran.", [])],
    "prints": [("", "", [call("run_bash", command="echo hi")]), ("", "It said hi.", [])],
    "misused": [("", "", [call("read_file")]), ("", "I couldn't look.", [])],
    "ask": [
        (
            "",
            "One question.",
            [call("ask_user_question", question="Which?", options=["Red", "Blue"])],
        ),
        ("", "Good choice.", []),
    ],
    "plan": [
        ("", "<plan>\n1. Look <img src=x>\n2. Report\n</plan>\nStarting.", [READ]),
        ("", "<plan>\n1. Look <img src=x>\n2. Report\n</plan>\nFinished.", []),
    ],
    "written-call": [
        ("", 'Listing.\n<tool>{"name": "list_dir", "arguments": {"path": "."}}</tool>', []),
        ("", "There are notes.", []),
    ],
    "own-way": [
        ("", "Listing.\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>", []),
        ("", "There are notes.", []),
    ],
    "json-call": [
        ("", '```json\n{"name": "list_dir", "arguments": {"path": "."}}\n```', []),
        ("", "There are notes.", []),
    ],
    "choices": [
        (
            "",
            'Pick.\n\n```hud\n{"panel":"choices","title":"Colour","options":["Red","Blue"]}\n```',
            [],
        )
    ],
    # Years, amounts and lists where the panels expect words, JSON with a comma too many, and one
    # with nothing in it.
    "panels": [
        (
            "",
            "The years.\n\n"
            '```hud\n{"panel":"table","title":"Sales","columns":["Shop",2026],"rows":[["Izmir",14]]}\n```\n'
            '```hud\n{"panel":"bar","title":"Won","labels":[2025,2026],"values":["1,200","42%"]}\n```\n'
            '```hud\n{"panel":"choices","title":"Which year?","options":[2025,2026]}\n```\n'
            '```hud\n{"panel":"list","title":"Won","items":["two",]}\n```\n'
            '```hud\n{"panel":"list","title":"Lost"}\n```\n\nPick one.',
            [],
        )
    ],
    # A question with buttons, a form, a list to tick off, and a chart.
    "asks": [
        (
            "",
            "Four things.\n\n"
            '```hud\n{"panel":"choices","title":"Which?","prompt":"I take","options":["Red","Blue"]}\n```\n'
            '```hud\n{"panel":"form","fields":[{"name":"city","label":"City"}],"submit":"To {city}."}\n```\n'
            '```hud\n{"panel":"checklist","items":["Bread","Milk"]}\n```\n'
            '```hud\n{"panel":"bar","title":"Votes","labels":["Yes","No"],"values":[12,3]}\n```',
            [],
        ),
        ("", "Noted.", []),
    ],
    # A chart in the middle of the text, and one that is asked for with the tool.
    "cards": [
        (
            "",
            "First the money.\n\n"
            '```hud\n{"panel":"bar","title":"Spent","unit":"\u20ac","labels":["Rent","Food"],"values":[900,420]}\n```\n\n'
            "Rent takes the most.",
            [call("show_widget", type="line", title="Weight", data=WEIGHT)],
        ),
        ("", "It goes down.", []),
    ],
    "card-among": [
        (
            "",
            "",
            [
                call(
                    "show_widget",
                    type="stats",
                    title="Sold",
                    data={"items": [{"label": "a", "value": 1}]},
                ),
                call("list_dir", path="."),
                READ,
            ],
        ),
        ("", "There it is.", []),
    ],
    "remember": [
        ("", "", [READ, call("memory", op="remember", text="Sam prefers tabs", kind="work")]),
        ("", "Noted.", []),
    ],
    "learn": [
        (
            "",
            "",
            [
                call(
                    "skill_save",
                    name="weekly review",
                    description="Prepare the weekly review. Use when asked how the week went.",
                    instructions="1. Read notes.txt.\n2. List what was done and what is open.\n"
                    "3. Keep it to five lines, and ask what matters most next week.",
                )
            ],
        ),
        ("", "Saved.", []),
    ],
    "halted": [("", "", [READ, call("run_bash", command="echo tick; sleep 30"), READ])],
    "fails": [("", "", [READ]), ("Now the answer.", "Half an ans", OllamaError("it stopped"))],
    "long": [
        (
            "",
            "\n\n".join(f"Line {i}." for i in range(80)),
            [call("run_bash", command="git status")],
        ),
        ("", "Done.", []),
    ],
    "long-ask": [
        (
            "",
            "\n\n".join(f"Line {i}." for i in range(40)),
            [call("ask_user_question", question="Which?", options=["Red", "Blue"])],
        ),
        ("", "\n\n".join(f"More {i}." for i in range(40)), []),
    ],
    "retried": [("", "", [READ]), ("Now the answer.", "The full ans", ConnectionResetError())],
    "markdown": [
        (
            "",
            "# Title\n\nSome **bold** and `a*b*c`.\n\n```py\nif x < 1:\n    go('é')\n```\n\n"
            "1. one\n\n2. two\n   - deeper\n\n| a | b |\n|--|--|\n| `x|y` | 2 |\n\n"
            "<b title='x'>not bold</b>, H<sub>2</sub>O, \\(x^2\\)\n\n"
            + "\n\n".join(f"Line {i}." for i in range(40)),
            [],
        )
    ],
}

ENDING = [case for case in CASES if case != "halted"]


class CaseClient:
    """Plays the case named in the last message, one step per request."""

    def __init__(self) -> None:
        self.pace = 0.0
        self.whole = threading.Event()  # a call comes when it is whole, and that can take a while
        self.whole.set()

    def list_models(self):
        return [{"name": "test-model"}]

    def _step(self, messages, options=None):
        asked = max(
            i
            for i, m in enumerate(messages)
            if m["role"] == "user" and str(m["content"]).startswith("case ")
        )
        steps = CASES[str(messages[asked]["content"]).split()[1]]
        done = sum(1 for m in messages[asked:] if m["role"] == "assistant")
        done += (options or {}).get("think") is False  # thoughts in circles aren't sent
        return steps[min(done, len(steps) - 1)]

    def chat(self, model=None, messages=(), **_k):
        if "short title" in str(messages[-1]["content"]):
            return {"role": "assistant", "content": "A case"}
        thinking, text, ends = self._step(messages)
        if isinstance(ends, OllamaError):
            raise ends
        return {"role": "assistant", "content": text + "wer.", "thinking": thinking}

    def chat_stream_assembled(self, model=None, messages=(), options=None, **_k):
        thinking, text, calls = self._step(messages, options)
        for kind, whole in (("thinking", thinking), ("delta", text)):
            for i in range(0, len(whole), 5):
                time.sleep(self.pace)
                yield (kind, whole[i : i + 5])
        self.whole.wait(30)
        if isinstance(calls, Exception):
            raise OllamaError("connection lost") from calls
        message = {"role": "assistant", "content": text, "thinking": thinking}
        if calls:
            message["tool_calls"] = calls
        yield ("done", {"message": message, "eval_count": 5, "prompt_eval_count": 5})


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("one\ntwo\n")
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    client = CaseClient()
    config = {"gateway": {"port": PORT}, "ollama": {"num_ctx": 40960}}
    gw = Gateway(Agent(client, "test-model", workspace, stream=True), config, port=PORT)
    assert gw.start()
    try:
        yield gw, client
    finally:
        gw.stop()


@pytest.fixture()
def page(app):
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CAGENTIC_E2E_CHROMIUM") or None)
        pg = browser.new_page()
        errors: list[str] = []
        pg.on("pageerror", lambda exc: errors.append(str(exc)))
        pg.goto(f"http://127.0.0.1:{app[0].port}/")
        pg.wait_for_selector("#input:enabled")
        yield pg
        assert errors == []
        browser.close()


def until(check, timeout: float = 15.0) -> None:
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.03)


def say(pg, case: str) -> None:
    pg.evaluate("newChat()")
    pg.wait_for_selector(".msg-row", state="detached")
    pg.fill("#input", f"case {case}")
    pg.press("#input", "Enter")
    pg.wait_for_selector(".msg-row.user")


def finish(pg) -> None:
    """Until the reply is over, saying yes to whatever it asks, or the first answer it offers."""
    card = ".perm-box:not(.decided):not(.fresh)"

    def over() -> bool:
        pg.evaluate(
            "card => document.querySelector(`${card} .ask-options button, ${card} .yes`)?.click()",
            card,
        )
        return pg.query_selector("#stopBtn.hidden") is not None

    until(over)
    pg.wait_for_selector(".msg-row.arriving", state="detached")  # the question has moved in


def reloaded(pg) -> str:
    pg.reload()
    pg.wait_for_selector(".msg-row.user")
    return pg.evaluate(DUMP)


@pytest.mark.parametrize("case", ENDING)
def test_a_chat_opened_again_looks_as_it_did(page, case) -> None:
    say(page, case)
    finish(page)
    live = page.evaluate(DUMP)
    assert live.count("div.assistant.msg-row") == 1  # one reply, whatever it took
    assert not any(mark in live for mark in ("<plan>", "<tool>", "<function", '"name"'))
    assert "  img" not in live  # what a model writes is text, in a plan's steps too
    assert reloaded(page) == live


@pytest.mark.parametrize("case", ENDING)
def test_a_reply_looks_the_same_to_a_window_that_came_halfway(app, page, case) -> None:
    app[1].pace = 0.03
    say(page, case)
    for _ in range(3):
        time.sleep(0.1)
        page.reload()
        page.wait_for_selector(".msg-row.user")
    app[1].pace = 0.0
    finish(page)
    joined = page.evaluate(DUMP)
    assert reloaded(page) == joined


def test_every_call_of_one_message_gets_its_own_result(page) -> None:
    say(page, "together")
    finish(page)
    rows = page.eval_on_selector_all(".tool-row", "rows => rows.map(r => r.className)")
    assert [("ok" in r, "pending" in r) for r in rows] == [
        (True, False),
        (False, False),
        (True, False),
    ]
    assert page.inner_text(".tool-summary") == "Read a file, 1 failed"


@pytest.mark.parametrize(
    "case, said, kept",
    [
        ("remember", "Memory updated Sam prefers tabs", memory.list_memories),
        ("learn", "Skill saved weekly-review: Prepare the weekly review.", skills.learned_skills),
    ],
)
def test_what_was_remembered_is_said_and_can_be_taken_back(page, case, said, kept) -> None:
    """It was folded away under "Used 2 tools", without a way back."""
    say(page, case)
    finish(page)
    row = page.wait_for_selector(".memory-row")
    assert " ".join(row.inner_text().split()).startswith(said)
    assert page.evaluate("document.querySelector('.memory-row').closest('details')") is None
    assert len(kept()) == 1
    page.click(".memory-row >> text=Undo")
    page.wait_for_selector(".memory-row.past")
    assert kept() == []
    live = page.evaluate(DUMP)
    assert "Undo" not in live and reloaded(page) == live


def test_why_a_step_did_not_work_is_there_to_its_last_word(page) -> None:
    """It had six tenths of its line, which is only as long as its words: "the wron…"."""
    say(page, "misused")
    finish(page)
    assert page.inner_text(".tool-summary .tres") == "The model used this tool the wrong way"
    for width in (1280, 360):
        page.set_viewport_size({"width": width, "height": 800})
        cut = "(said) => said.scrollWidth - said.clientWidth"
        until(lambda: page.eval_on_selector(".tool-summary .tres", cut) <= 0)


def test_what_was_written_before_stop_is_kept_even_after_a_tool(app, page) -> None:
    app[1].pace = 0.15
    say(page, "steps")
    # Its own words: "Reading the result" is what stands there before they come.
    until(lambda: "Reading them" in page.inner_text(".j-thread"))
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    assert page.inner_text(".assistant-content > .note-row") == "This reply was stopped."
    until(lambda: not app[0].is_busy())
    after = reloaded(page)
    assert "Reading them" in after and "This reply was stopped." in after
    assert "Looked in" in after
    # It ends the words above it. It stood under their Copy and Regenerate.
    assert page.evaluate(
        "document.querySelector('.assistant-content > .note-row.ending').nextElementSibling.className"
    ).startswith("msg-actions")


def test_a_model_that_thinks_in_circles_comes_to_its_answer(page) -> None:
    """All there was to see was "Thinking", for as long as somebody waited."""
    say(page, "circles")
    finish(page)
    parts = [part for part in page.inner_text(".assistant-content").splitlines() if part]
    assert parts[0].startswith("Thought for")
    assert parts[1] == (
        "The model was thinking the same thing over and over, so Cagentic asked it for its answer."
    )
    assert parts[2] == "Take C."


LINE = """() => ['label','about','at','hint'].map(part =>
  document.querySelector('.thinking-row .thinking-'+part)?.textContent || '')"""


def test_the_page_says_what_a_model_is_writing(app, page, monkeypatch) -> None:
    """Nobody can read a file before it is complete, and for a minute there was one sentence with a
    dot behind it. Magnitude and the services say what is coming."""
    more, enough = threading.Event(), threading.Event()

    def reply(model=None, messages=(), **_k):
        message = {"role": "assistant", "content": "Written."}
        if messages[-1]["role"] != "tool":
            message = {"role": "assistant", "content": "I will write it."}
            message["tool_calls"] = [call("write_file", path="new.txt", content="line\n" * 13)]
        yield ("delta", message["content"])
        if "tool_calls" in message:
            yield ("call", (0, "write_file", '{"path": "new.txt", "content": "'))
            yield ("call", (0, "write_file", "line\\n" * 12))
            more.wait(20)
            yield ("call", (0, "write_file", "line\\n"))
            enough.wait(20)
        yield ("done", {"message": message, "eval_count": 5, "prompt_eval_count": 5})

    monkeypatch.setattr(app[1], "chat_stream_assembled", reply)
    say(page, "of a file")
    until(lambda: page.evaluate(LINE)[:2] == ["Writing a file", "new.txt"])
    assert page.query_selector(".msg-body.cursor") is None
    assert page.inner_text(".assistant-content .msg-body") == "I will write it."
    time.sleep(1.1)
    more.set()
    until(lambda: page.evaluate(LINE)[2] == "\u00b7 13 lines")
    enough.set()
    page.wait_for_selector(".perm-box:not(.decided)")
    assert page.evaluate(LINE) == [""] * 4
    finish(page)
    assert "new.txt" in page.text_content(".tool-row")


def test_a_silence_is_a_call_that_is_being_written(app, page, monkeypatch) -> None:
    """Ollama says nothing before it is complete. "Thinking 12s" stood still meanwhile, and in the
    end the model had "Thought for 1m 20s"."""
    steps = [threading.Event() for _ in range(4)]

    def reply(model=None, messages=(), **_k):
        for (kind, text), event in zip(pieces, steps):
            yield (kind, text)
            event.wait(20)
        said = {k: "".join(t for kind, t in pieces if kind == k) for k in ("delta", "thinking")}
        message = {"role": "assistant", "content": said["delta"], "thinking": said["thinking"]}
        yield ("done", {"message": message, "eval_count": 5, "prompt_eval_count": 5})

    pieces = [
        ("thinking", "First the "),
        ("thinking", "folder."),
        ("delta", "I will "),
        ("delta", "write."),
    ]
    monkeypatch.setattr(app[1], "silent_calls", True, raising=False)
    monkeypatch.setattr(app[1], "chat_stream_assembled", reply)
    say(page, "of silence")
    thoughts = lambda: page.inner_text(".think-label")  # noqa: E731
    until(lambda: thoughts().startswith("Thinking"))
    until(lambda: page.evaluate(LINE)[0] == "Writing")
    assert thoughts() == "Thought for 1s"
    steps[0].set()  # it was only a pause: the same thought goes on, in the same line
    until(lambda: thoughts().startswith("Thinking") and page.evaluate(LINE)[0] == "")
    steps[1].set()
    page.wait_for_selector(".msg-body.cursor")
    assert page.evaluate("document.querySelector('.think-box')._said") == "First the folder."
    until(lambda: page.evaluate(LINE)[0] == "Writing")
    assert page.query_selector(".msg-body.cursor") is None
    steps[2].set()
    until(lambda: page.inner_text(".assistant-content .msg-body") == "I will write.")
    assert page.evaluate(LINE)[0] == "" and page.query_selector(".msg-body.cursor")
    steps[3].set()
    finish(page)
    # A pause within the thoughts is theirs, what came after the last of them isn't.
    assert re.fullmatch("Thought for [3-5]s", thoughts())


def test_a_service_that_has_gone_silent_says_so(app, page, monkeypatch) -> None:
    """Its words stood there with a dot for ten minutes, as if more were on its way."""
    goes_on = threading.Event()

    def reply(*_args, **_kwargs):
        yield ("delta", "The first words")
        goes_on.wait(20)
        done = {"role": "assistant", "content": "The first words"}
        yield ("done", {"message": done, "eval_count": 5, "prompt_eval_count": 5})

    monkeypatch.setattr(app[1], "chat_stream_assembled", reply)
    page.evaluate("isCloudModel = () => true")
    say(page, "of silence")
    page.wait_for_selector(".thinking-row.in-reply")
    assert page.inner_text(".thinking-hint") == ""
    page.evaluate("live.heard -= SILENT_MS")
    until(lambda: page.inner_text(".thinking-hint").startswith("Nothing has arrived for a while."))
    goes_on.set()
    finish(page)


def test_a_reply_stopped_in_a_bold_word_keeps_its_look(app, page) -> None:
    """The bold line turned into "**Day 2: Bel" the moment it was stopped."""
    app[1].pace = 0.15
    say(page, "bold")
    bold = page.locator(".msg-body strong")
    until(lambda: "Day 2: Bel" in "".join(bold.all_inner_texts()))
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    until(lambda: not app[0].is_busy())
    for _ in range(2):
        assert "*" not in page.inner_text(".msg-body")
        assert bold.inner_text().startswith("Day 2: Bel")
        reloaded(page)


def test_a_pause_of_a_cloud_service_counts_down_and_leaves_nothing(app, page) -> None:
    """A limit per minute ended the reply. It is waited out now, and a long job has many of them:
    as notes they would be all there is to see."""
    limit = OpenAIError(
        "OpenAI is limiting how much you can send right now. Wait 4 seconds, then send your "
        "message again."
    )
    limit.wait, limit.busy = 4, True
    ask, limits = app[1].chat_stream_assembled, [limit]

    def limited(model=None, messages=(), **k):
        if messages[-1]["role"] == "tool" and limits:
            raise limits.pop()
        yield from ask(model, messages, **k)

    app[1].chat_stream_assembled = limited
    say(page, "steps")
    until(lambda: "Trying again" in page.inner_text(".j-thread"))
    assert re.fullmatch(r"in [1-4]s", page.inner_text(".thinking-timer"))
    why = page.inner_text(".thinking-hint")
    assert why == "OpenAI is limiting how much you can send right now."
    finish(page)
    live = page.evaluate(DUMP)
    assert "limiting" not in live and "They say one and two." in live
    assert reloaded(page) == live


def test_a_second_try_is_said_only_while_it_lasts(app, page) -> None:
    """ "No answer came back; trying once more" stood above a good answer for as long as the chat."""
    model, answer = app[1], threading.Event()

    def nothing(**_k):
        raise OllamaError("bad gateway")
        yield

    def second(messages=(), **_k):
        if "short title" not in str(messages[-1]["content"]):
            answer.wait(20)
        return {"role": "assistant", "content": "Here it is."}

    model.chat_stream_assembled, model.chat = nothing, second
    say(page, "steps")
    until(lambda: "Trying again" in page.inner_text(".thinking-label"))
    assert page.inner_text(".thinking-hint") == "No answer came back."
    answer.set()
    finish(page)
    live = page.evaluate(DUMP)
    assert "came back" not in live and "Here it is." in live
    assert reloaded(page) == live


@pytest.mark.parametrize("case", ["approve", "alias"])
def test_stop_closes_an_open_approval(app, page, case) -> None:
    say(page, case)
    page.wait_for_selector(".perm-box .perm-btns")
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    assert page.query_selector(".perm-box") is None
    what = "Write a file new.txt" if case == "approve" else "Run a command touch new.txt"
    assert page.text_content(".tool-summary") == f"{what} Stopped"
    assert page.text_content(".tool-row .tres") == "Stopped"
    # Nothing is inside it, so a click does nothing. A search in the page opens what is closed all
    # the same, and that was a script error.
    page.evaluate("document.querySelector('.tool-activity').open = true")
    page.wait_for_timeout(100)
    assert page.locator(".tool-view").count() == 0


def test_a_reply_that_says_nothing_for_a_while_says_that_it_goes_on(app, page) -> None:
    """A model that writes a file into a call sends nothing until it is whole. The last sentence
    stood there with its dot for a minute, and the reply looked stuck."""
    app[1].whole.clear()
    say(page, "long")
    page.wait_for_selector(".thinking-row.in-reply .thinking-label:has-text('Writing')")
    assert page.locator(".cursor").count() == 0  # the line says it, so no dot does
    assert page.text_content(".thinking-timer") >= "3"
    app[1].whole.set()
    page.wait_for_selector(".perm-box:not(.fresh)")
    assert page.locator(".thinking-row").count() == 0
    page.click(".perm-box .no")
    finish(page)


def test_a_command_that_was_stopped_says_what_it_had_printed(app, page) -> None:
    # The row was a dead end until the page was loaded again, when it said "Couldn't run", and a
    # step stood below it that had never begun.
    say(page, "halted")
    page.click(".perm-box:not(.fresh) .yes")
    page.wait_for_selector(".thinking-label:has-text('Running a command')")
    time.sleep(0.7)
    page.click("#stopBtn")
    page.wait_for_selector(".tool-row:last-child button.tool-line", state="attached")
    # The step says so first, and on a busy computer the end of the reply came after the look at it.
    page.wait_for_selector(
        ".msg-row.assistant:not(.live) ~ .ending, .msg-row.assistant:not(.live) .ending"
    )
    live = page.evaluate(DUMP)
    assert page.text_content(".tool-activity > summary") == "Read a file, 1 stopped"
    page.click(".tool-activity > summary")
    page.click(".tool-row:last-child button.tool-line")
    assert page.inner_text(".tool-view pre") == "$ echo tick; sleep 30\ntick"
    assert page.locator(".tool-row").count() == 2
    until(lambda: not app[0].is_busy())
    assert reloaded(page) == live


def workspace_has(gw, name: str) -> bool:
    return (gw.engine.state.workspace / name).exists()


def test_what_is_being_typed_does_not_answer_a_card(app, page) -> None:
    """The card took the cursor: "no wait, not that" lost its first word, and the first space after
    it pressed Approve."""
    say(page, "approve")
    page.keyboard.type("no wait, not that", delay=60)
    page.wait_for_selector(".perm-box:not(.fresh)")
    assert page.input_value("#input") == "no wait, not that"
    assert not workspace_has(app[0], "new.txt")
    # Esc is on the button that says no. It used to end the whole reply.
    page.keyboard.press("Escape")
    page.wait_for_selector(".msg-body:has-text('Written.')")
    assert page.query_selector(".note-row") is None and page.query_selector(".perm-box") is None
    assert not workspace_has(app[0], "new.txt")
    assert page.input_value("#input") == "no wait, not that"


def test_one_key_and_one_click_answer_one_card(app, page) -> None:
    # Enter that is still down from sending the message is no answer to what comes after it.
    page.fill("#input", "case twice")
    for _ in range(45):
        page.keyboard.down("Enter")
        time.sleep(0.03)
    page.keyboard.up("Enter")
    page.wait_for_selector(".perm-box:not(.fresh)")
    assert not workspace_has(app[0], "a.txt")
    # The next card comes where this one was, in time for the second half of a double click.
    page.dblclick(".perm-box .yes")
    until(lambda: "b.txt" in page.inner_text(".perm-box:not(.decided)"))
    page.wait_for_selector(".perm-box:not(.fresh)")
    assert workspace_has(app[0], "a.txt") and not workspace_has(app[0], "b.txt")
    time.sleep(0.6)
    page.keyboard.press("Enter")
    until(lambda: workspace_has(app[0], "b.txt"))


def test_a_standing_yes_can_be_taken_back_where_it_was_given(app, page) -> None:
    say(page, "alias")
    page.wait_for_selector(".perm-box:not(.fresh)")
    page.click(".perm-standing button")
    page.wait_for_selector(".msg-body:has-text('Ran.')")
    # It was on the card, which goes with its step: after a quick command that took 14 ms.
    assert page.inner_text(".allowed-note").startswith("Allowed until you quit: ")
    page.click(".allowed-note button")
    page.wait_for_selector(".allowed-note", state="detached")
    say(page, "alias")
    page.wait_for_selector(".perm-box")
    finish(page)


def test_a_plan_stays_after_it_was_approved(page) -> None:
    say(page, "proposal")
    page.wait_for_selector(".perm-box:not(.fresh)")
    assert page.inner_text(".perm-box .no").startswith("Keep planning")
    finish(page)
    assert page.inner_text(".plan-kept-head span") == "Approved"
    assert page.locator(".plan-kept li").all_inner_texts() == ["Pack", "Drive"]


def test_the_page_is_typed_at_from_anywhere(app, page) -> None:
    """After a click on a reply, or once Stop was gone, the letters went nowhere."""
    say(page, "steps")
    finish(page)
    page.click(".msg-row.assistant .msg-body")
    page.keyboard.type("and then")
    assert page.input_value("#input") == "and then"
    page.fill("#input", "")
    page.click("#mainContent", position={"x": 4, "y": 300})
    page.keyboard.type("/")
    page.wait_for_selector("#slashMenu .slash-item")
    assert page.input_value("#input") == "/"
    page.fill("#input", "")
    # What was selected in a reply is still selected when the reply ends.
    app[1].pace = 0.05
    page.fill("#input", "case steps")
    page.press("#input", "Enter")
    until(lambda: page.locator(".msg-row.assistant").count() == 2)
    page.evaluate("getSelection().selectAllChildren(document.querySelector('.bubble'))")
    finish(page)
    assert page.evaluate("getSelection().toString()") == "case steps"


def test_what_is_written_already_stays_put_while_the_reply_goes_on(app, page) -> None:
    """The whole reply was drawn again for every piece of text: a selection vanished under the
    mouse, and Copy on a code block did nothing if the next piece came during the click."""
    app[1].pace = 0.03
    page.evaluate(KEEP_COPIES)
    say(page, "markdown")
    page.wait_for_selector(".msg-row.assistant ol")
    page.evaluate(
        "() => { window.block = document.querySelector('.codeblock');"
        " getSelection().selectAllChildren(document.querySelector('.msg-row.assistant h1')); }"
    )
    until(lambda: "Line 5." in page.inner_text(".msg-row.assistant"))
    assert page.evaluate("getSelection().toString()") == "Title"
    page.click(".cb-copy")
    app[1].pace = 0.0
    finish(page)
    assert page.evaluate("block.isConnected")
    assert page.evaluate("window.copied") == "if x < 1:\n    go('é')"
    page.click(".msg-actions.reply button")
    until(lambda: page.evaluate("window.copied") == CASES["markdown"][0][1])


# What is copied, as text and with its formatting, in place of the computer's own clipboard.
KEEP_COPIES = """() => {
  navigator.clipboard.writeText = async t => { window.copied = t; window.formatted = ''; };
  navigator.clipboard.write = async ([item]) => {
    window.copied = await (await item.getType('text/plain')).text();
    window.formatted = await (await item.getType('text/html')).text();
  };
}"""
# As copying with the mouse and Ctrl+C does it.
COPY_SELECTION = """() => {
  const event = new ClipboardEvent('copy', {clipboardData: new DataTransfer(), bubbles: true, cancelable: true});
  (getSelection().focusNode.parentElement || document.body).dispatchEvent(event);
  return ['text/plain', 'text/html'].map(type => event.clipboardData.getData(type));
}"""


def test_what_is_copied_keeps_its_formatting_and_nothing_of_the_page(app, page) -> None:
    """A table arrived in Word as bars and dashes, and what was copied with the mouse as white
    text on black, with the "Copy" of every code block in between."""
    page.evaluate(KEEP_COPIES)
    say(page, "markdown")
    finish(page)
    page.click(".msg-actions.reply button")
    until(lambda: page.evaluate("window.copied") == CASES["markdown"][0][1])
    reply = page.evaluate("window.formatted")
    assert "<h1>Title</h1>" in reply and "<strong>bold</strong>" in reply
    assert "<table" in reply and "H<sub>2</sub>O" in reply
    assert "class=" not in reply and "color" not in reply and "Copy" not in reply

    page.click("#headerMenuBtn")
    page.click("#hmCopy")
    until(lambda: page.evaluate("window.copied").startswith("You:\ncase markdown\n\nCagentic:\n"))
    chat = page.evaluate("window.formatted")
    assert chat.startswith("<p><b>You</b></p><p>case markdown</p><p><b>Cagentic</b></p><h1>")

    # The first two rows of the table, picked with the mouse.
    page.evaluate(
        "() => { const rows = document.querySelectorAll('.msg-body tr');"
        " getSelection().setBaseAndExtent(rows[0], 0, rows[1], rows[1].children.length); }"
    )
    text, picked = page.evaluate(COPY_SELECTION)
    assert "x|y" in text
    assert picked.startswith("<table") and picked.count("<tr>") == 2 and "class=" not in picked
    # Of code only the text: its lines ran together elsewhere.
    page.evaluate(
        "() => getSelection().selectAllChildren(document.querySelector('.codeblock code'))"
    )
    text, picked = page.evaluate(COPY_SELECTION)
    assert text.strip() == "if x < 1:\n    go('é')" and picked == ""


def view(pg) -> dict:
    return pg.evaluate(
        "(() => { const l=document.querySelector('#log'), p=document.querySelector('#jumpBtn');"
        # From the end of what was written: below a short answer there is free space.
        " return {top:l.scrollTop, below:Math.max(0,Math.round(gapBelow())),"
        " pill:p.classList.contains('hidden')?'':p.innerText.trim()||p.getAttribute('aria-label')}; })()"
    )


def test_reading_back_is_left_alone_while_the_reply_goes_on(app, page) -> None:
    """A touchpad scrolls a few pixels at a time. Anything within 80px of the end counted as
    following, so each step was undone by the next piece of text."""
    app[1].pace = 0.03
    say(page, "long")
    until(lambda: view(page)["top"] > 100)
    assert view(page)["below"] < 100  # it glides, so it is a line or two behind
    page.mouse.move(640, 300)
    page.mouse.wheel(0, -3)
    # The wheel arrives a moment later. Until then the view follows, some way behind the end, so
    # only a longer way than that says that it has stopped.
    until(lambda: page.evaluate("!_stick") and view(page)["below"] > 130)
    top = view(page)["top"]
    app[1].pace = 0.0
    page.wait_for_selector(".perm-box", state="attached")
    # The question at the end neither pulls the view down nor takes the keyboard for a button
    # that can't be seen: the next Enter or Space would have been a yes.
    assert view(page)["top"] == top and view(page)["pill"] == "Approval needed"
    assert page.evaluate("document.activeElement.closest('.perm-box')") is None

    page.keyboard.press("Enter")  # shows the question; it has not been seen yet
    until(lambda: view(page) == {**view(page), "below": 0, "pill": ""})
    assert page.is_visible(".perm-box .yes")
    page.wait_for_selector(".perm-box:not(.fresh)")
    page.keyboard.press("Enter")
    finish(page)
    # Following again, down to the line under the reply and whatever changes size after it.
    until(lambda: view(page)["below"] <= 1)
    page.set_viewport_size({"width": 700, "height": 500})
    until(lambda: view(page)["below"] <= 1)
    page.click(".tool-activity summary")
    page.wait_for_selector(".tool-row", state="visible")


def test_the_question_goes_to_the_top_and_nothing_moves_after_that(app, page) -> None:
    """A reply of three commands moved everything above it up and down eleven times: with each line
    that came or went, the view jumped to the new end."""
    app[1].pace = 0.01
    say(page, "plain")
    finish(page)
    page.evaluate(
        """() => { window.seen = []; const l = document.querySelector('#log'); (function look() {
          const all = document.querySelectorAll('.msg-row.user'), row = all[all.length - 1];
          if (all.length > 1) seen.push(row.offsetTop - l.offsetTop - l.scrollTop);
          requestAnimationFrame(look); })(); }"""
    )
    page.fill("#input", "case steps")
    page.press("#input", "Enter")
    page.wait_for_selector(".msg-row.user >> nth=1")
    finish(page)
    seen = [round(top) for top in page.evaluate("seen")]
    there = seen.index(24)
    assert seen[:there] == sorted(seen[:there], reverse=True) and set(seen[there:]) == {24}
    parts = "els => els.map(e => e.classList[0])"
    reply = ".msg-row.assistant >> nth=1 >> .assistant-content > :not(.hidden)"
    assert page.locator(reply).evaluate_all(parts) == [
        *("think-box", "msg-body", "tool-activity"),
        *("msg-body", "tool-activity"),
        *("msg-body", "msg-actions"),
    ]


@pytest.mark.parametrize("sent", ["a file", "several lines"])
def test_the_question_is_gone_to_when_the_box_gives_up_its_room(page, sent) -> None:
    """The message box gets smaller when the file or the lines in it go out. The browser then moved
    the end of the chat down with it, which was taken for a person who scrolls up: the question
    stayed half under the box, and the whole answer passed below the edge."""
    before = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "\n\n".join(f"line {i}" for i in range(40))},
    ]
    page.evaluate("many => { clearLog(); drawSaved(many); scrollDown(true); }", before)
    text = "case plain"
    if sent == "a file":
        file = {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"one"}
        page.set_input_files("#fileInput", files=[file])
        page.wait_for_selector("text=notes.txt")
    else:
        text += "\nand\nthen\nsome\nmore"
    page.fill("#input", text)
    until(lambda: page.evaluate("gapBelow() <= 1 && _glide.to === null && _stick"))
    # The browser tells of its own move before or after the first step to the question, as it comes.
    page.evaluate(
        "() => new MutationObserver(() => log.dispatchEvent(new Event('scroll')))"
        ".observe(log.querySelector('.j-thread'), {childList: true})"
    )
    page.press("#input", "Enter")
    page.wait_for_selector(".msg-row.user >> nth=1")
    finish(page)
    until(lambda: page.evaluate("_glide.to === null"))
    asked = page.locator(".msg-row.user").nth(1).bounding_box()
    log = page.locator("#log").bounding_box()
    assert 0 <= asked["y"] - log["y"] <= 30, "the question is at the top of what is in view"


# Whether the button that leads back to the reply was there at any moment.
WATCH_PILL = """() => { window.lost = 0; const p = document.querySelector('#jumpBtn');
  (function look() { if (!p.classList.contains('hidden')) lost++; requestAnimationFrame(look); })(); }"""


def test_the_view_stays_with_the_reply_whatever_is_typed(app, page) -> None:
    """The message box grows and gives its lines back, and the browser moves the view for it. That
    counted as the person scrolling up: the answer to a question of three lines was written out of
    sight, and so was the rest of a reply once the next message had a second line."""
    say(page, "plain")
    finish(page)
    page.evaluate(WATCH_PILL)
    more = "and here is what I am after, so that you know before I ask. " * 5
    page.fill("#input", "case long " + more)
    page.press("#input", "Enter")
    app[1].pace = 0.02
    asked = page.locator(".msg-row.user").nth(1)
    until(lambda: asked.count() and asked.evaluate("row => row.offsetTop - log.scrollTop") < 150)
    until(lambda: "Line 25." in page.inner_text(".j-thread"))
    page.keyboard.type("case plain " + more, delay=1)
    assert page.evaluate("input.offsetHeight") > 60
    page.keyboard.press("Enter")
    page.wait_for_selector("#queueBox .queue-row, #queueBox :text('case plain')")
    until(lambda: "Line 60." in page.inner_text(".j-thread"))
    assert page.evaluate("lost") == 0
    # A key is the person's.
    page.keyboard.press("PageUp")
    # On a busy computer the reply has come to its question by now, and the button says that.
    until(lambda: view(page)["pill"] in ("Jump to latest message", "Approval needed"))
    assert view(page)["below"] > 100


@pytest.mark.parametrize(("key", "ctrl"), [("PageUp", False), ("Home", True)])
def test_text_that_arrives_does_not_take_a_step_up_back(app, page, key, ctrl) -> None:
    """Page Up in the message box did nothing now and then while a reply was written: the browser
    tells of the step a moment later, and the text that came in between took it back."""
    app[1].pace = 0.0
    say(page, "long")
    finish(page)
    until(lambda: view(page)["below"] <= 1 and not view(page)["pill"])
    page.evaluate(
        """([key, ctrlKey]) => {
          const press = {key, ctrlKey, bubbles: true, cancelable: true};
          input.dispatchEvent(new KeyboardEvent('keydown', press)); scrollDown(); }""",
        [key, ctrl],
    )
    until(lambda: view(page)["pill"] == "Jump to latest message")
    assert view(page)["below"] > 100


def test_an_answer_does_not_send_the_view_away_from_the_reply(app, page) -> None:
    """The card got smaller, the status line came below it, and the reply went on out of sight."""
    say(page, "long-ask")
    page.wait_for_selector(".ask-box:not(.fresh)")
    page.evaluate(WATCH_PILL)
    app[1].pace = 0.01
    page.click(".ask-options button")
    finish(page)
    until(lambda: view(page)["below"] <= 1)
    assert "More 39." in page.inner_text(".j-thread") and page.evaluate("lost") == 0
    # The card has the question and the answer: no line above it says the question once more.
    assert page.inner_text(".j-thread").count("Which?") == 1


def test_nothing_moves_under_a_selection_or_a_reader(app, page) -> None:
    app[1].pace = 0.02
    say(page, "long")
    until(lambda: view(page)["top"] > 100)
    page.evaluate("getSelection().selectAllChildren(document.querySelector('.msg-body p'))")
    until(lambda: view(page)["below"] > 100)
    top = view(page)["top"]
    until(lambda: view(page)["below"] > 200)
    assert view(page)["top"] == top and view(page)["pill"] == "Jump to latest message"
    page.evaluate("getSelection().removeAllRanges()")
    until(lambda: view(page)["below"] < 100 and view(page)["pill"] == "")
    # A message that waited its turn goes out by itself, while somebody reads further up.
    page.fill("#input", "case plain")
    page.press("#input", "Enter")
    page.mouse.move(640, 300)
    page.mouse.wheel(0, -200)
    until(lambda: view(page)["pill"] == "Jump to latest message")
    top = view(page)["top"]
    app[1].pace = 0.0
    page.wait_for_selector(".perm-box", state="attached")
    finish(page)
    until(lambda: "A plain answer." in page.inner_text(".j-thread"))
    assert view(page)["top"] == top
    # The first screen has no end to jump to: the button lay across its greeting.
    page.evaluate("newChat()")
    page.wait_for_selector(".msg-row", state="detached")
    assert view(page)["pill"] == ""


def test_a_command_answers_in_lines_below_the_reply(app, page) -> None:
    say(page, "plain")
    finish(page)
    page.fill("#input", "/help")
    page.press("#input", "Escape")
    page.press("#input", "Enter")
    page.wait_for_selector(".j-thread > .note-row")  # its own row, not part of the last reply
    lines = page.inner_text(".j-thread > .note-row").splitlines()
    assert lines[0] == "Commands:"
    names = [line.split()[0] for line in lines[1:]]
    assert names == [f"/{command['name']}" for command in app[0].list_commands()]


def test_a_step_opens_to_what_came_of_it_live_and_after_a_reload(page) -> None:
    """The row was the end of it: what a command had printed was nowhere to be seen."""
    say(page, "prints")
    finish(page)
    steps = ".tool-activity > summary"

    def opened() -> str:
        # One step has no list around it: the line opens straight to what it printed.
        assert page.locator(steps).count() == 1 and not page.is_visible(".tool-line")
        page.focus(steps)
        page.keyboard.press("Enter")
        page.wait_for_selector(".tool-view", state="visible")
        return page.inner_text(".tool-view pre")

    live = opened()
    assert live.startswith("$ echo hi\nhi")
    assert "exit code" not in live and "--- " not in live
    page.keyboard.press("Enter")
    page.wait_for_selector(".tool-view", state="hidden")
    reloaded(page)
    assert opened() == live


def test_thoughts_are_drawn_like_an_answer(app, page) -> None:
    """ "1.  **Analyze the Request:**", with all its marks, is how most models think."""
    app[1].pace = 0.01
    say(page, "thinks")
    page.wait_for_selector(".think-box.live")
    page.click(".think-box > summary")
    until(lambda: "Point 25 of many" in page.inner_text(".think-body"))
    # What it is at stays in view, also for whoever opens it now.
    left = "el => el.scrollTop > 0 && el.scrollHeight - el.scrollTop - el.clientHeight"
    assert page.eval_on_selector(".think-body", left) < 40
    finish(page)
    page.click(".think-box > summary")
    page.click(".think-box > summary")  # and later it is read from the start
    until(lambda: page.eval_on_selector(".think-body", "el => el.scrollTop") == 0)
    assert not set("*#") & set(page.inner_text(".think-body"))
    assert page.locator(".think-body > ol > li").count() == 2
    assert page.locator(".think-body li li li").all_inner_texts() == [
        "A: 2130 euros",
        "B: 1890 euros",
    ]


def test_what_a_helper_answered_is_drawn_like_an_answer(page) -> None:
    say(page, "helper")
    finish(page)
    for _ in range(2):  # live, and when the chat is opened again
        page.click(".tool-activity > summary")
        view = page.locator(".tool-view > .md-small")
        assert view.locator("p > strong").inner_text() == "B"
        assert view.locator("li").first.inner_text() == "240 euros less"
        reloaded(page)


def test_each_of_several_steps_opens_by_itself(page) -> None:
    say(page, "together")
    finish(page)
    page.click(".tool-activity > summary")
    lines = page.locator("button.tool-line")
    assert lines.count() == 3
    lines.nth(1).click()
    assert page.locator(".tool-view:visible").count() == 1
    assert "missing.txt" in page.inner_text(".tool-view .cb-head + pre")
    assert [lines.nth(i).get_attribute("aria-expanded") for i in range(3)] == [
        *("false", "true", "false")
    ]


def test_a_file_a_reply_wrote_stands_at_its_end(app, page, monkeypatch) -> None:
    """ "I've saved it as new.txt" left you to find out where."""
    from cagentic import open_file

    opened: list[tuple[str, str]] = []
    monkeypatch.setattr(open_file, "open_file", lambda path: opened.append(("open", path.name)))
    monkeypatch.setattr(
        open_file, "show_in_folder", lambda path: opened.append(("folder", path.name))
    )
    say(page, "approve")
    finish(page)
    for _again in range(2):
        chip = page.locator(".made-files .made-file button")
        assert chip.count() == 2 and chip.nth(0).inner_text() == "new.txt"
        chip.nth(0).click()
        until(lambda: opened == [("open", "new.txt")])
        chip.nth(1).click()
        until(lambda: opened == [("open", "new.txt"), ("folder", "new.txt")])
        opened.clear()
        reloaded(page)
    (app[0].agent.state.workspace / "new.txt").unlink()
    page.locator(".made-files .made-file button").nth(0).click()
    page.wait_for_selector("#appToast.show:has-text('new.txt isn’t there any more.')")


def test_a_document_it_made_opens_and_is_shown_as_what_it_says(app, page, monkeypatch) -> None:
    from cagentic import open_file

    opened: list[str] = []
    monkeypatch.setattr(open_file, "open_file", lambda path: opened.append(path.name))
    say(page, "workbook")
    finish(page)
    for live in (True, False):
        if not live:
            reloaded(page)
        page.locator(".made-files .made-file button").nth(0).click()
        until(lambda: opened == ["budget.xlsx"])
        opened.clear()
        page.evaluate("document.querySelector('.tool-activity').open = true")
        line = page.locator("button.tool-line")
        if line.get_attribute("aria-expanded") != "true":
            line.click()
        assert "3 rows" in line.inner_text()
        assert page.locator(".tool-view table td").first.inner_text() == "Rent"
    page.get_by_role("button", name="Undo", exact=True).click()
    until(lambda: not (app[0].agent.state.workspace / "budget.xlsx").exists())


def test_a_change_to_a_file_is_undone_where_it_is_shown(app, page) -> None:
    """The terminal had an /undo, and the app nothing."""
    say(page, "twice")
    finish(page)
    work = app[0].agent.state.workspace

    def shown() -> list[list[str]]:
        parts = page.locator(".tool-activity > summary, .tool-line"), page.locator(".made-name")
        return [part.all_text_contents() for part in parts]

    page.click(".tool-activity > summary")
    for line in page.locator("button.tool-line").all():
        line.click()
    undo = page.get_by_role("button", name="Undo", exact=True)
    show = page.get_by_role("button", name="Show in folder", exact=True)
    assert undo.count() == show.count() == 2
    undo.nth(0).click()
    page.wait_for_selector("#appToast.show:has-text('a.txt was deleted again')")
    assert undo.count() == 1 and not (work / "a.txt").exists() and (work / "b.txt").exists()
    assert show.count() == 1  # there is nothing left to show, and it had moved to where Undo was
    (work / "b.txt").write_text("mine")
    undo.click()
    page.wait_for_selector("#appToast.show:has-text('b.txt changed after Cagentic')")
    assert (work / "b.txt").read_text() == "mine"
    live = shown()
    assert live[0][1:] == ["Wrotea.txt1 line added, undone", "Wroteb.txt1 line added"]
    assert live[1] == ["b.txt"]
    reloaded(page)
    assert shown() == live


def test_the_dot_stays_at_the_end_of_the_text_in_a_chat_that_has_scrolled(app, page) -> None:
    """It was laid out against the window and not the message, so it hung in the empty space below
    the reply, as far down as the chat had scrolled."""
    say(page, "plain")
    finish(page)
    app[1].pace = 0.3
    page.fill("#input", "case plain")
    page.press("#input", "Enter")
    page.wait_for_selector(".cursor > :last-child")
    until(lambda: view(page)["top"] > 50)
    # Whatever belongs to the line being written, but isn't where that line is.
    astray = page.evaluate(
        """() => {
          const ends = '.cursor > :last-child, .cursor > ol > li:last-child';
          const line = [...document.querySelectorAll(ends)].pop(), at = line.getBoundingClientRect();
          const all = log.getBoundingClientRect(), found = [];
          for (let y = all.top + 1; y < all.bottom; y += 4) for (let x = all.left + 1; x < all.right; x += 4)
            if ((y < at.top || y > at.bottom) && document.elementFromPoint(x, y) === line) found.push([x, y]);
          return found; }"""
    )
    assert astray == []
    app[1].pace = 0.0
    finish(page)


def test_the_line_under_the_header_goes_with_the_chat_it_belongs_to(page) -> None:
    """With Windows' animations off, a chat that is emptied is at its top without having scrolled
    there: the first screen kept the line that says there is more above."""
    page.emulate_media(reduced_motion="reduce")
    line = "() => document.querySelector('#app').classList.contains('scrolled')"
    many = [{"role": r, "content": f"{r} {i}"} for i in range(20) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); scrollDown(true); }", many)
    until(lambda: page.evaluate(line))
    page.evaluate("newChat()")
    page.wait_for_selector(".j-empty")
    until(lambda: not page.evaluate(line))


def test_sending_in_a_long_chat_does_not_race_through_it(page) -> None:
    """The rows at the top go once there are more than 320. The place in the chat was noted after
    that, and the height of what had gone was taken off once more: with every message sent, the
    page went back thousands of pixels and ran down again."""
    many = [{"role": r, "content": f"{r} {i}"} for i in range(200) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    page.evaluate(
        "() => { window.seen = []; (function look() { seen.push(gapBelow());"
        " requestAnimationFrame(look); })(); }"
    )
    page.fill("#input", "case plain")
    page.press("#input", "Enter")
    page.wait_for_selector(".thread-trimmed", state="attached")
    finish(page)
    assert max(page.evaluate("seen")) < page.evaluate("log.clientHeight")
    # What went from the top is one click away, and what is in view stays where it is.
    until(lambda: page.evaluate("_glide.to === null"))
    asked = page.locator(".msg-row.user", has_text="case plain")
    where = asked.bounding_box()["y"]
    page.evaluate("showEarlier()")
    assert page.locator(".msg-row").first.inner_text().startswith("user 0")
    assert abs(asked.bounding_box()["y"] - where) < 2


def test_finding_in_a_long_chat_looks_through_all_of_it(page) -> None:
    many = [{"role": r, "content": f"{r} {i}"} for i in range(200) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    page.fill("#input", "case plain")
    page.press("#input", "Enter")
    page.wait_for_selector(".thread-trimmed", state="attached")
    finish(page)
    assert page.locator(".thread-trimmed button").inner_text() == "Show earlier messages"
    assert page.locator(".msg-row").nth(0).get_attribute("class").split()[1] == "user"
    page.keyboard.press("Control+f")
    page.keyboard.type("assistant 3")
    # 3, 30 to 39
    until(lambda: page.inner_text("#findCount").endswith("of 11"))


def test_a_language_from_right_to_left_reads_that_way(page) -> None:
    """A Latin word in an Arabic sentence put its two halves in the wrong order, and the question
    mark of a Hebrew one stood at its beginning."""
    page.evaluate(
        "said => { clearLog(); drawSaved(said); }",
        [
            {"role": "user", "content": "\u05de\u05d4 \u05e9\u05dc\u05d5\u05de\u05da?"},
            {
                "role": "assistant",
                "content": "\u0645\u0631\u062d\u0628\u0627.\n\n"
                "- \u0627\u0644\u063a\u062f\u0627\u0621 Roma \u0627\u0644\u0646\u0647\u0631\n\n"
                "```\nprint(1)\n```\n\nIn English.",
            },
        ],
    )
    # Where a piece of the text stands, from the left.
    left = """([css, text]) => {
        const words = document.createTreeWalker(document.querySelector(css), NodeFilter.SHOW_TEXT);
        for (let node; (node = words.nextNode()); ) {
            const at = node.data.indexOf(text);
            if (at < 0) continue;
            const part = document.createRange();
            part.setStart(node, at);
            part.setEnd(node, at + text.length);
            return part.getBoundingClientRect().left;
        }
    }"""

    def stands(css, text):
        return page.evaluate(left, [css, text])

    assert stands(".user-message-text", "?") < stands(".user-message-text", "\u05de\u05d4")
    first, latin, last = (
        stands(".msg-body li", w)
        for w in ("\u0627\u0644\u063a\u062f\u0627\u0621", "Roma", "\u0627\u0644\u0646\u0647\u0631")
    )
    assert last < latin < first
    body = page.locator(".msg-body").bounding_box()
    assert first > body["x"] + body["width"] / 2  # at the right edge, beside its marker
    assert stands(".codeblock pre", "print") < body["x"] + 40
    assert stands(".msg-body > p:last-child", "In English") < body["x"] + 4


def test_the_keys_move_the_chat_after_a_click_into_it(page) -> None:
    """The box around it had the focus. That has nothing to scroll, so the arrows did nothing."""
    many = [{"role": r, "content": f"{r} {i}"} for i in range(60) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    area = page.locator("#log").bounding_box()
    page.mouse.click(area["x"] + 6, area["y"] + 200)

    def moves(key):
        page.evaluate("log.scrollTop = 1000")
        page.keyboard.press(key)
        time.sleep(0.4)
        return page.evaluate("Math.round(log.scrollTop)") - 1000

    assert moves("ArrowDown") > 0 > moves("ArrowUp")
    assert moves("Space") > 200 and moves("Shift+Space") < -200
    assert moves("Home") == -1000
    assert moves("End") > 1000 and view(page)["below"] <= 1
    # On the way up the view lets go of the end at once, or the next words take it back there.
    page.evaluate("log.dispatchEvent(new KeyboardEvent('keydown', {key: 'Home', bubbles: true}))")
    assert page.evaluate("_stick") is False
    page.keyboard.type("x")
    assert page.input_value("#input") == "x"


def test_a_chat_is_printed_whole_and_black_on_white(page) -> None:
    """Ctrl+P gave one page: the window as it stood, pale grey, with the message box on it."""
    said = [{"role": "user", "content": "My opening question"}]
    for n in range(30):
        said.append({"role": "assistant", "content": f"Answer {n}. " + "Some more words. " * 60})
    wide = "|" + "|".join(f"c{n}" for n in range(12)) + "|\n|" + "---|" * 12
    said.append({"role": "assistant", "content": f"{wide}\n|" + "value|" * 11 + "lastcell|"})
    page.evaluate("said => { clearLog(); drawSaved(said); applyTheme('dark'); }", said)
    page.evaluate(
        "() => addEventListener('beforeprint', () => { window._ink = getComputedStyle("
        "document.querySelector('.msg-row.assistant')).color; })"
    )
    page.fill("#input", "not sent yet")

    pages = [p.extract_text() for p in PdfReader(io.BytesIO(page.pdf(format="A4"))).pages]

    text = "\n".join(pages)
    assert len(pages) > 5
    assert "My opening question" in pages[0] and "Answer 29." in text and "lastcell" in text
    assert "not sent yet" not in text and "New chat" not in text
    assert page.evaluate("window._ink") == "rgb(10, 10, 10)"
    assert page.get_attribute("html", "data-theme") == "dark"  # as it was before


def test_a_long_chat_opens_whole(page) -> None:
    """Past 320 messages the top was cut off as it opened, under a note to open the chat again."""
    many = [{"role": r, "content": f"{r} {i}"} for i in range(200) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    assert page.evaluate("getThread().children.length") == 400
    assert page.query_selector(".thread-trimmed") is None
    assert view(page)["below"] <= 1


CARD = '.pn-card:not([data-kind="sent"])'


def test_a_card_shows_what_the_model_put_in_it(page) -> None:
    # A year as the head of a column ended the reply with "Cagentic isn't responding", and the
    # chat, and with it the whole page, could not be opened again.
    say(page, "panels")
    finish(page)
    for _ in ("live", "opened again"):
        table, chart, mended = page.eval_on_selector_all(
            f"{CARD} > .pn-body", "all => all.map(e => e.innerText)"
        )
        assert table.split() == ["Shop", "2026", "Izmir", "14"]
        # The words of the model, and not our reading of them.
        assert {"1,200", "42%"} <= set(chart.split()) and "NaN" not in chart
        assert mended.strip() == "two"  # a comma too many
        assert page.eval_on_selector_all(".ix-choice", "all => all.map(e => e.innerText)") == [
            "2025",
            "2026",
        ]
        # What can't be drawn says so, and is there as it was written.
        assert page.inner_text('[data-kind="sent"] .pn-note').startswith("This card couldn\u2019t")
        assert page.inner_text(".msg-row.assistant pre") == '{"panel":"list","title":"Lost"}'
        assert page.query_selector(".note-row") is None
        reloaded(page)


def block(panel: object) -> str:
    return f"```hud\n{panel if isinstance(panel, str) else json.dumps(panel)}\n```"


def show(pg, *panels: dict) -> list[str]:
    """All of them in one reply: what each card says, without its title."""
    pg.evaluate(
        "text => { clearLog(); drawSaved([{role: 'assistant', content: text}]); }",
        "\n\n".join(map(block, panels)),
    )
    seen = "all => all.map(e => e.innerText.replace(/\\s+/g, ' ').trim())"
    return pg.eval_on_selector_all(f"{CARD} > .pn-body", seen)


# What stands in a reply, from top to bottom.
ORDER = """() => [...document.querySelectorAll('.msg-row.assistant .msg-body > *')].map(e =>
  e.matches('.card-slot') ? [...e.children].map(c => c.dataset.kind || c.className).join() : e.innerText)"""


def test_a_card_stands_where_it_was_written(page) -> None:
    """It opened a panel beside the chat, and every line of the text broke anew for it."""
    column = "(r => [r.x, r.width])(document.querySelector('.msg-row.assistant p').getBoundingClientRect())"
    say(page, "plain")
    finish(page)
    before = page.evaluate(column)
    say(page, "cards")
    finish(page)
    for _ in ("live", "opened again"):
        assert page.evaluate(ORDER) == [
            "First the money.",
            "bar",
            "Rent takes the most.",
            "line",
            "It goes down.",
        ]
        card = page.locator(".pn-card").first.bounding_box()
        assert page.evaluate(column) == before == [card["x"], card["width"]]
        # The card says what the step did, so there is no line for it.
        assert page.locator(".tool-activity").count() == 0
        reloaded(page)
    # The unit once, in the title, and an axis that fits the numbers.
    assert page.locator(".pn-head").all_inner_texts() == ["Spent", "Weight, kg"]
    ticks = page.locator('.pn-svg text[text-anchor="end"]').all_text_contents()
    assert ticks == ["80", "81", "82", "83", "84", "85"]
    under = page.locator('.pn-svg text[text-anchor="middle"]').all_text_contents()
    assert under == ["Oct 1", "Nov 1", "Dec 1"]


def test_a_card_is_made_once_while_the_reply_goes_on(app, page) -> None:
    CASES["form"] = [
        (
            "",
            "One moment.\n\n"
            + block({"panel": "form", "fields": [{"name": "city", "label": "City"}]})
            + "\n\n"
            + block({"panel": "bar", "labels": ["A", "B"], "values": [1, 2]})
            + "\n\n"
            + "And more words after it. " * 8,
            [],
        )
    ]
    app[1].pace = 0.03
    say(page, "form")
    # While the numbers of the chart arrive, a line says what is going on, and the caret is gone.
    until(lambda: page.locator(".thinking-label").all_inner_texts() == ["Drawing a chart"])
    assert page.locator(".cursor").count() == 0
    page.fill(".ix-form input", "Izm")
    page.type(".ix-form input", "ir", delay=60)
    page.evaluate("window.card = document.querySelector('.ix-panel')")
    finish(page)
    # What is typed into a card, and the cursor in it, outlast the rest of the reply.
    assert page.input_value(".ix-form input") == "Izmir"
    assert page.evaluate("card === document.querySelector('.ix-panel')")
    assert page.evaluate("document.activeElement === card.querySelector('input')")
    assert page.locator(".thinking-row").count() == 0


def test_a_chart_is_black_and_white_and_as_large_as_its_text(page) -> None:
    two = [{"label": "Income", "values": [2400, 2650]}, {"label": "Spent", "values": [1950, 1870]}]
    show(
        page,
        {"panel": "bar", "unit": "EUR", "labels": ["Nov", "Dec"], "datasets": two},
        {"panel": "pie", "labels": ["Rent", "Food", "Fun"], "values": [40, 35, 25]},
        {"panel": "bar", "color": "#e5484d", "labels": ["A"], "values": [1]},
    )
    drawn = "all => all.map(e => getComputedStyle(e)[e.closest('.pn-ring') ? 'stroke' : 'fill'])"
    shades = page.eval_on_selector_all(".pn-svg path, .pn-ring circle", drawn)
    assert len(shades) == 7
    for shade in shades:
        red, green, blue = re.findall(r"\d+", shade)[:3]
        assert red == green == blue, shades
    # Another colour only when the person asked for one.
    assert page.evaluate(
        "getComputedStyle(document.querySelector('.pn-rows .lane i')).backgroundColor"
    ) == ("rgb(229, 72, 77)")
    ticks = page.locator('.pn-svg text[text-anchor="end"]').all_text_contents()
    assert ticks == ["0 \u20ac", "1,000 \u20ac", "2,000 \u20ac", "3,000 \u20ac"]
    # Drawn for the room there is: at half the width it is not half as large.
    fits = """(() => { const [svg, area] = ['.pn-svg', '.pn-area'].map(q => document.querySelector(q));
      return !document.getAnimations().length && svg.clientWidth === area.clientWidth && svg.clientWidth; })()"""
    sizes, before = [], 0
    for width in (1280, 420):
        page.set_viewport_size({"width": width, "height": 800})
        until(lambda: page.evaluate(fits) not in (False, before))
        before = page.evaluate(fits)
        sizes.append(
            page.evaluate("getComputedStyle(document.querySelector('.pn-svg text')).fontSize")
        )
        assert page.evaluate("log.scrollWidth <= log.clientWidth")
    assert sizes == ["12px", "12px"]


def test_a_table_scrolls_in_its_card_and_no_amount_breaks(page) -> None:
    rows = [
        [f"Shop {n}", f"{20 + n},400 \u20ac", "a few words that go on for a while"]
        for n in range(60)
    ]
    page.set_viewport_size({"width": 420, "height": 800})
    show(
        page,
        {
            "panel": "table",
            "columns": ["Shop", "Price", "Notes", "More", "Else"],
            "rows": [r + r[1:] for r in rows],
        },
    )
    box = page.locator(".pn-scroll")
    high, tall, wide, across = box.evaluate(
        "e => [e.clientHeight, e.scrollHeight, e.clientWidth, e.scrollWidth]"
    )
    assert high <= 480 < tall and wide < across
    top = page.locator(".pn-table th").first.bounding_box()["y"]
    box.evaluate("e => { e.scrollTop = 900; }")
    assert page.locator(".pn-table th").first.bounding_box()["y"] == top  # the names stay
    assert page.evaluate("log.scrollWidth <= log.clientWidth")
    lines = (
        "all => Math.max(...all.map(e => e.getClientRects().length && Math.round(e.offsetHeight)))"
    )
    one = page.eval_on_selector_all(".pn-table th", lines)
    # In an ordinary table of a reply as well.
    page.evaluate(
        "text => { clearLog(); drawSaved([{role: 'assistant', content: text}]); }",
        "| What | Per year |\n|--|--|\n"
        "| A long name that takes all the room there is in this narrow window | 21,400 \u20ac |\n"
        "| `sleep 5 ms` | \u20ac 1 200 |",
    )
    cells = page.locator(".md-table td").all_text_contents()
    assert cells[1] == "21,400\u00a0\u20ac" and cells[3] == "\u20ac\u00a01\u00a0200"
    assert cells[2] == "sleep 5 ms"  # what is copied from code is what was written
    assert one < 40


def test_a_reply_is_copied_with_the_numbers_of_its_cards(page) -> None:
    say(page, "cards")
    finish(page)
    said = (
        "First the money.\n\nSpent\nRent\t900 \u20ac\nFood\t420 \u20ac\n\nRent takes the most.\n\n"
        "Weight, kg\n2026-10-01\t84.2\n2026-11-01\t82.4\n2026-12-01\t80.8\n\nIt goes down."
    )
    assert page.evaluate("replyText(document.querySelector('.msg-row.assistant'))") == said
    # For a document: a table for each.
    html = page.evaluate("replyHTML(document.querySelector('.msg-row.assistant'))")
    assert html.count("<table") == 2 and "<th" in html and "svg" not in html
    reloaded(page)
    assert page.evaluate("replyText(document.querySelector('.msg-row.assistant'))") == said


def test_a_chart_never_makes_up_a_number(page) -> None:
    # "n/a" in the second place was drawn as 1, its place in the list. Later one such word took the
    # whole chart with it. It is a gap with its word in it.
    values = [5, "n/a", 7]
    drawn = show(
        page,
        {"panel": "bar", "labels": ["Jan", "Feb", "Mar"], "values": values},
        {"panel": "pie", "values": values},
        {"panel": "line", "datasets": [{"values": values}]},
    )
    assert len(drawn) == 3 and all("n/a" in text for text in drawn)
    marks = (
        f"[...document.querySelectorAll('{CARD}')].map((b,i) => b.querySelectorAll(%s[i]).length)"
    )
    assert page.evaluate(marks % "['.pn-svg path','circle','circle']") == [2, 2, 2]
    # Nothing at all to draw: the way it was written.
    assert show(page, {"panel": "bar", "labels": ["A"], "values": ["soon"]}) == []
    assert '"soon"' in page.inner_text(".j-thread pre")


NUMBERS = [
    ("$1,200", 1200),
    ("241,30 \u20ac", 241.3),
    ("1.200,50", 1200.5),
    ("1.200 \u20ba", 1200),
    ("1 200", 1200),
    ("+1,2%", 1.2),
    ("\u22123", -3),
    ("-$5", -5),
    ("3.5M", 3.5e6),
    ("4 Mrd. \u20ac", 4e9),
    ("7h 30m", 7.5),
    ("5 m", 5),
    # A date, a score, a quarter and nothing at all are no numbers.
    ("2026-12-26", None),
    ("2-1", None),
    ("Q3 2026", None),
    ("", None),
    (None, None),
    (True, None),
]


def test_a_number_is_read_the_way_it_is_written(page) -> None:
    """241,30 euros were shown as 24,130.00."""
    read = page.evaluate("all => all.map(v => asNumber(v, null))", [v for v, _ in NUMBERS])
    assert read == [pytest.approx(n) if n is not None else None for _, n in NUMBERS]


def test_a_chart_is_read_in_every_shape_it_is_written_in(page) -> None:
    """All but the first were an empty chart with an axis from 0 to 1."""
    two = [{"label": "Mon", "value": 3}, {"label": "Tue", "value": 5}]
    shapes = [
        {"labels": ["Mon", "Tue"], "values": [3, 5]},
        {"items": two},
        {"data": two},
        {"labels": ["Mon", "Tue"], "datasets": [{"data": [3, 5]}]},
        {"data": {"labels": ["Mon", "Tue"], "datasets": [{"data": [3, 5]}]}},
        {"data": {"data": {"labels": ["Mon", "Tue"], "values": [3, 5]}}},
        {"data": [{"labels": ["Mon", "Tue"], "values": [3, 5]}]},  # qwen3:0.6b
        {"values": {"Mon": 3, "Tue": 5}},
        {"rows": [["Mon", 3], ["Tue", 5]]},
        {"points": [{"x": "Mon", "y": 3}, {"x": "Tue", "y": 5}]},
    ]
    read = "p => { const d = chartData(p); return [d.names, d.sets.map(s => s.n)]; }"
    for shape in shapes:
        assert page.evaluate(read, shape) == [["Mon", "Tue"], [[3, 5]]], shape
    kinds = "all => all.map(panelKind)"
    named = [{"panel": "donut"}, {"panel": "chart", "type": "area"}, {"type": "bar_chart"}]
    assert page.evaluate(kinds, named) == ["pie", "line", "bar"]


def test_odd_units_names_and_kinds_are_read_too(page) -> None:
    one = {"panel": "bar", "labels": ["Rent"], "values": [900]}
    drawn = show(page, *({**one, "unit": unit} for unit in ("\u20ac", "$", "%")))
    assert drawn == [
        "Rent 900 \u20ac Rent 900 \u20ac",
        "Rent $900 Rent $900",
        "Rent 900% Rent 900%",
    ]
    # Product names with a number in them were taken for dates: every second one was missing.
    phones = ["Pixel 9 Pro", "Pixel 9", "iPhone 16", "iPhone 16 Pro", "Galaxy S25", "Xiaomi 15"]
    show(page, {"panel": "bar", "labels": phones, "values": [1099, 899, 949, 1199, 899, 999]})
    assert page.locator(".pn-rows > div > span").all_inner_texts() == phones
    # Two names in another alphabet were the same name, and the lines had none.
    cities = ["\u041c\u043e\u0441\u043a\u0432\u0430", "\u041a\u0430\u0437\u0430\u043d\u044c"]
    show(
        page,
        {"panel": "line", "datasets": [{"label": c, "data": [n, 5]} for n, c in enumerate(cities)]},
    )
    assert page.locator(".pn-legend span").all_inner_texts() == cities
    # A word that is no colour was black on black. How high a chart is, isn't the model's to say.
    show(page, {**one, "color": "primary"}, {"panel": "line", "values": [1, 2], "high": 5000})
    bar = "getComputedStyle(document.querySelector('.pn-rows .lane i')).backgroundColor"
    assert page.evaluate(bar) in ("rgb(237, 237, 237)", "rgb(10, 10, 10)")
    assert page.locator(".pn-svg").last.bounding_box()["height"] < 300
    # The shape of the tool, written into the answer, with a record where a word belongs.
    weather = {
        "location": {"name": "Berlin"},
        "current": {"temp_c": 3, "condition": {"text": "Snow"}},
    }
    assert show(page, {"type": "weather", "data": weather}) == ["3\u00b0C Snow"]
    assert page.inner_text(".pn-head") == "Berlin"
    table = {"panel": "table", "columns": ["Offline"], "rows": [[True], [False]]}
    assert show(page, {"panels": [table, {"type": "list", "items": ["a"]}]}) == [
        "Offline \u2713 \u2717",
        "a",
    ]
    # The title beside the data, with an empty one where it belongs.
    warning = {"level": "warn", "title": "Low battery", "text": "Plug it in."}
    assert show(page, {"panel": "alert", "title": "", "data": warning}) == [
        "Low battery Plug it in."
    ]
    # Without a kind, what is there says what it is.
    kinds = "[...document.querySelectorAll('.pn-card, .ix-panel')].map(e => e.dataset.kind || e.className)"
    show(page, {"labels": ["A"], "values": [1]}, {"rows": [["a", "b"]]}, {"options": ["Yes", "No"]})
    assert page.evaluate(kinds) == ["bar", "table", "ix-panel ix-choices"]
    # Nothing to draw, and a kind that every object has: as they were written, without an error.
    assert show(page, {"panel": "progress", "title": "Run"}, {"panel": "constructor"}) == []
    assert page.evaluate(kinds) == ["sent", "sent"]


def test_a_bar_below_zero_is_there(page) -> None:
    [text] = show(page, {"panel": "bar", "labels": ["Jan", "Feb"], "values": [-200, 300]})
    assert "-200" in text
    down, up, zero = page.evaluate(
        "[...document.querySelectorAll('.pn-svg path, .pn-svg .zero')]"
        ".map(e => e.getBBox()).sort((a,b) => (b.height>0)-(a.height>0)).map(b => [b.y, b.y+b.height])"
    )
    assert down[0] == zero[0] == up[1] and down[1] > zero[0] > up[0]


def test_nothing_is_on_a_card_that_the_model_did_not_give(page) -> None:
    # "NYSE" for every short name, "● OPEN" by this computer's clock, tabs that did nothing.
    [shares] = show(page, {"panel": "stocks", "symbol": "AAPL", "price": 231.4, "change": 2.1})
    assert shares == "231.40 \u25b2 +2.10" and page.inner_text(".pn-head") == "AAPL"
    # A low that nobody gave was 0 degrees, and a wind without a unit blew in miles.
    [weather] = show(
        page,
        {
            "panel": "weather",
            "current": {"temp": "31\u00b0C", "wind": 12},
            "forecast": [{"day": "2026-12-26", "high": 30}],
        },
    )
    assert weather == "31\u00b0C Wind 12 Sat 30\u00b0"
    # The time of a game that is still to come was left out.
    [game] = show(
        page,
        {
            "panel": "sports",
            "games": [{"home": "A", "away": "B", "status": "scheduled", "time": "18:30"}],
        },
    )
    assert game == "A B 18:30"
    # A share of 75% was a bar of 0%.
    [done] = show(page, {"panel": "progress", "items": [{"label": "Run", "pct": "75%"}]})
    assert done == "Run 75%"


def test_one_card_asked_for_twice_in_a_reply_is_there_once(page) -> None:
    """With the tool, and once more in the text that follows it."""
    chart = {"title": "Votes", "labels": ["Yes", "No"], "values": [12, 3]}
    widget = {"type": "bar", "title": "Votes", "data": chart}
    did = {"name": "show_widget", "ok": True, "first_line": "OK: displayed bar widget 'Votes'"}
    reply = {"role": "assistant", "content": "", "tool_details": [{**did, "widget": widget}]}
    again = {"role": "assistant", "content": "Here.\n\n" + block({"panel": "bar", **chart})}
    asked = {"role": "user", "content": "Once more"}
    page.evaluate("many => { clearLog(); drawSaved(many); }", [reply, again])
    assert page.locator(".pn-card").count() == 1
    # In the next reply it was asked for again, and comes again.
    page.evaluate("many => { clearLog(); drawSaved(many); }", [reply, asked, again])
    assert page.locator(".pn-card").count() == 2


def test_what_a_card_shows_can_be_copied(page) -> None:
    # A tab between the cells, so that it is a table again in a spreadsheet.
    page.evaluate(KEEP_COPIES)
    for panel, text in (
        ({"panel": "bar", "labels": ["Yes", "No"], "values": [12, 3]}, "Yes\t12\nNo\t3"),
        (
            {"panel": "table", "columns": ["A", "B"], "rows": [["1", ""], ["", "**2**"]]},
            "A\tB\n1\t\n\t2",
        ),
        ({"panel": "stats", "items": {"Files": 12}}, "Files\t12"),
        ({"panel": "list", "items": ["Bread", "Milk"]}, "Bread\nMilk"),
    ):
        show(page, panel)
        page.hover(".pn-card")
        page.click(".pn-copy")
        until(lambda: page.evaluate("window.copied") == text)


ASKED = """[...document.querySelectorAll('.ix-panel')].map(p => [p.classList.contains('ix-used'),
  [...p.querySelectorAll('.ix-active')].map(b => b.innerText.trim()).join(),
  [...p.querySelectorAll('input')].map(i => i.type === 'checkbox' ? i.checked : i.value).join()])"""


def test_what_was_answered_stays_answered(page) -> None:
    """Opened again, every old button could be pressed once more, and the ticks were gone."""
    say(page, "asks")
    finish(page)
    # Nothing typed: "To ." was sent.
    page.click(".ix-submit")
    assert page.locator(".msg-row.user").count() == 1
    page.click(".ix-check >> nth=1")
    page.click(".ix-choice >> nth=1")
    until(lambda: page.locator(".msg-row.user").count() == 2)
    finish(page)
    assert page.inner_text(".msg-row.user >> nth=1 >> .user-message-text") == "I take Blue"
    # The form was not answered, so it still works, here and after the chat was left.
    half = [[True, "Blue", ""], [False, "", ""], [False, "", "false,true"]]
    assert page.evaluate(ASKED) == half
    reloaded(page)
    assert page.evaluate(ASKED) == half
    page.fill(".ix-form input", "Izmir")
    page.press(".ix-form input", "Enter")
    until(lambda: page.locator(".msg-row.user").count() == 3)
    finish(page)
    whole = [half[0], [True, "Send", "Izmir"], half[2]]
    live = page.evaluate(DUMP)
    assert page.evaluate(ASKED) == whole
    assert reloaded(page) == live and page.evaluate(ASKED) == whole


def test_the_newest_question_gets_the_answer(page) -> None:
    ask = {
        "role": "assistant",
        "content": '```hud\n{"panel":"actions","buttons":["Yes","No"]}\n```',
    }
    chat = [{"role": "user", "content": "Go"}, ask, {"role": "user", "content": "Later"}, ask]
    page.evaluate("many => { clearLog(); drawSaved(many); }", chat)
    assert [used for used, *_ in page.evaluate(ASKED)] == [False, False]
    chat.append({"role": "user", "content": "Yes"})
    page.evaluate("many => { clearLog(); drawSaved(many); }", chat)
    assert [used for used, *_ in page.evaluate(ASKED)] == [False, True]


def test_a_chart_belongs_to_its_answer(page) -> None:
    cards = "[...document.querySelectorAll('.pn-card')].map(c => c.getAttribute('aria-label'))"
    say(page, "asks")
    finish(page)
    assert page.evaluate(cards) == ["Votes"]
    # Written again without a chart: the old one stood on beside the new answer.
    page.hover(".msg-row.user")
    page.click('.msg-row.user [data-act="edit"]')
    page.fill(".edit-area", "case panels")
    page.press(".edit-area", "Enter")
    until(lambda: len(page.evaluate(cards)) == 4)
    finish(page)
    assert page.evaluate(cards) == ["Sales", "Won", "Won", "Lost"]
    # The other version of the reply has its own.
    page.click('.versions [aria-label="Earlier version of this message"]')
    until(lambda: page.evaluate(cards) == ["Votes"])


def test_an_answer_that_is_only_a_chart_is_not_an_empty_line(page) -> None:
    page.evaluate(KEEP_COPIES)
    show(page, {"panel": "bar", "title": "Votes", "labels": ["Yes"], "values": [12]})
    assert page.is_visible(".pn-card")
    page.hover(".msg-row.assistant")
    page.click('.msg-row.assistant [data-act="copy"]')
    until(lambda: page.evaluate("window.copied") == "Votes\nYes\t12")


def test_half_a_card_is_nothing_to_read(page) -> None:
    """A reply stopped inside a card ended in half of its JSON; one without the last fence in all of it."""
    whole = '{"panel":"bar","title":"Votes","labels":["Yes"],"values":[12]}'
    for text, cards in ((whole[:30], 0), (whole, 1)):
        chat = [{"role": "assistant", "content": f"Here it comes.\n\n```hud\n{text}"}]
        page.evaluate("many => { clearLog(); drawSaved(many); }", chat)
        assert page.inner_text(".msg-body > p").strip() == "Here it comes."
        assert page.locator(".j-thread pre").count() == 0
        assert page.locator(".pn-card").count() == cards


def test_a_card_that_a_model_marked_as_json_is_drawn(page) -> None:
    """Muse Glimmer did, and a list stood there as one long line of code."""
    card = '{"panel":"list","title":"At a glance","items":["AnyGear","Desktop"]}'
    code = '{"panels":[1]}'
    text = (
        f"Here.\n\n```json\n{code}\n```\n\n```json\n{card}\n```\n\nAnd:\n\n```\n{card}\n```\nDone."
    )
    page.evaluate(
        "text => { clearLog(); drawSaved([{role:'assistant',content:text}]); }",
        text.replace("AnyGear", "One", 1),
    )
    assert page.locator(".pn-card").count() == 2
    assert page.locator(".j-thread pre").all_inner_texts() == [code]
    assert '"panel"' not in page.evaluate("replyText(document.querySelector('.msg-row.assistant'))")
    # While it arrives, not a letter of it is shown as code.
    seen = page.evaluate(
        """text => { const out=new Set(); for(let n=1;n<text.length;n++)
            for(const b of replyBlocks(text.slice(0,n),true)) if(b.includes('panel&quot;')||b.includes('"panel"')) out.add(b);
            return [...out]; }""",
        f"Here.\n\n```json\n{card}\n",
    )
    assert seen == []


HOSTILE = [
    {
        "panel": "stats",
        "items": [{"label": "a", "value": 1, "accent": '"><img src=//evil.example/1>'}],
    },
    {"panel": "alert", "level": '"><img src=//evil.example/2>', "text": "x"},
    {"panel": "bar", "values": [1, 2], "color": "url(https://evil.example/3)"},
    {"panel": "line", "datasets": [{"values": [1, 2], "color": "url(https://evil.example/4)"}]},
    {
        "panel": "sports",
        "games": [{"home": "A", "home_color": "red;background:url(//evil.example/5);"}],
    },
    {
        "panel": "calendar",
        "events": [{"title": "A", "all_day": True, "color": "red;position:fixed"}],
    },
    {
        "panel": "calendar",
        "events": [{"start": "9:00", "color": "0;background:url(//evil.example/6)"}],
    },
    {"panel": "image", "url": "https://evil.example/7"},
]


def test_a_card_loads_nothing_and_stays_in_its_place(page) -> None:
    # The address can hold what the model has just read, and nobody pressed anything.
    asked: list[str] = []
    page.route(
        "**/*evil.example/**", lambda route: (asked.append(route.request.url), route.abort())
    )
    assert len(show(page, *HOSTILE)) == len(HOSTILE)
    assert page.locator(".pn-card img").count() == 0
    assert page.locator(".img-gate").count() == 1  # the picture waits for a click
    fixed = "all => all.filter(e => getComputedStyle(e).position === 'fixed').length"
    assert page.eval_on_selector_all(".pn-card *", fixed) == 0
    page.wait_for_timeout(200)
    assert asked == []


def test_one_message_that_can_not_be_drawn_does_not_keep_the_chat_shut(page) -> None:
    chat = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first", "stats": {"seconds": {}}, "tool_details": [None]},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "second"},
    ]
    page.evaluate("chat => { clearLog(); drawSaved(chat); }", chat)
    shown = page.inner_text(".j-thread")
    assert "first" in shown and "second" in shown
    assert "Part of this chat can\u2019t be shown." in shown


def test_a_reply_is_read_aloud_the_way_a_person_would(page) -> None:
    """ "Prices rose 1 by 3% vertical bar A vertical bar": the marks of the text were read as well."""
    said = {
        "Prices **rose** [1](https://a.test/x) by 3% [2].\n\n[2]: https://b.test/y": "Prices rose by 3%.",
        "| Shop | 2026 |\n|---|:-:|\n| Izmir | 14 |": "Shop, 2026. Izmir, 14.",
        "# Plan\n- [ ] buy milk\n- pay\n\nSee https://www.example.com/a/long/path?x=1.": (
            "Plan. buy milk. pay. See example.com."
        ),
        '```hud\n{"panel":"bar"}\n```\nRun it:\n```sh\nls\n```': "Run it: code block.",
        "2 * 3 is 6, and 5 > 3": "2 * 3 is 6, and 5 > 3.",
    }
    for text, aloud in said.items():
        assert page.evaluate("t => plain(t)", text) == aloud


def test_the_voice_stops_when_the_person_goes_on(page) -> None:
    """It read the last reply to its end through the next message, a new chat and Esc."""
    page.evaluate(
        """() => { window.said = []; speechSynthesis.speak = u => said.push(u.text);
        speechSynthesis.cancel = () => said.push(''); toggleVoiceOut(); }"""
    )
    reading = "[window.__jSpeak === true, said.at(-1)]"
    aloud = [True, "A plain answer. 1. one. 2. two."]
    say(page, "plain")
    finish(page)
    assert page.evaluate(reading) == aloud
    page.keyboard.press("Escape")
    assert page.evaluate(reading) == [False, ""]
    for go_on in ("addUser('next', {})", "newChat()", "toggleVoiceOut()"):
        page.evaluate("speak('A plain answer. 1. one. 2. two.')")
        assert page.evaluate(reading) == aloud
        page.evaluate(go_on)
        assert page.evaluate(reading) == [False, ""], go_on


def test_a_question_that_was_open_at_the_stop_was_asked(app, page) -> None:
    """The line above its card said "Couldn't ask you a question"."""
    say(page, "ask")
    page.wait_for_selector(".ask-box:not(.decided)")
    page.click("#stopBtn")
    page.wait_for_selector(".note-row.ending")
    for _ in ("live", "opened again"):
        assert page.inner_text(".ask-box") == "Which?\nNot answered"
        assert "ask you" not in page.inner_text(".j-thread")
        page.evaluate("loadChat(state.currentId)")
        page.wait_for_timeout(400)
