"""What a conversation looks like, while it is written and when it is opened again.

The page used to have two renderers, one for the live reply and one for a saved chat, and they
drifted apart: a reply that used two tools became two or three replies after a restart, the error
that ended a chat was gone, and with several calls in one message a tool row never stopped
spinning. Each case here is a kind of reply a model really gives, drawn live, then reloaded.

Skipped unless Playwright is installed, like test_browser_smoke.py.
"""

from __future__ import annotations

import os
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import memory, skills  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.ollama_client import OllamaError  # noqa: E402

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
# case -> the steps of the reply: (thinking, text, tool calls). An exception ends the stream.
CASES: dict[str, list[tuple]] = {
    "plain": [("", "A plain answer.\n\n1. one\n2. two", [])],
    "steps": [
        ("First the folder.", "Let me look.", [call("list_dir", path=".")]),
        ("\n\nNow the notes.\n", "Reading them.", [READ]),
        ("Done.", "They say one and two.", []),
    ],
    "silent": [("", "", [READ]), ("", "", [call("list_dir", path=".")]), ("", "Looked.", [])],
    "together": [
        ("", "Three at once.", [READ, call("read_file", path="missing.txt"), READ | {}]),
        ("", "Two worked.", []),
    ],
    "approve": [("", "I will write it.", [call("write_file", path="new.txt", content="hi\n")])]
    + [("", "Written.", [])],
    # A name the model knows from elsewhere: the card says run_bash, the call says bash.
    "alias": [("", "Running it.", [call("bash", command="touch new.txt")]), ("", "Ran.", [])],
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
    "fails": [("", "", [READ]), ("Now the answer.", "Half an ans", OllamaError("it stopped"))],
    "long": [
        (
            "",
            "\n\n".join(f"Line {i}." for i in range(80)),
            [call("run_bash", command="git status")],
        ),
        ("", "Done.", []),
    ],
    "retried": [("", "", [READ]), ("Now the answer.", "The full ans", ConnectionResetError())],
    "markdown": [
        (
            "",
            "# Title\n\nSome **bold** and `a*b*c`.\n\n```py\nif x < 1:\n    go('é')\n```\n\n"
            "1. one\n\n2. two\n   - deeper\n\n| a | b |\n|--|--|\n| `x|y` | 2 |\n\n"
            "<b>not bold</b>, \\(x^2\\)\n\n" + "\n\n".join(f"Line {i}." for i in range(40)),
            [],
        )
    ],
}


class CaseClient:
    """Plays the case named in the last message, one step per request."""

    def __init__(self) -> None:
        self.pace = 0.0

    def list_models(self):
        return [{"name": "test-model"}]

    def _step(self, messages):
        asked = max(
            i
            for i, m in enumerate(messages)
            if m["role"] == "user" and str(m["content"]).startswith("case ")
        )
        steps = CASES[str(messages[asked]["content"]).split()[1]]
        done = sum(1 for m in messages[asked:] if m["role"] == "assistant")
        return steps[min(done, len(steps) - 1)]

    def chat(self, model=None, messages=(), **_k):
        if "short title" in str(messages[-1]["content"]):
            return {"role": "assistant", "content": "A case"}
        thinking, text, ends = self._step(messages)
        if isinstance(ends, OllamaError):
            raise ends
        return {"role": "assistant", "content": text + "wer.", "thinking": thinking}

    def chat_stream_assembled(self, model=None, messages=(), **_k):
        thinking, text, calls = self._step(messages)
        for kind, whole in (("thinking", thinking), ("delta", text)):
            for i in range(0, len(whole), 5):
                time.sleep(self.pace)
                yield (kind, whole[i : i + 5])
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
        pg.wait_for_selector("#input")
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
    """Until the reply is over, saying yes to whatever it asks."""

    def over() -> bool:
        button = pg.query_selector(".perm-box:not(.decided) .perm-btns .yes")
        if button:
            button.click()
        return pg.query_selector("#stopBtn.hidden") is not None

    until(over)


def reloaded(pg) -> str:
    pg.reload()
    pg.wait_for_selector(".msg-row.user")
    return pg.evaluate(DUMP)


@pytest.mark.parametrize("case", CASES)
def test_a_chat_opened_again_looks_as_it_did(page, case) -> None:
    say(page, case)
    finish(page)
    live = page.evaluate(DUMP)
    assert live.count("div.assistant.msg-row") == 1  # one reply, whatever it took
    assert "<plan>" not in live and "<tool>" not in live and '"name"' not in live
    assert "  img" not in live  # what a model writes is text, in a plan's steps too
    assert reloaded(page) == live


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


def test_what_was_written_before_stop_is_kept_even_after_a_tool(app, page) -> None:
    app[1].pace = 0.15
    say(page, "steps")
    until(lambda: "Reading" in page.inner_text(".j-thread"))
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    assert page.inner_text(".note-row") == "This reply was stopped."
    until(lambda: not app[0].is_busy())
    after = reloaded(page)
    assert "Reading" in after and "This reply was stopped." in after and "Listed folder" in after


@pytest.mark.parametrize("case", ["approve", "alias"])
def test_stop_closes_an_open_approval(app, page, case) -> None:
    say(page, case)
    page.wait_for_selector(".perm-box .perm-btns")
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    assert page.query_selector(".perm-box") is None
    what = "Write a file" if case == "approve" else "Run a command"
    assert page.inner_text(".tool-summary") == f"{what}: stopped"
    assert page.text_content(".tool-row .tres") == "Stopped"


def test_what_is_written_already_stays_put_while_the_reply_goes_on(app, page) -> None:
    """The whole reply was drawn again for every piece of text: a selection vanished under the
    mouse, and Copy on a code block did nothing if the next piece came during the click."""
    app[1].pace = 0.03
    page.evaluate(
        "navigator.clipboard.writeText = t => { window.copied = t; return Promise.resolve(); }"
    )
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


def view(pg) -> dict:
    return pg.evaluate(
        "(() => { const l=document.querySelector('#log'), p=document.querySelector('#jumpBtn');"
        " return {top:l.scrollTop, below:Math.round(l.scrollHeight-l.scrollTop-l.clientHeight),"
        " pill:p.classList.contains('hidden')?'':p.innerText.trim()}; })()"
    )


def test_reading_back_is_left_alone_while_the_reply_goes_on(app, page) -> None:
    """A touchpad scrolls a few pixels at a time. Anything within 80px of the end counted as
    following, so each step was undone by the next piece of text."""
    app[1].pace = 0.03
    say(page, "long")
    until(lambda: view(page)["top"] > 100)
    assert view(page)["below"] <= 1
    page.mouse.move(640, 300)
    page.mouse.wheel(0, -3)
    until(lambda: view(page)["below"] > 60)
    top = view(page)["top"]
    app[1].pace = 0.0
    page.wait_for_selector(".perm-box", state="attached")
    # The question at the end neither pulls the view down nor takes the keyboard for a button
    # that can't be seen: the next Enter or Space would have been a yes.
    assert view(page)["top"] == top and view(page)["pill"] == "Approval needed"
    assert page.evaluate("document.activeElement.closest('.perm-box')") is None

    page.click("#jumpBtn")
    until(lambda: view(page) == {**view(page), "below": 0, "pill": ""})
    assert page.evaluate("document.activeElement.textContent").startswith("Approve")
    page.keyboard.press("Enter")
    finish(page)
    # Following again, down to the line under the reply and whatever changes size after it.
    until(lambda: view(page)["below"] <= 1)
    page.set_viewport_size({"width": 700, "height": 500})
    until(lambda: view(page)["below"] <= 1)
    page.click(".tool-activity summary")
    page.wait_for_selector(".tool-row", state="visible")


def test_a_command_answers_in_lines_below_the_reply(page) -> None:
    say(page, "plain")
    finish(page)
    page.fill("#input", "/help")
    page.press("#input", "Escape")
    page.press("#input", "Enter")
    page.wait_for_selector(".j-thread > .note-row")  # its own row, not part of the last reply
    lines = page.inner_text(".j-thread > .note-row").splitlines()
    assert any(line.startswith("Commands") for line in lines) and len(lines) > 20


def test_a_call_that_was_refused_says_why_in_words(page) -> None:
    said = {
        "ERROR: permission denied (user denied)": "You said no",
        "ERROR: denied by the user": "You said no",
        "ERROR: denied by the user, who said never": "Not run: you said never for this tool",
        "ERROR: not approved, because nobody answered": "Not run: nobody answered in time",
        "ERROR: plan mode is on, so nothing can be changed yet": "Not run: plan mode is on",
        "ERROR: tool 'x' is not in an enabled tool group": (
            "Not run: this tool is turned off in Settings"
        ),
        "ERROR: no such file: denied by the user.txt": "",
    }
    assert {line: page.evaluate("line => unrunReason(line)", line) for line in said} == said


def test_a_long_chat_opens_whole(page) -> None:
    """Past 320 messages the top was cut off as it opened, under a note to open the chat again."""
    many = [{"role": r, "content": f"{r} {i}"} for i in range(200) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    assert page.evaluate("getThread().children.length") == 400
    assert page.query_selector(".thread-trimmed") is None
    assert view(page)["below"] <= 1


def test_a_panel_shows_what_the_model_put_in_it(page) -> None:
    # A year as the head of a column ended the reply with "Cagentic isn't responding", and the
    # chat, and with it the whole page, could not be opened again.
    say(page, "panels")
    finish(page)
    for _ in ("live", "opened again"):
        table, chart, mended = page.eval_on_selector_all(
            ".hud-win-body", "all => all.map(e => e.innerText)"
        )
        assert table.split() == ["Shop", "2026", "Izmir", "14"]
        # The words of the model, and not our reading of them.
        assert {"1,200", "42%"} <= set(chart.split()) and "NaN" not in chart
        assert mended.strip() == "two"  # a comma too many
        assert page.eval_on_selector_all(".ix-choice", "all => all.map(e => e.innerText)") == [
            "2025",
            "2026",
        ]
        # What can't be drawn is there as it was written.
        assert page.inner_text(".msg-row.assistant pre") == '{"panel":"list","title":"Lost"}'
        assert page.query_selector(".note-row") is None
        reloaded(page)


def show(pg, *panels: dict) -> list[str]:
    """Each panel drawn in an empty pane: what its card says."""
    pg.evaluate("clearViewport()")
    for panel in panels:
        pg.evaluate("p => renderPanels('```hud\\n' + JSON.stringify(p) + '\\n```')", panel)
    seen = "all => all.map(e => e.innerText.replace(/\\s+/g, ' ').trim())"
    return pg.eval_on_selector_all(".hud-win-body", seen)


def test_a_chart_never_makes_up_a_number(page) -> None:
    # "n/a" in the second place was drawn as 1, its place in the list. Later one such word took the
    # whole chart with it. It is a gap with its word in it.
    values = [5, "n/a", 7]
    drawn = show(
        page,
        {"panel": "bar", "values": values},
        {"panel": "pie", "values": values},
        {"panel": "line", "datasets": [{"values": values}]},
    )
    assert len(drawn) == 3 and all("n/a" in text for text in drawn)
    marks = "[...document.querySelectorAll('.hud-win-body')].map((b,i) => b.querySelectorAll(%s[i]).length)"
    assert page.evaluate(marks % "['path','circle','circle']") == [2, 2, 2]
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
    assert [text.split(" Rent")[0] for text in drawn] == ["900 \u20ac", "$900", "900%"]
    # Product names with a number in them were taken for dates: every second one was missing.
    phones = ["Pixel 9 Pro", "Pixel 9", "iPhone 16", "iPhone 16 Pro", "Galaxy S25", "Xiaomi 15"]
    show(page, {"panel": "bar", "labels": phones, "values": [1099, 899, 949, 1199, 899, 999]})
    assert page.locator(".pn-bars .name").all_inner_texts() == phones
    # Two names in another alphabet were the same name, and the one line had no legend.
    [text] = show(
        page,
        {"panel": "line", "title": "\u0426\u0435\u043d\u0430"}
        | {"datasets": [{"label": "\u041c\u043e\u0441\u043a\u0432\u0430", "data": [1, 2]}]},
    )
    assert text.startswith("\u041c\u043e\u0441\u043a\u0432\u0430")
    # A word that is no colour was black on black. How high a chart is, isn't the model's to say.
    show(page, {**one, "color": "primary"}, {"panel": "line", "values": [1, 2], "high": 5000})
    assert page.get_attribute(".pn-svg path", "fill") == "var(--series-1)"
    assert page.locator(".pn-svg").last.bounding_box()["height"] < 300
    # The shape of the tool, written into the answer, with a record where a word belongs.
    weather = {
        "location": {"name": "Berlin"},
        "current": {"temp_c": 3, "condition": {"text": "Snow"}},
    }
    assert show(page, {"type": "weather", "data": weather}) == ["Berlin 3\u00b0C Snow"]
    table = {"panel": "table", "columns": ["Offline"], "rows": [[True], [False]]}
    assert show(page, {"panels": [table, {"type": "list", "items": ["a"]}]}) == [
        "Offline \u2713 \u2717",
        "a",
    ]
    # Nothing to draw, and a kind that every object has: as they were written, without an error.
    assert show(page, {"panel": "progress", "title": "Run"}, {"panel": "constructor"}) == []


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
    assert shares == "AAPL 231.40 \u25b2 +2.10"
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
    assert game == "18:30 A B"
    # A share of 75% was a bar of 0%.
    [done] = show(page, {"panel": "progress", "items": [{"label": "Run", "pct": "75%"}]})
    assert done == "Run 75%"


def test_the_same_panel_again_comes_back(page) -> None:
    """ "Show me that chart again": the answer said here it is, and nothing came."""
    chart = {"panel": "bar", "title": "Votes", "labels": ["Yes", "No"], "values": [12, 3]}
    show(page, chart)
    page.click(".hud-win-close")
    assert page.is_hidden("#workspacePane")
    page.evaluate("p => renderPanels('```hud\\n' + JSON.stringify(p) + '\\n```')", chart)
    assert page.is_visible(".hud-window") and page.locator(".hud-window").count() == 1
    assert page.is_hidden("#restorePill")


def test_a_few_panels_keep_their_height(page) -> None:
    """They shared the height of the window: with four, the lower half of each chart was cut off."""
    charts = [{"panel": "bar", "title": f"No. {n}", "values": [1, 2, n]} for n in range(5)]
    show(page, *charts)
    cut = "all => all.filter(e => e.scrollHeight > e.clientHeight + 1).length"
    assert page.eval_on_selector_all(".hud-win-body", cut) == 0
    # The newest is the one in view.
    last = page.locator(".hud-window").last.bounding_box()
    assert last["y"] + last["height"] <= page.viewport_size["height"]


@pytest.mark.parametrize("width", (768, 960, 1100, 1300))
def test_panels_stand_beside_the_chat_and_not_on_it(page, width) -> None:
    """In a window of half a screen they lay over the end of every line and the Send button."""
    page.set_viewport_size({"width": width, "height": 760})
    show(page, {"panel": "bar", "values": [1, 2]})

    def edges(part: str) -> tuple[int, int]:
        box = page.locator(part).bounding_box()
        return round(box["x"]), round(box["x"] + box["width"])

    # The chat glides to its new width.
    until(lambda: edges("#app")[1] == edges("#workspacePane")[0])
    left, right = edges(".cmd-box")
    assert right < edges("#workspacePane")[0] and right - left > 200
    assert edges("#workspacePane")[1] == width


def test_what_a_panel_shows_can_be_copied(page) -> None:
    # A tab between the cells, so that it is a table again in a spreadsheet.
    page.evaluate(
        "navigator.clipboard.writeText = t => { window.copied = t; return Promise.resolve(); }"
    )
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
        page.click(".hud-win-copy")
        assert page.evaluate("window.copied") == text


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
    cards = "_visibleWorkspaceWindows().map(w => w.querySelector('.hud-win-title').innerText)"
    say(page, "asks")
    finish(page)
    # The answer has a button to it, and what was closed stays closed until that is pressed.
    page.click(".hud-win-close")
    reloaded(page)
    assert page.evaluate(cards) == []
    page.click(".pn-chip")
    assert page.evaluate(cards) == ["Votes"]
    # Written again without a chart: the old one stood on beside the new answer.
    page.hover(".msg-row.user")
    page.click('.msg-row.user [data-act="edit"]')
    page.fill(".edit-area", "case panels")
    page.press(".edit-area", "Enter")
    until(lambda: page.locator(".pn-chip").count() == 3)
    finish(page)
    assert page.evaluate(cards) == ["Sales", "Won", "Won"]
    reloaded(page)
    assert page.evaluate(cards) == ["Sales", "Won", "Won"]


def test_an_answer_that_is_only_a_chart_is_not_an_empty_line(page) -> None:
    page.evaluate(
        "navigator.clipboard.writeText = t => { window.copied = t; return Promise.resolve(); }"
    )
    chart = '```hud\n{"panel":"bar","title":"Votes","labels":["Yes"],"values":[12]}\n```'
    page.evaluate(
        "many => { clearLog(); drawSaved(many); }", [{"role": "assistant", "content": chart}]
    )
    assert page.inner_text(".pn-chip") == "Votes"
    page.hover(".msg-row.assistant")
    page.click('.msg-row.assistant [data-act="copy"]')
    assert page.evaluate("window.copied") == "Yes\t12"


def test_half_a_panel_is_nothing_to_read(page) -> None:
    """A reply stopped inside a panel ended in half of its JSON; one without the last fence in all of it."""
    whole = '{"panel":"bar","title":"Votes","labels":["Yes"],"values":[12]}'
    for text, cards in ((whole[:30], 0), (whole, 1)):
        page.evaluate("clearViewport()")
        chat = [{"role": "assistant", "content": f"Here it comes.\n\n```hud\n{text}"}]
        page.evaluate("many => { clearLog(); drawSaved(many); }", chat)
        assert page.inner_text(".msg-body").strip() == "Here it comes."
        assert page.locator(".j-thread pre").count() == 0
        assert page.locator(".hud-window").count() == cards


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


def test_a_panel_loads_nothing_and_stays_in_its_place(page) -> None:
    # The address can hold what the model has just read, and nobody pressed anything.
    asked: list[str] = []
    page.route(
        "**/*evil.example/**", lambda route: (asked.append(route.request.url), route.abort())
    )
    for panel in HOSTILE:
        page.evaluate("p => renderPanels('```hud\\n' + JSON.stringify(p) + '\\n```')", panel)
    assert page.locator(".hud-window").count() == len(HOSTILE)
    assert page.locator(".hud-window img").count() == 0
    assert page.locator(".img-gate").count() == 1  # the picture waits for a click
    fixed = "all => all.filter(e => getComputedStyle(e).position === 'fixed').length"
    assert page.eval_on_selector_all(".hud-win-body *", fixed) == 0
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
