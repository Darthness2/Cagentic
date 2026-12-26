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


def call(name: str, **args) -> dict:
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
            "<b title='x'>not bold</b>, H<sub>2</sub>O, \\(x^2\\)\n\n"
            + "\n\n".join(f"Line {i}." for i in range(40)),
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


def test_what_was_written_before_stop_is_kept_even_after_a_tool(app, page) -> None:
    app[1].pace = 0.15
    say(page, "steps")
    # Its own words: "Reading the result" is what stands there before they come.
    until(lambda: "Reading them" in page.inner_text(".j-thread"))
    page.click("#stopBtn")
    page.wait_for_selector(".note-row")
    assert page.inner_text(".note-row") == "This reply was stopped."
    until(lambda: not app[0].is_busy())
    after = reloaded(page)
    assert "Reading them" in after and "This reply was stopped." in after
    assert "Looked in" in after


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
    until(lambda: view(page)["below"] > 60)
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


def test_a_command_answers_in_lines_below_the_reply(page) -> None:
    say(page, "plain")
    finish(page)
    page.fill("#input", "/help")
    page.press("#input", "Escape")
    page.press("#input", "Enter")
    page.wait_for_selector(".j-thread > .note-row")  # its own row, not part of the last reply
    lines = page.inner_text(".j-thread > .note-row").splitlines()
    assert any(line.startswith("Commands") for line in lines) and len(lines) > 20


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


def test_a_long_chat_opens_whole(page) -> None:
    """Past 320 messages the top was cut off as it opened, under a note to open the chat again."""
    many = [{"role": r, "content": f"{r} {i}"} for i in range(200) for r in ("user", "assistant")]
    page.evaluate("many => { clearLog(); drawSaved(many); }", many)
    assert page.evaluate("getThread().children.length") == 400
    assert page.query_selector(".thread-trimmed") is None
    assert view(page)["below"] <= 1
