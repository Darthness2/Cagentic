"""Regression coverage for the interactive terminal presentation layer."""

from __future__ import annotations

import os

import pytest

from cagentic import sessions, ui
from cagentic.agent import _RenderState, render_event
from cagentic.cli import _print_sessions, print_help
from cagentic.engine import Message, StreamingToolExecutor
from cagentic.permissions import terminal_resolver
from cagentic.state import AppState


def _set_terminal(monkeypatch, columns: int, lines: int = 24) -> None:
    size = os.terminal_size((columns, lines))
    monkeypatch.setattr(ui.shutil, "get_terminal_size", lambda _fallback: size)


def _assert_fits(output: str, columns: int) -> None:
    for line in output.splitlines():
        assert ui._vlen(line) <= columns, repr(line)


def test_no_color_markdown_is_rendered_instead_of_leaking_syntax(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")

    rendered = ui.render_markdown(
        "## Result\n"
        "A **clear** answer with `code`, *emphasis*, and [docs](https://example.test).\n"
        "- first\n"
        "```py\nprint('ok')\n```"
    )

    assert rendered == (
        "Result\n"
        "A clear answer with code, emphasis, and docs (https://example.test).\n"
        "• first\n"
        "│ print('ok')"
    )
    assert "\x1b" not in rendered


# Answers that exercise every inline rule, plus the punctuation that must NOT
# be read as markup (arithmetic, snake_case, a bare dash, a stray backtick).
_MD_CORPUS = {
    "bullets with bold": (
        "Here are ideas:\n\n"
        "- **Watch something** — I can look up episodes\n"
        "- **Learn something cool** — always something going on\n"
        "* **Star bullet** — the other marker\n"
    ),
    "headers": "# Big\n\n## Medium\n\n### Small\n\nbody text after\n",
    "a long header": "## A heading longer than a streamed fragment\n\nbody text after\n",
    "inline code": "Run `pip install -e .` then `pytest -q` to check.\n",
    "links": "See [the docs](https://example.com/a) and [more](https://x.y/z).\n",
    "nested indent": "  - indented bullet **bold** here\n    - deeper one\n",
    "italics": "This is *italic* and _also italic_ and 2 * 3 = 6.\n",
    "bold beside punctuation": "**Alpha**, **Beta**; **Gamma**! done\n",
    "unclosed bold": "this has **an unclosed span that never closes at all\n",
    "stray backtick": "a lone ` backtick and then plenty more text follows here\n",
    "snake_case": "call some_function_name(foo_bar) and file_name.py now\n",
    "mixed": (
        "## Plan\n\n"
        "- **step one** with `code` and [a link](http://e.co)\n"
        "- *just italic* and **bold** together\n\n"
        "Final `word`.\n"
    ),
    "implausibly long span": "x **" + ("y" * 400) + " tail\n",
    "dash that is not a bullet": "well - this is not a bullet, just a dash\n",
    "blank lines": "one\n\n\ntwo\n",
}


def _stream(chunks) -> str:
    out: list[str] = []
    md = ui.StreamMarkdown(emit=out.append)
    for chunk in chunks:
        md.feed(chunk)
    md.flush()
    return "".join(out)


@pytest.mark.parametrize("name", sorted(_MD_CORPUS))
@pytest.mark.parametrize("colored", [False, True])
def test_streamed_markdown_does_not_depend_on_chunk_boundaries(monkeypatch, name, colored):
    """What the user sees must not depend on where the network split the stream.

    ``render_markdown`` renders exactly the string it is handed, and the
    streaming renderer hands it mid-line fragments. A fragment boundary inside
    ``**bold**`` used to leave both halves unrendered, and a fragment that
    happened to *begin* with ``* `` was read as a bullet — which is how a clean
    answer reached the terminal as ``**Watch something*• — I can look up…``.
    Splitting inside a word was worse: ``some_function_name`` cut after
    ``some`` leaves ``_function_name``, whose ``_`` then satisfies the italic
    pattern's ``(?<!\\w)`` lookbehind and the underscores are eaten.

    So: for any chunking, the result must equal the one-shot render.
    """
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(ui, "_supports_color", lambda stream=None: colored)

    text = _MD_CORPUS[name]
    baseline = _stream([text])
    assert baseline  # a corpus entry that renders to nothing proves nothing

    for size in range(1, 41):
        chunks = [text[i : i + size] for i in range(0, len(text), size)]
        assert _stream(chunks) == baseline, f"chunk size {size} rendered differently"


def test_streamed_markdown_survives_ragged_chunk_boundaries(monkeypatch):
    """Providers do not split on a fixed stride — fuzz ragged splits too."""
    import random

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(ui, "_supports_color", lambda stream=None: True)

    rng = random.Random(20240607)
    for name, text in _MD_CORPUS.items():
        baseline = _stream([text])
        for _ in range(40):
            chunks, i = [], 0
            while i < len(text):
                step = rng.randint(1, 12)
                chunks.append(text[i : i + step])
                i += step
            assert _stream(chunks) == baseline, f"{name} rendered differently when split ragged"


def test_banner_and_messages_fit_a_narrow_terminal(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    _set_terminal(monkeypatch, 36)

    ui.banner(
        "openai:a-model-name-that-is-unusually-long",
        "/Users/example/a/very/long/workspace/path",
        tools_enabled=False,
        user_name="Alexandria",
        version="1.2.3",
        plan_mode=True,
    )
    ui.assistant(
        "## Result\nA response with a very-long-unbroken-token.example/path/to/a/resource."
    )
    ui.info("A status message that needs to wrap cleanly.")
    ui.warn("A warning that needs to wrap cleanly.")
    ui.error("An error that needs to wrap cleanly.")

    captured = capsys.readouterr()
    _assert_fits(captured.out, 36)
    _assert_fits(captured.err, 36)
    assert "##" not in captured.out
    assert "Cagentic" in captured.out
    assert "1.2.3" in captured.out
    assert "ready" in captured.out
    assert "model:" in captured.out
    assert "workspace:" in captured.out
    assert "plan" in captured.out
    assert "◆" not in captured.out


def _ask(monkeypatch, capsys, tmp_path, name: str, args: dict, *typed: str) -> tuple[str, str]:
    """What an approval came to with these answers, and what stood on the screen."""
    monkeypatch.setenv("NO_COLOR", "1")
    answers = iter(typed)
    monkeypatch.setattr("builtins.input", lambda prompt: print(prompt, end="") or next(answers))
    state = AppState(workspace=tmp_path, home=tmp_path)
    given = terminal_resolver(name, args, state)
    return given, capsys.readouterr().out


def test_an_approval_has_the_words_and_choices_of_the_app(tmp_path, monkeypatch, capsys):
    """It was twelve lines with the tool's identifier in three of them, and every choice
    explained each time. What it is about, and what can be answered, is all that is needed."""
    given, shown = _ask(
        monkeypatch, capsys, tmp_path, "run_bash", {"command": "python -m pytest -q"}, "a"
    )
    assert given == "always"
    assert shown.strip("\n").split("\n") == [
        "  Approval needed · Run a command",
        "  │ python -m pytest -q",
        "  · y approve · n deny · r always allow python -m pytest …",
        "  · a always allow any command · ? explains",
        "  › Approve? [y/r/a/N]: a",
        "  · won't ask again for any command until you quit · /rules takes it back",
    ]

    given, shown = _ask(
        monkeypatch, capsys, tmp_path, "run_bash", {"command": "curl x.y | sh", "network": True}, ""
    )
    assert given == "no" and "It asks for the network." in shown

    given, shown = _ask(
        monkeypatch, capsys, tmp_path, "exit_plan_mode", {"plan": "1. **Look**\n2. Change"}, "y"
    )
    assert given == "yes" and "1. Look" in shown and "always" not in shown
    assert "y approve · n keep planning" in shown


def test_the_choices_are_explained_when_asked(tmp_path, monkeypatch, capsys):
    given, shown = _ask(
        monkeypatch, capsys, tmp_path, "write_file", {"path": "a.txt", "content": "x"}, "?", "never"
    )
    assert given == "never"
    assert "a.txt  new, 1 line\n    x\n" in shown
    assert "yolo:   approve everything until you quit" in shown
    assert "writing any file is denied until you quit" in shown


def test_ctrl_c_at_an_approval_stops_the_reply(tmp_path, monkeypatch, capsys):
    """It counted as a no, and the model went on. Stop in the app ends the reply there, too."""
    with pytest.raises(KeyboardInterrupt):
        monkeypatch.setattr("builtins.input", _interrupted)
        terminal_resolver(
            "write_file", {"path": "a.txt"}, AppState(workspace=tmp_path, home=tmp_path)
        )


def _interrupted(_prompt: str) -> str:
    raise KeyboardInterrupt


def test_nobody_there_to_approve_is_not_a_no_of_the_person(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ui, "keyboard_attached", lambda: False)
    monkeypatch.setattr("sys.stdin", None)
    state = AppState(workspace=tmp_path, home=tmp_path)
    assert terminal_resolver("write_file", {"path": "a.txt"}, state) == "unanswered"
    assert "--allowed-tools" in capsys.readouterr().out


def test_the_clock_stands_still_while_a_question_is_open(tmp_path, monkeypatch):
    """The status bar said "working 4m 10s" for as long as nobody was there to approve."""
    now = [100.0]
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(ui.time, "monotonic", lambda: now[0])
    bar = ui.StatusBar()
    monkeypatch.setattr(ui, "_bar_on_screen", bar)
    now[0] += 5
    assert "working 5.0s" in bar._compose()

    def answered(_prompt: str) -> str:
        now[0] += 300
        assert bar._compose().strip() == "waiting for your answer"
        return "y"

    monkeypatch.setattr("builtins.input", answered)
    state = AppState(workspace=tmp_path, home=tmp_path)
    assert terminal_resolver("write_file", {"path": "a.txt"}, state) == "yes"
    assert "working 5.0s" in bar._compose()


def test_a_question_takes_a_number_or_words_and_not_enter_alone(tmp_path, monkeypatch, capsys):
    """Enter alone was sent as the answer "(empty)". How long it took to answer counted as the
    time the reply had taken, which it does not in the app."""
    from cagentic.agent import Agent
    from cagentic.engine import QueryEngine
    from cagentic.tools import ToolContext, t_ask_user_question

    monkeypatch.setenv("NO_COLOR", "1")
    agent = Agent(object(), "test-model", tmp_path)  # type: ignore[arg-type]
    assert isinstance(agent.engine, QueryEngine) and agent.engine.executor.ask_user is not None
    ctx = ToolContext(root=tmp_path, engine=agent.engine, ask_user=agent.engine.executor.ask_user)
    asked = {"question": "Which colour?", "options": ["Red", "Green"]}
    typed = iter(["", "2", "7", "a warm one"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(typed))
    assert [t_ask_user_question(asked, ctx) for _ in range(3)] == ["Green", "7", "a warm one"]
    assert "type an answer, or press Ctrl-C to stop" in capsys.readouterr().out


def test_three_wrong_keys_deny(tmp_path, monkeypatch, capsys):
    given, shown = _ask(
        monkeypatch, capsys, tmp_path, "write_file", {"path": "a.txt"}, "maybe", "what", "eh"
    )
    assert given == "no"
    assert "'maybe' is not one of the choices" in shown and "so it was denied" in shown


def test_a_mistyped_permission_choice_is_asked_again(tmp_path, monkeypatch, capsys):
    """One wrong key was a "no", and the model was told that the user had refused."""
    monkeypatch.setenv("NO_COLOR", "1")
    typed = iter(["t", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(typed))
    state = AppState(workspace=tmp_path, home=tmp_path)

    assert terminal_resolver("write_file", {"path": "important.txt"}, state) == "yes"
    assert "'t' is not one of the choices" in capsys.readouterr().out


def test_help_reflows_and_advertises_only_quit(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    _set_terminal(monkeypatch, 48)

    print_help()

    output = capsys.readouterr().out
    _assert_fits(output, 48)
    assert "/quit" in output
    assert "/exit" not in output


def test_session_list_reflows_metadata(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    _set_terminal(monkeypatch, 40)
    monkeypatch.setattr(
        sessions,
        "list_all",
        lambda: [
            {
                "id": "session-123456789",
                "title": "A conversation title that is much too long for the viewport",
                "updated_at": 0,
                "turns": 12,
                "model": "openai:a-very-long-model-name",
            }
        ],
    )

    listed = _print_sessions(active_id="session-123456789")

    output = capsys.readouterr().out
    assert listed
    assert "A conversation title" in output
    assert "12 turns" in output
    _assert_fits(output, 40)


def test_panel_wraps_long_titles_and_unbroken_content(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    _set_terminal(monkeypatch, 24)

    ui.panel(
        "a-very-long-unbroken-value-that-must-wrap",
        title="A title far too long",
    )

    _assert_fits(capsys.readouterr().out, 24)


def test_color_controls_cover_dumb_term_and_explicit_override(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("CAGENTIC_COLOR", "auto")
    assert ui.color("hello", ui.GLOW) == "hello"

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("CAGENTIC_COLOR", "always")
    assert "\x1b[" in ui.color("hello", ui.GLOW)


def test_reduced_motion_and_dumb_term_disable_cursor_painting(monkeypatch):
    stream = type("TTY", (), {"isatty": lambda self: True})()
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.delenv("CAGENTIC_MOTION", raising=False)
    assert ui.supports_cursor_control(stream) is False
    assert ui.motion_enabled(stream) is False

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("CAGENTIC_MOTION", "reduce")
    assert ui.supports_cursor_control(stream) is True
    assert ui.motion_enabled(stream) is False


def test_repeated_tool_calls_do_not_leak_cursor_escapes_to_logs(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    state = _RenderState()
    for summary in ("one.py", "two.py"):
        render_event(Message("tool_call", {"name": "read_file", "summary": summary}), state)
        render_event(
            Message(
                "tool_result",
                {
                    "name": "read_file",
                    "result": f"OK: {summary} (1 line)",
                    "first_line": f"OK: {summary} (1 line)",
                    "ok": True,
                },
            ),
            state,
        )

    output = capsys.readouterr().out
    assert output.count("read_file") == 2
    assert "\x1b" not in output


def test_calls_that_run_side_by_side_each_keep_their_own_line(tmp_path, monkeypatch, capsys):
    """Three slow page fetches showed nothing until the first was back, because each call was
    announced together with its result. Now all are announced first, so a result has to find its
    own call."""
    monkeypatch.setenv("NO_COLOR", "1")
    (tmp_path / "one.txt").write_text("1")
    (tmp_path / "two.txt").write_text("2")
    executor = StreamingToolExecutor(
        AppState(workspace=tmp_path, home=tmp_path), terminal_resolver, engine=None
    )
    calls = [
        ("read_file", {"path": "one.txt"}, "tool"),
        ("list_dir", {"path": "."}, "tool"),
        ("read_file", {"path": "two.txt"}, "tool"),
    ]
    events = list(executor.execute(calls))
    assert [e.kind for e in events] == ["tool_call"] * 3 + ["tool_result"] * 3
    assert [e.data["id"] for e in events[:3]] == [e.data["id"] for e in events[3:]]

    state = _RenderState()
    for event in events:
        render_event(event, state)
    output = capsys.readouterr().out
    assert "one.txt" in output and "two.txt" in output


def _rows(monkeypatch, capsys, *results: tuple[dict, str], **state) -> list[str]:
    """What stands on the screen after these calls, each with its result."""
    from cagentic.tool_labels import label_pair, permission_label

    monkeypatch.setenv("NO_COLOR", "1")
    rs = _RenderState(**state)
    capsys.readouterr()
    for call, result in results:
        one, many = label_pair(call["name"])
        call = {"label": one, "label_plural": many, "ask": permission_label(call["name"]), **call}
        render_event(Message("tool_call", call), rs)
        ok = not result.startswith("ERROR")
        if not ok:
            render_event(Message("tool_denied", {"name": call["name"], "reason": "x"}), rs)
        done = {
            "name": call["name"],
            "result": result,
            "first_line": result.split("\n")[0],
            "ok": ok,
        }
        render_event(Message("tool_result", done), rs)
    lines: list[str] = []
    for line in capsys.readouterr().out.split("\n"):
        if "\x1b[1A" in line:
            lines.pop()
        lines.append(ui._strip_ansi(line).strip("\r"))
    return [line for line in lines if line]


def _command(text: str) -> dict:
    return {"name": "run_bash", "summary": text, "args": {"command": text}}


def test_a_command_shows_what_it_printed(monkeypatch, capsys):
    """ "✓ PASS (exit code 0)" was all of it, and "✓ FAIL (exit code 1)" when it had failed."""
    lines = "\n".join(f"line {number}" for number in range(1, 41))
    ran = (_command("make"), f"PASS (exit code 0)\n--- output ---\n{lines}\nNOTE: for the model")
    assert _rows(monkeypatch, capsys, ran) == [
        "  ✓ Ran command  make",
        "    line 1",
        "    line 2",
        "    … 35 more lines · Ctrl-O shows all of it",
        "    line 38",
        "    line 39",
        "    line 40",
    ]
    # After `cagentic -p` there is no prompt where the key would work.
    assert "    … 35 more lines" in _rows(monkeypatch, capsys, ran, prompt_follows=False)

    assert _rows(
        monkeypatch,
        capsys,
        (_command("mkdir x"), "PASS (exit code 0)\n(no output)"),
        (_command("false"), "FAIL (exit code 1)\n--- stderr ---\noh no\n\n  ↳ a hint"),
        (_command("sleep 9"), "ERROR: timed out after 1 second\n--- stdout so far ---\nbegun"),
    ) == [
        "  ✓ Ran command  mkdir x  no output",
        "  × Ran command  false  ended with exit code 1",
        "    oh no",
        "  × Ran command  sleep 9  timed out after 1 second",
        "    begun",
    ]


def test_how_a_long_command_ended_is_not_cut_off(monkeypatch, capsys):
    monkeypatch.setattr(ui, "width", lambda *_: 60)
    (row,) = _rows(monkeypatch, capsys, (_command("echo " + "x" * 200), "FAIL (exit code 3)"))
    assert row.endswith("…  ended with exit code 3") and len(row) <= 60


def test_files_that_share_a_line_are_all_named(monkeypatch, capsys):
    """Three files were "Read 3 files  c.txt ✓ (9 lines)": only the last one, as if it were all."""
    monkeypatch.setattr(ui, "supports_cursor_control", lambda *_: True)

    def read(path: str) -> tuple[dict, str]:
        return {"name": "read_file", "summary": path}, f"{path}  (9 lines)\ntext"

    assert _rows(monkeypatch, capsys, read("a.txt")) == ["  ✓ Read file  a.txt  9 lines"]
    many = _rows(monkeypatch, capsys, read("a.txt"), read("b.txt"), read("c.txt"))
    assert many == ["  ✓ Read 3 files  a.txt, b.txt, c.txt"]
    parts = _rows(monkeypatch, capsys, read("a.txt"), read("a.txt"))
    assert parts == ["  ✓ Read file  a.txt × 2"]


@pytest.mark.parametrize(
    ("result", "words"),
    [
        ("ERROR: denied by the user\nDo not try this again", "You said no"),
        ("ERROR: denied by the user, who said never", "Not run: you said never for this tool"),
        ("ERROR: plan mode is on, so nothing can be changed yet", "Not run: plan mode is on"),
        ("ERROR: denied by rule run_bash:rm *", "Not run: your rule run_bash:rm * forbids it"),
        ("ERROR: blocked by hook (not on Fridays)", "Not run: not on Fridays"),
    ],
)
def test_a_call_that_was_refused_is_one_line_in_plain_words(monkeypatch, capsys, result, words):
    """It took three: the call, "permission denied: run_bash (denied by the user)", and
    "Ran command  denied by the user", for one that never ran."""
    shown = _rows(monkeypatch, capsys, (_command("rm -r x"), result))
    assert shown == [f"  × Run a command  rm -r x  {words}"]


def test_everything_that_was_remembered_stays_on_the_screen(tmp_path, monkeypatch, capsys):
    """The second memory of a reply was drawn over the first, like the second of two files that
    were read, and nothing said how to take one back."""
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(ui, "supports_cursor_control", lambda *_: True)
    executor = StreamingToolExecutor(
        AppState(workspace=tmp_path, home=tmp_path), terminal_resolver, engine=None
    )
    facts = ("Sam likes tea", "Sam lives in Izmir")
    calls = [("memory", {"op": "remember", "text": text}, "tool") for text in facts]
    calls.append(("memory", {"op": "list"}, "tool"))
    state = _RenderState()
    for event in executor.execute(calls):
        render_event(event, state)
    output = capsys.readouterr().out
    for text in facts:
        assert f"✓ remembered: {text}  (/memory undo)" in output
    assert "\x1b[1A" not in output  # the way up to the line before
    assert "✓ Used memory" in output  # looking at it was "Updated memory"


def test_untrusted_terminal_controls_are_removed(monkeypatch, capsys):
    monkeypatch.setenv("NO_COLOR", "1")
    _set_terminal(monkeypatch, 40)

    ui.info("\x1b[2Jvisible\x00 text")
    ui.assistant("answer \x1b]0;spoofed title\x07done")

    output = capsys.readouterr().out
    assert "visible text" in output
    assert "answer done" in output
    assert "\x1b" not in output
    assert "\x00" not in output


@pytest.mark.parametrize("columns", [32, 48, 80])
@pytest.mark.parametrize("colored", [False, True])
def test_core_render_matrix_fits_viewport(monkeypatch, capsys, columns, colored):
    _set_terminal(monkeypatch, columns)
    if colored:
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("CAGENTIC_COLOR", "always")
    else:
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setenv("CAGENTIC_COLOR", "auto")

    ui.banner("openai:gpt-4o", "/Users/example/project/with/a/long/path", True, "Alex")
    ui.assistant("## Summary\nA concise response with **emphasis** and a long/path/value.")
    ui.plan(["Inspect the current state", "Apply the update", "Verify the result"])
    ui.tool_call("read_file", "/Users/example/project/a/long/file.py")
    ui.tool_result("184 lines")
    print_help()

    output = capsys.readouterr().out
    _assert_fits(output, columns)
    assert ("\x1b[" in output) is colored


@pytest.mark.parametrize("legacy", [False, True])
def test_a_console_that_knows_no_codes_gets_none(monkeypatch, legacy):
    """In the "legacy" mode of the Windows console every colour and every move of the cursor
    stood on the screen as text."""
    import ctypes
    import types

    kernel32 = types.SimpleNamespace(
        GetStdHandle=lambda _which: 7,
        GetConsoleMode=lambda _handle, _mode: 1,
        SetConsoleMode=lambda _handle, _mode: 0 if legacy else 1,
    )
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)
    with monkeypatch.context() as on_windows:
        on_windows.setattr(ui.os, "name", "nt")
        understood = ui._enable_windows_ansi()
    assert understood is not legacy

    for name in ("NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE", "CAGENTIC_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(ui, "_CODES_UNDERSTOOD", understood)
    console = types.SimpleNamespace(isatty=lambda: True)
    assert ui._supports_color(console) is not legacy
    assert ui.supports_cursor_control(console) is not legacy
