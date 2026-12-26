"""A terminal session ends when its input or its window does, and when somebody says so.

prompt_toolkit only knows terminals. A file as the input was not read at all, a pipe got the
toolbar and its cursor codes mixed into the output, and on Windows NUL, which passes for a
terminal, was asked for keys without end. Closing the window left the program behind about one
time in three, and a terminal that stays behind keeps an update of the app waiting.
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types

import pytest

from cagentic import agent as agent_module
from cagentic import cli, ui
from cagentic.agent import Agent
from cagentic.prompt import Prompt, leave_open_prompt

pytestmark = pytest.mark.usefixtures("model_is_there")


class _Client:
    """A model that says what it was asked last."""

    supports_streaming = False
    host = "http://unused"
    num_ctx = 8192

    def __init__(self) -> None:
        self.asked: list[str] = []

    def list_models(self) -> list[str]:
        return ["test-model"]

    def chat(self, *_args, **kwargs) -> dict:
        self.asked.append(kwargs["messages"][-1]["content"])
        return {"role": "assistant", "content": f"answer to {self.asked[-1]}"}


@pytest.fixture
def agent(tmp_path, monkeypatch) -> Agent:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return Agent(_Client(), "test-model", tmp_path, stream=False)


def piped(monkeypatch, data: bytes) -> None:
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="cp1254"))


def test_every_line_of_a_file_is_a_message_and_its_end_is_the_end(agent, monkeypatch, capsys):
    piped(monkeypatch, "naber, İğne?\nand this\n".encode())
    assert cli.repl(agent, {}) == 0
    assert agent.client.asked == ["naber, İğne?", "and this"]
    out = capsys.readouterr().out
    assert "› and this" in out and "answer to and this" in out
    # No toolbar, no menu, no cursor codes: this goes into a file or to another program.
    assert "\x1b" not in out and "/ commands ·" not in out.split("› naber")[1]


@pytest.mark.parametrize("stdin", [None, io.StringIO("")])
def test_no_input_at_all_ends_at_once(agent, monkeypatch, stdin):
    monkeypatch.setattr(sys, "stdin", stdin)
    assert cli.repl(agent, {}) == 0
    assert agent.client.asked == []


@pytest.mark.parametrize("is_console", [True, False])
def test_on_windows_only_a_console_counts_as_a_keyboard(monkeypatch, is_console):
    """NUL's isatty() is true there."""
    kernel32 = types.SimpleNamespace(
        GetConsoleMode=lambda *_a: int(is_console),
        GetFileInformationByHandleEx=lambda *_a: 0,
    )
    nul = types.SimpleNamespace(isatty=lambda: True, fileno=lambda: 0)
    monkeypatch.setitem(sys.modules, "msvcrt", types.SimpleNamespace(get_osfhandle=lambda fd: fd))
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)
    monkeypatch.setattr(sys, "stdin", nul)
    with monkeypatch.context() as on_windows:
        on_windows.setattr(ui.os, "name", "nt")
        attached = ui.keyboard_attached()
    assert attached is is_console


def test_a_signal_ends_an_open_prompt_the_way_ctrl_d_does():
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    assert leave_open_prompt() is False  # nothing is open
    with create_pipe_input() as keys:
        session: PromptSession = PromptSession(input=keys, output=DummyOutput())
        threading.Timer(0.2, leave_open_prompt).start()
        with pytest.raises(EOFError):
            session.prompt("> ")


@pytest.mark.skipif(os.name == "nt", reason="closes a pseudo terminal")
def test_closing_the_window_ends_the_program(tmp_path):
    import pty
    import select

    from test_before_the_first_word import FakeOllama

    ollama = FakeOllama()
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "OLLAMA_HOST": ollama.url,
        "CAGENTIC_MODEL": "small",
        "TERM": "xterm",
        "PYTHONPATH": os.path.dirname(os.path.dirname(cli.__file__)),
    }
    try:
        for _again in range(4):
            window, terminal = pty.openpty()
            program = subprocess.Popen(
                [sys.executable, "-m", "cagentic.cli"],
                stdin=terminal,
                stdout=terminal,
                stderr=terminal,
                env=env,
                start_new_session=True,
            )
            os.close(terminal)
            seen = b""
            while b"\x1b[?2004h" not in seen:  # the prompt is open: pasting is switched on
                assert select.select([window], [], [], 20)[0], seen
                seen += os.read(window, 65536)
            os.write(window, b"\x1b[12;3R")  # where the cursor is, which it asks for
            time.sleep(0.2)
            os.close(window)
            program.send_signal(signal.SIGHUP)
            time.sleep(0.001)
            program.send_signal(signal.SIGHUP)  # the shell it runs in passes its own on
            try:
                program.wait(8)
            except subprocess.TimeoutExpired:
                program.kill()
                program.wait()
                pytest.fail("still there after its window was closed")
    finally:
        ollama.close()


@pytest.fixture
def console(monkeypatch):
    """A Windows console; `console(event)` is what it does when that happens to its window."""
    handlers = []
    kernel32 = types.SimpleNamespace(
        SetConsoleCtrlHandler=lambda handler, add: handlers.append(handler) or add
    )
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)

    def happens(event: int) -> list[int]:
        return [handler(event) for handler in handlers]

    return happens


def test_windows_waits_for_the_clean_up_when_the_window_is_closed(console, monkeypatch):
    """It ends the program as soon as its handlers are done, and Python's own only took a note."""
    done = []
    with monkeypatch.context() as on_windows:
        on_windows.setattr(cli.os, "name", "nt")
        cli._when_window_closes(lambda: done.append("models freed"))
    assert console(0) == [0] and console(1) == [0] and not done  # Ctrl-C and Ctrl-Break
    assert console(2) == [0] and done == ["models freed"]


def test_a_reply_is_kept_when_the_window_is_closed_on_windows(tmp_path, monkeypatch):
    agent = Agent(_Client(), "test-model", tmp_path)
    on_screen = threading.Event()
    draw = agent_module.render_event

    def render_event(event, state):
        draw(event, state)
        if event.kind == "delta":
            on_screen.set()

    def endless(*_args, **_kwargs):
        yield "delta", "The first words"
        while True:
            time.sleep(0.01)
            yield "delta", " and more"

    monkeypatch.setattr(agent_module, "render_event", render_event)
    agent.client.chat_stream_assembled = endless
    kept = []
    agent.on_turn_complete = lambda a: kept.append(a.messages[-1])
    turn = threading.Thread(target=agent.turn, args=("write a lot",), daemon=True)
    turn.start()
    assert on_screen.wait(5)
    cli._window_closed(agent, lambda: None)
    assert not agent.answering
    assert kept[0]["role"] == "assistant" and kept[0]["content"].startswith("The first words")


@pytest.mark.parametrize("word", ["/exit", "/quit", "/bye", "/q", "exit", "Quit", ":q", "exit()"])
def test_what_people_type_to_leave_leaves(agent, monkeypatch, word):
    piped(monkeypatch, f"{word}\nnot asked any more\n".encode())
    assert cli.repl(agent, {}) == 0
    assert agent.client.asked == []


def test_a_sentence_about_leaving_is_still_a_message(agent, monkeypatch):
    piped(monkeypatch, b"quit smoking tips\n")
    assert cli.repl(agent, {}) == 0
    assert agent.client.asked == ["quit smoking tips"]


def test_output_that_nobody_reads_any_more_is_no_error(monkeypatch, capsys):
    """`cagentic --sessions | more` and then q: Windows calls that an invalid argument."""
    left = []
    monkeypatch.setattr(cli, "_leave_quietly", lambda: left.append(1) or 1)
    monkeypatch.setattr(cli.cli, "main", lambda **_kw: (_ for _ in ()).throw(OSError(5, "I/O")))
    assert cli.main([]) == 1
    assert left and "unexpected" not in capsys.readouterr().err
    # Something about a file is said, as before.
    missing = OSError(5, "I/O", "config.json")
    monkeypatch.setattr(cli.cli, "main", lambda **_kw: (_ for _ in ()).throw(missing))
    assert cli.main([]) == 1
    assert "config.json" in capsys.readouterr().err


def test_the_prompt_shows_no_note_about_a_missing_menu_to_a_file(monkeypatch):
    piped(monkeypatch, b"")
    assert Prompt().status_note is None


class _Worker(_Client):
    """A model that says something, reads a folder, and then answers."""

    def chat(self, *_args, **kwargs) -> dict:
        if kwargs["messages"][-1]["role"] == "tool":
            return {"role": "assistant", "content": "# Result\n\n- one **file**"}
        call = {"id": "c1", "function": {"name": "list_dir", "arguments": {"path": "."}}}
        return {"role": "assistant", "content": "Let me look.", "tool_calls": [call]}


@pytest.fixture
def one_shot(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_MODEL", "test-model")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_build_client", lambda *_a, **_k: _Worker())
    return lambda *args: cli.main(["-p", "how many?", *args])


def test_a_file_gets_the_answer_as_it_was_written_and_nothing_else(one_shot, capsys):
    """It held the signs, the indent, "•" for "-", the tools that ran and the figures."""
    assert one_shot() == 0
    shown = capsys.readouterr()
    assert shown.out == "# Result\n\n- one **file**\n"
    # What it did meanwhile is on the screen, in the order it happened, without the answer.
    assert "Let me look." in shown.err and "Result" not in shown.err
    assert shown.err.index("Let me look.") < shown.err.index("Listed")


def test_json_holds_whole_messages_without_signs(one_shot, capsys, monkeypatch):
    long = "a sentence that is a good deal longer than any window would have room for " * 3
    turn = Agent.turn

    def warned(self, *args, **kwargs):
        cli.ui.error(long)
        return turn(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "turn", warned)
    assert one_shot("--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["response"] == "# Result\n\n- one **file**"
    assert data["errors"] == [long.strip()]
    assert data["events"][0] == "Let me look."
    assert data["events"][1].startswith("Listed") and len(data["events"]) == 2


@pytest.fixture
def pipe(monkeypatch):
    """Standard input as a pipe that a test writes to; closed at the end."""
    reads, writes = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(reads, "r", encoding="cp1254"))
    yield writes
    with contextlib.suppress(OSError):
        os.close(writes)


@pytest.fixture
def asked(one_shot, monkeypatch):
    """What the model is asked by `… | cagentic -p "how many?"`, and what the person is told."""
    client = _Client()
    monkeypatch.setattr(cli, "_build_client", lambda *_a, **_k: client)
    return lambda *args: (one_shot(*args), "".join(client.asked))


def test_what_comes_through_the_pipe_goes_with_the_question(asked, pipe, tmp_path, capsys):
    """`git diff | cagentic -p "Write a commit message"` answered without the diff, and said
    nothing about it."""
    (tmp_path / "key.txt").write_text("the private key")
    os.write(pipe, "+ naber, İğne?\n+ see @key.txt\n".encode())
    os.close(pipe)
    code, question = asked()
    assert code == 0
    assert question.startswith("how many?\n\n") and "\n+ naber, İğne?\n" in question
    # Only what the person typed names files to send along: a pipe can come from anywhere.
    assert "the private key" not in question
    assert "2 lines came through the pipe" in capsys.readouterr().err


def test_a_pipe_that_nobody_writes_to_does_not_hold_up_a_script(asked, pipe, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_PIPE_PATIENCE", 0.2)
    assert asked() == (0, "how many?")
    assert "Nothing came through the pipe" in capsys.readouterr().err


def test_somebody_at_a_terminal_gets_a_slow_pipe_waited_for(asked, pipe, monkeypatch, capsys):
    """Tests and builds say nothing for a while, and the whole output is what is asked about."""
    monkeypatch.setattr(cli, "_PIPE_PATIENCE", 0.05)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    late = threading.Timer(0.6, lambda: (os.write(pipe, b"3 failed\n"), os.close(pipe)))
    late.start()
    assert "3 failed" in asked()[1]
    late.join()


def test_a_picture_through_the_pipe_is_refused_in_words(asked, pipe, capsys):
    os.write(pipe, b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    os.close(pipe)
    assert asked() == (1, "")
    assert "isn't text" in capsys.readouterr().err
