"""Chats in the terminal: taking one up again, undoing turns, deleting.

The app goes back to a chat's folder, its model and what was said. In the terminal `--continue`
did none of the three: the next "make the header blue" was done in whatever folder the terminal
was opened in, by whatever model is the default.
"""

from __future__ import annotations

import pytest

from cagentic import cli, config, learn, model_choice, sessions, versions
from cagentic import gateway as gateway_module
from cagentic.agent import Agent
from cagentic.ollama_client import OllamaError

pytestmark = pytest.mark.usefixtures("model_is_there")


class _Client:
    """Answers every message."""

    host = "http://127.0.0.1:1"

    def list_models(self) -> list[str]:
        return ["test-model"]

    def chat_stream_assembled(self, *_args, **_kwargs):
        yield "delta", "sure"
        yield "done", {"message": {"role": "assistant", "content": "sure"}}


class _Typed:
    """The prompt, with a person who types these lines."""

    status_note = None

    def __init__(self, *lines: str) -> None:
        self.lines = iter(lines)

    def ask(self, _prefix: str, default: str = "") -> str:
        return next(self.lines)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(cli, "_build_client", lambda *_a, **_k: _Client())
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    return one, two


def _talk(agent: Agent, monkeypatch, *lines: str, **kwargs) -> Agent:
    monkeypatch.setattr(cli, "Prompt", lambda: _Typed(*lines, "/quit"))
    assert cli.repl(agent, {}, **kwargs) == 0
    return agent


def _agent(folder, model="test-model") -> Agent:
    return Agent(_Client(), model, folder, config={})


def _questions(chat_id: str) -> list[str]:
    return [m["content"] for m in sessions.load(chat_id)["messages"] if m["role"] == "user"]


def _again(**options) -> cli.RuntimeOptions:
    return cli.RuntimeOptions(mode="chat", continue_last=True, **options)


def test_a_chat_goes_on_in_the_folder_it_was_held_in(folders, monkeypatch, capsys):
    one, two = folders
    _talk(_agent(one), monkeypatch, "hello")

    agent = _agent(two)
    assert cli._resume_session(agent, _again()) is not None
    assert agent.state.workspace == one

    # `-C` says where to work, so there it only says that the chat was somewhere else.
    agent = _agent(two)
    cli._resume_session(agent, _again(cwd=two))
    assert agent.state.workspace == two
    assert "this chat worked in" in capsys.readouterr().out

    one.rmdir()
    agent = _agent(two)
    cli._resume_session(agent, _again())
    assert agent.state.workspace == two
    assert "not there any more" in " ".join(capsys.readouterr().out.split())


def test_resume_goes_back_to_the_folder_too(folders, monkeypatch, capsys):
    one, two = folders
    _talk(_agent(one), monkeypatch, "hello")
    chat = sessions.list_all()[0]["id"]
    agent = _talk(_agent(two), monkeypatch, f"/resume {chat}", "and on")
    assert agent.state.workspace == one
    assert _questions(chat) == ["hello", "and on"]


def test_looking_at_a_chat_of_the_app_does_not_move_it(folders, monkeypatch):
    """One without a folder is in the app's usual one, and stays there until it is gone on with."""
    chat = sessions.make("test-model")
    chat["messages"] = [{"role": "user", "content": "from the app", "_id": "a"}]
    sessions.save(chat)
    _talk(_agent(folders[1]), monkeypatch, f"/resume {chat['id']}")
    assert not sessions.load(chat["id"]).get("workspace")


def test_the_app_opens_a_chat_of_the_terminal_in_its_folder(folders, monkeypatch):
    one, two = folders
    _talk(_agent(one), monkeypatch, "hello")
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    app = gateway_module.Gateway(_agent(two), {}, port=0)
    app.load_chat(sessions.list_all()[0]["id"])
    assert app.engine.state.workspace == one


def test_a_chat_goes_on_with_its_own_model(folders, monkeypatch, capsys):
    one, _two = folders
    _talk(_agent(one, "the-big-one"), monkeypatch, "hello")

    agent = _agent(one)
    cli._resume_session(agent, _again())
    assert agent.model == "the-big-one"

    agent = _agent(one)
    cli._resume_session(agent, _again(model="test-model"))  # -m says otherwise
    assert agent.model == "test-model"

    def no_key(*_a, **_k):
        raise RuntimeError("add a key first")

    monkeypatch.setattr(cli, "_build_client", no_key)
    agent = _agent(one)
    assert cli._resume_session(agent, _again()) is not None, "it has to open all the same"
    assert agent.model == "test-model"
    assert "add a key first" in " ".join(capsys.readouterr().out.split())

    def deleted(typed, _cfg, **_kw):
        raise model_choice.Unusable(f"{typed} isn't on this computer.")

    # Said at once. It failed with the next message.
    monkeypatch.setattr(model_choice, "resolve", deleted)
    agent = _agent(one)
    assert cli._resume_session(agent, _again()) is not None and agent.model == "test-model"
    assert "the-big-one isn't on this computer" in " ".join(capsys.readouterr().out.split())


def test_a_chat_that_goes_on_is_shown_and_can_be_retried(folders, monkeypatch, capsys):
    one, _two = folders
    _talk(_agent(one), monkeypatch, "first", "second question")
    capsys.readouterr()
    agent = _agent(one)
    chat = cli._resume_session(agent, _again())
    _talk(agent, monkeypatch, "/retry", resumed=chat)
    out = capsys.readouterr().out
    assert "second question" in out and "sure" in out
    assert "Tell me what you need" not in out, "that is for a new chat"
    assert "retrying: second question" in out
    assert _questions(chat["id"]) == ["first", "second question"]


def test_retry_keeps_the_reply_that_was_there(folders, monkeypatch, capsys):
    """It was gone for good, with every other version that the app had kept of it, and also when
    nothing came in its place."""
    one, _two = folders
    chat = sessions.make("test-model")
    first, second = (
        [{"role": "user", "content": "a poem", "_id": n}, {"role": "assistant", "content": n}]
        for n in ("poem 1", "poem 2")
    )
    chat["messages"] = versions.keep(first, second, 0)  # written anew in the app
    sessions.save(chat)

    def stored() -> tuple[str, list[str]]:
        """The reply on show, and the others."""
        question, reply = sessions.load(chat["id"])["messages"]
        return reply["content"], [v[1]["content"] for v in question["_versions"]["others"]]

    while_asked = []  # what is left if the window is closed then

    class Poet(_Client):
        poems = iter(["", "poem 3"])

        def chat_stream_assembled(self, *_args, **_kwargs):
            while_asked.append(stored())
            if not (poem := next(self.poems)):
                self.chat()
            yield "done", {"message": {"role": "assistant", "content": poem}}

        def chat(self, *_args, **_kwargs):
            raise OllamaError("Out of ink.")

    agent = Agent(Poet(), "test-model", one, config={})
    _talk(agent, monkeypatch, "/retry", resumed=cli._resume_session(agent, _again()))
    assert stored() == ("poem 2", ["poem 1"])
    said = capsys.readouterr()
    assert "Out of ink." in said.err and "the earlier one stays" in said.out

    _talk(agent, monkeypatch, "/retry", resumed=cli._resume_session(agent, _again()))
    assert stored() == ("poem 3", ["poem 1", "poem 2"])
    assert "the earlier one stays" not in capsys.readouterr().out
    assert while_asked == [("poem 2", ["poem 1"])] * 2


def test_retry_takes_out_nothing_that_the_app_has_added(folders, monkeypatch):
    """Both had the chat open. The question asked last is the app's then."""

    def lines():
        yield "first"
        chat = sessions.load(sessions.list_all()[0]["id"])
        chat["messages"] += [
            {"role": "user", "content": "from the app", "_id": "a"},
            {"role": "assistant", "content": "its reply"},
        ]
        sessions.save(chat)
        yield "/retry"
        yield "/quit"

    prompt = _Typed()
    prompt.lines = lines()
    monkeypatch.setattr(cli, "Prompt", lambda: prompt)
    assert cli.repl(_agent(folders[0]), {}) == 0
    messages = sessions.load(sessions.list_all()[0]["id"])["messages"]
    assert [m["content"] for m in messages] == ["first", "sure", "from the app", "sure"]
    [left] = messages[2]["_versions"]["others"]
    assert [m["content"] for m in left] == ["from the app", "its reply"]


def test_an_unknown_chat_ends_instead_of_starting_an_empty_one(folders, monkeypatch, capsys):
    one, _two = folders
    _talk(_agent(one), monkeypatch, "hello")
    capsys.readouterr()
    assert cli.main(["-C", str(one), "-m", "test-model", "--resume", "nope", "-p", "go on"]) == 1
    said = capsys.readouterr()
    assert "no session matching 'nope'" in said.err and "sure" not in said.out


def test_what_is_said_with_p_in_a_chat_is_part_of_it(folders, monkeypatch):
    one, _two = folders
    _talk(_agent(one), monkeypatch, "hello")
    chat = sessions.list_all()[0]["id"]
    assert cli.main(["-m", "test-model", "--resume", chat, "-p", "and this"]) == 0
    assert _questions(chat) == ["hello", "and this"]
    assert cli.main(["-C", str(one), "-m", "test-model", "-p", "on its own"]) == 0
    assert len(sessions.list_all()) == 1, "without a chat to go on with nothing is stored"


def test_a_chat_is_shown_again_as_it_looked(capsys):
    """The raw names of the tools, a pasted text run together, and nothing about a stopped reply."""
    call = {"id": "1", "function": {"name": "run_bash", "arguments": {"command": "echo hi"}}}
    cli._replay_conversation(
        [
            {"role": "user", "content": "line one\nline two"},
            {"role": "assistant", "content": "I look.", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "1", "content": "PASS (exit code 0)\nhi"},
            {
                "role": "assistant",
                "content": "It s",
                "ending": {"how": "stopped", "text": "Ended."},
            },
        ]
    )
    out = capsys.readouterr().out
    assert "› line one\n    line two\n" in out
    assert "✓ Ran command  echo hi\n    hi\n" in out
    assert "run_bash" not in out
    assert "! Ended." in out


def test_a_long_paste_is_shown_shortened(capsys):
    cli._replay_conversation([{"role": "user", "content": "\n".join(map(str, range(200)))}])
    out = capsys.readouterr().out
    assert "11\n" in out and "… 188 more lines" in out and "150" not in out


class _Writer(_Client):
    """Writes the file that is named in the message, then says so."""

    def chat_stream_assembled(self, *_args, messages, **_kwargs):
        asked = str(messages[-1]["content"])
        answer = {"role": "assistant", "content": "done"}
        if messages[-1]["role"] == "user" and asked.startswith("write "):
            arguments = {"path": asked.split()[1], "content": "new\n"}
            answer["tool_calls"] = [{"function": {"name": "write_file", "arguments": arguments}}]
        yield "delta", "done"
        yield "done", {"message": answer}


def _writer(folder) -> Agent:
    return Agent(_Writer(), "test-model", folder, yolo=True, config={})


def test_rewind_leaves_the_files_of_another_chat_alone(folders, monkeypatch, capsys):
    """/rewind 1 after /new put back what the chat before had changed."""
    one, _two = folders
    _talk(
        _writer(one),
        monkeypatch,
        "write a.txt",
        "/new",
        "hello",
        "write b.txt",
        "/rewind",
        "/rewind 1",
    )
    assert (one / "a.txt").exists() and not (one / "b.txt").exists()
    out = capsys.readouterr().out
    assert "turn 2: write b.txt" in out and "1 edit" in out
    assert "1 file put back" in out


def test_rewind_undoes_the_files_of_a_chat_that_was_taken_up_again(folders, monkeypatch, capsys):
    """It said that the turn was undone, and the file stayed as the turn had left it."""
    one, _two = folders
    _talk(_writer(one), monkeypatch, "hello", "and more")
    agent = _writer(one)
    chat = cli._resume_session(agent, _again())
    _talk(agent, monkeypatch, "write b.txt", "/rewind 3", resumed=chat)
    assert not (one / "b.txt").exists()
    assert _questions(chat["id"]) == ["hello", "and more"]


def test_a_number_is_the_place_in_the_list_that_was_shown(folders, monkeypatch, capsys):
    """The app, or a save, changes the order in between: "/delete 2" deleted another chat."""
    one, _two = folders
    chats = {}
    for age, title in enumerate(("newest", "middle", "oldest")):
        chat = chats[title] = sessions.make("test-model", title=title)
        chat["messages"] = [{"role": "user", "content": title}]
        chat["updated_at"] = 1_700_000_000 - age
        sessions.save(chat, touch=False)

    class Typed(_Typed):
        def ask(self, prefix: str, default: str = "") -> str:
            line = super().ask(prefix, default)
            if line.startswith("/delete"):  # somebody writes in the oldest chat, in the app
                sessions.save(chats["oldest"])
            return line

    monkeypatch.setattr(cli, "Prompt", lambda: Typed("/sessions", "/delete 2", "/quit"))
    monkeypatch.setattr(cli.ui, "input_prompt", lambda *_a, **_k: "y")
    assert cli.repl(_agent(one), {}) == 0
    assert {chat["title"] for chat in sessions.list_all()} == {"newest", "oldest"}
    assert "deleted “middle”" in capsys.readouterr().out


def test_nothing_is_deleted_without_a_yes(folders, monkeypatch, capsys):
    one, _two = folders
    _talk(_agent(one), monkeypatch, "hello")
    chat = sessions.list_all()[0]["id"]
    questions: list[str] = []
    for answer in ("", "n", "maybe"):
        monkeypatch.setattr(
            cli.ui, "input_prompt", lambda q, *_a, said=answer: questions.append(q) or said
        )
        _talk(_agent(one), monkeypatch, f"/delete {chat}", f"/resume {chat}", "/clear")
    assert _questions(chat) == ["hello"]
    assert "“hello”" in questions[0]


def test_a_chat_that_cannot_be_saved_is_said(folders, monkeypatch, capsys):
    def full(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli.sessions, "save", full)
    _talk(_agent(folders[0]), monkeypatch, "hello")
    assert "can't be saved right now" in " ".join(capsys.readouterr().out.split())


def test_a_window_closed_in_the_middle_of_an_answer_loses_nothing(folders, monkeypatch, capsys):
    """Windows ends the program at once then. The question was stored only with its answer."""
    one, _two = folders
    (one / "a.txt").write_text("hello", encoding="utf-8")
    stored: list[list[dict]] = []  # the chat as it is on the disk whenever the model is asked

    class Working(_Client):
        def chat_stream_assembled(self, *_args, **_kwargs):
            stored.append(sessions.load(sessions.list_all()[0]["id"])["messages"])
            if len(stored) > 1:
                yield from super().chat_stream_assembled()
                return
            call = {"id": "1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
            yield "done", {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}

    _talk(Agent(Working(), "test-model", one, config={}), monkeypatch, "what is in a.txt?")
    assert [[m["role"] for m in chat] for chat in stored] == [
        ["user"],
        ["user", "assistant", "tool"],
    ]

    for chat in stored:
        capsys.readouterr()
        cli._replay_conversation(chat)
        assert "/retry asks it again" in capsys.readouterr().out
    cli._replay_conversation(sessions.load(sessions.list_all()[0]["id"])["messages"])
    assert "/retry" not in capsys.readouterr().out


def _set_elsewhere(**values) -> None:
    """The app, or another terminal, saves these settings."""
    there = config.load()
    for key, value in values.items():
        config.set_value(there, key.replace("__", "."), value)
    config.save(there)


def test_an_open_terminal_follows_what_the_app_changes(folders, monkeypatch, capsys):
    """It read the settings once, at the start. "Learn from chats" was switched off in the app, and
    a terminal that was open went on learning, with the old name and the tools that were off."""
    cfg = config.load()
    agent = Agent(_Client(), "test-model", folders[0], config=cfg)
    settings = cli._SharedSettings()
    _set_elsewhere(
        user_name="Nora",
        tool_groups=["files"],
        memory__learn=False,
        permissions={"allow": [], "deny": ["run_bash(git push *)"]},
    )

    settings.take(agent, cfg)

    assert agent.state.user_name == "Nora" and agent.state.tool_groups == {"files"}
    assert not learn.enabled(agent.engine.config)
    assert agent.state.permission_rules["deny"] == ["run_bash(git push *)"]
    assert "Nora" in agent.messages[0]["content"]
    said = " ".join(capsys.readouterr().out.split())
    assert "changed in another window: your name, the tools, learning from chats, what" in said
    settings.take(agent, cfg)
    assert "another window" not in capsys.readouterr().out


def test_rules_for_one_run_stay_in_force_whatever_is_saved_meanwhile(folders, capsys):
    """`--disallowed-tools run_bash`, then `/rules allow web_search`: commands ran again."""
    cfg = config.load()
    agent = Agent(_Client(), "test-model", folders[0], config=cfg)
    options = cli.RuntimeOptions(mode="chat", disallowed_tools="run_bash")
    cli._apply_automation_options(agent, options)

    assert cli._change_rules(agent, cfg, "allow", "web_search")
    assert agent.state.permission_rules == {"allow": ["web_search"], "deny": ["run_bash"]}
    assert cfg["permissions"].get("deny", []) == []  # for this run, so never saved
    capsys.readouterr()
    cli._change_rules(agent, cfg, "", "")
    assert "until you quit" in capsys.readouterr().out
    assert not cli._change_rules(agent, cfg, "remove", "run_bash")  # nothing to save
    assert agent.state.permission_rules["deny"] == []
