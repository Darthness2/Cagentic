"""`ask_user_question` on a front end that is not the terminal.

The tool reads stdin, which belongs to the REPL — on the gateway it used to return an error
telling the model to ask in its reply instead. That works, but it turns a question with defined
options into free text somebody has to parse back out of a sentence. The gateway now puts the
question to whoever is watching and parks the turn until they answer, the same way an approval
prompt does.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from cagentic.agent import Agent
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.replies import Reply
from cagentic.tools import ToolContext, t_ask_user_question


def make_gateway(tmp_path: Path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    (tmp_path / "root").mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19615}}, port=19615)


def test_the_question_reaches_the_client_and_the_answer_comes_back(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    events: list[tuple[str, dict]] = []
    gw._active_emit = lambda kind, data: events.append((kind, data))

    answer: list[str] = []
    asking = threading.Thread(
        target=lambda: answer.append(gw.ask_user("Which one?", ["Red", "Blue"]))
    )
    asking.start()

    # Wait for the question to be put, then answer it the way the HTTP route would.
    for _ in range(200):
        if events:
            break
        threading.Event().wait(0.01)
    kind, payload = events[0]
    assert kind == "question"
    assert payload["question"] == "Which one?"
    assert payload["options"] == ["Red", "Blue"]

    gw.deliver_answer("Blue", payload["id"])
    asking.join(timeout=5)

    assert answer == ["Blue"]


def test_a_stale_id_does_not_answer_the_live_question(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    events: list[tuple[str, dict]] = []
    gw._active_emit = lambda kind, data: events.append((kind, data))

    answer: list[str] = []
    asking = threading.Thread(target=lambda: answer.append(gw.ask_user("Which one?", ["A"])))
    asking.start()
    for _ in range(200):
        if events:
            break
        threading.Event().wait(0.01)

    # An answer to a question that already went away must not satisfy this one.
    gw.deliver_answer("wrong", "00000000-0000-0000-0000-000000000000")
    assert not answer

    gw.deliver_answer("A", events[0][1]["id"])
    asking.join(timeout=5)
    assert answer == ["A"]


def test_with_nobody_watching_the_model_is_told_rather_than_left_hanging(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    gw._active_emit = None

    result = gw.ask_user("Which one?", ["A"])

    assert result.startswith("ERROR:")


class _Turn:
    """What answers for an engine that is not the terminal's."""

    def stopping(self) -> bool:
        return False


def test_the_tool_uses_the_asker_when_there_is_no_terminal():
    asked: list[tuple[str, list[str]]] = []

    def asker(question, options):
        asked.append((question, options))
        return "Blue"

    # An engine whose resolver is not the terminal one — i.e. anything but the REPL.
    class _Engine:
        permission_resolver = _Turn()

    ctx = ToolContext(root=Path.cwd(), engine=_Engine(), ask_user=asker)
    result = t_ask_user_question({"question": "Which one?", "options": ["Red", "Blue"]}, ctx)

    assert result == "Blue"
    assert asked == [("Which one?", ["Red", "Blue"])]


def test_without_an_asker_the_tool_still_explains_itself():
    class _Engine:
        permission_resolver = _Turn()

    ctx = ToolContext(root=Path.cwd(), engine=_Engine())
    result = t_ask_user_question({"question": "Which one?", "options": ["Red"]}, ctx)

    # The old behaviour, kept for any front end that cannot prompt at all.
    assert result.startswith("ERROR: no terminal to prompt on")
    assert "Which one?" in result


# ---- approvals, which wait the same way ------------------------------------


class _Page(Reply):
    """A reply that a page can come back to, with what was written to it."""

    def __init__(self) -> None:
        super().__init__("a chat")
        self.events: list[tuple[str, dict]] = []

    def __call__(self, kind: str, data: dict) -> None:
        self.events.append((kind, data))

    def wait(self, count: int = 1) -> dict:
        for _ in range(500):
            if len(self.events) >= count:
                return self.events[count - 1][1]
            threading.Event().wait(0.01)
        raise AssertionError("nothing was asked")


def _ask(gw: Gateway, page: _Page, call, chat=None) -> tuple[threading.Thread, list]:
    """Run `call` the way a reply in `chat`, the open one if none is given, would."""
    out: list = []
    (chat or gw._open).emit = page
    thread = threading.Thread(target=lambda: out.append(call()), daemon=True)
    thread.start()
    page.wait()
    return thread, out


def _approve(gw: Gateway, command: str = "ls -la", chat=None):
    state = (chat or gw._open).engine.state
    return lambda: gw._resolve("run_bash", {"command": command}, state)


def test_stopping_one_chat_leaves_another_chats_card_alone(tmp_path, monkeypatch):
    """There was one "current" prompt for the whole app: Stop answered whichever it was."""
    gw = make_gateway(tmp_path, monkeypatch)
    here, there = _Page(), _Page()
    other = gw._open
    gw.new_chat()
    gw._chats[other.id] = other  # which is being answered, so it is still in memory
    mine, mine_out = _ask(gw, here, _approve(gw))
    theirs, theirs_out = _ask(gw, there, _approve(gw, "git status", other), other)

    gw.abort_generation()
    mine.join(timeout=5)
    assert mine_out == ["unanswered"]
    assert not theirs_out

    assert gw.deliver_permission("yes", there.events[0][1]["id"])
    theirs.join(timeout=5)
    assert theirs_out == ["yes"]


def test_a_question_does_not_hold_up_leaving_the_chat(tmp_path, monkeypatch):
    """Only approvals were woken, so opening another chat hung for 15 s and then failed."""
    gw = make_gateway(tmp_path, monkeypatch)
    page = _Page()
    thread, out = _ask(gw, page, lambda: gw.ask_user("Which one?", ["A"]))
    gw._drop_prompts(gw.engine)
    thread.join(timeout=5)
    assert out and out[0].startswith("ERROR: nobody answered")


def test_an_answer_nobody_waits_for_is_refused_not_applied(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    page = _Page()
    thread, out = _ask(gw, page, _approve(gw))
    assert not gw.deliver_permission("yes", "")
    assert not gw.deliver_permission("yes", "00000000-0000-0000-0000-000000000000")
    assert not out
    prompt_id = page.events[0][1]["id"]
    assert gw.deliver_permission("no", prompt_id)
    thread.join(timeout=5)
    assert out == ["no"]
    assert not gw.deliver_permission("yes", prompt_id), "answered once is answered"


def test_the_wait_lasts_as_long_as_the_reply_does(tmp_path, monkeypatch):
    """After five minutes the call counted as denied while the card still said Approve. And
    then closing the window did: it answered for the person, who was only away from it."""
    gw = make_gateway(tmp_path, monkeypatch)
    page = _Page()
    now = time.monotonic
    monkeypatch.setattr("cagentic.gateway.time.monotonic", lambda: now() + 3600)
    thread, out = _ask(gw, page, _approve(gw))
    monkeypatch.setattr("cagentic.gateway.time.monotonic", lambda: now() + 7200)
    thread.join(timeout=1.5)
    assert thread.is_alive() and not out
    gw._stop(gw.engine)
    thread.join(timeout=5)
    assert out == ["unanswered"]


def test_a_caller_nobody_can_answer_does_not_wait_for_ever(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    asked = threading.Event()
    now = time.monotonic
    gw._active_emit = lambda kind, data: asked.set()
    out: list = []
    thread = threading.Thread(target=lambda: out.append(_approve(gw)()), daemon=True)
    thread.start()
    assert asked.wait(5)
    monkeypatch.setattr("cagentic.gateway.time.monotonic", lambda: now() + 301)
    thread.join(timeout=5)
    assert out == ["unanswered"]


def test_only_the_rule_that_was_shown_can_be_granted(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    page = _Page()
    thread, out = _ask(gw, page, _approve(gw, "git status -sb"))
    asked = page.events[0][1]
    assert (asked["rule"], asked["rule_label"]) == ("run_bash(git status *)", "git status …")
    gw.deliver_permission("rule", asked["id"], "run_bash")
    thread.join(timeout=5)
    assert out == ["yes"]


def test_the_card_shows_all_of_the_command_and_what_it_can_reach(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    monkeypatch.setattr("cagentic.sandbox.backend", lambda config=None: "none")
    command = "echo " + "x" * 90 + " && rm -rf ~"
    page = _Page()
    thread, _out = _ask(gw, page, _approve(gw, command))
    asked = page.events[0][1]
    assert asked["request"] == command
    assert "rm -rf" not in asked["summary"], "the summary alone hid it"
    assert asked["unconfined"] and "no network" not in asked["sandbox"]
    gw.deliver_permission("no", asked["id"])
    thread.join(timeout=5)


def test_the_card_asks_about_a_file_by_its_name_and_folder(tmp_path, monkeypatch):
    """ "Edit a file", then "notes.md +3 -0": a yes to a file without saying where it would be."""
    gw = make_gateway(tmp_path, monkeypatch)
    where = gw.engine.state.workspace
    page = _Page()
    args = {"path": "trips/notes.md", "content": "Pack\n"}
    thread, _out = _ask(gw, page, lambda: gw._resolve("write_file", args, gw.engine.state))
    asked = page.events[0][1]
    assert asked["title"] == "Save this file?" and asked["file"] == "notes.md"
    assert Path(asked["path"]) == where / "trips" / "notes.md"
    assert Path(asked["folder"]).parts == (where.name, "trips")
    gw.deliver_permission("no", asked["id"])
    thread.join(timeout=5)


def test_a_call_that_grants_permission_offers_no_always(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch)
    page = _Page()
    args = {"path": ".cagentic/settings.local.json", "content": "{}"}
    thread, _out = _ask(gw, page, lambda: gw._resolve("write_file", args, gw.engine.state))
    asked = page.events[0][1]
    assert asked["once"] and "rule" not in asked and asked["note"]
    gw.deliver_permission("no", asked["id"])
    thread.join(timeout=5)


def test_an_always_can_be_seen_and_taken_back(tmp_path, monkeypatch):
    """One click too many could only be undone by restarting the app."""
    gw = make_gateway(tmp_path, monkeypatch)
    gw.config["permissions"] = {"allow": ["run_bash(git log *)"], "deny": ["read_file(.env)"]}
    state = gw.engine.state
    state.update(
        permissions={"run_bash": "always", "run_bash(ls *)": "always"},
        permission_rules={"allow": ["run_bash(git log *)"], "deny": ["read_file(.env)"]},
    )
    listed = {entry["key"]: entry for entry in gw.get_settings()["approvals"]}
    assert [entry["text"] for entry in listed.values()][:3] == ["any command", "ls …", "git log …"]
    assert listed["run_bash(git log *)"]["saved"] and not listed["read_file(.env)"]["allowed"]

    gw.update_settings({"ask_again": "run_bash"})
    assert state.permissions == {"run_bash(ls *)": "always"}
    gw.update_settings({"ask_again": "run_bash(git log *)"})
    assert gw.config["permissions"] == {"allow": [], "deny": ["read_file(.env)"]}
    assert state.permission_rules == gw.config["permissions"]
