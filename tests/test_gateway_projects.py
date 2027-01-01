from __future__ import annotations

import collections
import json
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from cagentic import gateway as gateway_module
from cagentic import projects, sessions
from cagentic.agent import Agent
from cagentic.engine import Message
from cagentic.gateway import Gateway
from cagentic.ollama_client import OllamaClient
from cagentic.workspaces import WorkspaceError


def make_gateway(tmp_path: Path, monkeypatch, port: int) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", root)
    return Gateway(agent, {"gateway": {"port": port}}, port=port)


def request(gw: Gateway, path: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{gw.port}{path}",
        data=data,
        headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_settings_application_errors_use_an_http_error_status(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 19007)
    monkeypatch.setattr(gw, "update_settings", lambda _data: {"error": "model unavailable"})
    assert gw.start()
    try:
        status, payload = request(gw, "/api/settings", {"model": "missing"})
        assert status == 400
        assert payload == {"error": "model unavailable"}
    finally:
        gw.stop()


def test_workspace_browse_roots_children_sorting_and_files(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18992)
    root = tmp_path / "root"
    (root / "zulu").mkdir()
    (root / "Alpha").mkdir()
    (root / "beta").mkdir()
    (root / "file.txt").write_text("not a folder")
    assert gw.start()
    try:
        status, payload = request(gw, "/api/workspace/browse?path=")
        assert status == 200
        assert payload["folders"] == [{"name": "root", "path": str(root.resolve())}]
        encoded = urllib.parse.quote(str(root), safe="")
        status, payload = request(gw, f"/api/workspace/browse?path={encoded}")
        assert status == 200
        assert [f["name"] for f in payload["folders"]] == ["Alpha", "beta", "zulu"]
        assert "file.txt" not in json.dumps(payload)
    finally:
        gw.stop()


def test_workspace_rejects_outside_traversal_and_symlink_escape(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18993)
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)
    assert gw.start()
    try:
        for candidate in (outside, root / ".." / "outside", root / "escape"):
            encoded = urllib.parse.quote(str(candidate), safe="")
            status, _ = request(gw, f"/api/workspace/browse?path={encoded}")
            assert status in (400, 403)
    finally:
        gw.stop()


def test_workspace_selection_canonicalizes(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18994)
    child = tmp_path / "root" / "child"
    child.mkdir()
    alias = tmp_path / "root" / "alias"
    alias.symlink_to(child, target_is_directory=True)
    assert gw.start()
    try:
        status, payload = request(gw, "/api/workspace", {"path": str(alias)})
        assert status == 200
        assert payload["workspace"] == str(child.resolve())
    finally:
        gw.stop()


def test_collama_requires_project_but_normal_new_chat_does_not(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18995)
    assert gw.start()
    try:
        status, payload = request(gw, "/api/chats/new", {"client": "collama"})
        assert status == 400 and "project" in payload["error"]
        status, payload = request(gw, "/api/chat", {"client": "collama", "prompt": "hello"})
        assert status == 400 and "project" in payload["error"]
        status, payload = request(gw, "/api/chats/new", {})
        assert status == 200 and payload["current"]["id"]
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw.port}/api/chat",
            data=json.dumps({"message": "hello"}).encode(),
            headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as response:
            assert response.status == 200
    finally:
        gw.stop()


def test_web_chat_busy_conflict_is_json_409_before_streaming(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 19010)
    assert gw.start()
    assert gw._turn_lock.acquire(blocking=False)
    try:
        status, payload = request(gw, "/api/chat", {"message": "do not append me"})
        assert status == 409
        assert payload["error"] == "Cagentic is still working on the previous message."
        assert payload["code"] == "busy"  # the page keeps the message until that one is done
    finally:
        gw._turn_lock.release()
        gw.stop()


def test_a_message_for_another_chat_does_not_leak_the_main_turn_lock(tmp_path, monkeypatch):
    """Messaging a chat other than the open one left the app "still working" for good."""
    gw = make_gateway(tmp_path, monkeypatch, 19021)
    another = {**sessions.make("test"), "messages": [{"role": "user", "content": "hello"}]}
    sessions.save(another)
    ran = []

    def turn(message, emit, chat, *_a, **_k):
        ran.append(chat.id)
        chat.lock.release()

    monkeypatch.setattr(gw, "run_turn", turn)
    monkeypatch.setattr(gw, "_model_for_chat", lambda spec: spec)
    assert gw.start()
    try:
        req = urllib.request.Request(
            gw.url() + "/api/chat",
            data=json.dumps({"message": "hi", "id": another["id"]}).encode(),
            headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as response:
            assert '"end"' in response.read().decode()
        assert ran == [another["id"]] != [gw.session["id"]]
        assert not gw._turn_lock.locked()
    finally:
        gw.stop()


def test_project_persistence_immutability_legacy_assignment_and_bootstrap(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18996)
    folder = tmp_path / "root" / "one"
    folder.mkdir()
    project = {"kind": "gatewayFolder", "value": str(folder)}
    current = gw.new_chat(gw.validate_project(project))
    gw.session["messages"] = [{"role": "user", "content": "hello"}]
    gw.engine.messages = list(gw.session["messages"])
    gw._save_current()
    session_id = current["id"]
    assert gw.load_chat(session_id)["project"] == project
    assert next(c for c in gw.bootstrap()["chats"] if c["id"] == session_id)["project"] == project
    assert (
        next(s for s in gw.list_sessions_compat()["sessions"] if s["id"] == session_id)["project"]
        == project
    )
    gw.rename_chat(session_id, "renamed")
    restarted = make_gateway(tmp_path, monkeypatch, 19001)
    loaded = restarted.load_chat(session_id)
    assert loaded["title"] == "renamed"
    assert loaded["project"] == project
    with pytest.raises(Exception) as exc:
        gw.pin_collama_project({"kind": "repository", "value": "owner/repo"})
    assert getattr(exc.value, "status", None) == 409

    legacy = gw.new_chat()
    gw.pin_collama_project({"kind": "repository", "value": "owner/repo"})
    assert gw.current_chat()["project"]["value"] == "owner/repo"
    assert legacy["id"] == gw.session["id"]


def test_repository_and_folder_sessions_do_not_leak_workspace(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18997)
    root = (tmp_path / "root").resolve()
    folder = root / "folder"
    folder.mkdir()
    folder_id = gw.new_chat(gw.validate_project({"kind": "gatewayFolder", "value": str(folder)}))[
        "id"
    ]
    assert gw.engine.state.workspace == folder
    repo_id = gw.new_chat(gw.validate_project({"kind": "repository", "value": "owner/repo"}))["id"]
    assert gw.engine.state.workspace == root
    assert gw.engine.state.default_repository == "owner/repo"
    gw.load_chat(folder_id)
    assert gw.engine.state.workspace == folder
    assert gw.engine.state.default_repository is None
    gw.load_chat(repo_id)
    assert gw.engine.state.workspace == root
    assert gw.engine.state.default_repository == "owner/repo"


def test_project_change_returns_http_409(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 18998)
    gw.new_chat(gw.validate_project({"kind": "repository", "value": "owner/one"}))
    assert gw.start()
    try:
        status, payload = request(
            gw,
            "/api/chat",
            {
                "client": "collama",
                "prompt": "hello",
                "project": {"kind": "repository", "value": "owner/two"},
            },
        )
        assert status == 409
        assert "immutable" in payload["error"]
    finally:
        gw.stop()


def _said(gw: Gateway) -> None:
    gw.engine.messages.extend(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    )


def test_a_chat_whose_folder_is_gone_opens_and_says_so(tmp_path, monkeypatch):
    # It was refused: nothing in that chat could be read until the folder was back.
    gw = make_gateway(tmp_path, monkeypatch, 18999)
    root = (tmp_path / "root").resolve()
    folder = root / "temporary"
    folder.mkdir()
    project = {"kind": "gatewayFolder", "value": str(folder)}
    chat = gw.new_chat(gw.validate_project(project))["id"]
    _said(gw)
    gw.new_chat()
    folder.rmdir()

    opened = gw.load_chat(chat)
    assert opened["id"] == gw.session["id"] == chat
    (note,) = opened["messages"][-1]["notes"]
    assert str(folder) in note["text"] and str(root) in note["text"]
    assert (gw.engine.state.workspace, gw.engine.state.workspace_boundary) == (root, None)
    assert "working directory" not in gw.engine.project_context
    # A client that names the folder doesn't get another one in its place.
    with pytest.raises(WorkspaceError):
        gw.begin_collama_turn(None)
    # Nothing was given up: with the folder back, the chat is where it belongs.
    folder.mkdir()
    gw.new_chat()
    assert "notes" not in gw.load_chat(chat)["messages"][-1]
    assert gw.engine.state.workspace == gw.engine.state.workspace_boundary == folder


def test_a_chat_comes_back_in_the_folder_it_was_moved_to(tmp_path, monkeypatch):
    # "Use my site folder" held until another chat was opened. Back in the first one, "make the
    # header blue" looked for the file in the usual folder.
    gw = make_gateway(tmp_path, monkeypatch, 18999)
    root, site = (tmp_path / "root").resolve(), (tmp_path / "site").resolve()
    site.mkdir()
    chat = gw.session["id"]
    picture, _ = gw.save_upload("a.png", "aGk=")
    _said(gw)
    gw.engine.state.update(workspace=site)  # what set_workspace does
    _said(gw)

    gw.new_chat()
    assert gw.engine.state.workspace == root
    assert "notes" not in gw.load_chat(chat)["messages"][-1]
    assert (gw.engine.state.workspace, gw.engine.state.workspace_boundary) == (site, None)
    assert gw.read_picture(picture["path"]) == (b"hi", "image/png")  # sent before the move
    assert site / gateway_module.UPLOAD_DIR in gw._upload_folders()

    gw.new_chat()
    site.rename(tmp_path / "elsewhere")
    assert str(site) in gw.load_chat(chat)["messages"][-1]["notes"][0]["text"]
    assert gw.engine.state.workspace == root
    # Looking at it is not a move: the folder may be on a drive that isn't plugged in.
    _said(gw)
    gw.new_chat()
    assert sessions.load(chat)["workspace"] == str(site)


def test_gateway_model_switch_changes_provider_and_persists_full_spec(tmp_path, monkeypatch):
    import cagentic.gateway as gateway_module

    gw = make_gateway(tmp_path, monkeypatch, 19003)
    clients = {"openai": object(), "ollama": object()}
    monkeypatch.setattr(gateway_module, "_build_client", lambda _cfg, provider: clients[provider])
    monkeypatch.setattr(gateway_module._config, "save", lambda _cfg: None)

    assert gw.set_model("openai:gpt-test") == {"model": "openai:gpt-test"}
    assert gw.engine.client is clients["openai"]
    cloud_id = gw.new_chat()["id"]
    assert gw.session["model"] == "openai:gpt-test"
    gw.engine.messages.append({"role": "user", "content": "persist me"})
    gw._save_current()
    gw.new_chat()

    assert gw.set_model("local-test") == {"model": "local-test"}
    assert gw.engine.client is clients["ollama"]
    assert gw.load_chat(cloud_id)["model"] == "openai:gpt-test"
    assert gw.engine.client is clients["openai"]


def test_a_new_chat_is_titled_before_its_first_reply(tmp_path, monkeypatch):
    """Dec 21 (Mete): name the chat first. The title used to be written after the
    reply but before the stream ended, so a large local model kept Stop up for
    minutes under a finished answer."""
    gw = make_gateway(tmp_path, monkeypatch, 19009)
    order = []
    title_requests = []

    def fake_title(model, prompt):
        title_requests.append(prompt)
        order.append("title-call")
        return "**Gateway Reliability Fixes**"

    def fake_turn(message, **_kwargs):
        gw.engine.messages.append({"role": "user", "content": message, "_id": message})
        yield Message("user", {"text": message, "id": message})
        gw.engine.get_ready()
        order.append("reply")
        gw.engine.messages.append({"role": "assistant", "content": "Done."})
        yield Message("assistant", {"text": "Done."})
        yield Message("done", {})

    monkeypatch.setattr(gw.engine.client, "short_answer", fake_title)
    monkeypatch.setattr(gw.engine, "submit_message", fake_turn)
    monkeypatch.setattr(gw, "_bring_in_model", lambda *_a: 0)  # there is no Ollama here

    titled = []

    def emit(kind, data):
        if kind == "chat_titled":
            order.append("titled")
            titled.append(data["title"])
            assert data["id"] == gw.session["id"]
            # The chat is listed, under its title, while the reply is still to come.
            listed = {c["id"]: c["title"] for c in sessions.list_all()}
            assert listed.get(gw.session["id"]) == data["title"]

    gw.run_turn("Please improve gateway reliability", emit)
    # Listed the moment it is sent, under its first words, and named before the reply.
    assert order == ["titled", "title-call", "titled", "reply"]
    assert titled == ["Please improve gateway reliability", "Gateway Reliability Fixes"]
    # Asked from the user's words alone: there is no reply yet.
    assert "Please improve gateway reliability" in title_requests[0]
    assert "assistant:" not in title_requests[0]
    assert gw.session["title"] == "Gateway Reliability Fixes"
    assert sessions.load(gw.session["id"])["title"] == "Gateway Reliability Fixes"
    assert sessions.load(gw.session["id"])["messages"][-1]["content"] == "Done."

    gw.run_turn("One more change", lambda *_args: None)
    assert len(title_requests) == 1


def _watch(thread, done, seconds):
    """Wait for *done*, and say what *thread* was doing all that time, for the failure message."""
    seen = collections.Counter()
    until = time.monotonic() + seconds
    while not done.wait(0.02) and time.monotonic() < until:
        frame = sys._current_frames().get(thread.ident)
        own = [f for f in traceback.extract_stack(frame) if "cagentic" in f.filename.lower()]
        seen[" > ".join(f"{f.name}:{f.lineno}" for f in own[-4:])] += 1
    return seen.most_common(8)


def test_what_a_model_was_asked_for_is_no_name_also_with_a_number_in_the_message(monkeypatch):
    # The 3 of the fruits was in both, so the whole request stood in the sidebar as the chat's name.
    said = "Title: 3-6 plain words, no quotes, no trailing punctuation"
    monkeypatch.setattr(gateway_module, "ask_briefly", lambda *_a, **_k: said)
    asked = [{"role": "user", "content": "Make a small bar chart of 3 fruits"}]
    assert gateway_module.Gateway._ask_title(None, "test", asked) == ""
    said = "Title language"
    asked = [{"role": "user", "content": "In which language is this title?"}]
    assert gateway_module.Gateway._ask_title(None, "test", asked) == "Title language"


def test_a_chat_that_begins_with_hi_is_named_when_it_is_about_something(tmp_path, monkeypatch):
    """It was called "Greeting" for good, after a request the first reply had to wait for. With a
    small model it was called "3-6 plain words", because that is what it had been asked for."""
    gw = make_gateway(tmp_path, monkeypatch, 19013)
    asked, titled = [], []
    answers = iter(["3-6 plain words"] * 4 + ["Loud laptop fan"])

    def short_answer(_model, prompt):
        asked.append(prompt)
        return next(answers)

    def reply(**_kwargs):
        yield ("done", {"message": {"role": "assistant", "content": "Hello there."}})

    def say(message):
        gw.run_turn(
            message, lambda kind, d: titled.append(d["title"]) if kind == "chat_titled" else None
        )

    monkeypatch.setattr(gw.engine.client, "short_answer", short_answer)
    monkeypatch.setattr(gw.engine.client, "chat_stream_assembled", reply)
    monkeypatch.setattr(gw, "_bring_in_model", lambda *_a: 0)  # there is no Ollama here
    say("hi")
    say("you there?")
    assert not asked and titled == ["hi"] and gw.session["title"] == "hi"
    say("my laptop fan is loud since yesterday, what can I do?")
    # "3-6 plain words" isn't a name, so it keeps the first words of what it is about.
    words = "my laptop fan is loud since yesterday, what can I do?"
    assert "laptop fan" in asked[0] and titled == ["hi", words]

    # More tries after the replies, with those to go by. No later reply waits for a name.
    def tried():
        until = time.monotonic() + 5
        while gw.beside(gw.session["id"])["naming"]:
            assert time.monotonic() < until
            time.sleep(0.01)
        return len(asked)

    assert tried() == 2 and "Hello there." in asked[1].partition("laptop fan")[2]
    for number in (3, 4, 4, 4):  # and one that never finds a name is left alone
        say("it got louder since I opened this window")
        assert tried() == number

    gw.new_chat()
    say("hello")
    say("my laptop fan is loud since yesterday, what can I do?")
    assert titled == ["hi", words, "hello", words, "Loud laptop fan"]
    assert sessions.load(gw.session["id"])["title"] == "Loud laptop fan"

    gw.new_chat()
    say("hey")
    gw.rename_chat(gw.session["id"], "Mine")
    say("how do heat pumps work when it is cold outside?")
    assert len(asked) == 5 and gw.session["title"] == "Mine"


def test_a_chat_that_begins_with_a_file_is_not_called_by_its_path(tmp_path, monkeypatch):
    """The path the app keeps the file under was in the sidebar: ".cagentic/uploads/3f2a..."."""
    gw = make_gateway(tmp_path, monkeypatch, 19014)
    asked = []

    def reply(**_kwargs):
        yield ("done", {"message": {"role": "assistant", "content": "It is a lease."}})

    monkeypatch.setattr(
        gw.engine.client, "short_answer", lambda _m, prompt: asked.append(prompt) or "Lease terms"
    )
    monkeypatch.setattr(gw.engine.client, "chat_stream_assembled", reply)
    monkeypatch.setattr(gw, "_bring_in_model", lambda *_a: 0)  # there is no Ollama here
    (tmp_path / ".cagentic" / "uploads" / "abc").mkdir(parents=True)
    file = tmp_path / ".cagentic" / "uploads" / "abc" / "my lease.txt"
    file.write_text("The deposit is 900.", encoding="utf-8")
    gw.run_turn('@".cagentic/uploads/abc/my lease.txt"', lambda *_event: None)
    # Nothing was asked yet, so there is nothing to name it after but the file.
    assert gw.session["title"] == "my lease.txt" and not asked
    gw.run_turn("How long before the end do I have to cancel it?", lambda *_event: None)
    assert gw.session["title"] == "Lease terms"
    assert "my lease.txt" in asked[0] and "uploads" not in asked[0]


def test_new_chat_neither_waits_for_a_reply_nor_ends_it(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 19011)
    title_started = threading.Event()
    release_title = threading.Event()
    replies = []

    def slow_title(_model, _prompt):
        title_started.set()
        release_title.wait(5)
        return "Original Chat Title"

    def reply(messages=(), **_kwargs):
        replies.append(messages[-1]["content"])
        yield ("done", {"message": {"role": "assistant", "content": "Done."}})

    old_id = gw.session["id"]
    monkeypatch.setattr(gw.engine.client, "short_answer", slow_title)
    monkeypatch.setattr(gw.engine.client, "chat_stream_assembled", reply)
    monkeypatch.setattr(gw, "_bring_in_model", lambda *_a: 0)  # there is no Ollama here
    turn = threading.Thread(
        target=gw.run_turn, args=("First message of this chat", lambda *_args: None)
    )
    turn.start()
    busy_with = _watch(turn, title_started, 1)
    assert title_started.is_set(), busy_with

    began = time.monotonic()
    current = gw.new_chat()
    assert current["id"] != old_id and time.monotonic() - began < 1
    assert turn.is_alive() and replies == []
    # What was typed is there already, in a chat named after it.
    kept = sessions.load(old_id)
    assert [m["content"] for m in kept["messages"]] == ["First message of this chat"]
    assert kept["title"] == "First message of this chat"

    release_title.set()
    turn.join(5)
    kept = sessions.load(old_id)
    assert [m["content"] for m in kept["messages"]] == ["First message of this chat", "Done."]
    assert kept["title"] == "Original Chat Title"
    assert gw.current_chat()["id"] == current["id"] and not gw.current_chat()["messages"]
    release_title.set()

    # And the stop does not carry over into the next turn.
    gw.run_turn("Second message", lambda *_args: None)
    assert replies == ["First message of this chat", "Second message"]


def test_the_title_asks_ollama_not_to_reason_and_survives_a_refusal(monkeypatch):
    """The title now runs before the reply, so a reasoning model must not spend
    a minute thinking about five words; a model without the switch refuses it."""
    from cagentic import ollama_client
    from cagentic.ollama_client import OllamaClient

    sent = []

    class Reply:
        def __init__(self, status, body):
            self.status_code, self._body, self.text = status, body, str(body)

        def json(self):
            return self._body

    def fake_post(url, json=None, **_kwargs):
        if url.endswith("/api/show"):
            return Reply(404, {})
        sent.append(dict(json))
        if "think" in json:
            return Reply(400, {"error": "registry.ollama.ai/x does not support thinking"})
        return Reply(200, {"message": {"role": "assistant", "content": "Heat pump basics"}})

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    title = Gateway._ask_title(
        OllamaClient("http://127.0.0.1:1"), "x", [{"role": "user", "content": "hi"}]
    )
    assert title == "Heat pump basics"
    assert sent[0]["think"] is False
    assert sent[0]["options"]["num_predict"] == 32
    assert "think" not in sent[1]


def test_context_compact_is_hidden_persistent_and_idempotent(tmp_path, monkeypatch):
    from cagentic.services.compact import SUMMARY_MARKER

    gw = make_gateway(tmp_path, monkeypatch, 19004)
    project = {"kind": "repository", "value": "owner/repo"}
    session_id = gw.new_chat(gw.validate_project(project))["id"]
    original = []
    for index in range(10):
        original.extend(
            [
                {"role": "user", "content": f"request-{index} " + "x" * 500},
                {"role": "assistant", "content": f"answer-{index} " + "y" * 500},
            ]
        )
    gw.engine.load_messages(original)
    gw._save_current()
    monkeypatch.setattr(
        gw,
        "_summarize_compaction",
        lambda _older, _model: "Requirements retained; changed files and errors retained.",
    )

    result, status = gw.compact_context(session_id, project, threshold=0.1)
    assert status == 200
    assert result["after"] < result["before"]
    assert result["usage"]["input"] == result["after"]
    assert all(SUMMARY_MARKER not in m.get("content", "") for m in result["messages"])
    # The person keeps the whole chat; a line shows where the model's own view begins.
    users = [m for m in result["messages"] if m["role"] == "user"]
    assert [m["content"] for m in users] == [m["content"] for m in original if m["role"] == "user"]
    assert sum(1 for m in users if m.get("summary_above")) == 1
    stored = sessions.load(session_id)
    summaries = [
        m
        for m in stored["messages"]
        if m.get("role") == "system" and SUMMARY_MARKER in m.get("content", "")
    ]
    assert len(summaries) == 1

    duplicate, status = gw.compact_context(session_id, project, threshold=0.1)
    assert status == 200
    assert duplicate["before"] == duplicate["after"]
    stored = sessions.load(session_id)
    assert sum(SUMMARY_MARKER in m.get("content", "") for m in stored["messages"]) == 1


def test_context_compact_project_mismatch_and_busy_conflict(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 19005)
    project = {"kind": "repository", "value": "owner/repo"}
    session_id = gw.new_chat(gw.validate_project(project))["id"]
    result, status = gw.compact_context(
        session_id, {"kind": "repository", "value": "owner/other"}, 0.9
    )
    assert status == 409
    assert "does not match" in result["error"]
    gw._turn_lock.acquire()
    try:
        result, status = gw.compact_context(session_id, project, 0.9)
    finally:
        gw._turn_lock.release()
    assert status == 409
    assert "busy" in result["error"]


def test_context_compact_http_contract(tmp_path, monkeypatch):
    gw = make_gateway(tmp_path, monkeypatch, 19006)
    project = {"kind": "repository", "value": "owner/repo"}
    session_id = gw.new_chat(gw.validate_project(project))["id"]
    assert gw.start()
    try:
        status, payload = request(
            gw,
            "/api/context/compact",
            {
                "client": "collama",
                "id": session_id,
                "threshold": 0.9,
                "project": project,
            },
        )
        assert status == 200
        assert payload["id"] == session_id
        assert payload["project"] == project
        assert payload["usage"]["input"] == payload["after"]
    finally:
        gw.stop()


def test_a_body_that_is_not_a_json_object_makes_no_project(tmp_path, monkeypatch):
    # Handlers read fields with .get(). A JSON list, or bytes that aren't UTF-8, counted as a
    # request without any fields, which made an "Untitled Project".
    gw = make_gateway(tmp_path, monkeypatch, 19008)
    assert gw.start()
    try:
        for raw in (b"[1, 2]", b'"text"', b"\xff\xfe{"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{gw.port}/api/projects/create",
                data=raw,
                headers={"X-Cagentic-Token": gw.token, "Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(req)
            assert refused.value.code == 400
        assert request(gw, "/api/projects") == (200, [])
    finally:
        gw.stop()


def test_no_two_projects_have_the_same_name(tmp_path, monkeypatch):
    """They read the same in the sidebar, the search and "Add to project"."""
    gw = make_gateway(tmp_path, monkeypatch, 19009)
    said = "There is already a project called “House move”."
    move = gw.create_project("House move")["project"]["id"]
    thesis = gw.create_project("Thesis")["project"]["id"]
    assert gw.create_project(" house  MOVE ") == {"error": said}
    assert gw.rename_project(thesis, "House move") == {"error": said}
    # What was written in the settings is kept, only the name isn't.
    kept = gw.update_project_config(thesis, "Short answers.", "", "House move")
    assert (kept["name_taken"], kept["project"]["name"]) == (said, "Thesis")
    assert kept["project"]["system_prompt"] == "Short answers."
    # Its own name, written another way, is no other project's.
    assert gw.rename_project(move, "House Move")["project"]["name"] == "House Move"
    assert gw.update_project_config(thesis, "Short.", "", "Thesis")["name_taken"] == ""
    assert sorted(p["name"] for p in gw.list_projects()) == ["House Move", "Thesis"]


def test_a_chat_that_is_gone_is_neither_renamed_nor_moved(tmp_path, monkeypatch):
    """Deleted in another window, and this one said "Moved to Thesis"."""
    gw = make_gateway(tmp_path, monkeypatch, 19010)
    thesis = gw.create_project("Thesis")["project"]["id"]
    chat = {"id": "abc123def456", "title": "Hi", "messages": [{"role": "user", "content": "Hi"}]}
    sessions.save(chat)
    assert "error" not in gw.rename_chat(chat["id"], "A name")
    assert "error" not in gw.add_chat_to_project(thesis, chat["id"])
    gw.delete_chat(chat["id"])
    gone = {"error": gateway_module._CHAT_GONE}
    assert gw.rename_chat(chat["id"], "Another") == gone
    assert gw.add_chat_to_project(thesis, chat["id"]) == gone
    assert [p["chats"] for p in gw.list_projects()] == [[]]


def test_a_project_deleted_while_its_new_name_is_saved_stays_deleted(tmp_path, monkeypatch):
    # The rename had read it before, wrote it after, and it was back in the list.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    project = projects.create("House")["id"]
    reads, go_on = threading.Event(), threading.Event()
    load = projects.load

    def slow_load(project_id):
        found = load(project_id)
        reads.set()
        go_on.wait(5)
        return found

    monkeypatch.setattr(projects, "load", slow_load)
    renames = threading.Thread(target=projects.rename, args=(project, "Garden"))
    renames.start()
    assert reads.wait(5)
    deletes = threading.Thread(target=projects.delete, args=(project,))
    deletes.start()
    deletes.join(0.3)
    go_on.set()
    renames.join(5)
    deletes.join(5)
    assert projects.list_all() == []
