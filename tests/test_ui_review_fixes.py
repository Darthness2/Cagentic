"""The Dec 2026 UI review: things that looked done and were not.

A review of the rendered app found features that silently did nothing (filing the open chat
into a project), state that leaked (a typing cursor after Stop, one draft shared by every
chat), and feedback that was missing or in the wrong place (Enter during a reply, status
lines written into the conversation). Each test here pins one of those so it cannot quietly
come back.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cagentic import gateway as gateway_module
from cagentic import projects, sessions, tool_labels
from cagentic.agent import Agent
from cagentic.engine import Message, normalize_messages_for_api
from cagentic.gateway import GATEWAY_COMMANDS, Gateway
from cagentic.ollama_client import OllamaClient

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")


@pytest.fixture
def gw(tmp_path, monkeypatch) -> Gateway:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    agent = Agent(OllamaClient("http://127.0.0.1:1"), "test", tmp_path / "root")
    return Gateway(agent, {"gateway": {"port": 19521}}, port=19521)


def _function(name: str) -> str:
    """The source of one top-level function in app.js."""
    start = _JS.index(f"function {name}(")
    end = _JS.index("\nfunction ", start + 1)
    return _JS[start:end]


# -- projects -----------------------------------------------------------------


def test_filing_the_open_chat_survives_the_next_flush(gw) -> None:
    # The open chat is held in memory and written back on every list or switch. Filing it
    # used to update only the stored copy, so the very next flush undid it.
    project = projects.create("Thesis")
    gw.engine.messages.append({"role": "user", "content": "hello"})
    gw._save_current()
    chat_id = gw.session["id"]

    result = gw.add_chat_to_project(project["id"], chat_id)

    assert gw.session["project_id"] == project["id"]
    listed = {c["id"]: c for c in result["chats"]}
    assert listed[chat_id]["project_id"] == project["id"]
    gw.list_chats()  # another flush
    assert (sessions.load(chat_id) or {}).get("project_id") == project["id"]


def test_taking_the_open_chat_out_of_a_project_survives_too(gw) -> None:
    project = projects.create("Thesis")
    gw.engine.messages.append({"role": "user", "content": "hello"})
    gw._save_current()
    chat_id = gw.session["id"]
    gw.add_chat_to_project(project["id"], chat_id)

    gw.remove_chat_from_project(project["id"], chat_id)
    gw.list_chats()

    assert not gw.session.get("project_id")
    assert not (sessions.load(chat_id) or {}).get("project_id")


def test_a_filed_chat_can_be_seen_and_taken_back_out() -> None:
    # The project it went into opens, and the menu offers the way back.
    picker = _function("showProjectPicker")
    assert "state._openProjects.add(p.id)" in picker
    assert "'/api/projects/remove_chat'" in _JS
    assert "Remove from project" in _function("chatMenuItemsHTML")
    # A chat whose project was deleted goes back under Chats rather than nowhere.
    assert "!c.project_id||!projChats[c.project_id]" in _JS


def test_moving_a_chat_takes_it_out_of_the_project_it_was_in(gw) -> None:
    # A chat is in one project. Moving it used to leave it in the old project's list too,
    # so that project went on counting a chat it no longer held.
    first, second = projects.create("Thesis"), projects.create("Taxes")
    gw.engine.messages.append({"role": "user", "content": "hello"})
    gw._save_current()
    chat_id = gw.session["id"]
    gw.add_chat_to_project(first["id"], chat_id)

    result = gw.add_chat_to_project(second["id"], chat_id)

    counts = {p["id"]: p["chat_count"] for p in result["projects"]}
    assert counts == {first["id"]: 0, second["id"]: 1}


def test_filing_into_a_project_that_is_gone_is_refused(gw) -> None:
    # It used to stamp the chat with the dead id, and the chat dropped out of its group.
    gw.engine.messages.append({"role": "user", "content": "hello"})
    gw._save_current()
    result = gw.add_chat_to_project("no-such-project", gw.session["id"])
    assert "error" in result
    assert not gw.session.get("project_id")


def test_new_project_from_add_to_project_files_the_chat() -> None:
    # "New project" in the Add to project dialog made an empty project and left the chat
    # where it was; and the group it opened was the list's last, which is the oldest.
    assert "showNewProjectModal(chatId)" in _JS[_JS.index("$('#projectModalNewBtn').onclick") :]
    create = _JS[_JS.index("$('#newProjectOk').onclick") :]
    create = create[: create.index("\n};")]
    assert "'/api/projects/add_chat'" in create
    assert "r.projects[r.projects.length-1]" not in create
    assert "state._openProjects.add(made.id)" in create


# -- stopping a reply ---------------------------------------------------------


def test_a_stopped_reply_is_kept(gw, monkeypatch) -> None:
    # The engine records a reply only when its stream completes. Stop used to leave the
    # user's message with nothing after it: the half-written answer was gone on reload and
    # the next message was merged into the first by context collapse.
    def fake_submit(message, display_prompt=None):
        gw.engine.messages.append({"role": "user", "content": message})
        yield Message("delta", {"text": "Half an "})
        yield Message("delta", {"text": "answer"})
        yield Message("delta", {"text": " that is never sent"})

    monkeypatch.setattr(gw.engine, "submit_message", fake_submit)
    seen: list[str] = []

    def emit(kind: str, data: dict) -> None:
        if kind == "delta":
            seen.append(data["text"])
            if len(seen) == 3:
                raise gateway_module._ClientGone()

    with pytest.raises(gateway_module._ClientGone):
        gw.run_turn("write something long", emit)

    kept = gw.engine.messages[-1]
    assert (kept["role"], kept["content"]) == ("assistant", "Half an answer that is never sent")
    stored = sessions.load(gw.session["id"]) or {}
    assert stored["messages"][-1]["role"] == "assistant"


def test_the_chat_keeps_why_a_reply_ended_and_the_model_never_reads_it(gw, monkeypatch) -> None:
    # An error and "Stopped." were drawn from the stream and lived only in the open page, so a
    # chat opened again ended on a question nobody had answered.
    def fake_submit(message, display_prompt=None):
        gw.engine.messages.append({"role": "user", "content": message})
        yield Message("delta", {"text": "Half"})
        yield Message("error", {"text": "the model crashed"})

    monkeypatch.setattr(gw.engine, "submit_message", fake_submit)
    gw.run_turn("hi", lambda *_: None)

    shown = gw.render_messages((sessions.load(gw.session["id"]) or {})["messages"])
    assert [m["role"] for m in shown] == ["user", "assistant"]
    assert shown[-1]["content"] == "Half"
    assert shown[-1]["notes"] == [{"kind": "error", "text": "the model crashed"}]
    sent = normalize_messages_for_api(gw.engine.messages)
    assert "crashed" not in str(sent) and all("_notes" not in m for m in sent)

    def stopped_submit(message, display_prompt=None):
        gw.engine.messages.append({"role": "user", "content": message})
        yield Message("delta", {"text": "Half"})
        gw.abort_generation()

    monkeypatch.setattr(gw.engine, "submit_message", stopped_submit)
    gw.run_turn("again", lambda *_: None)
    assert gw.render_messages(gw.engine.messages)[-1]["notes"][-1]["text"] == "Stopped."


def test_a_reply_stopped_after_a_tool_ran_keeps_its_last_words(gw) -> None:
    # Only a reply that had used no tool was kept: after one, what was on screen was gone.
    gw.engine.messages.extend(
        [
            {"role": "user", "content": "read it"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "name": "read_file", "content": "one"},
        ]
    )
    partial = gateway_module._PartialReply()
    partial.note(Message("delta", {"text": "The file says"}))
    partial.keep(gw.engine.messages)
    assert gw.engine.messages[-1] == {"role": "assistant", "content": "The file says"}


def test_a_file_keeps_its_name_when_the_chat_is_opened_again(gw) -> None:
    # The name on disk is made safe: "Ödev taslağı.txt" came back as "_dev_tasla__.txt".
    saved, _status = gw.save_upload("Ödev taslağı.txt", "aGk=")
    gw.engine.messages.append({"role": "user", "content": f"look @{saved['path']}"})
    (shown,) = gw.render_messages(gw.engine.messages)
    assert [(a["name"], a["size"]) for a in shown["attachments"]] == [("Ödev taslağı.txt", 2)]


def test_opening_another_chat_stops_a_streaming_reply_at_once(gw) -> None:
    # Switching chats asks the turn to stop and waits for it, but the engine only looked at
    # the request between tool calls: a long answer streamed on to its end while the app sat
    # on the old chat for up to 15 seconds. The stream is closed and what arrived is kept.
    closed: list[bool] = []

    class StreamingClient:
        def chat_stream_assembled(self, model=None, messages=(), **_k):
            try:
                for i in range(1000):
                    yield ("delta", f"word{i} ")
            finally:
                closed.append(True)

    gw.engine.client = StreamingClient()
    gw.engine.stream = True
    gw.engine.learning = False
    seen: list[str] = []

    def emit(kind: str, data: dict) -> None:
        if kind == "delta":
            seen.append(data["text"])
            if len(seen) == 3:
                gw.engine._abort_turn = True  # what _interrupt_turn does

    gw.run_turn("write something long", emit)

    assert len(seen) == 3
    assert closed == [True]
    assert gw.engine.messages[-1] == {"role": "assistant", "content": "word0 word1 word2"}


def test_a_stop_between_a_tool_call_and_its_result_is_left_alone(gw) -> None:
    # Every tool call needs exactly one result; appending prose after an unanswered call
    # would break that pairing, so only a turn still ending on the user's message is touched.
    gw.engine.messages.extend(
        [
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        ]
    )
    before = list(gw.engine.messages)
    partial = gateway_module._PartialReply()
    partial.note(Message("delta", {"text": "partial text"}))
    partial.keep(gw.engine.messages)
    assert gw.engine.messages == before
    gw.engine.messages[:] = [{"role": "user", "content": "hi"}]
    blank = gateway_module._PartialReply()
    blank.note(Message("delta", {"text": "   "}))
    blank.keep(gw.engine.messages)
    assert len(gw.engine.messages) == 1


def test_a_reply_stopped_while_the_model_was_thinking_keeps_the_thoughts(gw) -> None:
    gw.engine.messages.append({"role": "user", "content": "hi"})
    partial = gateway_module._PartialReply()
    partial.note(Message("context", {}))
    partial.note(Message("thinking", {"text": "Let me ", "delta": True}))
    partial.note(Message("thinking", {"text": "see", "delta": True}))
    partial.keep(gw.engine.messages)
    saved = gw.engine.messages[-1]
    assert (saved["role"], saved["content"], saved["thinking"]) == ("assistant", "", "Let me see")


def test_stop_settles_the_live_reply_and_escape_closes_dialogs_first() -> None:
    assert "settleLiveBody();" in _function("abortGeneration")
    keys = _JS[_JS.index("if(e.key==='Escape'){") :]
    keys = keys[: keys.index("// ---- SETTINGS")]
    # Stop is the last resort, after every dialog and menu has had its turn.
    assert keys.index("closeSettings()") < keys.index("abortGeneration()")
    assert keys.index("closePalette()") < keys.index("abortGeneration()")


def test_a_finished_tool_says_used_and_is_named_in_plain_words() -> None:
    # Live tool rows dropped the label the engine sends, so they read "read_file" until a
    # reload, and the group heading kept saying "Using 1 tool…" after the tool was done.
    assert "addToolRow(d);" in _function("handle") and "t.label" in _function("addToolRow")
    finish = _function("finishToolRow")
    assert "tool.label" in finish and "syncToolActivity(" in finish


def test_a_stopped_turn_closes_its_approval_card_and_running_tools() -> None:
    # After Stop the gateway has already answered "no", but the card kept live Approve
    # buttons (Enter still pointed at one) and the tool row said "Running…" for good.
    assert "settleStaleTurnUI();" in _function("finishTurn")
    # The card belongs to its tool row and goes with it (tests/e2e/test_transcript.py).
    assert "finishToolRow(row,{})" in _function("settleStaleTurnUI")
    assert "closeCard(row,t);" in _function("finishToolRow")
    # An answered question has to count as decided, or it would be closed as unanswered.
    assert "box.classList.add('decided');" in _function("showQuestion")


# -- small things that looked broken ------------------------------------------


def test_attachment_previews_are_allowed_by_the_page_policy() -> None:
    assert "URL.createObjectURL(file)" in _JS
    assert "blob:" in gateway_module._Handler._CSP.split("img-src")[1].split(";")[0]


def test_the_model_menu_highlight_is_not_the_streaming_caret() -> None:
    assert "classList.toggle('is-marked'" in _function("modelMenuMark")
    assert ".mm-item.is-marked" in _CSS and ".mm-item.cursor" not in _CSS


def test_copying_code_keeps_the_buttons_icon() -> None:
    flash = _function("flashBtn")
    assert "btn.textContent=" not in flash
    assert "<span>Copy</span></button>" in _function("_codeBlockHTML")


def test_copying_a_reply_copies_its_markdown() -> None:
    assert "row._rawParts" in _function("replyText")
    assert "replyText(row)" in _function("wireReplyActions")
    assert "_rawParts" in _function("settleLiveBody")


def test_the_sidebar_comes_before_the_conversation_in_tab_order() -> None:
    assert _HTML.index('class="skip-link"') < _HTML.index('id="sessionsPanel"')
    assert _HTML.index('id="sessionsPanel"') < _HTML.index('id="app"')


# -- drafts and the queue -----------------------------------------------------


def test_each_chat_keeps_its_own_draft() -> None:
    assert "switchDraft(cur);" in _function("setCurrent")
    assert "localStorage.setItem(DRAFTS_KEY" in _function("saveDraft")
    assert "window.addEventListener('pagehide',saveDraft)" in _JS


def test_enter_during_a_reply_queues_the_message() -> None:
    submit = _function("submit")
    assert "if(state.busy){" in submit and "queueMessage()" in submit
    finish = _function("finishTurn")
    # Sent only after a reply that completed; handed back after a stop or a failure.
    assert "unqueue(!announce)" in finish
    assert 'id="queuedNote"' in _HTML and 'id="queuedCancel"' in _HTML


# -- saying things in the right place -----------------------------------------


def test_app_status_is_a_toast_not_a_line_in_the_conversation() -> None:
    assert "function toast(text,isErr" in _JS
    assert "toast('Now using '" in _function("switchModel")
    assert "addNote('Model switched" not in _JS
    assert ".mb-toast.app-toast" in _CSS


def test_confirmations_name_what_they_delete() -> None:
    assert "opts.title" in _function("showConfirm")
    assert "Delete this chat?" not in _JS and "Delete this project?" not in _JS
    assert "ok:'Delete chat'" in _function("confirmDeleteChat")


def test_the_header_menu_is_about_the_open_chat() -> None:
    menu = _HTML[_HTML.index('id="headerMenu"') : _HTML.index("</header>")]
    for item in ("hmRename", "hmProject", "hmCopy", "hmDelete", "voiceOutBtn"):
        assert f'id="{item}"' in menu
    # App-wide things live in the sidebar and the palette, not on a chat's own menu.
    assert "themeBtn" not in menu and "configBtn" not in menu


def test_sidebar_rows_answer_a_right_click() -> None:
    assert "$('#sessionList').addEventListener('contextmenu'" in _JS


def test_commands_are_described_for_the_person_reading_the_menu() -> None:
    for _name, _args, hint in GATEWAY_COMMANDS:
        assert hint[0].isupper(), hint
    assert ".slash-item, .slash-item .slash-hint { font-family: var(--ui); }" in _CSS


def test_an_approval_prompt_says_what_it_is_asking_in_plain_words() -> None:
    assert tool_labels.permission_label("run_bash") == "Run a command"
    assert tool_labels.permission_label("edit_file") == "Edit a file"
    # A tool nobody listed (an MCP server's, say) still reads as words.
    assert tool_labels.permission_label("calendar_sync") == "Sync calendar"
    assert tool_labels.permission_label("goal_delete") == "Delete a goal"
    # Nothing asks permission for what it says it has already done.
    done = {label.split()[0] for label, _ in tool_labels._LABELS.values()} - {"Read", "Set"}
    for name in tool_labels._LABELS:
        assert tool_labels.permission_label(name).split()[0] not in done, name
    assert tool_labels.permission_label("") == "Use a tool"
    prompt = _function("showPermission")
    assert "d.label" in prompt and "btns.querySelector('.yes').focus(" in prompt
    assert "if(e.key==='Escape')" in prompt


def test_the_permission_event_carries_the_label_and_keeps_the_tool_id() -> None:
    source = (_ROOT / "cagentic" / "gateway.py").read_text(encoding="utf-8")
    resolve = source[source.index("def _resolve(") :]
    resolve = resolve[: resolve.index('emit("permission", payload)')]
    assert 'payload["label"] = permission_label(name)' in resolve
    assert '"tool": name' in resolve  # the extension reads this field


def test_reply_actions_wait_for_the_reply() -> None:
    assert "live.row.classList.add('live')" in _function("ensureLiveAssistant")
    assert ".msg-row.assistant.live .msg-actions.reply { display: none; }" in _CSS


def test_new_motion_is_css_so_reduced_motion_covers_it() -> None:
    assert "@keyframes menuIn" in _CSS
    assert ':root[data-motion="reduce"] *' in _CSS
    # Nothing animates from script.
    assert ".animate(" not in _JS and "requestAnimationFrame(step" not in _JS


# -- memory and skills (added with PR 25) -------------------------------------


def test_a_forgotten_memory_can_be_put_back(gw) -> None:
    from cagentic import memory

    saved, _ = memory.remember("Prefers tabs over spaces", "preference")
    item = next(m for m in gw.memory_overview()["memories"] if m["id"] == saved.id)
    assert gw.memory_forget({"id": saved.id})["ok"]
    assert not gw.memory_overview()["memories"]
    # Undo sends back exactly what the row showed.
    restored = gw.memory_restore({k: item[k] for k in ("text", "kind", "folder", "source")})
    assert restored["ok"]
    [back] = restored["memories"]
    assert (back["text"], back["kind"], back["source"]) == (
        "Prefers tabs over spaces",
        item["kind"],
        item["source"],
    )


def test_restoring_still_refuses_a_secret(gw) -> None:
    result = gw.memory_restore({"text": "My password is hunter2hunter2", "kind": "about"})
    assert "error" in result
    assert not gw.memory_overview()["memories"]


def test_settings_can_show_a_learned_skills_steps(gw) -> None:
    from cagentic import skills

    skills.save_skill(
        "tidy-downloads",
        "Sort the Downloads folder by file type",
        "1. List the folder.\n2. Make one subfolder per type.\n3. Move each file into its folder.",
    )
    [skill] = gw.memory_overview()["skills"]
    assert skill["steps"].startswith("1. List the folder.")
    assert "---" not in skill["steps"]


def test_forgetting_is_one_click_with_undo_and_removing_a_skill_asks() -> None:
    assert "/api/memory/restore" in _JS
    assert "label:'Undo'" in _JS
    assert "title:'Remove the skill" in _JS
    # The old Forget all passed no title, so the dialog read "Are you sure?".
    assert "title:'Forget all '" in _JS


def test_a_saved_memory_shows_in_the_reply_with_a_way_to_the_list() -> None:
    chip = _function("memoryChipOf")
    assert "Memory updated" in chip and "Skill saved" in chip
    assert "memoryChipOf" in _function("finishToolRow")
    assert "openSettings('personalization',{focus:'#stMemTitle'})" in _function("finishToolRow")


def test_memory_motion_follows_the_in_app_reduce_motion_setting() -> None:
    assert "dataset.motion!=='reduce'" in _function("motionOK")
    assert "motionOK()" in _function("stMemLeave")
