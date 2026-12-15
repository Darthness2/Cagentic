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
from cagentic.engine import Message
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

    assert gw.engine.messages[-1] == {
        "role": "assistant",
        "content": "Half an answer that is never sent",
    }
    stored = sessions.load(gw.session["id"]) or {}
    assert stored["messages"][-1]["role"] == "assistant"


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
    gw._keep_stopped_reply("partial text")
    assert gw.engine.messages == before
    gw.engine.messages[:] = [{"role": "user", "content": "hi"}]
    gw._keep_stopped_reply("   ")
    assert len(gw.engine.messages) == 1


def test_stop_settles_the_live_reply_and_escape_closes_dialogs_first() -> None:
    assert "settleLiveBody(false);" in _function("abortGeneration")
    keys = _JS[_JS.index("if(e.key==='Escape'){") :]
    keys = keys[: keys.index("// ---- SETTINGS")]
    # Stop is the last resort, after every dialog and menu has had its turn.
    assert keys.index("closeSettings()") < keys.index("abortGeneration()")
    assert keys.index("closePalette()") < keys.index("abortGeneration()")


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
    assert "row._rawParts" in _function("wireReplyActions")
    assert "addAssistant(html,pendingTools.concat(tools),m.content)" in _JS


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
    assert "function toast(text,isErr)" in _JS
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
    assert tool_labels.permission_label("calendar_sync") == "Use calendar sync"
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
