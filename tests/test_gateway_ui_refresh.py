"""Regression guards for the responsive gateway workspace refresh."""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_ASSETS = _ROOT / "cagentic" / "gateway_assets"
_HTML = (_ASSETS / "index.html").read_text(encoding="utf-8")
_CSS = (_ASSETS / "app.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "app.js").read_text(encoding="utf-8")


def test_rich_outputs_use_a_responsive_accessible_workspace() -> None:
    assert '<aside id="workspacePane"' in _HTML
    assert 'aria-labelledby="workspaceTitle"' in _HTML
    assert "body.workspace-open #app" in _CSS
    assert "@media (max-width: 767px)" in _CSS
    assert "workspaceOverlay" in _JS
    assert "app.inert=dialogOpen||drawerOpen||workspaceOverlay" in _JS
    assert "ownedFocus=win.contains(document.activeElement)" in _JS
    assert "visible.length>0&&!(mobileSheet&&state.busy)" in _JS
    assert "pane.setAttribute('role',mobileSheet?'dialog':'region')" in _JS


def test_compact_header_menu_exposes_state_and_keyboard_navigation() -> None:
    assert 'id="headerMenu" role="menu"' in _HTML
    # The theme row left this menu in the Dec 2026 review (it cycled the theme blindly and
    # belonged to Settings); the menu's one stateful row is now read-aloud, with a tick.
    assert 'id="themeState"' not in _HTML
    assert 'id="voiceOutBtn" type="button" role="menuitemcheckbox" aria-checked="false"' in _HTML
    assert "e.key==='ArrowDown'||e.key==='ArrowUp'" in _JS
    assert "closeHeaderMenu(true)" in _JS


def test_connection_and_settings_failures_are_visible() -> None:
    assert 'id="gatewayStatusText">Connecting' in _HTML
    assert 'id="settingsStatus"' in _HTML
    assert "setConnectionState('offline'" in _JS
    assert "showBootState('error',e)" in _JS
    assert "Settings could not be saved" in _JS


def test_streaming_markdown_is_painted_on_a_timer_not_per_delta() -> None:
    """Repainting per delta re-parses the whole answer for every token.

    This used to coalesce onto an animation frame, which still meant a full
    re-parse and re-insert 60 times a second; on a long reply the frames overran
    their budget and the text advanced in lurches. It is now paced instead, so
    what matters is that the schedule is still coalesced and still cancellable.
    """
    assert "const LIVE_PAINT_MS=" in _JS
    assert "if(_liveRenderFrame) return;" in _JS
    assert "clearTimeout(_liveRenderFrame)" in _JS
    # A delta must never paint synchronously.
    assert "scheduleLiveBody();" in _JS


def test_voice_input_never_sends_without_review() -> None:
    result_handler = _JS[_JS.index("recog.onresult") : _JS.index("function toggleMic")]
    assert "input.value=left+before+txt.trim()+after+right" in result_handler
    assert "input.focus()" in result_handler
    assert "submit()" not in result_handler
    assert "send(" not in result_handler
    assert "text.slice(0,600)" not in _JS
    assert "const chunks=[]" in _JS


def test_user_facing_messages_hide_internal_upload_paths() -> None:
    assert "function _splitUserPayload" in _JS
    assert "user-attachment-name" in _JS
    assert "displayText" in _JS
    assert "r._attachments=parsed.attachments" in _JS
    assert "newRaw=withMentions(newText," in _JS


def test_streams_require_a_terminal_event_and_keep_handler_failures_visible() -> None:
    # Without its last event a reply isn't over: the page asks for the rest of it.
    assert "if(chunk.done) throw new Error('The connection was cut.')" in _JS
    assert "if(event.kind==='end'){" in _JS
    assert "onEvent(event);" in _JS
    assert "try{onEvent" not in _JS
    # Only a step that starts over drops what it had shown; other warnings leave the reply alone.
    assert "if(d.restart){ live.retrying=true;" in _JS
    assert "out={ok:true,errorText:'',refused:false,undone:false}" in _JS


def test_boot_gates_conversation_actions_and_restores_unsent_drafts() -> None:
    assert "bootReady: false" in _JS
    # send() is the gate: nothing leaves before boot or during a turn. submit() no longer
    # returns while busy, because Enter during a reply now queues the message instead.
    assert "if(state.busy||!state.bootReady) return;" in _JS
    assert "if(!state.bootReady) return;" in _JS
    assert "restoreComposerDraft(text,presentation)" in _JS
    assert "Your message was not sent. It is back in the box." in _JS


def test_new_chat_is_serialized_and_stops_nothing() -> None:
    assert "creatingChat: false" in _JS
    assert "if(!state.bootReady||state.creatingChat) return" in _JS
    # It ended the reply in the chat that was open, and waited for that.
    for opens in ("newChat()", "loadChat(id)", "deleteChat(id)", "setCurrent(cur)"):
        body = _JS[_JS.index(f"function {opens}") :]
        assert "abort" not in body[: body.index("\n}\n")]


def test_rejected_busy_send_restores_the_draft_and_optimistic_bubble() -> None:
    send = _JS[_JS.index("async function send(") : _JS.index("// ---- ATTACHMENTS")]
    assert "no=await res.json()" in send
    assert "removeOptimisticTurn(optimistic); restoreComposerDraft(text,presentation)" in send
    assert "Your message was not sent. It is back in the box." in send
    # Another window's reply is what it has to wait for: then it waits above the box.
    assert "if(no.code==='busy'" in send
    assert "if(outcome.refused)" in send
    assert "await reconcileCurrent" in send


def test_regenerate_preserves_the_live_thinking_indicator() -> None:
    stream_edit = _JS[_JS.index("async function streamEdit") : _JS.index("function editMsg")]
    assert "const thinking=live.thinking" in stream_edit
    assert "truncateAfter(target,false)" in stream_edit
    assert "getThread().appendChild(thinking)" in stream_edit
    assert stream_edit.index("truncateAfter(target,false)") < stream_edit.index(
        "getThread().appendChild(thinking)"
    )


def test_user_message_toolbar_only_offers_copy_and_edit() -> None:
    toolbar = _JS[_JS.index("const MSG_ACTIONS_HTML") : _JS.index("const REPLY_ACTIONS_HTML")]
    assert 'data-act="copy"' in toolbar
    assert 'data-act="edit"' in toolbar
    assert 'data-act="resend"' not in toolbar
    assert 'data-act="delete"' not in toolbar


def test_composer_accepts_the_next_draft_while_a_response_streams() -> None:
    composer = _JS[_JS.index("function syncComposerState") : _JS.index("function setBusy")]
    assert "input.disabled=!state.bootReady" in composer
    assert "input.disabled=state.busy" not in composer
    # A next message can be sent too, with files: it waits above the box (test_using_a_model.py).
    assert "sendBtn.disabled=state.busy" not in composer
    assert "$('#attachBtn').disabled=!state.bootReady" in composer
    assert "$('#micBtn').disabled=state.busy" in composer


def test_tool_activity_is_nested_inside_the_assistant_response() -> None:
    assistant = _JS[_JS.index("function addAssistant") : _JS.index("function wireReplyActions")]
    assert 'class="assistant-content"' in assistant
    # Its steps stand between the texts they happened between (tests/e2e/test_transcript.py).
    here = _JS[_JS.index("function activityHere") : _JS.index("// A long path is cut")]
    assert "box.className='tool-activity hidden'" in here and "return addPart(box)" in here
    assert "function syncToolActivity" in _JS
    sync = _JS[_JS.index("function syncToolActivity") : _JS.index("function addToolRow")]
    assert ".open=pending" not in sync
    assert ".tool-activity" in _CSS
    assert ".tool-list" in _CSS


def test_the_line_about_a_reply_sits_with_its_actions() -> None:
    """One quiet row under an answer (copy, regenerate, which model, how fast), not two."""
    done = _JS[_JS.index("} else if(k==='done')") : _JS.index("// Clipboard helper")]
    assert "placeStats(live.row,stats)" in done
    place = _JS[_JS.index("function placeStats") : _JS.index("function handle(ev)")]
    assert "querySelector('.msg-actions.reply')" in place and "actions.append(stats)" in place


def test_context_usage_is_a_meter_rather_than_a_transcript_note() -> None:
    """It used to arrive as an `info` line reading "sending ~N tokens to <model>".

    Every front end then had to recognise that wording to keep it out of the conversation — the
    terminal printed it, and the web page and the phone each pattern-matched the string. It is a
    measurement now, and what it feeds is the context meter.
    """
    handler = _JS[_JS.index("function handle(ev)") : _JS.index("function removeOptimisticTurn")]
    assert "k==='context'" in handler
    assert "showContextMeter(" in handler
    # The matching that went with the prose form is gone. (The wording still appears in a
    # comment explaining what this replaced, which is why this looks for the pattern rather
    # than the words.)
    assert "/^sending ~" not in _JS
    assert "internalTokenNote" not in _JS


def test_the_context_meter_only_colours_when_it_matters() -> None:
    # A permanently amber meter stops meaning anything.
    assert "ctx-warn" in _CSS and "ctx-hot" in _CSS
    assert "share>=0.75" in _JS
    assert "share>=0.9" in _JS


def test_touch_layouts_keep_controls_at_least_44_pixels() -> None:
    coarse = "".join(
        part.split("\n}\n", 1)[0] for part in _CSS.split("@media (pointer: coarse) {")[1:]
    )
    assert ".icon-btn" in coarse
    assert ".hud-win-close" in coarse
    assert "min-width: 44px; min-height: 44px" in coarse
    assert "--row-h: 44px" in coarse  # chats, projects and their headings
    # A narrow window is not a finger: the smallest one showed the fewest, tallest rows.
    narrow = _CSS.split("@media (max-width: 900px) {")[1:]
    assert not any("44px" in part.split("\n}\n", 1)[0] for part in narrow)


def test_explicit_themes_control_native_widgets_and_danger_contrast() -> None:
    assert ':root[data-theme="light"] { color-scheme: light; }' in _CSS
    assert ':root[data-theme="dark"] { color-scheme: dark; }' in _CSS
    assert "--on-hot:   #000000;" in _CSS
    assert "background: var(--hot); color: var(--on-hot)" in _CSS


def test_no_fractional_or_integer_font_size_is_below_twelve_pixels() -> None:
    sizes = [float(value) for value in re.findall(r"font(?:-size)?:\s*([\d.]+)px", _CSS)]
    assert all(size >= 12 for size in sizes), sizes


def test_no_function_of_the_page_is_there_twice() -> None:
    # The later one wins without a word: two branches each brought an `openCard`, and no chart was
    # drawn any more.
    names = re.findall(r"^(?:async )?function\*? ([\w$]+)", _JS, re.M)
    assert len(names) > 500
    assert {name for name in names if names.count(name) > 1} == set()
