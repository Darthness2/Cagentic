"""Settings, driven in a real browser: what the controls do between a click and "Saved".

The gateway's side of a setting is covered by tests/test_settings_system.py. These are the
faults only the page can have: a slow answer undoing a newer change, focus lost after a
save, text thrown away because saving failed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import memory, skills  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

from .test_browser_smoke import ScriptedClient, send  # noqa: E402

PORT = 18985


@pytest.fixture()
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    gateway = Gateway(agent, {"gateway": {"port": PORT}}, port=PORT)
    assert gateway.start()
    try:
        yield gateway
    finally:
        gateway.stop()


@pytest.fixture()
def pg(gw):
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{gw.port}/")
        page.wait_for_selector("#input")
        until(lambda: page.evaluate("state.bootReady"))
        yield page
        browser.close()


def until(check, seconds: float = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("it never happened")


def test_a_slow_answer_does_not_undo_a_newer_change(gw, pg, monkeypatch):
    # Two switches flipped in a row: the first save's answer came last, was from before the
    # second change, and flipped that switch back on screen although it was saved.
    real, calls = gw.update_settings, []

    def slow_first(data):
        calls.append(data)
        first, answer = len(calls) == 1, real(data)
        if first:
            time.sleep(0.8)
        return answer

    monkeypatch.setattr(gw, "update_settings", slow_first)
    pg.evaluate("openSettings('tools')")
    time.sleep(0.3)
    before = pg.is_checked("#tg-git"), pg.is_checked("#tg-shell")
    pg.eval_on_selector("#tg-git", "e=>e.click()")
    time.sleep(0.15)
    pg.eval_on_selector("#tg-shell", "e=>e.click()")
    time.sleep(1.6)
    assert (pg.is_checked("#tg-git"), pg.is_checked("#tg-shell")) == (not before[0], not before[1])


def test_the_keyboard_stays_on_the_switch_it_just_used(pg):
    # The list was drawn again after every save, so focus fell to the page behind the dialog.
    pg.evaluate("openSettings('tools')")
    pg.focus("#tg-web")
    pg.keyboard.press("Space")
    pg.wait_for_selector("#settingsStatus:has-text('Saved')", timeout=5000)
    assert pg.evaluate("document.activeElement.id") == "tg-web"
    # Shift+Tab from the first control wraps to the last one instead of leaving the dialog.
    pg.focus("#stTab-tools")
    pg.keyboard.press("Shift+Tab")
    assert pg.evaluate("$('#settingsModal').contains(document.activeElement)")


def test_selecting_text_and_letting_go_outside_keeps_settings_open(pg):
    pg.evaluate("openSettings('general')")
    box = pg.locator("#setName").bounding_box()
    pg.mouse.move(box["x"] + box["width"] - 6, box["y"] + box["height"] / 2)
    pg.mouse.down()
    pg.mouse.move(8, 300)
    pg.mouse.up()
    assert pg.is_visible("#settingsModal")
    pg.mouse.click(8, 300)
    until(lambda: pg.is_hidden("#settingsModal"))


def test_instructions_that_could_not_be_saved_are_kept(gw, pg):
    pg.evaluate("openSettings('personalization')")
    time.sleep(0.3)
    pg.route(
        "**/api/settings", lambda r: r.abort() if r.request.method == "POST" else r.continue_()
    )
    pg.fill("#setSysPrompt", "Answer in Dutch.")
    pg.keyboard.press("Escape")
    # The dialog is closed by the time it fails, so the page says it.
    pg.wait_for_selector("#appToast.show:has-text('not saved')", timeout=5000)
    pg.unroute("**/api/settings")
    pg.evaluate("openSettings('personalization')")
    assert pg.input_value("#setSysPrompt") == "Answer in Dutch."
    pg.keyboard.press("Escape")
    until(lambda: gw.get_settings()["system_prompt"] == "Answer in Dutch.")


def test_instructions_that_are_too_long_say_they_were_cut(pg):
    pg.evaluate("openSettings('personalization')")
    pg.focus("#setSysPrompt")
    pg.evaluate("document.execCommand('insertText',false,'word '.repeat(2000))")
    assert len(pg.input_value("#setSysPrompt")) == 8000
    assert "cut off" in pg.inner_text("#sysPromptCount")


def test_a_tab_from_before_a_restart_says_to_reload(gw, pg):
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector('[data-setting="response_style"] [data-value="concise"]')
    # What a restart of the app does to a tab that stays open: a new key.
    gw.token = "a-new-key"
    pg.click('[data-setting="response_style"] [data-value="concise"]')
    until(lambda: "Reload the page" in pg.inner_text("#settingsStatus"))
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate("openSettings('personalization')")
    pg.click('[data-setting="response_style"] [data-value="concise"]')
    until(lambda: gw.get_settings()["response_style"] == "concise")


def test_a_page_that_can_not_open_says_why_and_how_to_go_on(gw, pg, monkeypatch):
    # "Could not open the workspace. Check that the local gateway is running" was all of it, and
    # after a restart of the app "Try again" went on failing for as long as it was pressed.
    def full():
        raise gateway_module._Refused(500, "Your disk is full.")

    with monkeypatch.context() as patch:
        patch.setattr(gw, "bootstrap", full)
        pg.evaluate("boot()")
        pg.wait_for_selector(".boot-state.error:has-text('Your disk is full.')", timeout=5000)
    pg.click(".boot-retry:has-text('Try again')")
    until(lambda: pg.evaluate("state.bootReady"))

    gw.token = "a-new-key"  # what a restart does to a tab that stays open
    pg.evaluate("boot()")
    pg.click(".boot-retry:has-text('Reload')")
    until(lambda: pg.evaluate("typeof state==='object'&&state.bootReady"))
    assert pg.query_selector(".boot-state") is None


def test_after_erasing_everything_settings_lists_nothing(gw, pg):
    memory.remember("Sam has a cat named Miso")
    send(pg, "hi there")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector("#stMemList:has-text('Miso')", timeout=5000)
    pg.click("#stTab-data")
    pg.click("#stEraseAll")
    pg.click("#confirmOk")
    pg.wait_for_selector("#settingsStatus:has-text('All data erased')", timeout=5000)
    pg.click("#stTab-personalization")
    pg.wait_for_selector("#stMemList:has-text('Nothing yet')", timeout=5000)
    assert "Miso" not in pg.inner_text("#stMemList")


def test_a_refused_memory_edit_keeps_what_was_typed(gw, pg):
    memory.remember("Sam has a dog named Rex")
    pg.evaluate("openSettings('personalization')")
    pg.click("#stMemList [data-act='edit']")
    typed = "Sam's key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    pg.fill("#stMemList input", typed)
    pg.press("#stMemList input", "Enter")
    pg.wait_for_selector("#appToast.show:has-text('Secrets are never saved')", timeout=5000)
    assert pg.input_value("#stMemList input") == typed
    pg.press("#stMemList input", "Escape")
    pg.wait_for_selector("#stMemList:has-text('named Rex')", timeout=5000)
    assert pg.is_visible("#settingsModal")


def test_what_a_switch_says_is_what_happens(gw, pg):
    # "Watch my schedule" says nothing about tools that would put something in it and are off.
    gw.update_settings({"tool_groups": {"reminders": False}})
    pg.evaluate("openSettings('notifications')")
    until(lambda: "turn on “Reminders” under Tools" in pg.inner_text("#stReminders"))
    gw.update_settings({"tool_groups": {"reminders": True}})
    pg.evaluate("openSettings('notifications')")
    until(lambda: "Ask for one in a chat" in pg.inner_text("#stReminders"))
    # Nothing looks at the schedule, so there is nothing to notify about.
    pg.eval_on_selector("#setProactive", "e=>e.click()")
    until(lambda: pg.is_disabled("#setDesktopNotifications"))
    # No voices on the device: the sample said nothing and gave no reason.
    pg.click("#stTab-voice")
    pg.evaluate("voices=[]; loadVoices=()=>{}")
    pg.click("#stVoiceTest")
    pg.wait_for_selector("#settingsStatus.error:has-text('no voices')", timeout=5000)
    # Every voice can be picked, not only the English ones.
    pg.evaluate(
        "voices=[{name:'Xander',lang:'nl-NL'},{name:'David',lang:'en-US'}]; populateVoiceSelect()"
    )
    assert pg.locator("#setVoice option").all_inner_texts() == [
        "Auto",
        "David \u2014 en-US",
        "Xander \u2014 nl-NL",
    ]
    # Without suggestions the empty chat doesn't point at any.
    pg.click("#closeSettings")
    sync_api.expect(pg.locator("#starterPromptsTitle")).to_be_visible()
    pg.evaluate("setPref('starters',false)")
    sync_api.expect(pg.locator("#starterPromptsTitle")).to_be_hidden()


def test_tuning_shows_four_settings_and_keeps_the_rest_folded(gw, pg):
    pg.evaluate("openSettings('tuning')")
    seen = pg.locator("#stPane-tuning :is([data-tune],[data-setting]):visible")
    names = lambda: seen.evaluate_all("all=>all.map(e=>e.dataset.tune||e.dataset.setting)")  # noqa: E731
    assert names() == ["num_ctx", "think", "temperature", "keep_alive"]
    # What is folded away and was changed still counts, so the line says so.
    note = pg.locator("#tnChanged")
    assert note.inner_text() == ""
    pg.click("#tnMore > summary")
    assert len(names()) > 20
    pg.fill("#tn-top_k", "20")
    pg.press("#tn-top_k", "Tab")
    sync_api.expect(note).to_have_text("1 changed")
    # "Raise the limit" under a reply leads to a field in there: open, and ready to type in.
    pg.click("#tnMore > summary")
    pg.click("#closeSettings")
    pg.evaluate("openSettings('tuning',{focus:'#tn-max_steps'})")
    sync_api.expect(pg.locator("#tn-max_steps")).to_be_focused()


def test_a_notice_stays_for_the_pointer_and_goes_with_a_click(pg):
    notice = pg.locator("#appToast")
    pg.evaluate("toast('The chat couldn\u2019t be copied.',true)")
    sync_api.expect(notice).to_have_class("mb-toast app-toast err show")
    notice.click()
    sync_api.expect(notice).to_have_class("mb-toast app-toast err")
    # The button in it does its work, and what that has to say isn't put away with it.
    pg.evaluate("toast('Chat deleted.',false,{label:'Undo',run:()=>toast('It is back.')})")
    pg.fill("#input", "Hello")
    notice.locator("button").click()
    sync_api.expect(pg.locator("#appToast.show")).to_have_text("It is back.")
    # The keyboard stays in the message box: Enter pressed the button again and sent nothing.
    assert pg.evaluate("document.activeElement.id") == "input"
    # Pressed from the keyboard, the button that is gone doesn't keep it either.
    pg.evaluate("toast('Chat deleted.',false,{label:'Undo',run:()=>toast('It is back.')})")
    notice.locator("button").focus()
    pg.keyboard.press("Enter")
    sync_api.expect(pg.locator("#appToast.show")).to_have_text("It is back.")
    assert pg.evaluate("document.activeElement.id") == "input"


def test_the_title_and_the_model_share_the_header_at_every_width(pg):
    pg.emulate_media(reduced_motion="reduce")  # the sidebar slides away below 900
    pg.evaluate("setCurrent({id:'x',title:'t',messages:[{role:'user',content:'hi'}]})")
    for width in (1280, 1100, 960, 905, 880, 760):
        pg.set_viewport_size({"width": width, "height": 600})
        for title, model in (
            ("Compare the three moving companies and put their prices in a table", "Gemma 3 4B"),
            ("Compare the three moving companies", "Qwen4 35B A3B Instruct (UD-Q4_K_XL)"),
        ):
            left, name, end = pg.evaluate(
                """([title,model])=>{
                  conversationTitle.textContent=title; msName.textContent=model;
                  const edge=s=>document.querySelector(s).getBoundingClientRect();
                  return [edge('#modelSwitch').right,[edge('#conversationTitle').left,
                    edge('#conversationTitle').right],edge('#headerMenuBtn').left];
                }""",
                [title, model],
            )
            assert left <= name[0] < name[1] <= end, (width, title)
            assert name[1] - name[0] > 120, (width, title)


def test_the_memory_list_talks_to_the_person_it_is_about(gw, pg):
    memory.remember("Sam drinks tea")
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector("#stMemList:has-text('About you')", timeout=5000)
    # Finding is for a long list. The box was marked hidden and drawn anyway.
    assert not pg.is_visible("#stMemFilter")
    for n in range(7):
        memory.remember(f"Sam knows someone called {'ABCDEFG'[n] * 4}", "people")
    pg.evaluate("stLoadMemory()")
    pg.wait_for_selector("#stMemFilter", state="visible", timeout=5000)


def test_what_was_noticed_while_nobody_was_there_is_said_once(gw, pg):
    until(lambda: pg.evaluate("localStorage.getItem(NOTICED_KEY)"))
    memory.remember("Sam studies physics", source="noticed")
    back = "_noticedAsked=0; tellNoticed()"  # what coming back to the window does
    pg.evaluate(back)
    pg.wait_for_selector("#appToast.show:has-text('Sam studies physics')", timeout=5000)
    pg.click("#appToast .toast-act")
    pg.wait_for_selector("#stMemList:has-text('Noticed in a chat')", timeout=5000)
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate(back)
    assert pg.query_selector("#appToast.show") is None


def test_a_removed_skill_comes_back_with_undo(gw, pg):
    steps = "1. List the folder.\n2. Make a folder per type.\n3. Move each file into its folder."
    skills.save_skill("tidy-downloads", "Sort the Downloads folder by file type", steps)
    pg.evaluate("openSettings('personalization')")
    pg.click("#stSkillList [data-act='remove']")
    pg.click("#confirmOk")
    pg.wait_for_selector("#appToast.show:has-text('Skill removed')", timeout=5000)
    assert skills.learned_skills() == []
    pg.click("#appToast .toast-act")
    pg.wait_for_selector("#stSkillList:has-text('tidy-downloads')", timeout=5000)
    assert len(skills.learned_skills()) == 1


def test_a_question_hands_the_keyboard_back_to_settings(gw, pg):
    from cagentic import paired_devices

    paired_devices.pair("Phone")
    paired_devices.pair("Tablet")
    pg.evaluate("openSettings()")
    pg.click("#stTab-devices")  # there only because something is paired
    pg.wait_for_selector("#stDevices button")
    inside = "$('#settingsModal').contains(document.activeElement)"
    pg.click("#stDevices button >> nth=0")
    pg.click("#confirmCancel")
    until(lambda: pg.evaluate("document.activeElement.dataset.act") == "remove")
    for left in (1, 0):
        pg.click("#stDevices button >> nth=0")
        pg.click("#confirmOk")
        until(lambda n=left: pg.locator("#stDevices button").count() == n)
        until(lambda: pg.evaluate(inside))
    pg.click("#stTab-data")
    pg.evaluate("openSettings()")
    until(lambda: not pg.is_visible("#stTab-devices"))


def test_the_look_stays_when_the_app_comes_up_on_another_port(gw, pg):
    # A browser keeps localStorage per port: after "Port" was changed, or when another program had
    # it, theme, text size and voice were back to how they came.
    pg.evaluate("openSettings('appearance')")
    pg.click('.theme-tiles [data-value="light"]')
    pg.click('[data-pref="textSize"] [data-value="large"]')
    look = "[document.documentElement.dataset.theme, document.documentElement.dataset.text]"
    assert pg.evaluate(look) == ["light", "large"]

    def come_up_on(port):
        gw.stop()
        gw.requested_port = port
        assert gw.start() and gw.port == port
        pg.goto(f"http://127.0.0.1:{port}/")
        until(lambda: pg.evaluate("state.bootReady"))

    come_up_on(PORT + 1)
    assert pg.evaluate(look) == ["light", "large"]
    # What was chosen last counts, not what the first port still remembers.
    pg.evaluate("setPref('textSize','small')")
    come_up_on(PORT)
    assert pg.evaluate(look) == ["light", "small"]


def test_acting_without_asking_is_asked_once_and_shown_everywhere(gw, pg):
    # One click, no question, and from then on no sign of it outside Settings > Tools.
    on = lambda: gw.get_settings()["yolo"]  # noqa: E731
    pg.evaluate("openSettings('tools')")
    pg.click("label.toggle:has(#setYolo)")
    asked = pg.inner_text("#confirmMsg")
    assert "without a question, until you turn this off or quit Cagentic" in asked
    assert ("Commands can change any of your files" in asked) is not gw._commands_confined()
    pg.click("#confirmCancel")
    assert not pg.is_checked("#setYolo") and not on()
    pg.click("label.toggle:has(#setYolo)")
    pg.click("#confirmOk")
    until(on)
    assert pg.is_checked("#setYolo")
    pg.click("#closeSettings")
    pg.click("#freeBadge:has-text('Acts without asking')")
    until(lambda: not on())
    pg.wait_for_selector("#appToast.show:has-text('Cagentic asks again')", timeout=5000)
    assert not pg.is_visible("#freeBadge")
    # The command does the same, so it shows the same.
    send(pg, "/yolo on")
    pg.wait_for_selector("#freeBadge", state="visible", timeout=5000)


def test_a_tool_says_what_it_still_needs(gw, pg, monkeypatch):
    # Browser, GitHub and MCP could be switched on, said "Saved", and did nothing.
    monkeypatch.setattr(
        gateway_module,
        "whose_token",
        lambda token, _ssl: {"login": "sam"} if "good" in token else {"problem": "Not accepted."},
    )
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    pg.evaluate("openSettings('tools')")
    assert not pg.is_visible("#needs-browser") and not pg.is_visible("#needs-github")
    pg.click("label.toggle:has(#tg-browser)")
    needs = pg.locator("#needs-browser")
    sync_api.expect(needs).to_contain_text("isn\u2019t connected yet")
    assert "chrome://extensions" in needs.locator("ol").inner_text()
    folder = needs.locator(".st-path").inner_text()
    assert (Path(folder) / "connection.json").is_file(), "there is something to load"
    bridge = gw.agent.state.browser
    try:
        # The page finds out by itself, also when Chrome is closed again.
        bridge._polls["chrome"], bridge._seen["chrome"] = 1, time.monotonic()
        sync_api.expect(needs).to_have_text("Connected to Chrome.", timeout=8000)
        bridge._polls.clear(), bridge._seen.clear()
        bridge._started = float("-inf")
        sync_api.expect(needs).to_contain_text("isn\u2019t connected yet", timeout=8000)
        pg.click("label.toggle:has(#tg-browser)")
        sync_api.expect(needs).to_be_hidden()
    finally:
        bridge.stop()

    pg.click("label.toggle:has(#tg-github)")
    box = "#setGithubToken"
    pg.fill(box, "ghp_wrong0000000000")
    pg.press(box, "Enter")
    pg.wait_for_selector("#needs-github .st-problem:has-text('Not accepted.')", timeout=5000)
    assert pg.input_value(box) == ""  # a token never stays in the page
    assert pg.evaluate("document.activeElement.id") == "setGithubToken"
    pg.fill(box, "ghp_good00000001234")
    pg.click("[data-do='github-save']")
    pg.wait_for_selector("#needs-github:has-text('Signed in as sam')", timeout=5000)
    assert "ending 1234" in pg.inner_text("#needs-github")
    pg.click("[data-do='github-remove']")
    pg.wait_for_selector("#needs-github:has-text('needs an access token')", timeout=5000)
    # The parts of the app that are no tool to anybody are folded away.
    assert not pg.is_visible("#tg-system")
    pg.click("#tgMore summary")
    assert pg.is_visible("#needs-mcp a")


def test_a_server_is_set_up_and_looked_after_in_settings(gw, pg, tmp_path):
    # It said "None is set up yet" and linked to a page about editing a file, and a server that
    # couldn't start said so only in the middle of a chat.
    (tmp_path / "server.py").write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    asked = json.loads(line)\n"
        "    result = {'protocolVersion': '2025-06-18', 'capabilities': {}, 'tools': [{'name': 'a'}]}\n"
        "    if 'id' in asked:\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': asked['id'], 'result': result}), flush=True)\n",
        encoding="utf-8",
    )
    good = {"command": sys.executable, "args": [str(tmp_path / "server.py")]}
    pg.evaluate("openSettings('tools')")
    pg.click("#tgMore summary")
    needs = pg.locator("#needs-mcp")
    sync_api.expect(needs).to_contain_text("None is set up yet")
    try:
        pg.click("[data-do='server-add']")
        pg.wait_for_selector("#settingsStatus:has-text('Paste the block first.')", timeout=5000)
        pg.fill("#setServer", '"notes": {')
        pg.click("[data-do='server-add']")
        pg.wait_for_selector("#settingsStatus:has-text('Copy all of it')", timeout=5000)
        assert pg.input_value("#setServer") == '"notes": {', "it can still be completed"
        servers = {"notes": good, "gone": {"command": "no-such-program"}}
        pg.fill("#setServer", json.dumps({"mcpServers": servers}))
        pg.click("[data-do='server-add']")
        rows = needs.locator(".st-mem-row")
        sync_api.expect(rows).to_have_count(2, timeout=8000)
        # One that somebody set up is no detail any more.
        assert pg.locator("#stToolGroups #needs-mcp").count() == 1
        sync_api.expect(rows.nth(0)).to_contain_text(
            "no-such-program isn't installed", timeout=8000
        )
        sync_api.expect(rows.nth(1)).to_contain_text("1 tool", timeout=8000)
        assert pg.input_value("#setServer") == ""  # its key doesn't stay in the page

        pg.fill("#setServer", "the next one")
        pg.click("[data-do='server-check'][data-name='gone']")
        pg.wait_for_timeout(300)
        assert pg.evaluate("document.activeElement.dataset.name") == "gone"
        pg.click(".st-mem-row:has-text('notes') .toggle")
        sync_api.expect(rows.nth(1)).to_contain_text("Switched off", timeout=8000)
        assert "enabled" in gw.config["mcp"]["servers"]["notes"]
        pg.click("[data-do='server-remove'][data-name='gone']")
        pg.click("button:has-text('Remove server')")
        sync_api.expect(rows).to_have_count(1, timeout=8000)
        assert list(gw.config["mcp"]["servers"]) == ["notes"]
        assert pg.input_value("#setServer") == "the next one", "what is typed outlasts all that"
    finally:
        gw.agent.state.mcp.shutdown()


def test_the_folder_is_chosen_in_settings(gw, pg, tmp_path):
    # It said "To use another one, ask for it in a chat" and let you copy the path.
    pg.evaluate("openSettings('general')")
    assert pg.inner_text("#stWorkspace") == str(tmp_path / "work")
    assert pg.is_visible("#stWorkspaceCopy") and not pg.is_visible("#stWorkspaceChange")

    other = tmp_path / "work" / "Letters"
    other.mkdir()
    picks = [str(other), "", str(tmp_path / "gone")]
    pg.expose_function("pickFolder", lambda: (p := picks.pop(0)) and gw.choose_workspace(p) or {})
    pg.add_init_script(
        "window.pywebview={api:{choose_workspace:()=>pickFolder(),theme_changed(){}}}"
    )
    pg.goto(f"http://127.0.0.1:{gw.port}/?shell=desktop")
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate("openSettings('general')")
    pg.click("#stWorkspaceChange")
    pg.wait_for_selector("#settingsStatus:has-text('Saved')", timeout=5000)
    assert pg.inner_text("#stWorkspace") == str(other)
    pg.click("#stWorkspaceChange")  # closed without a choice
    until(lambda: pg.is_enabled("#stWorkspaceChange"))
    assert pg.inner_text("#stWorkspace") == str(other)
    pg.click("#stWorkspaceChange")
    pg.wait_for_selector("#settingsStatus.error:has-text('allow')", timeout=5000)
    assert pg.inner_text("#stWorkspace") == str(other)


def test_every_change_says_saved(pg):
    # The send key, the suggestions and all of Appearance changed without a word.
    pg.evaluate("openSettings('general')")
    saved = lambda: pg.inner_text("#settingsStatus") == "Saved"  # noqa: E731
    for pane, click in (
        ("general", "[data-pref='sendKey'] [data-value='mod']"),
        ("general", "label.toggle:has(#prefStarters)"),
        ("appearance", "[data-pref='theme'] [data-value='light']"),
        ("appearance", "[data-pref='textSize'] [data-value='large']"),
        ("appearance", "label.toggle:has(#prefCodeWrap)"),
    ):
        pg.click(f"#stTab-{pane}")
        pg.evaluate("stStatus('')")
        pg.click(click)
        assert saved(), click
    pg.click("#stTab-general")
    assert pg.inner_text("#stSendHint") == "Enter starts a new line."
    assert pg.evaluate("sendBtn.title") in ("Send (Ctrl+Enter)", "Send (\u2318Enter)")


class Local:
    """The chosen model as one that runs with Ollama, and what the page is told about it."""

    def __init__(self, pg):
        self.pg, self.asked = pg, []
        self.tuning = {
            "local": True,
            "model": "test-model",
            "auto_context": 32768,
            "limits": {"context": 40960, "layers": 28, "parameters": {}},
        }
        self.rows: list[dict] = []
        self.ollama = "running"
        self.remote = False
        pg.route("**/api/tuning", lambda r: r.fulfill(json=self.tuning))
        pg.route("**/api/models/loaded", lambda r: r.fulfill(json=self.memory()))
        pg.route("**/api/models/catalog", lambda r: r.fulfill(json=self.catalog()))
        pg.route("**/api/models/load", self.press)
        pg.route("**/api/models/unload", self.press)
        self.look()

    def look(self):
        self.pg.evaluate("Promise.all([memPoll(), loadModelCatalog()]).then(()=>true)")

    def memory(self):
        up = self.ollama in ("running", "slow")
        return {"available": up, "ollama": self.ollama, "problem": "", "models": self.rows}

    def catalog(self):
        model = {"spec": "test-model", "name": "Test Model", "remote": self.remote, "size": 10**9}
        groups = [{"id": "local", "label": "On this computer", "models": [model]}]
        return {"active": "test-model", "groups": groups}

    def loaded(self, **more):
        row = {"name": "test-model", "state": "loaded", "size": 2 * 10**9, "context": 8192}
        self.rows = [{**row, "cpu_percent": 0, "expires_in": 900, **more}]
        self.look()

    def press(self, route):
        self.asked.append((route.request.url.rsplit("/", 1)[-1], route.request.post_data_json))
        route.fulfill(json=self.memory())

    def says(self):
        return self.pg.inner_text("#tnLoaded")


def test_an_automatic_context_length_says_what_it_is(gw, pg):
    # Nothing chosen counted as nothing at all: "0K tokens", the slider at the far left, and an
    # orange warning that it leaves little room for the chat. That was every new installation.
    local = Local(pg)
    pg.evaluate("openSettings('tuning')")
    until(lambda: "up to 40K" in pg.inner_text("#tnCtxHint"))
    assert "Automatic is 32K" in pg.inner_text("#tnCtxHint")
    assert "pending" not in (pg.get_attribute("#tnCtxHint", "class") or "")
    assert pg.get_attribute("#tnCtxRange", "aria-valuetext") == "Automatic, 32K tokens"
    assert pg.evaluate("tnStops()[+$('#tnCtxRange').value]") == 32768
    assert pg.get_attribute("#tn-num_ctx", "placeholder") == "Auto (32K)"
    # A model made for less gets less, and that is worth saying.
    local.tuning |= {"auto_context": 8192, "limits": {"context": 8192, "parameters": {}}}
    pg.evaluate("tnLoadStatus()")
    until(lambda: "no more than 8K" in pg.inner_text("#tnCtxHint"))
    assert pg.get_attribute("#tnCtxRange", "aria-valuetext") == "Automatic, 8K tokens"


def test_a_context_length_that_is_too_much_says_so_before_it_is_loaded(gw, pg):
    # 256K on a model that hardly fits said only "Saved", and minutes later the load failed.
    local = Local(pg)
    limits = {"context": 262144, "parameters": {}}
    local.tuning |= {"limits": limits, "longest": {"good": 40960, "slow": 131072}}
    pg.evaluate("openSettings('tuning')")
    hint = lambda: pg.inner_text("#tnCtxHint")  # noqa: E731
    until(lambda: "supports up to 256K" in hint())
    for typed, said in (
        ("40960", "How much of the chat"),
        ("65536", "runs well with up to about 40K. With more, its replies are slow."),
        ("262144", "room for about 128K with this model. With more it probably won\u2019t load."),
        ("999999", "room for about 128K"),
    ):
        pg.fill("#tn-num_ctx", typed)
        pg.press("#tn-num_ctx", "Tab")
        until(lambda s=said: s in hint())
        warns = "pending" in (pg.get_attribute("#tnCtxHint", "class") or "")
        assert warns is (typed != "40960")
    # The slider says it while it is moved, before anything is saved, and an answer to something
    # else that comes meanwhile doesn't put the saved number back.
    slider = pg.locator("#tnCtxRange")
    slider.scroll_into_view_if_needed()
    box = slider.bounding_box()
    left, right, y = box["x"] + 1, box["x"] + box["width"] - 1, box["y"] + box["height"] / 2
    pg.mouse.move(right, y)
    pg.mouse.down()
    pg.mouse.move(left, y, steps=4)
    assert "leaves little room" in hint()
    pg.evaluate("tnLoadStatus()")
    pg.wait_for_function("performance.getEntriesByName(location.origin+'/api/tuning').length>1")
    pg.wait_for_timeout(100)
    assert "leaves little room" in hint() and pg.input_value("#tn-num_ctx") == "4096"
    pg.mouse.move(right, y, steps=4)
    assert "won\u2019t load" in hint()
    pg.mouse.up()
    # Unknown is not said, and neither is advice nobody can use.
    for longest in ({"good": None, "slow": None}, {"good": 0, "slow": 262144}, None):
        local.tuning["longest"] = longest
        pg.evaluate("tnLoadStatus()")
        until(lambda: "How much of the chat" in hint() or "only supports" in hint())
    local.tuning["longest"] = {"good": 0, "slow": 0}
    pg.evaluate("tnLoadStatus()")
    until(lambda: "more memory than this computer has, however short" in hint())


def test_tuning_says_how_the_model_is_loaded_now(gw, pg):
    # It was asked once, when the page opened: a model loaded, freed or chosen after that was still
    # described as before, and a new context length never said that the model has to load again.
    local = Local(pg)
    pg.evaluate("openSettings('tuning')")
    until(lambda: local.says().startswith("Not loaded right now"))
    local.loaded()
    assert local.says() == "Loaded with 8K context, using 2 GB, all of it on the graphics card."
    local.loaded(reload=True)
    assert local.says().endswith(
        "Your next message loads it again, with the settings you have now."
    )
    local.loaded(cpu_percent=100)
    assert "runs on the processor alone" in local.says()
    local.loaded(state="loading", waits_for="")
    assert local.says() == "Loading into memory\u2026"
    local.rows, local.ollama = [], "stopped"
    local.look()
    assert "isn\u2019t running" in local.says()
    # What somebody is typing isn't touched by any of that.
    pg.click("#tnMore > summary")
    pg.fill("#tn-top_p", "3")
    pg.press("#tn-top_p", "Tab")
    pg.wait_for_selector(".st-field-error:has-text('from 0 to 1')", timeout=5000)
    local.ollama = "running"
    local.loaded()
    assert pg.input_value("#tn-top_p") == "3"


def test_a_new_context_length_is_followed_by_what_it_does(gw, pg):
    local = Local(pg)
    local.loaded()
    pg.evaluate("openSettings('tuning')")
    until(lambda: local.says().startswith("Loaded"))
    local.rows[0]["reload"] = True  # what the server says once the setting is saved
    pg.fill("#tn-num_ctx", "16384")
    pg.press("#tn-num_ctx", "Tab")
    until(lambda: "loads it again" in local.says())


def test_ollamas_cloud_models_are_not_loaded_here(gw, pg):
    local = Local(pg)
    local.remote = True
    local.look()
    pg.evaluate("openSettings('tuning')")
    until(lambda: local.says().startswith("This is a cloud model."))


def test_an_ollama_that_was_never_installed_is_not_called_stopped(gw, pg, monkeypatch):
    # "Not running" sent people looking for a program that they don't have.
    said = {"available": False, "ollama": "stopped", "models": []}
    row = pg.locator('.st-provider[data-provider="ollama"] .st-provider-state')
    for problem, state in (
        ("Ollama isn't installed on this computer.", "Not installed"),
        ("", "Not running"),
    ):
        monkeypatch.setattr(gw, "memory_status", lambda p=problem: {**said, "problem": p})
        pg.evaluate("memPoll()")
        pg.wait_for_function("p=>ollamaOff()&&mem.problem===p", arg=problem)
        pg.evaluate("openSettings('models')")
        sync_api.expect(row).to_have_text(state)
        pg.evaluate("closeSettings()")


def test_a_provider_row_says_what_is_known_about_its_key(gw, pg, monkeypatch):
    # "Connected, 7 models" stood beside any made-up key as soon as there was no internet.
    from cagentic import providers

    known: dict[str, providers.Cloud] = {}
    asked: list[tuple[str, str]] = []

    def ask(client, provider, base):
        asked.append((client.api_key, base))
        time.sleep(0.4)
        return known.get(base) or known[client.api_key]

    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(providers, "_ask_cloud", ask)
    offline = providers._not_reached("OpenAI", providers.OPENAI_URL, Exception())
    known["sk-mine-0123456789"] = offline
    gw.update_settings({"openai_api_key": "sk-mine-0123456789"})
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    asked.clear()

    # It couldn't be checked when it was saved, so that is made up for when the row is looked at.
    row = pg.locator("[data-provider=openai]")
    says, problem = row.locator(".st-provider-state"), row.locator(".st-problem")
    pg.evaluate("openSettings('models')")
    until(lambda: says.inner_text() == "Checking\u2026")
    until(lambda: says.inner_text() == "Can\u2019t be reached \u00b7 key ending 6789")
    assert asked == [("sk-mine-0123456789", providers.OPENAI_URL)]
    assert "Check your internet connection" in problem.inner_text()
    assert row.locator(".st-dot.on").count() == 0
    known["sk-mine-0123456789"] = providers.Cloud("works", models=("openai:gpt-5.6",))
    row.locator("[data-act=check]").click()
    until(lambda: says.inner_text() == "Connected \u00b7 key ending 6789 \u00b7 1 model")
    assert problem.inner_text() == "" and not row.locator("[data-act=check]").is_visible()
    assert row.locator(".st-dot.on").count() == 1

    # A service of its own: the address and its key are sent together, whichever Save is pressed,
    # and what is wrong stands under the box it is about.
    router = "https://router.example/v1"
    asked.clear()
    known[router] = providers.Cloud("unsuitable", *providers._wrong_address("router.example"))
    pg.fill("#setOpenaiKey", "key-of-router-0123")
    pg.fill("#setOpenaiBase", "router.example/v1/chat/completions")
    row.locator("[data-act=save-key]").click()
    until(lambda: says.inner_text() == "Wrong address \u00b7 key ending 0123")
    assert asked == [("key-of-router-0123", router)]
    assert pg.input_value("#setOpenaiBase") == router and pg.input_value("#setOpenaiKey") == ""
    assert pg.evaluate("document.activeElement.id") == "setOpenaiBase"
    assert pg.get_attribute("#setOpenaiBase", "aria-invalid") == "true"
    assert pg.get_attribute("#setOpenaiKey", "aria-invalid") is None
    boxes = [problem.bounding_box()["y"], pg.locator("#setOpenaiBase").bounding_box()["y"]]
    assert boxes[0] > boxes[1]
    row.locator("[data-act=remove-key]").click()
    until(lambda: says.inner_text() == "Not connected")
    assert "To use router.example, paste its key" in problem.inner_text()
    assert not row.locator("[data-act=check]").is_visible()

    # LM Studio takes no key: its address is enough. It was saved without a word, "Not connected".
    asked.clear()
    lm_studio = ("openai:qwen/qwen3-8b", "openai:google/gemma-3-12b")
    known["http://localhost:1234/v1"] = providers.Cloud("works", models=lm_studio)
    pg.fill("#setOpenaiBase", "localhost:1234/v1")
    row.locator("[data-act=save-base]").click()
    until(lambda: says.inner_text() == "Connected \u00b7 2 models")
    assert asked == [("", "http://localhost:1234/v1")] and problem.inner_text() == ""
    assert not row.locator("[data-act=remove-key]").is_visible()
    # Switched off while it is checked, the button dropped the keyboard on the way.
    assert pg.evaluate("document.activeElement.dataset.act") == "save-base"
