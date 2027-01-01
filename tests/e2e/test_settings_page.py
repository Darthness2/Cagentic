"""Settings, driven in a real browser: what the controls do between a click and "Saved".

The gateway's side of a setting is covered by tests/test_settings_system.py. These are the
faults only the page can have: a slow answer undoing a newer change, focus lost after a
save, text thrown away because saving failed.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import memory, projects, reminders, skills  # noqa: E402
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
        # A reply or a name still on its way was saved into the next test's folder, as a chat of its own.
        until(lambda: not gateway._replying() and not gateway._naming_late, 15)


@pytest.fixture()
def pg(gw):
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{gw.port}/")
        page.wait_for_selector("#input:enabled")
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


def test_what_was_typed_last_outlives_the_window(gw, pg):
    """These boxes save when they are left. A window that was closed with the cursor in one lost it."""
    project = projects.create("Garden")
    pg.reload()
    pg.wait_for_selector("#input:enabled")
    pg.evaluate("openSettings('general')")
    pg.fill("#setName", "Nora")
    pg.reload()
    until(lambda: gw.get_settings()["user_name"] == "Nora")
    pg.wait_for_selector("#input:enabled")
    pg.evaluate("openSettings('personalization')")
    pg.click("#setSysPrompt")
    pg.keyboard.type("Answer in one line.")
    pg.reload()
    until(lambda: gw.get_settings()["system_prompt"] == "Answer in one line.")
    pg.wait_for_selector("#input:enabled")
    pg.evaluate("id => showProjectConfig(id)", project["id"])
    pg.click("#projConfigPrompt")
    pg.keyboard.type("Metric units.")
    pg.goto("about:blank")
    until(lambda: projects.load(project["id"])["system_prompt"] == "Metric units.")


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
    def full(*_shown):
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
    reminders.add("Pay the rent", due_at=time.time() - 60)
    send(pg, "hi there")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector("#stMemList:has-text('Miso')", timeout=5000)
    pg.click("#stTab-notifications")
    pg.wait_for_selector("#stReminders:has-text('Pay the rent')", timeout=5000)
    pg.evaluate("lookAtNotices()")
    sync_api.expect(pg.locator("#noticeWrap")).to_be_visible()
    pg.click("#stTab-data")
    pg.click("#stEraseAll")
    pg.click("#confirmOk")
    pg.wait_for_selector("#settingsStatus:has-text('All data erased')", timeout=5000)
    # The bell and the list went on for up to half a minute with what was gone.
    until(lambda: "Pay the rent" not in pg.inner_text("#stReminders"))
    sync_api.expect(pg.locator("#noticeWrap")).to_be_hidden()
    pg.click("#stDeleteAll")  # it asked "Delete all 0 chats?"
    sync_api.expect(pg.locator("#settingsStatus")).to_have_text("There are no chats to delete.")
    pg.click("#stTab-personalization")
    pg.wait_for_selector("#stMemList:has-text('Nothing yet')", timeout=5000)
    assert "Miso" not in pg.inner_text("#stMemList")


def test_a_list_that_could_not_be_read_says_so_and_can_be_asked_again(gw, pg, monkeypatch):
    # "Loading…" stood there for good, also when the answer had been an error.
    def full(*_a):
        raise OSError("The disk is full.")

    with monkeypatch.context() as broken:
        broken.setattr(gw, "memory_overview", full)
        broken.setattr(gw, "planned", full)
        pg.evaluate("openSettings('notifications')")
        for box in ("#stReminders", "#stRoutines"):
            until(lambda box=box: pg.inner_text(box).endswith("Try again"))
        pg.click('.st-tab[data-pane="personalization"]')
        for box in ("#stMemList", "#stSkillList"):
            until(lambda box=box: pg.inner_text(box).endswith("Try again"))
    pg.click("#stMemList button")
    until(lambda: pg.inner_text("#stMemList").startswith("Nothing yet"))
    # The button that was pressed is gone; the keyboard stays in Settings.
    assert pg.evaluate("document.activeElement.dataset.pane") == "personalization"
    pg.click('.st-tab[data-pane="notifications"]')
    until(lambda: pg.inner_text("#stReminders").startswith("No reminders"))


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
    # Without the schedule there is still a long reply that is done, or waits for an answer.
    pg.eval_on_selector("#setProactive", "e=>e.click()")
    until(lambda: gw.get_settings()["proactive_enabled"] is False)
    until(lambda: pg.evaluate("state.settings.proactive_enabled===false"))
    assert pg.is_enabled("#setDesktopNotifications")
    # No voices on the device: the sample said nothing and gave no reason.
    pg.click("#stTab-voice")
    # The browser tells of its voices when it has got round to them, in the middle of this on a slow
    # computer, and the page then takes its list (an empty one here) for the one below.
    pg.evaluate("voices=[]; speechSynthesis.onvoiceschanged=null; loadVoices=()=>{}")
    pg.click("#stVoiceTest")
    pg.wait_for_selector("#settingsStatus.error:has-text('no voices')", timeout=5000)
    # Every voice can be picked, not only the English ones, and the list says which ones send what
    # they read to a company.
    pg.evaluate(
        "voices=[{name:'Google Deutsch',lang:'de-DE',localService:false},"
        "{name:'Anna',lang:'de-DE',localService:true},{name:'Xander',lang:'nl-NL',localService:true},"
        "{name:'Google UK English Female',lang:'en-GB',localService:false},"
        "{name:'David',lang:'en-US',localService:true}]; populateVoiceSelect()"
    )
    assert pg.locator("#setVoice option").all_inner_texts() == [
        "Auto",
        "Google UK English Female, online",
        "David",
        "Xander",
        "Anna",
        "Google Deutsch, online",
    ]
    sync_api.expect(pg.locator("#stVoiceOnline")).to_be_visible()
    # Auto speaks the language of the reply, with a voice that keeps the text on this computer.
    picked = pg.evaluate("""() => ['The weather is fine and you can go for a walk.',
        'Das Wetter ist schön und du kannst mit dem Hund auf die Wiese.',
        'Het weer is mooi en je kunt met de hond naar het park.',
        'Hava çok güzel ve bugün bir yürüyüş için uygun.', 'OK'].map(t => pickVoice(t).name)""")
    assert picked == ["David", "Anna", "Xander", "David", "David"]
    pg.evaluate("voices=voices.filter(isOnlineVoice); populateVoiceSelect()")
    assert pg.evaluate("pickVoice('The weather is fine and you can go.')") is None
    pg.click("#stVoiceTest")
    pg.wait_for_selector("#settingsStatus.error:has-text('only online voices')", timeout=5000)
    # Without the web tools nothing on the empty chat offers to search the web.
    looking = pg.locator(".qcard:has-text('Look something up')")
    assert looking.count() == 1
    pg.evaluate("saveSetting({tool_groups:{web:false}})")
    sync_api.expect(looking).to_have_count(0)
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


def test_the_temperature_goes_back_to_automatic(gw, pg):
    # One number went to every model, whatever its makers say, and nothing led back to theirs.
    pg.evaluate("openSettings('tuning')")
    shown, back = pg.locator("#tempVal"), pg.locator("#tempAuto")
    sync_api.expect(shown).to_contain_text("Auto")
    sync_api.expect(back).to_be_hidden()
    pg.focus("#setTemp")
    pg.keyboard.press("ArrowRight")
    sync_api.expect(back).to_be_visible()
    until(lambda: gw.config.get("temperature") is not None)
    back.click()
    sync_api.expect(back).to_be_hidden()
    sync_api.expect(shown).to_contain_text("Auto")
    assert gw.config.get("temperature") is None


def test_a_notice_stays_for_the_pointer_and_goes_with_a_click(pg):
    notice = pg.locator("#appToast")
    pg.evaluate("toast('Couldn\u2019t copy the chat.',true)")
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


def test_a_notice_keeps_off_the_message_box_in_a_small_window(pg):
    """As narrow as the side panel, it lay over the box for eight seconds and took the clicks."""

    def apart():
        return pg.evaluate(
            "() => { const [a, b] = ['#appToast.show', '#cmdBox'].map("
            "s => document.querySelector(s).getBoundingClientRect());"
            " return a.height > 40 && (a.bottom <= b.top || a.top >= b.bottom); }"
        )

    pg.set_viewport_size({"width": 420, "height": 500})
    pg.evaluate("toast('A notice that says at some length what could be done. '.repeat(3), true)")
    until(apart)
    send(pg, "hello")  # and the box goes to the foot of the window, where the notice was
    pg.wait_for_selector(".msg-row.assistant")
    until(apart)


def test_the_mouse_wheel_reaches_every_section_on_a_narrow_window(pg):
    """In the side panel of Chrome the sections are a strip, and only clicking from one to the next
    led to the last ones."""
    pg.set_viewport_size({"width": 420, "height": 700})
    pg.evaluate("openSettings('general')")
    pg.hover(".st-tab.active")
    strip = pg.locator(".st-tabs")
    assert "at-end" not in strip.get_attribute("class")
    pg.mouse.wheel(0, 2000)
    sync_api.expect(strip).to_have_class("st-tabs scrolled at-end")
    pg.locator(".st-tab", has_text="About").click(timeout=2000)
    sync_api.expect(pg.locator("#stPaneTitle")).to_have_text("About")
    pg.hover(".st-tab.active")
    pg.mouse.wheel(0, -2000)
    sync_api.expect(strip).to_have_class("st-tabs")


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
    pg.wait_for_selector("#stMemList:has-text('Sam drinks tea')", timeout=5000)
    # Under it, only what is out of the ordinary is said. "user, told" is how it is filed.
    assert pg.inner_text("#stMemList .st-mem-text").strip() == "Sam drinks tea"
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
    pg.click("#stTab-devices")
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


def test_a_switch_shows_its_state_in_a_contrast_theme(gw, pg):
    # Windows takes every background away in those, and a switch that was on looked like one that was off.
    browser = pg.context.browser.new_context(forced_colors="active")
    page = browser.new_page()
    page.goto(pg.url)
    until(lambda: page.evaluate("state.bootReady"))
    page.evaluate("openSettings('tools')")
    drawn = [
        page.evaluate(f"getComputedStyle(document.querySelector('{one} + span')).backgroundColor")
        for one in ("#tg-files", "#setYolo")
    ]
    assert page.is_checked("#tg-files") and not page.is_checked("#setYolo")
    assert drawn[0] != drawn[1]
    chosen = "getComputedStyle(document.querySelector('.st-tab%s')).outlineStyle"
    assert page.evaluate(chosen % ".active") == "solid"
    assert page.evaluate(chosen % ":not(.active)") == "none"
    browser.close()


def test_a_look_chosen_in_one_tab_counts_in_the_other(gw, pg):
    # The other tab kept its own, and the next change there put the first one back for both.
    browser = pg.context.browser.new_context()
    one, two = browser.new_page(), browser.new_page()
    for tab in (one, two):
        tab.goto(pg.url)
        until(lambda tab=tab: tab.evaluate("state.bootReady"))
    look = "[document.documentElement.dataset.theme, document.documentElement.dataset.text]"
    one.evaluate("applyTheme('light'); setPref('textSize','large')")
    until(lambda: two.evaluate(look) == ["light", "large"])
    two.evaluate("setPref('codeWrap',true)")
    one.reload()
    assert one.evaluate(look) == ["light", "large"]
    browser.close()


def test_the_look_stays_when_the_app_comes_up_on_another_port(gw, pg):
    # A browser keeps localStorage per port: after "Port" was changed, or when another program had
    # it, theme, text size and voice were back to how they came.
    # Ports of its own: another test of a parallel run takes PORT as soon as it is given up.
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as a:
        with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as b:
            first, second = a.server_address[1], b.server_address[1]

    def come_up_on(port):
        gw.stop()
        gw.requested_port = port
        assert gw.start() and gw.port == port
        pg.goto(f"http://127.0.0.1:{port}/")
        until(lambda: pg.evaluate("state.bootReady"))

    come_up_on(first)
    pg.evaluate("openSettings('appearance')")
    pg.click('.theme-tiles [data-value="light"]')
    pg.click('[data-pref="textSize"] [data-value="large"]')
    look = "[document.documentElement.dataset.theme, document.documentElement.dataset.text]"
    assert pg.evaluate(look) == ["light", "large"]

    come_up_on(second)
    assert pg.evaluate(look) == ["light", "large"]
    # What was chosen last counts, not what the first port still remembers.
    pg.evaluate("setPref('textSize','small')")
    come_up_on(first)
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
    # So does another window, such as the side panel in Chrome, as soon as somebody turns to it.
    other = pg.context.browser.new_page()
    other.goto(pg.url)
    until(lambda: other.evaluate("state.bootReady"))
    sync_api.expect(other.locator("#freeBadge")).to_be_visible()
    pg.click("#freeBadge")
    until(lambda: not on())
    other.evaluate("dispatchEvent(new Event('focus'))")
    sync_api.expect(other.locator("#freeBadge")).to_be_hidden()
    other.close()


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
    sync_api.expect(pg.locator("#needs-github")).to_contain_text("isn\u2019t connected yet")
    pg.click("[data-do='open-connections']")
    pg.click("#svTokenFold summary")
    box = "#setGithubToken"
    pg.fill(box, "ghp_wrong0000000000")
    pg.press(box, "Enter")
    pg.wait_for_selector("#svGithub .st-problem:has-text('Not accepted.')", timeout=5000)
    assert pg.input_value(box) == ""  # a token never stays in the page
    assert pg.evaluate("document.activeElement.id") == "setGithubToken"
    pg.fill(box, "ghp_good00000001234")
    pg.click("[data-do='github-save']")
    pg.wait_for_selector("#svGithub:has-text('Signed in as sam')", timeout=5000)
    assert "ending 1234" in pg.inner_text("#svGithub")
    pg.click("[data-do='github-remove']")
    pg.wait_for_selector("#svGithub:has-text('No token is saved')", timeout=5000)
    pg.click("#stTab-tools")
    # The parts of the app that are no tool to anybody are folded away.
    assert not pg.is_visible("#tg-system")
    pg.click("#tgMore summary")
    assert pg.is_visible("#tg-system")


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
    pg.evaluate("openSettings('connections')")
    pg.click("#svOwnFold summary")
    needs = pg.locator("#svOwn")
    sync_api.expect(needs).to_contain_text("None yet.")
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


def test_a_service_is_connected_with_one_click(gw, pg, monkeypatch):
    """Notion took a file to edit, a program to install and a key that is hard to find."""
    from service_stand_in import Service

    from cagentic import mcp_auth, mcp_catalog

    service, opened = Service(), []
    notion = mcp_catalog.Service("notion", "Notion", service.url, "Your pages.")
    rest = tuple(one for one in mcp_catalog.SERVICES if one.id != "notion")
    monkeypatch.setattr(mcp_catalog, "SERVICES", (notion, *rest))
    monkeypatch.setattr(mcp_auth.webbrowser, "open", opened.append)
    try:
        pg.click("#sidebarConnectionsBtn")
        card = pg.locator(".sv-card:has-text('Notion')")
        sync_api.expect(card).to_contain_text("Your pages.")
        card.locator("button").click()
        sync_api.expect(card).to_contain_text("Waiting for you in your browser", timeout=8000)
        until(lambda: opened)  # a moment after the page says that it waits
        # For a browser that didn't open. Called off, it is as it was before.
        sync_api.expect(card.locator("a")).to_have_attribute("href", opened[0], timeout=8000)
        card.locator("button:has-text('Cancel')").click()
        sync_api.expect(card.locator("button")).to_have_text("Connect", timeout=8000)
        assert "mcp" not in gw.config or not gw.config["mcp"].get("servers")

        card.locator("button").click()
        until(lambda: len(opened) == 2)
        service.person(opened[1])
        sync_api.expect(card).to_contain_text("2 tools", timeout=8000)
        assert pg.locator(".sv-card").first.inner_text().startswith("N\nNotion")
        names = {s["function"]["name"] for s in gw.engine._tool_schemas()}
        assert "notion-search" in names

        # Taken back on the service's own page: it says so, and one click is enough again.
        service.end()
        gw.agent.state.mcp.check("notion")
        pg.click("#closeSettings")
        pg.click("#sidebarConnectionsBtn")
        sync_api.expect(card.locator("button").first).to_have_text("Sign in", timeout=8000)
        card.locator("button").first.click()
        until(lambda: len(opened) == 3)
        service.person(opened[2])
        sync_api.expect(card).to_contain_text("2 tools", timeout=8000)
        card.locator("button").click()
        pg.click("#confirmModal button:has-text('Disconnect')")
        sync_api.expect(card.locator("button")).to_have_text("Connect", timeout=8000)
        assert not mcp_auth.signed_in(service.url)
    finally:
        gw.agent.state.mcp.shutdown()
        service.close()


def test_a_mailbox_is_connected_and_looked_after_in_settings(gw, pg):
    # The password had to be typed into a chat, where it stays.
    from imap_stand_in import MailServer, mail

    gw.update_settings({"tool_groups": {"life": True}})
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate("openSettings('tools')")
    needs, focus = pg.locator("#needs-life"), "document.activeElement.id"
    sync_api.expect(needs).to_contain_text("aren\u2019t connected yet")
    with MailServer() as server:
        server.folders["INBOX"] = [mail(1, "Invoice")]
        pg.click("[data-name='mailbox']")
        assert pg.evaluate(focus) == "join-address"
        pg.fill("#join-address", "me@example.test")
        pg.fill("#join-host", f"127.0.0.1:{server.port}")
        pg.fill("#join-password", "typo")
        pg.press("#join-password", "Enter")
        sync_api.expect(needs).to_contain_text("was not accepted", timeout=8000)
        assert pg.input_value("#join-address") == "me@example.test", "nothing is typed twice"
        assert pg.evaluate(focus) == "join-password"
        pg.fill("#join-password", "app-password")
        pg.press("#join-password", "Enter")
        row = needs.locator(".st-mem-row")
        sync_api.expect(row).to_contain_text("1 unread, checked today at ", timeout=8000)
        assert "app-password" not in pg.content()
        pg.click("[data-name='mailbox']")
        assert pg.input_value("#join-password") == "", "and it isn't there for the next one"
        pg.click("[data-do='account-cancel']")

        server.people["me@example.test"] = "new-one"
        pg.click("[data-do='account-read']")
        sync_api.expect(row).to_contain_text("type the new one here", timeout=8000)
        pg.fill(".st-mem-row input", "new-one")
        pg.press(".st-mem-row input", "Enter")
        sync_api.expect(row).to_contain_text("1 unread", timeout=8000)
        assert pg.locator(".st-mem-row input").count() == 0

        server.silent = True  # and Cancel doesn't wait for a server that says nothing
        pg.click("[data-name='mailbox']")
        pg.fill("#join-address", "you@example.test")
        pg.fill("#join-host", f"127.0.0.1:{server.port}")
        pg.fill("#join-password", "x")
        pg.click("[data-do='account-add']")
        sync_api.expect(needs).to_contain_text("Connecting", timeout=5000)
        pg.click("[data-do='account-cancel']")
        sync_api.expect(needs.locator(".st-join")).to_have_count(0, timeout=2000)
        until(lambda: not gw._connecting)

    pg.click("[data-do='account-remove']")
    pg.click("#confirmOk")
    sync_api.expect(row).to_have_count(0, timeout=5000)
    sync_api.expect(needs).to_contain_text("aren\u2019t connected yet")


def test_the_folder_is_chosen_in_settings(gw, pg, tmp_path):
    # It said "To use another one, ask for it in a chat" and let you copy the path.
    pg.evaluate("openSettings('general')")
    assert pg.inner_text("#stWorkspace") == str(tmp_path / "work")
    assert pg.is_visible("#stWorkspaceCopy") and not pg.is_visible("#stWorkspaceChange")
    assert pg.is_visible("#stFolderElsewhere")  # or nobody finds where it is changed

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
    assert pg.evaluate("sendBtn.title") in ("Send (Ctrl Enter)", "Send (\u2318 Enter)")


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


def test_a_context_length_the_chosen_model_ignores_is_no_warning(gw, pg):
    # "This leaves little room for the chat", in orange, right under "the context length doesn't
    # apply to it": with a model of Magnitude, of LM Studio or in the cloud.
    pg.evaluate("openSettings('tuning')")
    hint = pg.locator("#tnCtxHint")
    until(lambda: pg.evaluate("_tuneStatus") is not None)
    show = "([s,n])=>{ ++_tuneAsk; _tuneStatus=s; state.settings.tuning.num_ctx=n; tnFill(); }"
    pg.evaluate(show, [{"local": True, "model": "small:1b", "limits": {}}, 8192])
    assert "little room" in hint.inner_text()
    pg.evaluate(show, [{"local": False, "model": "hf:a/big.gguf"}, 8192])
    assert hint.inner_text().endswith("For models that run with Ollama you have 8K.")
    assert "pending" not in (hint.get_attribute("class") or "")


def test_tuning_and_the_meter_name_the_same_context_length(gw, pg):
    # Settings said 64K, the number saved for Ollama, and the meter under the chat "of 128K", about
    # a model of Magnitude's. Both were right, and it looked like a mistake.
    pg.evaluate("openSettings('tuning')")
    until(lambda: pg.evaluate("_tuneStatus") is not None)
    show = """([spec,status,saved])=>{
      ++_tuneAsk; _tuneStatus=status; state.settings.model=spec; state.settings.tuning.num_ctx=saved; tnFill();
      const other=document.querySelector('#tnCtxOther'), own=document.querySelector('#tnCtxOwn');
      return {told:other.offsetParent?other.textContent:'', slider:!!own.offsetParent,
        hint:document.querySelector('#tnCtxHint').textContent}; }"""
    big, limit = "magnitude:hf:a/b/c.gguf", 131072
    status = {"local": False, "model": big, "context": limit}
    said = pg.evaluate(show, [big, status, 64000])
    assert not said["slider"]
    assert said["told"] == pg.evaluate("n=>ctxTokens(n,n)", limit) + " tokens" == "128K tokens"
    assert said["hint"].startswith("Set by Magnitude for this model. Load it to change this.")
    assert said["hint"].endswith("For models that run with Ollama you have 64,000.")
    # Back to one of Ollama's, and it is a setting again.
    local = {"local": True, "model": "small:1b", "limits": {}}
    said = pg.evaluate(show, ["small:1b", local, 65536])
    assert said["slider"] and not said["told"]


def test_the_context_of_one_of_magnitudes_models_is_a_slider_of_its_sizes(gw, pg):
    # It takes these and no others, and keeps the choice itself, for this model alone.
    big, asked, refuse = "magnitude:hf:a/b/c.gguf", [], []
    status = {
        "local": False,
        "model": "hf:a/b/c.gguf",
        "context": 131072,
        "sizes": [32768, 65536, 131072, 262144],
        "usual": 131072,
    }

    def change(model, tokens):
        asked.append({"model": model, "tokens": tokens})
        if refuse:
            return {"error": "This model is writing a reply."}, 409
        status["context"] = tokens
        return status, 200

    # In the gateway, not on the way to it: an answer Playwright gives in its place got lost now
    # and then on a busy machine, and the slider waited for it for good.
    gw.tuning_status, gw.set_model_context = lambda: status, change
    pg.evaluate("openSettings('tuning')")
    until(lambda: pg.evaluate("_tuneStatus") is not None)
    # The gateway here has another model, and every answer of its own that came in between put that
    # one back: the slider was gone for a moment, now and then just as the key was pressed.
    pg.evaluate("adoptModel=()=>{}")
    show = "s=>{ ++_tuneAsk; _tuneStatus=s; state.settings.model='" + big + "'; tnFill(); }"
    pg.evaluate(show, status)
    slider, value, hint = (pg.locator(s) for s in ("#tnBigRange", "#tnBigVal", "#tnCtxHint"))
    assert slider.is_visible() and value.inner_text() == "128K"
    assert not pg.locator("#tnCtxOwn").is_visible() and not pg.locator("#tnCtxOther").is_visible()
    slider.press("ArrowLeft")
    until(lambda: len(asked) == 1 and slider.is_enabled())
    assert asked[0]["model"] == big and asked[0]["tokens"] == 65536
    assert value.inner_text() == "64K" and "loads the model again" in hint.inner_text()
    # The way to go on with the keyboard is still there, and longer than usual comes with a warning.
    assert pg.evaluate("document.activeElement.id") == "tnBigRange"
    pg.evaluate(show, {**status, "context": 262144})
    assert "slower" in hint.inner_text()
    # Refused, it goes back to what the model has, and says why.
    refuse.append(True)
    pg.evaluate(show, status)
    slider.press("ArrowRight")
    until(lambda: len(asked) == 2 and slider.is_enabled())
    assert value.inner_text() == "64K"
    assert "writing a reply" in pg.inner_text("#settingsModal")


def test_tuning_says_once_which_rows_count_for_the_model_in_use(gw, pg):
    # With a model of Magnitude's chosen the card on top named two of the rows that don't count, the
    # context length said so again in three lines, and the line below said it of all four: "These
    # apply to every model that runs with Ollama". It was read three times.
    pg.evaluate("openSettings('tuning')")
    until(lambda: pg.evaluate("_tuneStatus") is not None)
    # Read in the same moment it is set: Settings ask for themselves and for the models when they open,
    # and on a busy computer those answers came in between, with the real model.
    show = """([spec,local])=>{
      ++_tuneAsk; _tuneStatus={local,model:spec,limits:{}}; state.settings.model=spec; tnFill();
      const pane=document.querySelector('#stPane-tuning'), more=pane.querySelector('#tnMore');
      const seen=what=>[...pane.querySelectorAll(what)].filter(el=>el.offsetParent);
      more.open=false;
      const rows=seen('.st-row').filter(r=>r.innerText.includes('Only for models that run with Ollama.'))
        .map(r=>r.querySelector('label').textContent);
      const said=seen('p').map(p=>p.innerText).join(' ');
      more.open=true;
      return {rows, two:said.includes('The other two are for models that run with Ollama'),
        card:pane.querySelector('#tnLoaded').innerText, note:more.querySelector('.st-note').innerText}; }"""
    for spec, card in (
        ("magnitude:hf:a/b/c.gguf", "Magnitude runs this one, and manages its memory itself."),
        ("openai:gpt-5.5", "This is a cloud model."),
    ):
        said = pg.evaluate(show, [spec, False])
        assert said["rows"] == ["Keep the model loaded"]
        assert said["card"].startswith(card) and not said["two"]
        assert said["note"].endswith("Memory and speed are only for models that run with Ollama.")
    said = pg.evaluate(show, ["small:1b", True])
    assert said["rows"] == [] and said["two"]
    assert "loads the model again with your next message" in said["note"]


def test_the_menus_way_to_the_dials_is_called_what_the_page_is(gw, pg):
    # "Model settings" opened a page called "Tuning", with another one called "Models" beside it.
    link = pg.locator("#mmTuning")
    name = link.text_content()
    pg.evaluate("document.querySelector('#mmTuning').click()")
    until(lambda: pg.locator("#stPane-tuning").is_visible())
    assert pg.inner_text("#stPaneTitle") == name


def test_a_shorter_context_is_no_advice_where_there_is_little_room_already(gw, pg):
    # "A shorter context leaves more room on the card." and right below it, in the same orange, "this
    # leaves little room for the chat": whoever followed the one got the other.
    local = Local(pg)
    pg.evaluate("openSettings('tuning')")
    for context, said, helps in ((32768, "32K", True), (8192, "8K", False)):
        local.loaded(context=context, cpu_percent=40)
        until(lambda s=said: f"Loaded with {s} context" in local.says())
        assert "40% of it runs on the processor" in local.says()
        assert ("A shorter context leaves more room on the card." in local.says()) is helps


def test_a_mixture_of_experts_partly_on_the_processor_is_no_warning(gw, pg):
    # "Best for this computer", "Runs well", and then Tuning said of it, in orange, that it is slow.
    local = Local(pg)
    pg.evaluate("openSettings('tuning')")
    for mixture in (True, False):
        local.loaded(context=32768, cpu_percent=40, mixture=mixture)
        until(lambda m=mixture: ("which suits this kind of model" in local.says()) is m)
        assert "40% of it runs on the processor" in local.says()
        assert ("That makes it slower" in local.says()) is not mixture
        assert "A shorter context leaves more room on the card." in local.says()
        orange = pg.evaluate("document.querySelector('#tnLoaded').classList.contains('pending')")
        assert orange is not mixture


def test_a_context_length_is_judged_while_it_is_typed(gw, pg):
    # 32768 was typed, and neither the slider nor the words under the label moved until the keyboard
    # left the field. Whether it counts could only be guessed.
    local = Local(pg)
    local.tuning |= {"limits": {"context": 262144, "parameters": {}}}
    pg.evaluate("openSettings('tuning')")
    until(lambda: "supports up to 256K" in pg.inner_text("#tnCtxHint"))
    pg.click("#tn-num_ctx")

    def shown() -> tuple[str, int]:
        return pg.inner_text("#tnCtxHint"), pg.evaluate("tnStops()[+$('#tnCtxRange').value]")

    pg.keyboard.type("4096")
    until(lambda: "leaves little room" in shown()[0] and shown()[1] == 4096)
    # An answer to something else doesn't put the saved one back.
    pg.evaluate("tnFill()")
    assert "leaves little room" in shown()[0] and shown()[1] == 4096
    pg.keyboard.press("Control+a")
    pg.keyboard.type("131072", delay=20)
    until(lambda: "How much of the chat" in shown()[0] and shown()[1] == 131072)
    assert pg.evaluate("document.activeElement.id") == "tn-num_ctx"
    # Emptied, it is automatic again. What is no length at all changes nothing until it is left.
    pg.keyboard.press("Control+a")
    pg.keyboard.press("Delete")
    until(lambda: "Automatic is" in shown()[0] and shown()[1] == 32768)
    pg.keyboard.type("12")
    pg.wait_for_timeout(500)
    assert "Automatic is" in shown()[0] and shown()[1] == 32768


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
    # Who asked for that in Tuning read that the graphics card is too small, and that a shorter
    # context would help.
    pg.evaluate("state.settings.tuning.num_gpu=10")
    local.loaded(cpu_percent=60)
    assert (
        "60% of it runs on the processor, because \u201cLayers on the graphics card\u201d is 10"
        in (local.says())
    )
    assert "too small" not in local.says() and "shorter context" not in local.says()
    pg.evaluate("state.settings.tuning.num_gpu=null")
    local.loaded(cpu_percent=60, context=32768)
    assert "too small for all of it" in local.says() and "shorter context" in local.says()
    local.loaded(state="loading", waits_for="")
    assert local.says() == "Loading into memory\u2026"
    local.loaded(state="loading", waits_for="", reload=True)
    assert local.says() == (
        "Loading into memory\u2026 This load still has the settings from before. "
        "Your next message loads it again, with the ones you have now."
    )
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
        pg.click("#closeSettings")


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
    # The first time, "Not connected" stood there until the service had answered.
    until(lambda: says.inner_text() == "Checking\u2026")
    until(lambda: says.inner_text() == "Connected to localhost:1234 \u00b7 2 models")
    assert asked == [("", "http://localhost:1234/v1")] and problem.inner_text() == ""
    assert not row.locator("[data-act=remove-key]").is_visible()
    # Switched off while it is checked, the button dropped the keyboard on the way.
    assert pg.evaluate("document.activeElement.dataset.act") == "save-base"
    # It is started and closed all day long: opened again, Settings said "Connected" of one that is off.
    known["http://localhost:1234/v1"] = providers.Cloud("unreachable", "Nothing answers there.")
    pg.click("#closeSettings")
    pg.evaluate("openSettings('models')")
    until(lambda: says.inner_text() == "Can\u2019t be reached")
    # And before its first model it is at the right address.
    known["http://localhost:1234/v1"] = providers.Cloud("empty", "It has no model yet.")
    row.locator("[data-act=check]").click()
    until(lambda: says.inner_text() == "No models yet")
    assert pg.get_attribute("#setOpenaiBase", "aria-invalid") is None
    assert problem.bounding_box()["y"] > pg.locator("#setOpenaiBase").bounding_box()["y"]
    assert row.locator("[data-act=check]").is_visible()


def test_a_service_of_ones_own_is_called_by_its_name_everywhere(gw, pg, monkeypatch):
    # LM Studio's address stood under "OpenAI", so the header, the menu and Tuning all said that
    # what is written to it goes to OpenAI.
    from cagentic import providers

    known = {
        "http://localhost:1234/v1": providers.Cloud("works", models=("openai:qwen/qwen3-8b",)),
        providers.OPENAI_URL: providers.Cloud("works", models=("openai:gpt-5.6",)),
    }
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(providers, "_ask_cloud", lambda _client, _provider, base: known[base])
    header, expect = pg.locator("#modelSwitch"), sync_api.expect
    for change, spec, name, place, cloud, tuning in (
        (
            {"openai_base_url": "localhost:1234/v1"},
            "openai:qwen/qwen3-8b",
            "Qwen3 8B",
            "localhost:1234",
            "Use ChatGPT or Claude",
            "This one runs at localhost:1234, which has settings of its own.",
        ),
        (
            {"openai_base_url": "", "openai_api_key": "sk-mine-0123456789"},
            "openai:gpt-5.6",
            "GPT-5.6",
            "OpenAI",
            "Cloud models",
            "This is a cloud model.",
        ),
    ):
        gw.update_settings(change)
        assert "error" not in gw.set_model(spec)
        pg.reload()
        until(lambda: pg.evaluate("state.bootReady"))
        expect(header).to_contain_text(name)
        assert place in header.get_attribute("title")
        header.click()
        expect(pg.locator(".mm-group", has_text=place)).to_have_count(1)
        expect(pg.locator("#mmProviders")).to_have_text(cloud)
        pg.keyboard.press("Escape")
        pg.evaluate("openSettings('tuning')")
        until(lambda: pg.inner_text("#tnLoaded").startswith(tuning))
        # And which of two models with one name is the default, when one of them is a service's.
        pg.evaluate("openSettings('models')")
        groups = "[...document.querySelectorAll('#setModel optgroup')].map(g=>g.label)"
        until(lambda: place in pg.evaluate(groups) or pg.evaluate(groups) == [])
        pg.click("#closeSettings")


def test_a_number_in_tuning_changes_only_by_what_is_typed(gw, pg):
    # Whoever clicked into a box and then scrolled on with the mouse over it changed it on the way:
    # an empty "Longest reply" became 1, so that every reply ended after one word, and an empty
    # context length became 1,024. Both said "Saved".
    Local(pg)
    pg.set_viewport_size({"width": 1100, "height": 600})
    pg.evaluate("openSettings('tuning')")
    pg.click("#tnMore > summary")
    body = pg.locator("#stBody")

    def saved(name):
        return gw.get_settings()["tuning"][name]

    for name in ("num_ctx", "num_predict", "min_p"):
        box = pg.locator(f"#tn-{name}")
        box.click()
        box.hover()
        before = body.evaluate("e=>e.scrollTop")
        pg.mouse.wheel(0, 60)
        until(lambda b=before: body.evaluate("e=>e.scrollTop") > b)  # the page moves instead
        assert box.input_value() == "" and saved(name) in (None, -1)
        assert pg.evaluate("document.activeElement.id") == f"tn-{name}"
        pg.keyboard.press("ArrowUp")  # by the browser's rule: the lowest number, and Min P 1
        assert box.input_value() == ""
        pg.keyboard.type("1")  # and one can still type
        assert box.input_value() == "1"
        pg.keyboard.press("Backspace")
    port = pg.locator("#setGwPort")
    pg.evaluate("openSettings('general'); $('#setGwPort').closest('details').open=true")
    port.click()
    was = port.input_value()
    pg.mouse.wheel(0, 60)
    pg.wait_for_timeout(100)
    assert port.input_value() == was
    port.fill("9000")
    port.press("Tab")
    until(lambda: gw.config["gateway"]["port"] == 9000)
    port.fill("")  # it said "Enter a port number", with the usual one written in the empty box
    port.press("Tab")
    until(lambda: gw.config["gateway"]["port"] == 8700)
    assert port.input_value() == "8700"


def test_a_comma_is_a_decimal_point_in_tuning(gw, pg):
    # The box dropped it without a word: "0,1" was saved as 1, and "0,05" was refused as 5.
    Local(pg)
    pg.evaluate("openSettings('tuning')")
    pg.click("#tnMore > summary")
    for name, typed, value in (
        ("min_p", "0,05", 0.05),
        ("repeat_penalty", "1,1", 1.1),
        ("presence_penalty", "-0,5", -0.5),
        ("num_ctx", "16,384", 16384),  # there it can only stand between thousands
    ):
        pg.click(f"#tn-{name}")
        pg.keyboard.type(typed)
        pg.keyboard.press("Tab")
        until(lambda n=name, v=value: gw.get_settings()["tuning"][n] == v)
    # Pasted as well, in place of what is there.
    pg.evaluate("openSettings('general')")
    pg.fill("#setName", " 0,9")
    pg.keyboard.press("ControlOrMeta+A")
    pg.keyboard.press("ControlOrMeta+C")
    pg.evaluate("openSettings('tuning')")
    pg.fill("#tn-top_p", "0.5")
    pg.keyboard.press("ControlOrMeta+A")
    pg.keyboard.press("ControlOrMeta+V")
    pg.keyboard.press("Tab")
    until(lambda: gw.get_settings()["tuning"]["top_p"] == 0.9)


def test_a_number_that_is_too_large_is_told_the_limit(gw, pg):
    # "Enter a whole number, 1,024 or more" was the answer to 99,999,999,999.
    Local(pg)
    pg.evaluate("openSettings('tuning')")
    pg.fill("#tn-num_ctx", "99999999999")
    pg.press("#tn-num_ctx", "Tab")
    until(lambda: "from 1,024 to 10,485,760" in pg.inner_text(".st-field-error"))
    pg.fill("#tn-num_ctx", "12")
    pg.press("#tn-num_ctx", "Tab")
    until(lambda: "1,024 or more" in pg.inner_text(".st-field-error"))


def test_a_save_that_takes_a_while_goes_on_saying_so(gw, pg, monkeypatch):
    # "Saving…" went after two seconds like "Saved" does, while a silent address takes ten.
    save = gw.update_settings
    monkeypatch.setattr(gw, "update_settings", lambda data: (time.sleep(2.5), save(data))[1])
    pg.evaluate("openSettings('models')")
    pg.evaluate("void saveSetting({effort: 'high'})")
    pg.wait_for_timeout(2100)
    assert pg.inner_text("#settingsStatus") == "Saving\u2026"
    until(lambda: pg.inner_text("#settingsStatus") == "Saved")


def test_a_refused_number_waits_to_be_corrected(gw, pg):
    # It went back to the old one, and the reason with it, as soon as the next box was saved: too
    # fast to be read by somebody who changes a few in a row.
    pg.evaluate("openSettings('tuning')")
    pg.click("#tnMore > summary")
    pg.fill("#tn-keep_recent", "9999")
    pg.fill("#tn-top_k", "30")
    pg.press("#tn-top_k", "Tab")
    until(lambda: pg.evaluate("state.settings.tuning.top_k") == 30)
    until(lambda: pg.inner_text("#settingsStatus") == "Saved")
    wrong = pg.locator(".st-field-error")
    assert wrong.all_inner_texts() == ["Enter a whole number from 4 to 200."]
    assert pg.input_value("#tn-keep_recent") == "9999"
    # The reset and the next time Settings opens show what is saved.
    saved = str(gw.get_settings()["tuning"]["keep_recent"])
    for back in ("closeSettings(); openSettings('tuning')", "$('#tnReset').click()"):
        pg.fill("#tn-keep_recent", "9999")
        pg.press("#tn-keep_recent", "Tab")
        assert wrong.count() == 1
        pg.evaluate(back)
        if "Reset" in back:
            pg.click("#confirmOk")
        until(lambda: pg.input_value("#tn-keep_recent") == saved)
        assert wrong.count() == 0


def test_the_context_meter_comes_back_with_a_model(gw, pg):
    # The last model was deleted and another one chosen: the meter of the open chat stayed away
    # until the next reply, because it asked while there was none yet.
    send(pg, "hello")
    meter = pg.locator("#tokenStats")
    until(lambda: not pg.evaluate("state.busy") and meter.is_visible())
    pg.evaluate("adoptModel('')")
    until(lambda: not meter.is_visible())  # nothing reads this chat now, so there is no share of it
    pg.evaluate("adoptModel('test-model')")
    until(meter.is_visible)


def test_a_double_click_on_save_saves_a_key_once(gw, pg, monkeypatch):
    # Whoever replaced a key with a double click read "Paste the key first." in red: it had been
    # saved and its box emptied before the second click came. (The first key puts "Remove" under the
    # pointer, and `_firstPress` keeps that click from it.)
    from cagentic import providers

    works = providers.Cloud("works", models=("anthropic:claude-opus-5-6",))
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(providers, "_ask_cloud", lambda *_a: works)
    pg.evaluate("openSettings('models')")
    status = pg.locator("#settingsStatus")
    for key in ("sk-ant-0123456789abcdef", "sk-ant-9876543210fedcba"):
        pg.fill("#setAnthropicKey", key)
        button = pg.locator("[data-provider=anthropic] [data-act=save-key]")
        button.scroll_into_view_if_needed()
        box = button.bounding_box()
        pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        pg.mouse.down()
        pg.mouse.up()
        until(lambda k=key: gw.get_settings()["providers"]["anthropic"]["key_hint"] == k[-4:])
        until(lambda: status.inner_text() == "Key saved")
        pg.mouse.down(click_count=2)
        pg.mouse.up(click_count=2)
        pg.wait_for_timeout(400)
        assert status.inner_text() == "Key saved"
        assert gw.get_settings()["providers"]["anthropic"]["key_hint"] == key[-4:]
        pg.evaluate("stStatus('')")


def test_a_service_chosen_in_another_window_is_named_in_this_one(gw, pg, monkeypatch):
    # The menu had it right, and the header went on saying that messages are sent to OpenAI: the
    # settings of a page were only asked for again when somebody opened them.
    from cagentic import providers

    model = "openai:qwen/qwen3-8b"
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(
        providers, "_ask_cloud", lambda *_a: providers.Cloud("works", models=(model,))
    )
    gw.update_settings({"openai_api_key": "sk-mine-0123456789"})
    assert "error" not in gw.set_model(model)
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady&&!!mm.catalog"))
    header = pg.locator("#modelSwitch")
    assert "OpenAI\u2019s servers" in header.get_attribute("title")
    gw.update_settings({"openai_base_url": "localhost:1234/v1"})  # what the other window did
    pg.evaluate("loadModelCatalog()")  # as when this one gets the focus
    until(lambda: "runs at localhost:1234" in header.get_attribute("title"))


class SmallOllama:
    """An Ollama with one model, as far as Settings asks."""

    def __enter__(self):
        class Answers(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = {"version": "0.40.0", "models": []}
                if self.path == "/api/tags":
                    details = {"family": "llama", "quantization_level": "Q4_K_M"}
                    body["models"] = [{"name": "small:1b", "size": 10**9, "details": details}]
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_a):
        self.server.shutdown()
        self.server.server_close()


def test_an_address_stays_as_it_was_typed_until_it_is_saved(gw, pg):
    # The look at Ollama every few seconds put the saved address back as soon as the cursor was
    # elsewhere: in the box for the key that belongs to it, which was then sent to the old address.
    pg.evaluate("openSettings('models')")
    pg.fill("#setOllamaHost", "192.168.1.50")
    pg.fill("#setOpenaiBase", "router.example/v1")
    pg.click("#setOpenaiKey")
    pg.evaluate("memPoll()")
    pg.evaluate("saveSetting({effort:'high'})")
    assert pg.input_value("#setOpenaiBase") == "router.example/v1"
    assert pg.input_value("#setOllamaHost") == "192.168.1.50"
    # Opened again, the page shows what is saved.
    pg.click("#closeSettings")
    pg.evaluate("openSettings('models')")
    assert pg.input_value("#setOpenaiBase") == "https://api.openai.com/v1"
    assert pg.input_value("#setOllamaHost") != "192.168.1.50"


def test_an_address_that_cannot_be_used_can_be_corrected(gw, pg):
    # The box went back to the old address, and what was wrong stood at the top of the window.
    pg.evaluate("openSettings('models')")
    for provider, box, act in (
        ("ollama", "#setOllamaHost", "save-host"),
        ("openai", "#setOpenaiBase", "save-base"),
    ):
        card = pg.locator(f'.st-provider[data-provider="{provider}"]')
        problem = card.locator(".st-problem")
        pg.fill(box, "htp://192.168.1.50:1234")
        card.locator(f"[data-act={act}]").click()
        sync_api.expect(problem).to_contain_text("That address can't be used")
        pg.evaluate("memPoll()")
        assert pg.input_value(box) == "htp://192.168.1.50:1234"
        assert pg.get_attribute(box, "aria-invalid") == "true"
        assert pg.evaluate("document.activeElement.id") == box[1:]
        assert pg.inner_text("#settingsStatus") == ""
        assert problem.bounding_box()["y"] > pg.locator(box).bounding_box()["y"]
        pg.keyboard.press("End")
        pg.keyboard.type("5")
        assert problem.inner_text() == "" and pg.get_attribute(box, "aria-invalid") is None


def test_a_saved_address_says_at_once_whether_ollama_is_there(gw, pg, monkeypatch):
    # "Saved" and "No models yet" about an address where nothing answers; and after the right one,
    # "Not running" and "Ollama is off" for up to twenty seconds, until the next look at it.
    from cagentic import desktop

    monkeypatch.setattr(desktop, "ollama_is_missing", lambda _host: False)
    monkeypatch.setattr(desktop, "_can_start", lambda _host: True)
    pg.evaluate("openSettings('models')")
    row = pg.locator("[data-provider=ollama]")
    # The page has looked before those two lines: "Not installed" could still come in below.
    pg.evaluate("memPoll()")
    sync_api.expect(row.locator(".st-provider-state")).to_have_text("Not running")
    pg.evaluate("""() => { window.said = [];
      const at = document.querySelector('[data-provider=ollama] .st-provider-state');
      new MutationObserver(() => said.push(at.textContent)).observe(at, {childList: true}); }""")
    with SmallOllama() as there:
        for typed, states in (
            ("127.0.0.1:9", ["Checking\u2026", "Not running"]),
            (
                there,
                ["Checking\u2026", "1 chat model"],
            ),  # the list of installed ones counts the others too
        ):
            pg.evaluate("said.length = 0")
            pg.fill("#setOllamaHost", typed)
            pg.press("#setOllamaHost", "Enter")
            sync_api.expect(row.locator(".st-provider-state")).to_have_text(states[-1])
            sync_api.expect(row.locator("[data-act=save-host]")).to_be_enabled()
            assert list(dict.fromkeys(pg.evaluate("said"))) == states
            assert pg.input_value("#setOllamaHost") == f"http://{typed}"
            assert pg.evaluate("ollamaOff()") == (typed != there)


@pytest.fixture
def slow_saves(gw, monkeypatch):
    """Saves that are done, but answered only when the test says so: `slow_saves[n].set()`."""
    from cagentic import providers

    refused = providers.Cloud("refused", problem="It refused this key.", field="key")
    monkeypatch.setattr(providers, "_CLOUDS", {})
    monkeypatch.setattr(providers, "_ask_cloud", lambda *_a: refused)
    save, gates = gw.update_settings, []

    def held(data):
        gate = threading.Event()
        gates.append(gate)
        answer = save(data)
        gate.wait(8)
        return answer

    monkeypatch.setattr(gw, "update_settings", held)
    return gates


def test_what_is_typed_while_a_save_is_answered_stays(gw, pg, slow_saves):
    # A service or an address where nothing is can take ten seconds. Who saw the wrong digit and
    # corrected it by then had the old address back in the middle of the new one, and the right
    # key was cleared away with the wrong one.
    pg.evaluate("openSettings('models')")
    for provider, box, first, second in (
        ("ollama", "#setOllamaHost", "127.0.0.1:9", "127.0.0.1:8"),
        ("openai", "#setOpenaiBase", "127.0.0.1:9/v1", "127.0.0.1:8/v1"),
        ("openai", "#setOpenaiKey", "sk-wrong-0123456789", "sk-right-0123456789"),
        ("anthropic", "#setAnthropicKey", "sk-ant-wrong-0123456789", "sk-ant-right-0123456789"),
    ):
        state = pg.locator(f"[data-provider={provider}] .st-provider-state")
        pg.fill(box, first)
        pg.press(box, "Enter")
        sync_api.expect(state).to_have_text("Checking\u2026")
        pg.fill(box, second)
        until(lambda: slow_saves)
        slow_saves.pop().set()
        sync_api.expect(state).not_to_have_text("Checking\u2026")
        pg.evaluate("memPoll()")
        pg.wait_for_timeout(200)
        assert pg.input_value(box) == second


def test_the_end_of_a_save_leaves_the_keyboard_where_somebody_types(gw, pg, slow_saves):
    # Half of the Anthropic key went into OpenAI's box: that is where the keyboard was put when the
    # service had refused its own.
    pg.evaluate("openSettings('models')")
    pg.fill("#setOllamaHost", "192.168.1.50")
    pg.fill("#setOpenaiKey", "sk-wrong-0123456789")
    pg.press("#setOpenaiKey", "Enter")
    pg.click("#setAnthropicKey")
    pg.keyboard.type("sk-ant-")
    until(lambda: slow_saves)
    slow_saves.pop().set()
    problem = pg.locator("[data-provider=openai] .st-problem")
    sync_api.expect(problem).to_have_text("It refused this key.")
    pg.keyboard.type("0123456789")
    assert pg.input_value("#setAnthropicKey") == "sk-ant-0123456789"
    assert pg.input_value("#setOpenaiKey") == ""
    # Nor does a key for Anthropic send away the address typed for Ollama.
    pg.press("#setAnthropicKey", "Enter")
    until(lambda: slow_saves)
    slow_saves.pop().set()
    sync_api.expect(pg.locator("[data-provider=anthropic] .st-problem")).not_to_be_empty()
    pg.evaluate("memPoll()")
    pg.wait_for_timeout(200)
    assert pg.input_value("#setOllamaHost") == "192.168.1.50"


def test_the_newest_save_of_a_service_says_how_it_ended(gw, pg, slow_saves):
    # The first of two answers took "Checking…" away and said "Saved" while the second, corrected
    # address was still being asked; and a service that had answered was "Not connected" until
    # another one, saved after it, had answered as well.
    pg.evaluate("openSettings('models')")
    ollama = pg.locator("[data-provider=ollama] .st-provider-state")
    pg.fill("#setOllamaHost", "127.0.0.1:9")
    pg.press("#setOllamaHost", "Enter")
    until(lambda: len(slow_saves) == 1)
    pg.press("#setOllamaHost", "Enter")  # again, out of impatience: it is on its way already
    pg.fill("#setOllamaHost", "127.0.0.1:8")
    pg.press("#setOllamaHost", "Enter")
    until(lambda: len(slow_saves) == 2)
    slow_saves[0].set()
    pg.wait_for_timeout(500)
    assert ollama.inner_text() == "Checking\u2026"
    assert pg.inner_text("#settingsStatus") == "Saving\u2026"
    slow_saves[1].set()
    sync_api.expect(ollama).not_to_have_text("Checking\u2026")
    assert pg.input_value("#setOllamaHost") == "http://127.0.0.1:8"

    pg.fill("#setOpenaiKey", "sk-0123456789abcdef")
    pg.press("#setOpenaiKey", "Enter")
    until(lambda: len(slow_saves) == 3)
    pg.fill("#setAnthropicKey", "sk-ant-0123456789abcdef")
    pg.press("#setAnthropicKey", "Enter")
    until(lambda: len(slow_saves) == 4)
    slow_saves[2].set()
    openai = pg.locator("[data-provider=openai] .st-provider-state")
    sync_api.expect(openai).to_contain_text("Key refused")
    slow_saves[3].set()


def test_an_ollama_on_another_computer_is_not_called_this_one(gw, pg, monkeypatch):
    # "On this computer" stood beside the address of another one, and over its models everywhere.
    from cagentic import desktop

    monkeypatch.setattr(desktop, "_is_local_host", lambda _host: False)
    with SmallOllama() as there:
        pg.evaluate("openSettings('models')")
        pg.fill("#setOllamaHost", there)
        pg.press("#setOllamaHost", "Enter")
        kind = pg.locator("[data-provider=ollama] .st-provider-kind")
        sync_api.expect(kind).to_have_text("On another computer")
        pg.click("#closeSettings")
        pg.evaluate("openModels('installed')")
        summary = pg.locator(".mb-installed-summary span").first
        sync_api.expect(summary).to_contain_text("GB on another computer")
        pg.evaluate("mbDelete('small:1b')")
        question = pg.locator("#confirmModal")
        sync_api.expect(question).to_contain_text("on the computer Ollama runs on.")


def test_tab_reaches_everything_in_the_settings_and_stays_in_them(gw, pg):
    """With "Advanced" folded at the end of a page, Tab walked out of the window from there, and the
    links under About were never reached: from the button before them Tab went back to the start."""
    here = (
        "const a=document.activeElement; return a===document.body?'out':"
        "(a.matches('summary')?'folded: ':'')+(a.id||a.getAttribute('href')||a.textContent.trim())"
    )
    walked = {}
    for pane in ("general", "about"):
        pg.evaluate("p=>openSettings(p)", pane)
        pg.locator(f"#stTab-{pane}").focus()
        walked[pane] = []
        for _ in range(12):
            pg.keyboard.press("Tab")
            walked[pane].append(pg.evaluate(f"()=>{{{here}}}"))
        assert "out" not in walked[pane]
        assert f"stTab-{pane}" in walked[pane], "it never came round"
    after = walked["general"].index("folded: Advanced") + 1
    assert walked["general"][after] in ("closeSettings", "stTab-general")
    links = pg.locator("#stPane-about a[href]:visible")
    assert links.count() == 2
    assert {one.get_attribute("href") for one in links.all()} <= set(walked["about"])


def test_the_context_memory_is_changed_after_a_yes_and_says_what_it_frees(gw, pg):
    # Two variables in PowerShell and a restart by hand, until now. And "half the memory" promised
    # 2 GB for a model where it is a quarter of one, so the number is the chosen model's own.
    local = Local(pg)
    shares, sent = {"q8_0": 0.53125, "q4_0": 0.28125}, []
    local.tuning["context_memory"] = {"kind": "", "shares": shares, "why_not": ""}
    local.tuning["limits"]["context_cost"] = {"token": 114688, "fixed": 0}

    def change(route):
        sent.append(route.request.post_data_json["kind"])
        memory = {**local.tuning["context_memory"], "kind": sent[-1]}
        local.tuning = {**local.tuning, "context_memory": memory}
        route.fulfill(json=local.tuning)

    pg.route("**/api/ollama/context-memory", change)
    pg.evaluate("openSettings('tuning',{focus:'#tnKeep'})")
    box, hint = pg.locator("#tnKeep"), pg.locator("#tnKeepHint")
    until(lambda: "half frees about 1.8 GB" in hint.inner_text())
    assert "32K of context" in hint.inner_text()
    box.select_option("q8_0")
    assert box.input_value() == "" and not sent, "not before somebody has said yes"
    pg.click("#confirmCancel")
    assert box.input_value() == "" and not sent
    box.select_option("q4_0")
    pg.click("#confirmOk")
    until(lambda: box.input_value() == "q4_0" and sent == ["q4_0"])
    assert "it frees about 2.7 GB" in hint.inner_text()
    assert pg.inner_text("#tnChanged") == "1 changed"
    # "Reset this page" means this, too.
    pg.click("#tnReset")
    assert "Ollama restarts" in pg.inner_text("#confirmMsg")
    pg.click("#confirmOk")
    until(lambda: box.input_value() == "" and sent == ["q4_0", ""])
    # Where it can't be changed, the reason is there and the box is not.
    local.tuning["context_memory"] = {"kind": "", "shares": shares, "why_not": "It runs elsewhere."}
    pg.evaluate("tnLoadStatus()")
    until(lambda: hint.inner_text().endswith("It runs elsewhere."))
    assert box.is_disabled()
